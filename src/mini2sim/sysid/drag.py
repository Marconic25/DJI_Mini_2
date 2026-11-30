"""Drag and wind identification from steady cruise legs flown in opposite headings.

Physical model
--------------
In steady level flight the horizontal component of the thrust vector balances the aerodynamic
drag.  With the thrust specific force in the heading frame (forward, right) obtained from the
logged Euler angles (see :func:`mini2sim.sysid._common.tilt_accel`)::

    a_t = ( -g_eff tan(theta),  g_eff tan(phi) / cos(theta) ),     g_eff = g - d(v_up)/dt

the horizontal momentum equation ``m dv_g/dt = m R(psi) a_t - D`` gives, at (quasi-)steady state,

    y := R(psi) a_t - dv_g/dt = D(v_a) / m ,           v_a = v_g - w     (air-relative velocity)

with the **drag model of the vehicle** (:mod:`mini2sim.vehicle.aero`), in heading-frame
components ``(u, v) = R(psi)^T v_a``::

    D_f = 1/2 rho CdA_x |u| u + k_lin u            D_r = 1/2 rho CdA_y |v| v + k_lin v

where ``k_lin = k_d * sum(omega)`` is the linear rotor drag [N/(m/s)].  The unknowns are
``theta = (CdA_x, k_lin, w_n, w_e [per wind group], optional trim offsets)``.  ``CdA_y`` is *not*
identifiable from forward flight (the lateral air speed is only the small crosswind) and is tied to
``CdA_x`` by an assumed ratio (default: nominal parameter file).

Each leg is reduced to one observation (mean over the steady tail of the leg), weighted by its
standard error; the nonlinear least squares is solved with ``scipy.optimize.least_squares`` and

* the covariance is ``chi2_red_eff (J^T J)^-1`` (Gauss-Newton, Birge ratio ``max(1, chi2/dof)`` so
  that unmodelled gusts inflate rather than deflate the uncertainty),
* a cluster bootstrap over *leg pairs* (a leg and its opposite-heading partner stay together) gives
  percentile confidence intervals.

Identifiability
---------------
The aircraft regulates *ground* velocity, so on a single heading the legs only differ in
``|v_g|`` and ``D(v_g - w)`` is a quadratic in ``v_g`` whose three coefficients mix
``CdA, k_lin, w``: wind and drag are nearly collinear.  A leg and its reverse have air speeds
``|v_g -/+ w_par|``; the pair therefore separates the *even* part of ``D`` (drag) from the *odd*
part (wind), and wind perpendicular to the legs shows up as a thrust direction that is not
aligned with the ground track.  See ``docs/sysid.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from mini2sim.logs.segment import Segment

from ._common import (
    Estimate,
    G,
    circ_mean,
    lsq_covariance,
    n_eff,
    percentile_ci,
    rot2,
    seg_slice,
    tilt_accel,
)

#: scales used to keep the optimiser variables O(1): CdA in 1e-2 m^2, k_lin in 1e-2 N/(m/s)
_S_CDA = 1e-2
_S_K = 1e-2


@dataclass(frozen=True)
class CruiseLeg:
    """Steady-state observation of one cruise leg (see module docstring)."""

    log_index: int
    t_start: float
    t_end: float
    mode: str
    amplitude: float
    v_ground: np.ndarray  # mean NED horizontal ground velocity [m/s]
    yaw: float  # circular mean heading [rad]
    y: np.ndarray  # thrust specific force minus ground acceleration, NED [m/s^2]
    sigma: float  # 1-sigma uncertainty of each component of y [m/s^2]
    accel: np.ndarray  # NED horizontal ground acceleration over the window [m/s^2]
    n: int
    group: int = 0  # wind group (flight)
    pair: int = -1  # bootstrap unit (leg + opposite partner)
    #: body-axis geometry factors (mean cos pitch, mean cos roll); 1.0 = heading-frame model
    cos_f: float = 1.0
    cos_r: float = 1.0

    def course(self) -> float:
        return float(np.arctan2(self.v_ground[1], self.v_ground[0]))


def _slope(t: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """OLS slope of v(t) and the residual std."""
    tc = t - t.mean()
    sxx = float(tc @ tc)
    if sxx <= 0 or len(t) < 3:
        return 0.0, float("nan")
    b = float(tc @ (v - v.mean()) / sxx)
    res = v - v.mean() - b * tc
    return b, float(np.sqrt(res @ res / max(len(t) - 2, 1)))


def extract_legs(
    df: pd.DataFrame,
    segments: list[Segment],
    log_index: int = 0,
    steady_fraction: float = 0.5,
    bias_rad: tuple[float, float] = (0.0, 0.0),
    sigma_floor: float = 0.01,
    min_samples: int = 8,
    body_axes: bool = False,
) -> list[CruiseLeg]:
    """Reduce every ``cruise`` segment of a log to a :class:`CruiseLeg`.

    Parameters
    ----------
    steady_fraction
        the last this fraction of the segment is used (the front part is the transient).
    bias_rad
        known attitude offsets ``(roll, pitch)`` subtracted from the logged angles (e.g. from a
        hover in calm air).
    body_axes
        the airframe drag of the vehicle model acts along the *body* axes (``vehicle/aero.py``).
        With tilt ``theta`` the thrust-balance observation then equals
        ``1/2 rho CdA cos(theta) u^2 + k_lin u / sqrt(cos(theta) cos(phi))`` (``u`` the
        heading-frame air speed): the heading-frame model is biased by ~10 % of the drag at 27 deg
        tilt.  ``True`` records the mean ``cos(theta)``, ``cos(phi)`` per leg, which
        :func:`predict_legs` applies.  Default ``False`` (pure heading-frame model).
    """
    legs: list[CruiseLeg] = []
    t = df["t"].to_numpy(dtype=float)
    for seg in segments:
        if seg.kind != "cruise":
            continue
        sl = seg_slice(df, seg, steady_fraction)
        if sl.stop - sl.start < min_samples:
            continue
        ts = t[sl]
        vn, ve, vd = (df[c].to_numpy(dtype=float)[sl] for c in ("vel_n", "vel_e", "vel_d"))
        roll = df["roll"].to_numpy(dtype=float)[sl] - bias_rad[0]
        pitch = df["pitch"].to_numpy(dtype=float)[sl] - bias_rad[1]
        yaw = df["yaw"].to_numpy(dtype=float)[sl]
        if not np.all(np.isfinite([vn, ve, vd, roll, pitch, yaw])):
            continue
        an, sn = _slope(ts, vn)
        ae, se = _slope(ts, ve)
        ad, _ = _slope(ts, vd)
        g_eff = G - ad  # a_up = -d(vel_d)/dt
        a_f, a_r = tilt_accel(roll, pitch, g_eff)
        a_n = np.cos(yaw) * a_f - np.sin(yaw) * a_r
        a_e = np.sin(yaw) * a_f + np.cos(yaw) * a_r
        y = np.array([a_n.mean() - an, a_e.mean() - ae])
        # uncertainty: SEM of the thrust acceleration + slope error of the velocity regression
        sem_t = np.mean(
            [np.std(a_n, ddof=1) / np.sqrt(n_eff(a_n)), np.std(a_e, ddof=1) / np.sqrt(n_eff(a_e))]
        )
        nn = len(ts)
        dtm = float(np.median(np.diff(ts)))
        sv = np.nanmean([sn, se])
        sem_slope = sv * np.sqrt(12.0 / (nn**3 * dtm**2)) if np.isfinite(sv) else 0.0
        sigma = float(max(np.hypot(sem_t, sem_slope), sigma_floor))
        legs.append(
            CruiseLeg(
                log_index=log_index,
                t_start=float(ts[0]),
                t_end=float(ts[-1]),
                mode=str(seg.metadata.get("mode", "N")),
                amplitude=float(seg.metadata.get("amplitude", np.nan)),
                v_ground=np.array([vn.mean(), ve.mean()]),
                yaw=circ_mean(yaw),
                y=y,
                sigma=sigma,
                accel=np.array([an, ae]),
                n=nn,
                group=log_index,
                cos_f=float(np.mean(np.cos(pitch))) if body_axes else 1.0,
                cos_r=float(np.mean(np.cos(roll))) if body_axes else 1.0,
            )
        )
    return assign_pairs(legs)


def assign_pairs(legs: list[CruiseLeg], min_course_diff_deg: float = 150.0) -> list[CruiseLeg]:
    """Label opposite-heading partners (same log, mode, similar amplitude): common ``pair`` id.

    Greedy nearest-in-time matching; unpaired legs get their own id.
    """
    import dataclasses

    pair = [-1] * len(legs)
    nxt = 0
    for i, a in enumerate(legs):
        if pair[i] >= 0:
            continue
        best, best_dt = None, np.inf
        for j in range(i + 1, len(legs)):
            b = legs[j]
            if pair[j] >= 0 or b.log_index != a.log_index or b.mode != a.mode:
                continue
            if abs(abs(a.amplitude) - abs(b.amplitude)) > 0.1:
                continue
            dcourse = abs(np.angle(np.exp(1j * (a.course() - b.course()))))
            if np.degrees(dcourse) < min_course_diff_deg:
                continue
            if b.t_start - a.t_end < best_dt:
                best, best_dt = j, b.t_start - a.t_end
        pair[i] = nxt
        if best is not None:
            pair[best] = nxt
        nxt += 1
    return [dataclasses.replace(leg, pair=p) for leg, p in zip(legs, pair, strict=True)]


# --------------------------------------------------------------------------------- model
def drag_accel_body(
    v_air_body: np.ndarray,
    cda_x: float,
    cda_y: float,
    k_lin: float,
    rho: float,
    mass: float,
    cos_f: float = 1.0,
    cos_r: float = 1.0,
) -> np.ndarray:
    """Drag deceleration magnitude components ``D/m`` along the heading axes [m/s^2].

    ``v_air_body`` has shape (..., 2) = (u, v).  The returned vector is the drag force on the
    vehicle with sign reversed (i.e. the thrust specific force that balances it).
    """
    u, v = v_air_body[..., 0], v_air_body[..., 1]
    k_fac = 1.0 / np.sqrt(cos_f * cos_r)  # rotor speed grows with thrust 1/sqrt(cos cos)
    df = 0.5 * rho * cda_x * cos_f * np.abs(u) * u + k_lin * k_fac * u
    dr = 0.5 * rho * cda_y * cos_r * np.abs(v) * v + k_lin * k_fac * v
    return np.stack([df, dr], axis=-1) / mass


@dataclass
class DragResult:
    """Result of :func:`fit_drag` (see the module docstring for the model)."""

    cda_x: Estimate
    k_lin: Estimate
    wind: dict[int, tuple[Estimate, Estimate]]  # group -> (north, east) [m/s]
    trim_fwd_right: tuple[Estimate, Estimate] | None
    param_names: list[str]
    cov: np.ndarray
    corr: np.ndarray
    condition_number: float
    chi2_red: float
    dof: int
    n_legs: int
    n_pairs: int
    mass: float
    rho: float
    cda_y_ratio: float
    legs: list[CruiseLeg] = field(repr=False, default_factory=list)
    residuals: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    n_boot: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def cda_y(self) -> float:
        return self.cda_x.value * self.cda_y_ratio

    def drag_force(self, v_air: np.ndarray | float) -> np.ndarray:
        """Total forward drag force [N] at air speed ``v_air`` (straight flight)."""
        v = np.asarray(v_air, dtype=float)
        return 0.5 * self.rho * self.cda_x.value * np.abs(v) * v + self.k_lin.value * v

    def theta_cov(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of ``(CdA_x, k_lin)`` (first two parameters)."""
        return np.array([self.cda_x.value, self.k_lin.value]), self.cov[:2, :2]


def _unpack(theta: np.ndarray, groups: list[int], fit_bias: bool):
    cda = theta[0] * _S_CDA
    k = theta[1] * _S_K
    wind = {g: theta[2 + 2 * i : 4 + 2 * i] for i, g in enumerate(groups)}
    bias = theta[2 + 2 * len(groups) :][:2] if fit_bias else np.zeros(2)
    return cda, k, wind, bias


def predict_legs(
    theta: np.ndarray,
    legs: list[CruiseLeg],
    groups: list[int],
    mass: float,
    rho: float,
    cda_y_ratio: float,
    fit_bias: bool,
) -> np.ndarray:
    """Model prediction of ``y`` for every leg, shape (n_legs, 2), NED [m/s^2]."""
    cda, k, wind, bias = _unpack(theta, groups, fit_bias)
    out = np.zeros((len(legs), 2))
    for i, leg in enumerate(legs):
        r = rot2(leg.yaw)
        v_air = leg.v_ground - wind[leg.group]
        d_b = drag_accel_body(
            r.T @ v_air, cda, cda * cda_y_ratio, k, rho, mass, leg.cos_f, leg.cos_r
        )
        out[i] = r @ (d_b + bias * G)
    return out


def _solve(
    legs: list[CruiseLeg],
    mass: float,
    rho: float,
    cda_y_ratio: float,
    groups: list[int],
    fit_bias: bool,
    x0: np.ndarray | None = None,
):
    y = np.array([leg.y for leg in legs])
    sig = np.array([leg.sigma for leg in legs])[:, None]
    ng = len(groups)
    nb = 2 if fit_bias else 0
    if x0 is None:
        x0 = np.concatenate([[0.5, 1.0], np.zeros(2 * ng), np.zeros(nb)])
    lo = np.concatenate([[0.0, 0.0], np.full(2 * ng, -25.0), np.full(nb, -0.2)])
    hi = np.concatenate([[20.0, 50.0], np.full(2 * ng, 25.0), np.full(nb, 0.2)])
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def fun(th):
        return (
            (predict_legs(th, legs, groups, mass, rho, cda_y_ratio, fit_bias) - y) / sig
        ).ravel()

    best = None
    # two starts: a small and a large drag guess (the problem is mildly non-convex)
    starts = [x0]
    if x0 is not None:
        alt = x0.copy()
        alt[0], alt[1] = 1.5, 0.2
        starts.append(np.clip(alt, lo + 1e-9, hi - 1e-9))
    for s in starts:
        sol = least_squares(fun, s, bounds=(lo, hi), x_scale=1.0, method="trf")
        if best is None or sol.cost < best.cost:
            best = sol
    return best


def fit_drag(
    legs: list[CruiseLeg],
    mass_kg: float,
    rho: float = 1.225,
    cda_y_ratio: float = 0.0080 / 0.0065,
    wind_scope: str = "flight",
    fit_bias: bool = False,
    n_boot: int = 0,
    rng: np.random.Generator | None = None,
) -> DragResult:
    """Jointly estimate ``CdA_x``, ``k_lin`` and the wind from cruise legs (see module docstring).

    Parameters
    ----------
    legs
        from :func:`extract_legs` (any number of logs).
    mass_kg
        take-off mass; the estimate of ``CdA`` scales as ``1/rho`` and the drag force as ``m``.
    rho
        air density [kg/m^3] (ISA at the flight altitude; sea level by default).
    cda_y_ratio
        assumed ``CdA_y / CdA_x`` (not identifiable, see above).
    wind_scope
        ``'flight'``: one constant wind vector per log (default), ``'global'``: a single wind.
    fit_bias
        also estimate a thrust-tilt offset ``(forward, right)`` [rad], common to all legs (sensor
        trim / CoM offset); it enters the model as an additive ``g * offset`` specific force.
    n_boot
        number of cluster-bootstrap replicates (over leg pairs) for the percentile CIs.
    """
    import dataclasses

    if len(legs) < 2:
        raise ValueError("need at least two cruise legs")
    if wind_scope == "global":
        legs = [dataclasses.replace(leg, group=0) for leg in legs]
    elif wind_scope != "flight":
        raise ValueError("wind_scope must be 'flight' or 'global'")
    groups = sorted({leg.group for leg in legs})
    sol = _solve(legs, mass_kg, rho, cda_y_ratio, groups, fit_bias)
    th = sol.x
    n_obs = 2 * len(legs)
    p = len(th)
    chi2 = 2.0 * sol.cost
    dof = max(n_obs - p, 1)
    chi2_red = chi2 / dof
    cov_s = lsq_covariance(sol.jac, chi2, n_obs, inflation=1.0)  # = chi2_red (J^T J)^-1
    if chi2_red < 1.0:  # do not deflate: weights are estimated, not known exactly
        cov_s = cov_s / max(chi2_red, 1e-12)
    # convert to physical units
    scale = np.concatenate([[_S_CDA, _S_K], np.ones(p - 2)])
    cov = cov_s * np.outer(scale, scale)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    sv = np.linalg.svd(sol.jac, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    corr = cov / np.outer(std, std).clip(1e-300)

    warns: list[str] = []
    n_pairs = len({leg.pair for leg in legs})
    for g in groups:
        gl = [leg for leg in legs if leg.group == g]
        courses = np.array([leg.course() for leg in gl])
        spread = (
            np.max(np.abs(np.angle(np.exp(1j * (courses[:, None] - courses[None, :])))))
            if len(gl) > 1
            else 0.0
        )
        if np.degrees(spread) < 150.0:
            warns.append(
                f"wind group {g}: no opposite-heading legs; wind and drag are not separable"
            )
    if cond > 1e4:
        warns.append(f"ill-conditioned drag problem (condition number {cond:.2g})")

    names = ["cda_x", "k_lin"]
    for g in groups:
        names += [f"wind_n[{g}]", f"wind_e[{g}]"]
    if fit_bias:
        names += ["trim_fwd", "trim_right"]

    # bootstrap over pairs
    boot = None
    if n_boot > 0:
        rng = rng or np.random.default_rng(0)
        units: dict[int, list[CruiseLeg]] = {}
        for leg in legs:
            units.setdefault(leg.pair, []).append(leg)
        keys = list(units)
        samples = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(keys), len(keys))
            lb = [leg for k in pick for leg in units[keys[k]]]
            gb = sorted({leg.group for leg in lb})
            if len(lb) < 3:
                continue
            x0 = np.concatenate(
                [
                    th[:2],
                    np.concatenate(
                        [th[2 + 2 * groups.index(g) : 4 + 2 * groups.index(g)] for g in gb]
                    ),
                    th[2 + 2 * len(groups) :],
                ]
            )
            try:
                sb = _solve(lb, mass_kg, rho, cda_y_ratio, gb, fit_bias, x0)
            except Exception:  # pragma: no cover - degenerate resample
                continue
            row = np.full(p, np.nan)
            row[0], row[1] = sb.x[0] * _S_CDA, sb.x[1] * _S_K
            for i, g in enumerate(groups):
                if g in gb:
                    j = gb.index(g)
                    row[2 + 2 * i : 4 + 2 * i] = sb.x[2 + 2 * j : 4 + 2 * j]
            if fit_bias:
                row[2 + 2 * len(groups) :] = sb.x[2 + 2 * len(gb) :]
            samples.append(row)
        boot = np.array(samples) if samples else None

    def est(i: int, val: float, unit: str) -> Estimate:
        ci = None
        if boot is not None and np.isfinite(boot[:, i]).sum() >= 10:
            ci = percentile_ci(boot[:, i][np.isfinite(boot[:, i])])
        return Estimate(
            val, float(std[i]), unit, ci, "gauss-newton+bootstrap" if ci else "gauss-newton"
        )

    cda_e = est(0, th[0] * _S_CDA, "m^2")
    k_e = est(1, th[1] * _S_K, "N/(m/s)")
    wind = {
        g: (est(2 + 2 * i, th[2 + 2 * i], "m/s"), est(3 + 2 * i, th[3 + 2 * i], "m/s"))
        for i, g in enumerate(groups)
    }
    trim = None
    if fit_bias:
        i0 = 2 + 2 * len(groups)
        trim = (est(i0, th[i0], "rad"), est(i0 + 1, th[i0 + 1], "rad"))
    resid = sol.fun.reshape(-1, 2)
    return DragResult(
        cda_x=cda_e,
        k_lin=k_e,
        wind=wind,
        trim_fwd_right=trim,
        param_names=names,
        cov=cov,
        corr=corr,
        condition_number=cond,
        chi2_red=float(chi2_red),
        dof=int(dof),
        n_legs=len(legs),
        n_pairs=n_pairs,
        mass=mass_kg,
        rho=rho,
        cda_y_ratio=cda_y_ratio,
        legs=legs,
        residuals=resid,
        n_boot=0 if boot is None else len(boot),
        warnings=warns,
    )


def cruise_speed_gain(
    legs: list[CruiseLeg], stick_deadband: float = 0.0, min_amplitude: float = 0.15
) -> dict[str, Estimate]:
    """Steady-state horizontal speed gain ``K`` (mode speed limit) per flight mode from cruise legs.

    The controller regulates the ground velocity along the heading to ``K * u_eff`` with
    ``u_eff = sign(u)(|u| - db)/(1 - db)``; the steady tail of a cruise leg therefore gives
    ``K_i = v_fwd / u_eff`` directly, without a transient model.  The step fits of
    :mod:`.response` estimate the same quantity but extrapolate it from 4 s transients (biased by
    several % when the step ends before the velocity has settled), so :func:`to_vehicle_params`
    prefers this estimate.  The standard deviation is the scatter of the legs over ``sqrt(n)``
    (floor 0.5 %, single leg 2 %); legs below ``min_amplitude`` are ignored.
    """
    by_mode: dict[str, list[float]] = {}
    for leg in legs:
        a = leg.amplitude
        if not np.isfinite(a) or abs(a) < min_amplitude:
            continue
        u_eff = np.sign(a) * max(abs(a) - stick_deadband, 0.0) / (1.0 - stick_deadband)
        if u_eff == 0.0:
            continue
        v_fwd = leg.v_ground[0] * np.cos(leg.yaw) + leg.v_ground[1] * np.sin(leg.yaw)
        by_mode.setdefault(leg.mode, []).append(float(v_fwd / u_eff))
    out: dict[str, Estimate] = {}
    for mode, ks in by_mode.items():
        k = np.asarray(ks)
        mean = float(k.mean())
        sem = float(k.std(ddof=1) / np.sqrt(len(k))) if len(k) > 1 else 0.02 * abs(mean)
        out[mode] = Estimate(
            mean, max(sem, 0.005 * abs(mean)), "m/s", None, f"cruise steady state (n={len(k)})"
        )
    return out


def identify_drag(
    logs: list[pd.DataFrame],
    segments: list[list[Segment]],
    mass_kg: float,
    **kwargs,
) -> DragResult:
    """Convenience: extract the legs of every log and fit (``kwargs`` go to :func:`fit_drag`)."""
    extract_kw = {
        k: kwargs.pop(k) for k in ("steady_fraction", "bias_rad", "sigma_floor") if k in kwargs
    }
    legs: list[CruiseLeg] = []
    for i, (df, segs) in enumerate(zip(logs, segments, strict=True)):
        legs += extract_legs(df, segs, log_index=i, **extract_kw)
    return fit_drag(assign_pairs(legs), mass_kg, **kwargs)
