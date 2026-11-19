"""Hover analysis: trim tilt, wind from tilt, hover power, SOC decay / endurance, hold quality.

Equations
---------
*Trim tilt.*  In a hover the aircraft holds zero ground velocity, so the mean thrust tilt equals
the drag of the air passing the vehicle plus a constant sensor / CoM trim offset ``b``::

    m a_t = D(-w) + m g b ,          a_t = (-g tan(theta), g tan(phi)/cos(theta))   [heading frame]

With the drag law of :mod:`mini2sim.sysid.drag` this is a 2-equation, 2-unknown inversion for the
wind ``w`` (:func:`wind_from_hover`).  The trim offset ``b`` is **not** observable from a single
hover (it is indistinguishable from a wind of the corresponding drag); a prior ``b ~ N(0, sigma_b)``
(default 0.3 deg, level-calibration accuracy) is propagated by Monte Carlo together with the tilt
measurement error and the drag covariance.  Hovers in calm air or in two opposite wind directions
(or the cruise-leg fit with ``fit_bias=True``) pin ``b`` down.

*Hover power* (needs ``batt_current``): ``P = mean(V I)`` with a standard error that accounts for
autocorrelation.  Without current: ``P = -d(soc)/dt * E_rated`` (:func:`soc_rate`) -- limited by the
1 % SOC quantisation and the rated-energy uncertainty.

*Endurance* from the pooled SOC slope ``r = -d(soc)/dt`` of all hover segments (OLS with a
separate intercept per segment): ``T = (soc_start - soc_reserve) / r``.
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
    has_signal,
    n_eff,
    rot2,
    seg_slice,
    sem,
    tilt_accel,
)
from .drag import DragResult, drag_accel_body


@dataclass
class HoverSegmentStats:
    """Statistics of one hover segment (all SI)."""

    log_index: int
    t_start: float
    t_end: float
    mode: str
    height: float
    yaw: float
    a_tilt_body: np.ndarray  # mean thrust specific force (forward, right) [m/s^2]
    a_tilt_sem: float  # standard error of each component [m/s^2]
    roll_mean: float
    pitch_mean: float
    v_ground: np.ndarray  # mean NED velocity [m/s]
    pos_rms_h: float  # rms horizontal deviation from the mean position [m]
    pos_cep95: float  # 95th percentile horizontal deviation [m]
    pos_rms_v: float  # rms vertical deviation [m]
    vel_rms_h: float  # rms horizontal speed [m/s]
    yaw_drift_deg_min: float
    power: Estimate | None = None  # mean electrical power V*I [W]
    n: int = 0

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def analyze_hover(df: pd.DataFrame, seg: Segment, log_index: int = 0) -> HoverSegmentStats:
    """Compute :class:`HoverSegmentStats` for one hover segment of ``df``."""
    sl = seg_slice(df, seg)
    t = df["t"].to_numpy(dtype=float)[sl]

    def col(c):
        return df[c].to_numpy(dtype=float)[sl]

    roll, pitch, yaw = col("roll"), col("pitch"), col("yaw")
    a_f, a_r = tilt_accel(roll, pitch)
    n_t = np.mean([n_eff(a_f), n_eff(a_r)])
    sem_a = float(np.mean([np.std(a_f, ddof=1), np.std(a_r, ddof=1)]) / np.sqrt(n_t))
    psi = circ_mean(yaw)
    pn, pe, pd_ = col("pos_n"), col("pos_e"), col("pos_d")
    dn, de = pn - pn.mean(), pe - pe.mean()
    r = np.hypot(dn, de)
    vn, ve = col("vel_n"), col("vel_e")
    yaw_u = np.unwrap(yaw)
    drift = np.polyfit(t - t[0], yaw_u, 1)[0] * 60.0 if len(t) > 2 else 0.0
    power = None
    if has_signal(df, "batt_voltage") and has_signal(df, "batt_current"):
        p = col("batt_voltage") * col("batt_current")
        if np.all(np.isfinite(p)):
            power = Estimate(float(p.mean()), sem(p), "W", method="mean(V*I)")
    return HoverSegmentStats(
        log_index=log_index,
        t_start=float(seg.t_start),
        t_end=float(seg.t_end),
        mode=str(seg.metadata.get("mode", "N")),
        height=float(-np.mean(pd_)),
        yaw=psi,
        a_tilt_body=np.array([a_f.mean(), a_r.mean()]),
        a_tilt_sem=sem_a,
        roll_mean=float(roll.mean()),
        pitch_mean=float(pitch.mean()),
        v_ground=np.array([vn.mean(), ve.mean()]),
        pos_rms_h=float(np.sqrt(np.mean(dn**2 + de**2))),
        pos_cep95=float(np.percentile(r, 95)),
        pos_rms_v=float(np.std(pd_)),
        vel_rms_h=float(np.sqrt(np.mean(vn**2 + ve**2))),
        yaw_drift_deg_min=float(np.degrees(drift)),
        power=power,
        n=len(t),
    )


def wind_from_tilt(
    a_tilt_body: np.ndarray,
    yaw: float,
    v_ground: np.ndarray,
    cda_x: float,
    k_lin: float,
    mass: float,
    rho: float,
    cda_y_ratio: float,
) -> np.ndarray:
    """Invert ``D(v_air)/m = a_tilt`` for the NED wind ``w = v_g - R v_air`` [m/s]."""
    a = np.asarray(a_tilt_body, dtype=float)

    def fun(v):
        return drag_accel_body(v, cda_x, cda_x * cda_y_ratio, k_lin, rho, mass) - a

    # initial guess: along the thrust direction, magnitude from the quadratic term only
    mag = np.linalg.norm(a)
    scale = np.sqrt(max(mass * mag / (0.5 * rho * max(cda_x, 1e-6)), 0.0))
    v0 = a / max(mag, 1e-12) * scale
    sol = least_squares(fun, v0, xtol=1e-12, ftol=1e-12)
    return np.asarray(v_ground, dtype=float) - rot2(yaw) @ sol.x


def wind_from_hover(
    stats: HoverSegmentStats,
    drag: DragResult,
    bias_sigma_rad: float = np.deg2rad(0.3),
    n_mc: int = 300,
    rng: np.random.Generator | None = None,
) -> tuple[Estimate, Estimate]:
    """Wind (north, east) from the mean hover tilt, by Monte Carlo error propagation.

    Sources of uncertainty: tilt measurement (SEM), unknown trim offset ``b ~ N(0, sigma_b)`` per
    axis, and the drag-parameter covariance.  The returned ``std`` is the Monte Carlo spread.
    """
    rng = rng or np.random.default_rng(0)
    mean, cov = drag.theta_cov()
    cov = 0.5 * (cov + cov.T) + 1e-18 * np.eye(2)
    draws = rng.multivariate_normal(mean, cov, size=n_mc)
    out = np.zeros((n_mc, 2))
    for i in range(n_mc):
        cda, k = np.clip(draws[i], 1e-6, None)
        a = (
            stats.a_tilt_body
            + rng.normal(0, stats.a_tilt_sem, 2)
            - rng.normal(0, bias_sigma_rad * G, 2)
        )
        out[i] = wind_from_tilt(
            a, stats.yaw, stats.v_ground, cda, k, drag.mass, drag.rho, drag.cda_y_ratio
        )
    nominal = wind_from_tilt(
        stats.a_tilt_body,
        stats.yaw,
        stats.v_ground,
        drag.cda_x.value,
        drag.k_lin.value,
        drag.mass,
        drag.rho,
        drag.cda_y_ratio,
    )
    sd = out.std(axis=0, ddof=1)
    return (
        Estimate(float(nominal[0]), float(sd[0]), "m/s", method="monte-carlo"),
        Estimate(float(nominal[1]), float(sd[1]), "m/s", method="monte-carlo"),
    )


def soc_rate(
    logs: list[pd.DataFrame], hovers: list[HoverSegmentStats], resolution: float = 0.01
) -> tuple[Estimate, float] | None:
    """Pooled SOC consumption rate ``-d(soc)/dt`` [1/s] over the hover segments.

    OLS slope with one intercept per segment.  The standard error uses the larger of the residual
    rms and the quantisation noise ``q/sqrt(12)`` (``q`` = largest of the observed SOC step and
    ``resolution``, default 1 %).  The residual of a quantised ramp is a deterministic sawtooth, not
    white noise, so a staircase term ``0.15 q / T`` (``T`` = hover duration; calibrated by
    simulation over random quantisation phases, rms error 0.07-0.12 q/T, max 0.2 q/T) is added in
    quadrature (see ``tests/sysid/test_hover.py``).

    Returns ``(rate, total_time_span)`` or ``None`` if SOC is unavailable / too little data.
    """
    sxx = sxy = 0.0
    parts = []
    levels = []
    for h in hovers:
        df = logs[h.log_index]
        if not has_signal(df, "batt_soc"):
            continue
        t = df["t"].to_numpy(dtype=float)
        m = (t >= h.t_start - 1e-9) & (t < h.t_end - 1e-9)
        tt, ss = t[m], df["batt_soc"].to_numpy(dtype=float)[m]
        ok = np.isfinite(ss)
        tt, ss = tt[ok], ss[ok]
        if len(tt) < 5:
            continue
        tc = tt - tt.mean()
        sxx += float(tc @ tc)
        sxy += float(tc @ (ss - ss.mean()))
        parts.append((tc, ss - ss.mean()))
        u = np.unique(np.round(ss, 6))
        if len(u) > 1:
            levels.append(np.min(np.diff(u)))
    if sxx <= 0 or not parts:
        return None
    b = sxy / sxx
    rss = sum(float(((y - b * tc) ** 2).sum()) for tc, y in parts)
    nobs = sum(len(tc) for tc, _ in parts)
    dof = max(nobs - len(parts) - 1, 1)
    q = max(float(np.min(levels)) if levels else 0.0, resolution)  # DJI SOC: integer percent
    sig = max(np.sqrt(rss / dof), q / np.sqrt(12.0))
    t_eff = float(np.sqrt(12.0 * sxx / nobs))  # = T for a single segment of duration T
    sd = float(np.hypot(sig / np.sqrt(sxx), 0.15 * q / t_eff))  # + staircase term, see docstring
    return Estimate(-b, sd, "1/s", method="ols+quantisation"), t_eff


@dataclass
class HoverResult:
    """Aggregated hover identification results."""

    segments: list[HoverSegmentStats]
    trim_tilt_deg: tuple[Estimate, Estimate] | None  # mean (roll, pitch) [deg], includes wind
    wind: dict[int, tuple[Estimate, Estimate]] = field(default_factory=dict)  # per log
    power: Estimate | None = None  # W, hover electrical power (current available)
    power_per_kg: Estimate | None = None
    power_from_soc: Estimate | None = None  # W, uses rated energy (lower accuracy)
    soc_rate: Estimate | None = None  # 1/s
    endurance_min: Estimate | None = None  # to soc_reserve, from the SOC rate
    endurance_from_power_min: Estimate | None = None
    soc_reserve: float = 0.2
    hold: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def identify_hover(
    logs: list[pd.DataFrame],
    segments: list[list[Segment]],
    mass_kg: float,
    drag: DragResult | None = None,
    energy_wh: float | None = None,
    soc_reserve: float = 0.2,
    soc_start: float = 1.0,
    usable_fraction: float = 0.9,
    bias_sigma_deg: float = 0.3,
    energy_rel_std: float = 0.10,
    min_duration: float = 10.0,
    seed: int = 0,
) -> HoverResult | None:
    """Run all hover analyses.  Returns ``None`` if no hover segment is present."""
    rng = np.random.default_rng(seed)
    stats: list[HoverSegmentStats] = []
    for i, (df, segs) in enumerate(zip(logs, segments, strict=True)):
        for s in segs:
            if s.kind == "hover" and s.duration >= min_duration:
                stats.append(analyze_hover(df, s, i))
    if not stats:
        return None
    w = np.array([h.duration for h in stats])
    roll = np.array([h.roll_mean for h in stats])
    pitch = np.array([h.pitch_mean for h in stats])
    sd_r = np.std(roll, ddof=1) / np.sqrt(len(stats)) if len(stats) > 1 else float("nan")
    sd_p = np.std(pitch, ddof=1) / np.sqrt(len(stats)) if len(stats) > 1 else float("nan")
    trim = (
        Estimate(
            float(np.degrees(np.average(roll, weights=w))),
            float(np.degrees(sd_r)),
            "deg",
            method="mean over hovers",
        ),
        Estimate(
            float(np.degrees(np.average(pitch, weights=w))),
            float(np.degrees(sd_p)),
            "deg",
            method="mean over hovers",
        ),
    )
    res = HoverResult(segments=stats, trim_tilt_deg=trim, soc_reserve=soc_reserve)
    res.hold = {
        "pos_rms_h": float(np.sqrt(np.average([h.pos_rms_h**2 for h in stats], weights=w))),
        "pos_cep95": float(np.average([h.pos_cep95 for h in stats], weights=w)),
        "pos_rms_v": float(np.sqrt(np.average([h.pos_rms_v**2 for h in stats], weights=w))),
        "vel_rms_h": float(np.sqrt(np.average([h.vel_rms_h**2 for h in stats], weights=w))),
        "yaw_drift_deg_min": float(
            np.average([abs(h.yaw_drift_deg_min) for h in stats], weights=w)
        ),
    }
    if drag is not None:
        by_log: dict[int, list[tuple[Estimate, Estimate]]] = {}
        for h in stats:
            by_log.setdefault(h.log_index, []).append(
                wind_from_hover(h, drag, np.deg2rad(bias_sigma_deg), rng=rng)
            )
        for i, lst in by_log.items():
            res.wind[i] = (
                Estimate(
                    float(np.mean([e[0].value for e in lst])),
                    float(np.mean([e[0].std for e in lst])),
                    "m/s",
                    method="monte-carlo",
                ),
                Estimate(
                    float(np.mean([e[1].value for e in lst])),
                    float(np.mean([e[1].std for e in lst])),
                    "m/s",
                    method="monte-carlo",
                ),
            )
    pw = [h for h in stats if h.power is not None]
    if pw:
        wp = np.array([h.duration for h in pw])
        pv = np.array([h.power.value for h in pw])
        ps = np.array([h.power.std for h in pw])
        mean = float(np.average(pv, weights=wp))
        spread = float(np.std(pv, ddof=1) / np.sqrt(len(pv))) if len(pv) > 1 else 0.0
        std = float(np.hypot(np.sqrt(np.sum((wp * ps) ** 2)) / wp.sum(), spread))
        res.power = Estimate(mean, std, "W", method="duration-weighted mean(V*I)")
        res.power_per_kg = Estimate(mean / mass_kg, std / mass_kg, "W/kg")
    sr = soc_rate(logs, stats)
    if sr is not None:
        rate, _ = sr
        res.soc_rate = rate
        if rate.value > 2.0 * rate.std:
            t_min = (soc_start - soc_reserve) / rate.value / 60.0
            res.endurance_min = Estimate(
                t_min, t_min * rate.std / rate.value, "min", method="delta"
            )
            if energy_wh is not None:
                e_j = energy_wh * 3600.0
                p = rate.value * e_j
                sd = float(np.hypot(rate.std * e_j, rate.value * e_j * energy_rel_std))
                res.power_from_soc = Estimate(p, sd, "W", method="-dsoc/dt * E_rated")
        else:
            res.warnings.append(
                "SOC decrease during the hovers is not significant (< 2 sigma, hovers too short "
                "for the 1 % SOC resolution); endurance from SOC not estimated"
            )
    elif energy_wh is not None:
        res.warnings.append("no battery SOC in hover segments")
    if res.power is not None and energy_wh is not None:
        t_min = energy_wh * usable_fraction / res.power.value * 60.0
        sd = t_min * float(np.hypot(res.power.std / res.power.value, energy_rel_std))
        res.endurance_from_power_min = Estimate(t_min, sd, "min", method="E_usable/P_hover")
    return res
