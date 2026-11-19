"""Battery and electrical-power identification.

Voltage model (2S Li-ion pack, terminal voltage under load)::

    V = OCV(soc) - R_int * I ,        OCV(soc) = sum_k c_k (soc - 0.5)^k       (k = 0..degree)

linear in ``(c_k, R_int)``, solved by OLS over all airborne samples (current is positive on
discharge; the DJI log only provides its magnitude, which is the right sign here).  ``R_int``
carries a 1 % uncertainty floor (current-sensor noise biases it low) and is an
*effective* resistance (ohmic + fast polarisation, no RC dynamics) and is identifiable only when the
load varies at roughly constant SOC (hover vs climb vs cruise).  Without current only a *loaded
voltage curve* ``V(soc)`` at the typical load of the flight is returned and ``R_int`` is unknown.

Capacity (needs current): ``Q(t) = integral(I dt)/3600`` [Ah] is regressed on ``soc`` with one
intercept per flight, ``Q = a - C soc``.  The SOC quantisation (1 %) is not white noise, so the
standard error is inflated by a factor 2.

Power curve: electrical power ``P = V I`` is averaged over the steady part of every cruise leg (and
hovers) and plotted against the air speed (ground speed minus the wind of the drag fit);
``P(v) = sum_j theta_j v^{p_j}`` with powers ``(0, 2, 3)`` by default (hover offset, profile/induced
growth and parasitic ``D v`` term) is fitted by weighted LS.  Without current,
:func:`fit_power_from_soc` regresses the SOC history of whole flights on the cumulative integrals
of the basis functions: ``soc(t) = c - (1/C) sum_j theta_j int v_air^{p_j} / V dt`` with the *rated*
capacity ``C`` and the measured voltage ``V``; its accuracy is limited by the SOC resolution, by the
10 % uncertainty of ``C`` (added to the reported std) and by the collinearity of the basis
functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mini2sim.logs.segment import Segment

from ._common import (
    Estimate,
    has_signal,
    lag1_inflation,
    lsq_covariance,
    seg_slice,
    sem,
)

SOC_REF = 0.5


@dataclass
class VoltageModel:
    """OCV polynomial (centred at ``SOC_REF``) and internal resistance."""

    degree: int
    coefs: np.ndarray  # c_0..c_degree [V]
    cov: np.ndarray  # covariance of (c_0..c_degree[, R_int])
    r_int: Estimate | None
    rms: float
    soc_range: tuple[float, float]
    n: int
    has_current: bool
    capacity_ah: Estimate | None = None

    def ocv(self, soc) -> np.ndarray:
        x = np.asarray(soc, dtype=float) - SOC_REF
        return sum(c * x**k for k, c in enumerate(self.coefs))

    def ocv_std(self, soc) -> np.ndarray:
        x = np.atleast_1d(np.asarray(soc, dtype=float)) - SOC_REF
        basis = np.stack([x**k for k in range(self.degree + 1)], axis=-1)
        c = self.cov[: self.degree + 1, : self.degree + 1]
        return np.sqrt(np.einsum("ni,ij,nj->n", basis, c, basis))


def _flying_samples(df: pd.DataFrame) -> np.ndarray:
    return df["is_flying"].to_numpy(dtype=bool)


def _hold_length(x: np.ndarray) -> int:
    """Typical run length of exactly repeated consecutive values (sample-and-hold), 1 if none."""
    same = np.diff(x) == 0.0
    if same.size == 0 or same.mean() < 0.5:
        return 1
    edges = np.flatnonzero(np.r_[True, ~same, True])  # block starts (in diff space + sentinels)
    runs = np.diff(edges)
    return int(max(np.median(runs), 1))


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """``x`` shifted by ``lag`` samples (previous block; the first ``lag`` samples use the next)."""
    z = np.empty_like(x)
    z[lag:] = x[:-lag]
    z[:lag] = x[lag : 2 * lag] if len(x) >= 2 * lag else x[:lag]
    return z


def fit_voltage_model(logs: list[pd.DataFrame], degree: int = 3) -> VoltageModel | None:
    """Fit ``V = OCV(soc) - R I`` (or the loaded-voltage curve without current)."""
    rows, ys, resid_groups, zs = [], [], [], []
    cand = [df for df in logs if has_signal(df, "batt_voltage") and has_signal(df, "batt_soc")]
    use_i = bool(cand) and all(has_signal(df, "batt_current") for df in cand)
    for df in cand:
        m = _flying_samples(df) & np.isfinite(df["batt_voltage"]) & np.isfinite(df["batt_soc"])
        if use_i:
            m &= np.isfinite(df["batt_current"])
        if m.sum() < degree + 3:
            continue
        soc = df["batt_soc"].to_numpy(dtype=float)[m] - SOC_REF
        cols = [soc**k for k in range(degree + 1)]
        if use_i:
            i_raw = df["batt_current"].to_numpy(dtype=float)[m]
            cols.append(-i_raw)
            lag = min(_hold_length(i_raw), max(len(i_raw) // 2, 1))
            zs.append(np.column_stack([*cols[:-1], -_lagged(i_raw, lag)]))
        rows.append(np.column_stack(cols))
        ys.append(df["batt_voltage"].to_numpy(dtype=float)[m])
        resid_groups.append(len(ys[-1]))
    if not rows:
        return None
    x, y = np.vstack(rows), np.concatenate(ys)
    soc_all = x[:, 1] + SOC_REF
    if np.ptp(soc_all) < 0.02:
        return None
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ coef
    infl = lag1_inflation(r)
    cov = lsq_covariance(x, float(r @ r), len(y), infl)
    # lsq_covariance expects the Jacobian of the residuals; for linear LS that is x
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    method = "ols"
    if use_i:
        # Errors-in-variables: noise on the measured current attenuates the OLS slope by
        # var(I_noise)/var(I) (4-10 % for a hover-dominated log with 0.1 A current noise).  The
        # current one hold-period earlier (an independent noise sample, nearly the same true load)
        # is an instrument: beta_iv = (Z'X)^-1 Z'y.  Used when it is relevant (first-stage
        # correlation >= 0.2), otherwise OLS.
        z = np.vstack(zs)
        a = z.T @ x
        if np.linalg.cond(a) < 1e12:
            u = x[:, :-1]
            res_i = x[:, -1] - u @ np.linalg.lstsq(u, x[:, -1], rcond=None)[0]
            res_z = z[:, -1] - u @ np.linalg.lstsq(u, z[:, -1], rcond=None)[0]
            strength = float(res_i @ res_z / np.sqrt((res_i @ res_i) * (res_z @ res_z)))
            if strength >= 0.2:
                ainv = np.linalg.inv(a)
                coef = ainv @ (z.T @ y)
                r = y - x @ coef
                s2 = float(r @ r) / max(len(y) - len(coef), 1)
                cov = lag1_inflation(r) * s2 * ainv @ (z.T @ z) @ ainv.T
                std = np.sqrt(np.clip(np.diag(cov), 0, None))
                method = "iv (lagged current)"
    r_int = None
    if use_i:
        # floor of 1 %: noise on the regressor I (errors-in-variables) biases R_int low by
        # var(I_noise)/var(I) ~ 0.1-0.5 %, and the current sensor gain is not known better
        sd = float(np.hypot(std[-1], 0.01 * abs(coef[-1])))
        r_int = Estimate(float(coef[-1]), sd, "ohm", method=method)
    return VoltageModel(
        degree=degree,
        coefs=coef[: degree + 1].copy(),
        cov=cov,
        r_int=r_int,
        rms=float(np.sqrt(np.mean(r**2))),
        soc_range=(float(soc_all.min()), float(soc_all.max())),
        n=len(y),
        has_current=use_i,
    )


def fit_capacity(logs: list[pd.DataFrame], min_soc_span: float = 0.05) -> Estimate | None:
    """Usable capacity [Ah] by coulomb counting against SOC (see module docstring)."""
    sxx = sxy = 0.0
    parts = []
    for df in logs:
        if not (has_signal(df, "batt_current") and has_signal(df, "batt_soc")):
            continue
        m = _flying_samples(df) & np.isfinite(df["batt_soc"]) & np.isfinite(df["batt_current"])
        if m.sum() < 10:
            continue
        t = df["t"].to_numpy(dtype=float)[m]
        i = df["batt_current"].to_numpy(dtype=float)[m]
        soc = df["batt_soc"].to_numpy(dtype=float)[m]
        if np.ptp(soc) < min_soc_span:
            continue
        q = np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 3600.0
        sc, qc = soc - soc.mean(), q - q.mean()
        sxx += float(sc @ sc)
        sxy += float(sc @ qc)
        parts.append((sc, qc))
    if sxx <= 0:
        return None
    b = sxy / sxx
    rss = sum(float(((q - b * s) ** 2).sum()) for s, q in parts)
    nobs = sum(len(s) for s, _ in parts)
    s2 = rss / max(nobs - len(parts) - 1, 1)
    sd = 2.0 * float(np.sqrt(s2 / sxx))
    sd = float(np.hypot(sd, 0.005 * abs(b)))  # integration / quantisation bias floor (0.5 %)
    return Estimate(-b, sd, "Ah", method="coulomb counting vs soc")


# ---------------------------------------------------------------------------- power curve
@dataclass(frozen=True)
class PowerPoint:
    kind: str  # 'hover' | 'cruise' | 'climb' | 'descent'
    log_index: int
    mode: str
    v_air: float
    v_ground: float
    vz: float  # climb rate [m/s]
    power: float
    std: float
    t_start: float = 0.0
    t_end: float = 0.0


def power_points(
    logs: list[pd.DataFrame],
    segments: list[list[Segment]],
    wind_by_log: dict[int, tuple[float, float]] | None = None,
    steady_fraction: float = 0.5,
) -> list[PowerPoint]:
    """Mean electrical power of hovers, cruise legs, climbs/descents (needs voltage + current)."""
    pts: list[PowerPoint] = []
    for i, (df, segs) in enumerate(zip(logs, segments, strict=True)):
        if not (has_signal(df, "batt_voltage") and has_signal(df, "batt_current")):
            continue
        w = np.asarray((wind_by_log or {}).get(i, (0.0, 0.0)), dtype=float)
        p_all = df["batt_voltage"].to_numpy(dtype=float) * df["batt_current"].to_numpy(dtype=float)
        vn, ve, vd = (df[c].to_numpy(dtype=float) for c in ("vel_n", "vel_e", "vel_d"))
        for seg in segs:
            if seg.kind not in ("hover", "cruise", "climb", "descent"):
                continue
            sl = seg_slice(df, seg, 1.0 if seg.kind == "hover" else steady_fraction)
            p = p_all[sl]
            if len(p) < 5 or not np.all(np.isfinite(p)):
                continue
            va = np.hypot(vn[sl].mean() - w[0], ve[sl].mean() - w[1])
            pts.append(
                PowerPoint(
                    seg.kind,
                    i,
                    str(seg.metadata.get("mode", "N")),
                    float(va),
                    float(np.hypot(vn[sl].mean(), ve[sl].mean())),
                    float(-vd[sl].mean()),
                    float(p.mean()),
                    float(sem(p)),
                    float(seg.t_start),
                    float(seg.t_end),
                )
            )
    return pts


@dataclass
class PowerCurve:
    """``P(v) = sum_j theta_j v^{p_j}`` with parameter covariance."""

    powers: tuple[int, ...]
    theta: np.ndarray
    cov: np.ndarray
    rms: float
    chi2_red: float
    n: int
    method: str
    energy_rel_std: float = 0.0

    def predict(self, v) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of the power at air speed ``v`` [W]."""
        v = np.atleast_1d(np.asarray(v, dtype=float))
        b = np.stack([v**p for p in self.powers], axis=-1)
        mean = b @ self.theta
        var = np.einsum("ni,ij,nj->n", b, self.cov, b) + (self.energy_rel_std * mean) ** 2
        return mean, np.sqrt(var)

    def estimates(self) -> dict[str, Estimate]:
        out = {}
        for j, p in enumerate(self.powers):
            sd = float(np.sqrt(self.cov[j, j] + (self.energy_rel_std * self.theta[j]) ** 2))
            out[f"p{p}"] = Estimate(float(self.theta[j]), sd, f"W/(m/s)^{p}", method=self.method)
        return out


def fit_power_curve(
    points: list[PowerPoint], powers: tuple[int, ...] = (0, 2, 3), max_vz: float = 0.5
) -> PowerCurve | None:
    """Weighted LS fit of the level-flight points (hover + cruise)."""
    pts = [p for p in points if p.kind in ("hover", "cruise") and abs(p.vz) <= max_vz]
    if len(pts) < len(powers) + 1:
        return None
    v = np.array([p.v_air for p in pts])
    y = np.array([p.power for p in pts])
    s = np.maximum(np.array([p.std for p in pts]), 0.05 * np.median(y) * 0.1)
    x = np.stack([v**p for p in powers], axis=1)
    xw, yw = x / s[:, None], y / s
    theta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    r = yw - xw @ theta
    dof = max(len(y) - len(powers), 1)
    chi2_red = float(r @ r) / dof
    cov = np.linalg.pinv(xw.T @ xw) * max(chi2_red, 1.0)
    return PowerCurve(
        powers, theta, cov, float(np.sqrt(np.mean((y - x @ theta) ** 2))), chi2_red, len(y), "wls"
    )


def fit_climb_slope(points: list[PowerPoint]) -> Estimate | None:
    """Slope ``dP/dvz`` [W/(m/s)] from climb/descent points relative to the hover/cruise level.

    Theory: ``m g / eta_total`` (potential-energy rate over the electrical efficiency).
    """
    cl = [p for p in points if p.kind in ("climb", "descent")]
    base = [p for p in points if p.kind == "hover"]
    if len(cl) < 2 or not base:
        return None
    p0 = float(np.mean([p.power for p in base]))
    vz = np.array([p.vz for p in cl])
    dp = np.array([p.power for p in cl]) - p0
    if np.ptp(vz) < 1.0:
        return None
    b = float(vz @ dp / (vz @ vz))
    r = dp - b * vz
    s = float(np.sqrt(r @ r / max(len(vz) - 1, 1) / (vz @ vz)))
    return Estimate(b, s, "W/(m/s)", method="through-origin ls vs hover")


def fit_power_from_soc(
    logs: list[pd.DataFrame],
    capacity_ah: float,
    wind_by_log: dict[int, tuple[float, float]] | None = None,
    powers: tuple[int, ...] = (0, 2, 3),
    energy_rel_std: float = 0.10,
    nominal_voltage: float = 7.7,
) -> PowerCurve | None:
    """Power curve without current: regress SOC histories on cumulative basis integrals.

    The fuel gauge counts charge, so ``d soc/dt = -I / C`` with ``I = P / V``; the *measured*
    terminal voltage ``V(t)`` (which includes the load-dependent sag) is used for the conversion
    (``nominal_voltage`` if the log has no voltage) and the **rated capacity** ``capacity_ah``
    (better known than the rated energy) sets the scale.
    """
    e_j = capacity_ah * 3600.0
    rows, ys, groups = [], [], []
    for i, df in enumerate(logs):
        if not has_signal(df, "batt_soc"):
            continue
        t = df["t"].to_numpy(dtype=float)
        w = np.asarray((wind_by_log or {}).get(i, (0.0, 0.0)), dtype=float)
        v = np.hypot(
            df["vel_n"].to_numpy(dtype=float) - w[0], df["vel_e"].to_numpy(dtype=float) - w[1]
        )
        fly = _flying_samples(df)
        v = np.where(fly, v, 0.0)
        volt = np.full(len(t), nominal_voltage)
        if has_signal(df, "batt_voltage"):
            vb = df["batt_voltage"].to_numpy(dtype=float)
            ok = np.isfinite(vb)
            volt = np.interp(t, t[ok], vb[ok])
        feats = []
        for p in powers:
            f = (v / 10.0) ** p / volt  # scaled for conditioning; /V converts W to A
            seg = 0.5 * (f[1:] + f[:-1]) * np.diff(t) * fly[1:]
            feats.append(np.concatenate([[0.0], np.cumsum(seg)]))
        soc = df["batt_soc"].to_numpy(dtype=float)
        m = fly & np.isfinite(soc)
        if m.sum() < 20 or np.ptp(soc[m]) < 0.03:
            continue
        rows.append(np.column_stack(feats)[m] / e_j)
        ys.append(soc[m])
        groups.append(i)
    if not rows:
        return None
    ng = len(rows)
    xs = []
    for k, r in enumerate(rows):
        ind = np.zeros((len(r), ng))
        ind[:, k] = 1.0
        xs.append(np.hstack([-r, ind]))
    x, y = np.vstack(xs), np.concatenate(ys)
    sol, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ sol
    infl = max(2.0, lag1_inflation(r))
    cov_full = lsq_covariance(x, float(r @ r), len(y), infl)
    npow = len(powers)
    scale = np.array([10.0 ** (-p) for p in powers])  # theta_j / 10^p_j  ->  theta_j (per m/s)^p
    theta = sol[:npow] * scale
    cov = cov_full[:npow, :npow] * np.outer(scale, scale)
    return PowerCurve(
        powers,
        theta,
        cov,
        float(np.sqrt(np.mean(r**2))),
        1.0,
        len(y),
        "soc-regression",
        energy_rel_std,
    )


@dataclass
class BatteryResult:
    """Everything the battery sub-module identified."""

    voltage: VoltageModel | None
    capacity_ah: Estimate | None
    points: list[PowerPoint] = field(default_factory=list)
    power_curve: PowerCurve | None = None
    climb_slope: Estimate | None = None
    has_current: bool = False
    warnings: list[str] = field(default_factory=list)


def identify_battery(
    logs: list[pd.DataFrame],
    segments: list[list[Segment]],
    wind_by_log: dict[int, tuple[float, float]] | None = None,
    capacity_ah: float | None = None,
    nominal_voltage: float = 7.7,
    degree: int = 3,
    powers: tuple[int, ...] = (0, 2, 3),
) -> BatteryResult | None:
    """Run the voltage, capacity and power-curve estimators on whatever the logs provide."""
    if not any(has_signal(df, "batt_voltage") or has_signal(df, "batt_soc") for df in logs):
        return None
    res = BatteryResult(None, None)
    cand = [df for df in logs if has_signal(df, "batt_voltage") and has_signal(df, "batt_soc")]
    res.has_current = bool(cand) and all(has_signal(df, "batt_current") for df in cand)
    res.voltage = fit_voltage_model(logs, degree)
    if res.voltage is None:
        res.warnings.append("voltage/SOC data insufficient for an OCV fit")
    if res.has_current:
        res.capacity_ah = fit_capacity(logs)
        res.points = power_points(logs, segments, wind_by_log)
        res.power_curve = fit_power_curve(res.points, powers)
        res.climb_slope = fit_climb_slope(res.points)
        if res.voltage is not None:
            res.voltage.capacity_ah = res.capacity_ah
    else:
        res.warnings.append(
            "no battery current: R_int and capacity are unidentifiable; the power curve comes from "
            "the SOC history and the rated capacity (low accuracy)"
        )
        if capacity_ah is not None:
            res.power_curve = fit_power_from_soc(
                logs, capacity_ah, wind_by_log, powers, nominal_voltage=nominal_voltage
            )
    return res
