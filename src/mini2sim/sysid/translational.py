"""Translational stability derivatives (X_u, Y_v) from closed-loop flight logs.

Why this is possible at all
---------------------------
The Mini 2 always flies under its own autopilot and the 10 Hz log has no motor commands and no
body rates, so the rotational derivatives (``M_q``, ``M_u``, ``L_p``) and the control derivatives
cannot be identified (``docs/translational_derivatives.md``).  The vehicle can however be *cut at
the attitude*: whatever the autopilot does, the horizontal thrust direction is fixed by the logged
roll and pitch, and the horizontal motion is logged as ground velocity.  The translational
dynamics therefore have a measured input and a measured output.  Along the heading axis
(forward), linearised about a trim speed ``V0``::

    du/dt = X_u u + X_theta tan(theta) + c
    dv/dt = Y_v v + Y_phi tan(phi)/cos(theta) + c            (lateral)

``tan(theta)`` is the thrust tilt (thrust ``T cos(theta) cos(phi) = m g``, see
``mini2sim.sysid._common.tilt_accel``), so ``X_theta = -g`` and ``Y_phi = +g`` exactly: a free
estimate of them is a built-in check of the chain (attitude sign, latency, units).
``X_u = -(1/m) dD/dV`` is the local slope of the drag; ``c`` collects the trim drag and the
(constant) wind, one intercept per heading sector because the wind component along the heading
changes with the heading.

Two problems and their fixes
----------------------------
1. *Noisy derivative.*  The velocity has 0.1 m/s resolution at 10 Hz: a finite difference has
   ~0.3 m/s^2 of noise.  Every signal (velocity, its finite difference, the thrust tilt, the
   instruments) goes through the *same* zero-phase Butterworth low-pass.  The equation is linear
   and time-invariant in the signals, so it still holds between the filtered signals (equation
   error on filtered data), while the noise above the cut-off (1 Hz, above the ~0.25 Hz velocity
   loop) is removed.  Filtering is done in NED and projected on the heading afterwards; turns
   are excluded with a guard time.
2. *Feedback.*  A gust changes the drag, the autopilot reacts by tilting: the regressors (tilt,
   speed) are correlated with the equation error and ordinary least squares is biased.  The
   pilot's stick is an *instrument*: it drives speed and tilt (relevant) but is not caused by the
   gusts (exogenous, as long as the pilot flies pre-planned inputs and does not correct drift).
   Two-stage least squares with the stick passed through first-order lags of several time
   constants (the stick history) is consistent; OLS is reported next to it to show the bias.

Uncertainty: the larger of the lag-1-inflated classical 2SLS standard deviation and a Newey-West
(Bartlett) one (never deflated).  Instrument strength: Sanderson-Windmeijer conditional
first-stage F per endogenous regressor, divided by the lag-1 inflation of the first-stage residual
(the samples are autocorrelated); below 10 the bin is flagged weak.

Bins: samples are grouped by the *reference* forward speed, the forward speed predicted from the
pitch stick alone (first stage over the whole log).  Selecting on an exogenous variable keeps the
selection independent of the gusts (selecting on the measured speed would not).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter

from ._common import Estimate, G, lag1_inflation

#: per axis: speed column, acceleration column, tilt regressor, stick, parameter names
AXES = {
    "forward": ("u", "du", "tan_theta", "rc_pitch", ("X_u", "X_theta")),
    "lateral": ("v", "dv", "tan_phi", "rc_roll", ("Y_v", "Y_phi")),
}


@dataclass(frozen=True)
class TranslationalConfig:
    """Settings of :func:`identify_translational` (SI units)."""

    cutoff_hz: float = 1.0  # low-pass applied to every signal
    filter_order: int = 2  # Butterworth order (applied forward and backward)
    instrument_taus: tuple[float, ...] = (0.3, 1.0, 3.0)  # stick lags used as instruments [s]
    #: bins of the reference speed (air-relative if a wind is given: a hover into a 5 m/s wind
    #: sits at -5 m/s, so the edges reach below zero)
    speed_edges: tuple[float, ...] = (-9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15, 17)
    min_samples: int = 150  # per bin (15 s at 10 Hz)
    max_yaw_rate_deg: float = 20.0  # exclude turns (heading wobbles ~15 deg/s in fast rolls)...
    max_climb: float = 1.0  # ... climbs [m/s] ...
    max_other_stick: float = 0.1  # ... and yaw / throttle stick activity
    guard_s: float = 2.0  # exclusion grows by this on both sides (filter settling)
    edge_s: float = 1.0  # dropped at both ends of a contiguous run
    sector_deg: float = 30.0  # heading sectors with their own intercept (wind)
    hac_lag_s: float = 3.0  # Newey-West bandwidth
    weak_f: float = 10.0  # first-stage F below this -> weak instruments
    min_f: float = 1.0  # below this the bin is not identifiable (no stick excitation)
    vertical_correction: bool = True  # scale the thrust tilt by g_eff / g


@dataclass
class AxisFit:
    """One regression (one speed bin, IV or OLS)."""

    method: str
    x_u: Estimate
    x_theta: Estimate
    intercepts: dict[str, Estimate]
    n: int
    speed_ref: float  # mean reference (stick-predicted) forward speed of the bin
    speed_mean: float  # mean measured forward speed (air-relative if a wind was given)
    first_stage_f: dict[str, float] = field(default_factory=dict)
    weak: bool = False
    identified: bool = True  # False: no usable stick excitation, values are NaN
    t_used: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))


@dataclass
class AxisResult:
    """Per-bin IV and OLS fits of one axis and the pooled fit (common ``X_theta``)."""

    axis: str
    names: tuple[str, str]
    bins: list[tuple[AxisFit, AxisFit]]  # (iv, ols) per populated bin, by speed
    pooled_iv: dict[str, Estimate]
    pooled_ols: dict[str, Estimate]
    warnings: list[str] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        """One row per bin: speeds, IV and OLS estimates, first-stage F."""
        a, b = self.names
        rows = []
        for iv, ols in self.bins:
            rows.append(
                {
                    "speed_ref": iv.speed_ref,
                    "speed": iv.speed_mean,
                    "n": iv.n,
                    f"{a}_iv": iv.x_u.value,
                    f"{a}_iv_std": iv.x_u.std,
                    f"{a}_ols": ols.x_u.value,
                    f"{a}_ols_std": ols.x_u.std,
                    f"{b}_iv": iv.x_theta.value,
                    f"{b}_iv_std": iv.x_theta.std,
                    f"{b}_ols": ols.x_theta.value,
                    "F_min": min(iv.first_stage_f.values(), default=np.nan),
                    "weak": iv.weak,
                    "identified": iv.identified,
                }
            )
        return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- signals
def _lowpass(x: np.ndarray, fs: float, cfg: TranslationalConfig) -> np.ndarray:
    """Zero-phase Butterworth low-pass (the same filter for every signal)."""
    b, a = butter(cfg.filter_order, cfg.cutoff_hz / (0.5 * fs))
    if len(x) <= 3 * max(len(a), len(b)):
        return np.full_like(x, np.nan)
    return filtfilt(b, a, x)


def _lag(x: np.ndarray, fs: float, tau: float) -> np.ndarray:
    """Causal first-order lag ``tau`` (exact discretisation, starting at the first value)."""
    a = np.exp(-1.0 / (fs * tau))
    y, _ = lfilter([1.0 - a], [1.0, -a], x, zi=[a * x[0]])
    return y


def _runs(t: np.ndarray) -> np.ndarray:
    """Run id of every sample: a new run starts after a time gap > 1.5 sample periods."""
    dt = np.diff(t)
    return np.r_[0, np.cumsum(dt > 1.5 * np.median(dt))]


def _dilate(bad: np.ndarray, n: int) -> np.ndarray:
    """Grow the True samples of ``bad`` by ``n`` samples on both sides."""
    if n <= 0 or not bad.any():
        return bad
    return np.convolve(bad.astype(float), np.ones(2 * n + 1), mode="same") > 0


def _raw_signals(df: pd.DataFrame, wind_ne) -> dict[str, np.ndarray]:
    """Unfiltered NED velocity (air-relative if a wind is given), thrust tilt in NED, sticks."""
    w = (0.0, 0.0) if wind_ne is None else wind_ne
    vn = df["vel_n"].to_numpy(dtype=float) - w[0]
    ve = df["vel_e"].to_numpy(dtype=float) - w[1]
    th, ph, psi = (df[c].to_numpy(dtype=float) for c in ("pitch", "roll", "yaw"))
    tan_t, tan_p = np.tan(th), np.tan(ph) / np.cos(th)
    c, s = np.cos(psi), np.sin(psi)
    return {
        "vn": vn,
        "ve": ve,
        "tn": c * tan_t - s * tan_p,  # thrust tilt vector in NED
        "te": s * tan_t + c * tan_p,
        "vd": df["vel_d"].to_numpy(dtype=float),
        "rc_pitch": df["rc_pitch"].to_numpy(dtype=float),
        "rc_roll": df["rc_roll"].to_numpy(dtype=float),
    }


def _filtered_run(raw, sl, t, psi, fs, cfg) -> dict[str, np.ndarray]:
    """Filter one contiguous run in NED and project on the heading frame.

    The thrust tilt is scaled by ``g_eff / g`` with ``g_eff = g + dv_up/dt`` (thrust
    ``T cos(theta) cos(phi) = m g_eff``): when the aircraft tilts quickly the collective lags and
    it sinks; without the correction this shows up as a speed-dependent force and biases X_u.
    """
    g_eff = 1.0
    if cfg.vertical_correction:
        g_eff = 1.0 - _lowpass(np.gradient(raw["vd"][sl], t[sl]), fs, cfg) / G
    tilt = {k: _lowpass(raw[k][sl] * g_eff, fs, cfg) for k in ("tn", "te")}
    lp = {**{k: _lowpass(raw[k][sl], fs, cfg) for k in ("vn", "ve")}, **tilt}
    an = _lowpass(np.gradient(raw["vn"][sl], t[sl]), fs, cfg)
    ae = _lowpass(np.gradient(raw["ve"][sl], t[sl]), fs, cfg)
    c, s = np.cos(psi[sl]), np.sin(psi[sl])
    out = {
        "u": c * lp["vn"] + s * lp["ve"],
        "v": -s * lp["vn"] + c * lp["ve"],
        "du": c * an + s * ae,
        "dv": -s * an + c * ae,
        "tan_theta": c * lp["tn"] + s * lp["te"],
        "tan_phi": -s * lp["tn"] + c * lp["te"],
    }
    for stick in ("rc_pitch", "rc_roll"):
        for tau in cfg.instrument_taus:
            out[f"{stick}_z{tau:g}"] = _lowpass(_lag(raw[stick][sl], fs, tau), fs, cfg)
    return out


def _valid_mask(df: pd.DataFrame, t: np.ndarray, psi: np.ndarray, fs, cfg) -> np.ndarray:
    """Airborne, level, straight, no yaw/throttle stick; grown by the guard time."""
    yaw_rate = _lowpass(np.gradient(psi, t), fs, cfg)  # the logged yaw is noisy (~0.3 deg)
    bad = ~(np.abs(np.degrees(yaw_rate)) <= cfg.max_yaw_rate_deg)
    bad |= ~(np.abs(df["vel_d"].to_numpy(dtype=float)) <= cfg.max_climb)
    for c in ("rc_yaw", "rc_throttle"):
        if c in df.columns:
            bad |= ~(np.abs(df[c].to_numpy(dtype=float)) <= cfg.max_other_stick)
    if "is_flying" in df.columns:
        bad |= ~df["is_flying"].to_numpy(dtype=bool)
    need = ["vel_n", "vel_e", "roll", "pitch", "yaw", "rc_pitch", "rc_roll"]
    bad |= ~np.all(np.isfinite(df[need].to_numpy(dtype=float)), axis=1)
    return ~_dilate(bad, int(round(cfg.guard_s * fs)))


def prepare_signals(
    df: pd.DataFrame, cfg: TranslationalConfig | None = None, wind_ne=None
) -> pd.DataFrame:
    """Filtered heading-frame signals of one log and the sample mask (see module docstring).

    ``wind_ne`` (optional, e.g. from the drag fit) makes the speeds air-relative; without it the
    intercepts absorb the wind and the speeds (and bins) are ground speeds.
    """
    cfg = cfg or TranslationalConfig()
    t = df["t"].to_numpy(dtype=float)
    fs = 1.0 / float(np.median(np.diff(t)))
    psi = np.unwrap(np.nan_to_num(df["yaw"].to_numpy(dtype=float)))
    raw = {k: np.nan_to_num(v) for k, v in _raw_signals(df, wind_ne).items()}
    run = _runs(t)
    valid = _valid_mask(df, t, psi, fs, cfg)
    edge = max(int(round(cfg.edge_s * fs)), 1)
    cols: dict[str, np.ndarray] = {}
    for r in np.unique(run):
        idx = np.flatnonzero(run == r)
        part = _filtered_run(raw, slice(idx[0], idx[-1] + 1), t, psi, fs, cfg)
        for k, v in part.items():
            cols.setdefault(k, np.full(len(t), np.nan))[idx] = v
        valid[idx[:edge]] = False
        valid[idx[-edge:]] = False
    out = pd.DataFrame({"t": t, "run": run, **cols})
    out["valid"] = valid & np.all(np.isfinite(out.to_numpy(dtype=float)), axis=1)
    n_sec = int(round(360.0 / cfg.sector_deg))
    out["sector"] = np.round(np.degrees(psi) / cfg.sector_deg).astype(int) % n_sec
    mode = df["flight_mode"] if "flight_mode" in df.columns else pd.Series("N", index=df.index)
    out["mode"] = mode.fillna("N").astype(str).to_numpy()
    out["speed_ref"] = _reference_speed(out, cfg)
    return out


def _instr_cols(stick: str, cfg: TranslationalConfig) -> list[str]:
    return [f"{stick}_z{tau:g}" for tau in cfg.instrument_taus]


def _instruments(sig: pd.DataFrame, stick: str, cfg: TranslationalConfig, modes=None, live=True):
    """Lagged sticks, one set per flight mode (the stick-to-speed gain depends on the mode)."""
    z = sig[_instr_cols(stick, cfg)].to_numpy()
    mode = sig["mode"].to_numpy()
    modes = sorted(set(mode)) if modes is None else modes
    z = np.hstack([z * (mode == m)[:, None] for m in modes])
    return _live(z) if live else z


def _live(z: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Drop instrument columns without variation (a mode or bin without that stick input: the
    lag filters leave numerically tiny tails that would make the first stage singular)."""
    return z[:, np.std(z, axis=0) > tol] if z.size else z


def _reference_speed(sig: pd.DataFrame, cfg: TranslationalConfig) -> np.ndarray:
    """Forward speed predicted from the pitch stick alone (exogenous binning variable)."""
    modes = sig["mode"].to_numpy()
    dummies = np.column_stack([modes == m for m in sorted(set(modes))]).astype(float)
    z = np.nan_to_num(np.hstack([dummies, _instruments(sig, "rc_pitch", cfg)]))
    m = sig["valid"].to_numpy()
    if m.sum() < z.shape[1] + 2:
        return np.full(len(sig), np.nan)
    beta, *_ = np.linalg.lstsq(z[m], sig["u"].to_numpy()[m], rcond=None)
    return z @ beta


# ------------------------------------------------------------------------------- estimators
def _partial_out(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Residual of ``a`` after least squares on the exogenous columns ``w``."""
    beta, *_ = np.linalg.lstsq(w, a, rcond=None)
    return a - w @ beta


def iv_2sls(y, x, z, runs, hac_lag: int):
    """Two-stage least squares ``y = x b + e`` with instruments ``z`` (``z = x`` gives OLS).

    Returns ``(b, std, resid)``; ``std`` is the larger of the lag-1-inflated classical and the
    Newey-West (Bartlett, ``hac_lag`` samples, lags only within a run) standard deviations.
    """
    n, k = x.shape
    xh = z @ np.linalg.lstsq(z, x, rcond=None)[0]  # first-stage fitted regressors
    a = np.linalg.pinv(xh.T @ xh)
    b = a @ (xh.T @ y)
    e = y - x @ b
    s2 = float(e @ e) / max(n - k, 1)
    std_cl = np.sqrt(np.clip(np.diag(a), 0.0, None) * s2 * lag1_inflation(e))
    g = xh * e[:, None]
    s = g.T @ g
    for lag in range(1, hac_lag + 1):
        same = runs[lag:] == runs[:-lag]
        gg = g[lag:][same].T @ g[:-lag][same]
        s += (1.0 - lag / (hac_lag + 1.0)) * (gg + gg.T)
    std_hac = np.sqrt(np.clip(np.diag(a @ s @ a) * n / max(n - k, 1), 0.0, None))
    return b, np.maximum(std_cl, std_hac), e


def first_stage_f(x_endog, z_excl, w_exog) -> list[float]:
    """Sanderson-Windmeijer conditional first-stage F of each endogenous regressor.

    The exogenous columns are partialled out; for regressor ``j`` the part explained by the
    other endogenous regressors is removed by 2SLS, and the F statistic of what remains on the
    excluded instruments is divided by the lag-1 inflation of its first-stage residual.
    """
    xt, zt = _partial_out(x_endog, w_exog), _partial_out(z_excl, w_exog)
    n, k = xt.shape
    m = zt.shape[1]
    out = []
    for j in range(k):
        xj, others = xt[:, j], np.delete(xt, j, axis=1)
        if others.shape[1]:
            oh = zt @ np.linalg.lstsq(zt, others, rcond=None)[0]
            xj = xj - others @ np.linalg.lstsq(oh, xj, rcond=None)[0]
        fit = zt @ np.linalg.lstsq(zt, xj, rcond=None)[0]
        res = xj - fit
        rss = float(res @ res)
        dof = max(n - m - w_exog.shape[1], 1)
        f = (float(fit @ fit) / max(m - k + 1, 1)) / (rss / dof) if rss > 0 else np.inf
        out.append(f / lag1_inflation(res))
    return out


def _design(sig: pd.DataFrame, axis: str, cfg: TranslationalConfig):
    """``y``, endogenous ``x`` (speed, tilt), sector dummies ``w``, excluded instruments ``z``."""
    spd, acc, tilt, stick, _ = AXES[axis]
    sectors = sorted(sig["sector"].unique())
    w = (sig["sector"].to_numpy()[:, None] == np.array(sectors)[None, :]).astype(float)
    names = [f"c_{s * cfg.sector_deg:g}deg" for s in sectors]
    z = _instruments(sig, stick, cfg)
    return sig[acc].to_numpy(), sig[[spd, tilt]].to_numpy(), w, z, names


def _fit(y, x, w, z, runs, lag, method):
    """IV (instruments ``z`` + ``w``) or OLS fit of ``y`` on ``[x, w]``."""
    zz = np.hstack([z, w]) if method == "iv" else np.hstack([x, w])
    return iv_2sls(y, np.hstack([x, w]), zz, runs, lag)


def _fit_bin(sig: pd.DataFrame, axis: str, cfg: TranslationalConfig, fs: float):
    """IV and OLS fits of one bin (``sig`` already restricted to its samples)."""
    names = AXES[axis][4]
    y, x, w, z, wnames = _design(sig, axis, cfg)
    runs, lag = sig["run_g"].to_numpy(), int(round(cfg.hac_lag_s * fs))
    ident = z.shape[1] >= x.shape[1]
    f = first_stage_f(x, z, w) if ident else [0.0] * x.shape[1]
    fstat = dict(zip(names, f, strict=True))
    ident = ident and min(f) >= cfg.min_f
    fits = []
    for method in ("iv", "ols"):
        b, sd, _ = _fit(y, x, w, z, runs, lag, method)
        if method == "iv" and not ident:  # under-identified: report NaN, not a number
            b, sd = np.full_like(b, np.nan), np.full_like(sd, np.nan)
        icp = {nm: Estimate(b[2 + i], sd[2 + i], "m/s^2", method=method)
               for i, nm in enumerate(wnames)}  # fmt: skip
        fits.append(
            AxisFit(
                method,
                Estimate(float(b[0]), float(sd[0]), "1/s", method=method),
                Estimate(float(b[1]), float(sd[1]), "m/s^2", method=method),
                icp,
                len(y),
                float(sig["speed_ref"].mean()),
                float(sig["u"].mean()),
                fstat if method == "iv" else {},
                method == "iv" and min(fstat.values()) < cfg.weak_f,
                ident or method == "ols",
                sig["t"].to_numpy(),
            )
        )
    return fits[0], fits[1]


def _pooled(parts: list[pd.DataFrame], axis: str, cfg: TranslationalConfig, fs: float):
    """Joint fit of all bins: ``X_u`` per bin, one common ``X_theta``, intercepts per bin/sector."""
    spd, acc, tilt, stick, names = AXES[axis]
    nb = len(parts)
    modes = sorted({m for p in parts for m in p["mode"].unique()})
    cols = sorted({(i, s) for i, p in enumerate(parts) for s in p["sector"].unique()})
    ys, xs, zs, ws, rs = [], [], [], [], []
    for i, p in enumerate(parts):
        sel = np.zeros((len(p), nb))
        sel[:, i] = 1.0
        xs.append(np.column_stack([sel * p[spd].to_numpy()[:, None], p[tilt].to_numpy()]))
        zi = _instruments(p, stick, cfg, modes, live=False)
        zs.append((sel[:, :, None] * zi[:, None, :]).reshape(len(p), -1))
        sec = p["sector"].to_numpy()
        ws.append(np.column_stack([(sec == s) & (i == b) for b, s in cols]).astype(float))
        ys.append(p[acc].to_numpy())
        rs.append(p["run_g"].to_numpy() + 100_000 * i)
    y, x, z, w, runs = (np.concatenate(a) for a in (ys, xs, zs, ws, rs))
    z = _live(z)
    lag = int(round(cfg.hac_lag_s * fs))
    out = []
    for method in ("iv", "ols"):
        b, sd, _ = _fit(y, x, w, z, runs, lag, method)
        v = [float(p["speed_ref"].mean()) for p in parts]  # key: bin reference speed
        est = {f"{names[0]}@{v[i]:.1f}m/s": Estimate(float(b[i]), float(sd[i]), "1/s",
               method=method) for i in range(nb)}  # fmt: skip
        est[names[1]] = Estimate(float(b[nb]), float(sd[nb]), "m/s^2", method=method)
        out.append(est)
    return out[0], out[1]


def fit_axis(sig: pd.DataFrame, axis: str, cfg: TranslationalConfig | None = None) -> AxisResult:
    """Fit one axis on prepared signals (:func:`prepare_signals`, logs concatenated)."""
    cfg = cfg or TranslationalConfig()
    names = AXES[axis][4]
    fs = 1.0 / float(np.median(np.diff(sig["t"].to_numpy())))
    s = sig[sig["valid"]]
    edges = np.asarray(cfg.speed_edges)
    which = np.digitize(s["speed_ref"].to_numpy(), edges) - 1
    bins, parts, warns = [], [], []
    for i in range(len(edges) - 1):
        p = s[which == i]
        if len(p) < cfg.min_samples:
            continue
        iv, ols = _fit_bin(p, axis, cfg, fs)
        f, rng = min(iv.first_stage_f.values()), f"{edges[i]:g}..{edges[i + 1]:g} m/s"
        if not iv.identified:
            stick = AXES[axis][3]
            warns.append(f"{axis} {rng}: NOT IDENTIFIABLE, no usable {stick} excitation "
                         f"(F = {f:.2f}); fly stick doublets at this speed")  # fmt: skip
        elif iv.weak:
            warns.append(f"{axis} {rng}: weak instruments (F = {f:.1f})")
        bins.append((iv, ols))
        if iv.identified:
            parts.append(p)
    if not parts:
        warns.append(f"{axis}: no identifiable speed bin (>= {cfg.min_samples} samples with "
                     f"{AXES[axis][3]} excitation)")  # fmt: skip
        return AxisResult(axis, names, bins, {}, {}, warns)
    piv, pols = _pooled(parts, axis, cfg, fs)
    return AxisResult(axis, names, bins, piv, pols, warns)


def identify_translational(
    logs: list[pd.DataFrame],
    cfg: TranslationalConfig | None = None,
    wind_ne: list | None = None,
    axes: tuple[str, ...] = ("forward", "lateral"),
) -> dict[str, AxisResult]:
    """``X_u``, ``X_theta`` (and ``Y_v``, ``Y_phi``) per trim-speed bin from one or more logs.

    ``wind_ne``: optional mean wind ``(north, east)`` per log (e.g. from ``DragResult.wind``) to
    bin and report air-relative speeds.  Returns one :class:`AxisResult` per axis.
    """
    cfg = cfg or TranslationalConfig()
    sigs = []
    for i, df in enumerate(logs):
        sg = prepare_signals(df, cfg, None if wind_ne is None else wind_ne[i])
        sg["run_g"] = sg["run"] + 10_000 * i
        sigs.append(sg)
    sig = pd.concat(sigs, ignore_index=True)
    return {a: fit_axis(sig, a, cfg) for a in axes}


# ------------------------------------------------------------------------------- steady route
def steady_xu(drag, v_air: float, cos_pitch: float = 1.0) -> Estimate:
    """``X_u = -(1/m) dD/dV`` at air speed ``v_air`` from a steady-leg drag fit (``fit_drag``).

    ``D = 1/2 rho CdA_x cos(theta) V^2 + k_lin V / sqrt(cos(theta))`` (body-axis drag, rotor
    speed growing with thrust; ``cos_pitch = 1`` is the heading-frame law).  The slope is the
    *partial* derivative at fixed attitude, the quantity the dynamic estimate measures.  The std
    follows from the (CdA_x, k_lin) covariance (delta method).
    """
    mean, cov = drag.theta_cov()
    grad = -np.array([drag.rho * cos_pitch * abs(v_air), 1.0 / np.sqrt(cos_pitch)]) / drag.mass
    return Estimate(float(grad @ mean), float(np.sqrt(grad @ cov @ grad)), "1/s",
                    method="steady-drag")  # fmt: skip


def steady_xu_legs(drag) -> pd.DataFrame:
    """Steady-route ``X_u`` at the heading-frame air speed of every leg of a drag fit."""
    rows = []
    for leg in drag.legs:
        wn, we = (e.value for e in drag.wind[leg.group])
        va = leg.v_ground - np.array([wn, we])
        v_fwd = float(np.cos(leg.yaw) * va[0] + np.sin(leg.yaw) * va[1])
        e = steady_xu(drag, v_fwd, leg.cos_f)
        rows.append({"t_start": leg.t_start, "v_air": v_fwd, "X_u": e.value, "X_u_std": e.std})
    return pd.DataFrame(rows)


def xu_line(result: AxisResult, rho: float, method: str = "iv") -> dict[str, Estimate]:
    """Weighted line ``X_u(V) = a + b V`` through the bins.

    For the drag law ``D = 1/2 rho CdA V^2 + k_lin V``: ``-a`` is the linear (rotor) drag per
    mass ``k_lin/m`` and ``-b/rho`` the parasitic ``CdA/m``; a dynamic cross-check of the steady
    drag fit.  Weak bins are skipped; needs >= 3 bins.
    """
    k = 0 if method == "iv" else 1
    pts = [(b[k].speed_mean, b[k].x_u.value, b[k].x_u.std) for b in result.bins if not b[0].weak]
    if len(pts) < 3:
        return {}
    v, xu, sd = (np.array(c) for c in zip(*pts, strict=True))
    a = np.column_stack([np.ones_like(v), v]) / sd[:, None]
    beta, *_ = np.linalg.lstsq(a, xu / sd, rcond=None)
    r = xu / sd - a @ beta
    cov = np.linalg.inv(a.T @ a) * max(1.0, float(r @ r) / max(len(v) - 2, 1))
    return {
        "k_lin_per_mass": Estimate(-beta[0], np.sqrt(cov[0, 0]), "1/s", method=method),
        "cda_per_mass": Estimate(-beta[1] / rho, np.sqrt(cov[1, 1]) / rho, "m^2/kg", method=method),
    }


__all__ = [
    "AXES",
    "AxisFit",
    "AxisResult",
    "TranslationalConfig",
    "first_stage_f",
    "fit_axis",
    "identify_translational",
    "iv_2sls",
    "prepare_signals",
    "steady_xu",
    "steady_xu_legs",
    "xu_line",
]
