"""Closed-loop response identification from stick steps.

Channels and models
-------------------
The flight controller is a closed black box; what is identified is the *stick -> output* response
of each channel, the quantity a pilot (and the replay of recorded sticks) sees.  With
``vc = K(u) u`` the commanded rate (``K`` = mode limit: max speed, climb/descent rate, yaw rate)::

    fo      v' = (vc - v) / tau                                     (first order)
    fo_lim  v' = clip((vc - v) / tau, -a_neg, a_pos)                (rate-limited first order)
    so      v'' + 2 zeta wn v' + wn^2 v = wn^2 vc                   (second order, I-P form)
    so_lim  same, with the commanded acceleration clipped to [-a_neg, a_pos] and the integrator
            frozen while clipped -- exactly the structure of the equivalent autopilot
            (:mod:`mini2sim.vehicle.autopilot`) for the velocity loops

and optionally a pure delay ``delta`` on the stick (GNSS latency + actuation).  Channels:

======== ============================== ============== =============================
channel  stick                          output ``y``   notes
======== ============================== ============== =============================
pitch    ``rc_pitch``                   body-forward   symmetric ``K``
roll     ``rc_roll``                    body-right     symmetric ``K``
throttle ``rc_throttle``                climb rate     ``K_up`` / ``K_dn``, ``a_pos``/``a_neg``
yaw      ``rc_yaw``                     yaw angle      model on the rate, observed through
                                                       its integral (no differentiation)
======== ============================== ============== =============================

Estimation
----------
For each (mode, channel) all step windows (pre-roll + hold + post-release) of all logs are fitted
jointly.  The model is integrated in continuous time on the log grid (exact first-order-hold
discretisation of the stick for linear models; RK4 with sub-stepping for the rate-limited ones), so
the 10 Hz sampling is handled by construction and no derivative of noisy data is needed.  Output
deviations from the pre-step value are fitted by bounded nonlinear least squares.  The covariance
is Gauss-Newton ``s^2 (J^T J)^-1`` inflated by the lag-1 residual autocorrelation, plus a 0.5 %
relative numerical floor (:data:`MODEL_FLOOR_REL`); a cluster bootstrap over step windows gives
percentile CIs (padded by the same floor).  Model order and rate limits are chosen by BIC (or AIC)
among the candidate models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import least_squares

from mini2sim.logs.segment import Segment

from ._common import Estimate, G, lsq_covariance, percentile_ci, seg_slice

#: relative width of the smooth integrator-freeze band of the rate-limited second-order model
SOFT_FREEZE = 0.01
#: relative numerical / structural error floor added to every parameter's variance
MODEL_FLOOR_REL = 0.005
MODELS = ("fo", "fo_lim", "so", "so_lim")
STICKS = ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw")


@dataclass(frozen=True)
class Channel:
    name: str
    stick: str
    asym: bool
    integrate: bool
    unit: str  # unit of the rate K


CHANNELS: dict[str, Channel] = {
    "pitch": Channel("pitch", "rc_pitch", False, False, "m/s"),
    "roll": Channel("roll", "rc_roll", False, False, "m/s"),
    "throttle": Channel("throttle", "rc_throttle", True, False, "m/s"),
    "yaw": Channel("yaw", "rc_yaw", False, True, "rad/s"),
}
_AXIS_TO_CHANNEL = {c.stick: c.name for c in CHANNELS.values()}

#: parameter bounds (lo, hi)
BOUNDS = {
    "K": (0.05, 60.0),
    "K_up": (0.05, 60.0),
    "K_dn": (0.05, 60.0),
    "tau": (0.02, 10.0),
    "wn": (0.2, 60.0),
    "zeta": (0.2, 5.0),
    "a_pos": (0.2, 200.0),
    "a_neg": (0.2, 200.0),
    "delay": (0.0, 1.0),
}


# ------------------------------------------------------------------------------- windows
@dataclass
class StepWindow:
    """One step with pre-roll and post-release, on the log grid."""

    log_index: int
    mode: str
    channel: str
    amplitude: float
    t_start: float  # absolute time of the first sample of the window
    dt: float
    u: np.ndarray  # stick samples
    y: np.ndarray  # output minus its pre-step mean
    i_on: int  # index of the first sample of the hold
    i_off: int  # index of the first sample after the hold
    tilt: np.ndarray | None = None  # forward/right thrust specific force [m/s^2] (pitch/roll)
    v_abs: np.ndarray | None = None  # absolute output (for the tilt regression)

    @property
    def n(self) -> int:
        return len(self.u)


def _apply_deadband(u: np.ndarray, db: float) -> np.ndarray:
    """Dead-band with rescaling, ``sign(u) max(|u| - db, 0) / (1 - db)`` (copy)."""
    u = np.array(u, dtype=float)
    if db <= 0.0:
        return u
    return np.sign(u) * np.clip(np.abs(u) - db, 0.0, None) / (1.0 - db)


def extract_windows(
    df: pd.DataFrame,
    segments: list[Segment],
    log_index: int = 0,
    pre: float = 1.0,
    post: float = 5.0,
    min_amplitude: float = 0.15,
    deadband: float = 0.08,
    stick_deadband: float = 0.0,
) -> list[StepWindow]:
    """Cut a :class:`StepWindow` around every ``step`` segment of ``df``.

    ``deadband`` is the activity threshold used to delimit the windows.  ``stick_deadband`` is the
    *controller's* stick dead-band: the stick enters the response model as
    ``sign(u) (|u| - db) / (1 - db)`` (zero inside the band), as in the equivalent autopilot.  It is
    not identifiable from steps alone (it trades against the gain ``K`` unless several small
    amplitudes are flown), so it is an input; 0 reproduces the pure ``vc = K u`` model.
    """
    t = df["t"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    st = np.stack([np.nan_to_num(df[s].to_numpy(dtype=float)) for s in STICKS])
    active = np.any(np.abs(st) > deadband, axis=0)
    yaw = df["yaw"].to_numpy(dtype=float)
    vn, ve, vd = (df[c].to_numpy(dtype=float) for c in ("vel_n", "vel_e", "vel_d"))
    roll, pitch = df["roll"].to_numpy(dtype=float), df["pitch"].to_numpy(dtype=float)
    out: list[StepWindow] = []
    n = len(t)
    for seg in segments:
        if seg.kind != "step" or seg.axis not in _AXIS_TO_CHANNEL:
            continue
        amp = float(seg.metadata.get("amplitude", 0.0))
        if abs(amp) < min_amplitude:
            continue
        ch = _AXIS_TO_CHANNEL[seg.axis]
        sl = seg_slice(df, seg)
        i_on, i_off = sl.start, sl.stop
        # pre-roll: back to `pre` seconds, stopping at the previous activity
        j = i_on
        while j > 0 and i_on - j < int(round(pre / dt)) and not active[j - 1]:
            j -= 1
        i0 = j
        if i_on - i0 < 3:
            continue
        # post-release: up to `post` seconds, stopping at the next activity / end of flight
        k = i_off
        while k < n and k - i_off < int(round(post / dt)) and not active[k]:
            k += 1
        i1 = k
        w = slice(i0, i1)
        if ch == "pitch":
            c, s = np.cos(yaw[w]), np.sin(yaw[w])
            y_abs = vn[w] * c + ve[w] * s
        elif ch == "roll":
            c, s = np.cos(yaw[w]), np.sin(yaw[w])
            y_abs = -vn[w] * s + ve[w] * c
        elif ch == "throttle":
            y_abs = -vd[w]
        else:
            y_abs = np.unwrap(yaw[w])
        if not np.all(np.isfinite(y_abs)):
            continue
        y0 = float(np.mean(y_abs[: i_on - i0]))
        tilt = None
        if ch in ("pitch", "roll"):
            tilt = (
                -G * np.tan(pitch[w]) if ch == "pitch" else G * np.tan(roll[w]) / np.cos(pitch[w])
            )
        out.append(
            StepWindow(
                log_index=log_index,
                mode=str(seg.metadata.get("mode", "N")),
                channel=ch,
                amplitude=amp,
                t_start=float(t[i0]),
                dt=dt,
                u=_apply_deadband(st[STICKS.index(seg.axis)][w], stick_deadband),
                y=y_abs - y0,
                i_on=i_on - i0,
                i_off=i_off - i0,
                tilt=tilt,
                v_abs=y_abs,
            )
        )
    return out


# ------------------------------------------------------------------------------ simulation
def _shift(u: np.ndarray, s: float) -> np.ndarray:
    """Delay the (batch of) sample sequences by ``s`` samples with linear interpolation."""
    if s <= 0:
        return u
    i = int(np.floor(s))
    a = s - i
    out = np.zeros_like(u)
    if i < u.shape[1]:
        out[:, i:] = (1 - a) * u[:, : u.shape[1] - i]
    if i + 1 < u.shape[1]:
        out[:, i + 1 :] += a * u[:, : u.shape[1] - i - 1]
    return out


def _linear_matrices(model: str, p: dict, integrate: bool):
    if model == "fo":
        a = np.array([[-1.0 / p["tau"]]])
        b = np.array([[1.0 / p["tau"]]])
    else:
        wn, z = p["wn"], p["zeta"]
        a = np.array([[-2 * z * wn, wn**2], [-1.0, 0.0]])
        b = np.array([[0.0], [1.0]])
    if integrate:
        nx = a.shape[0]
        a2 = np.zeros((nx + 1, nx + 1))
        a2[:nx, :nx] = a
        a2[nx, 0] = 1.0
        b2 = np.vstack([b, [[0.0]]])
        return a2, b2
    return a, b


def _foh(a: np.ndarray, b: np.ndarray, dt: float):
    """Exact first-order-hold discretisation: x+ = Phi x + Ga u + Gb (u+ - u)/dt."""
    nx = a.shape[0]
    m = np.zeros((nx + 2, nx + 2))
    m[:nx, :nx] = a
    m[:nx, nx : nx + 1] = b
    m[nx, nx + 1] = 1.0
    e = expm(m * dt)
    return e[:nx, :nx], e[:nx, nx], e[:nx, nx + 1]


def _shift_rows(u: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per-row delay (in samples, array of shape (rows,)) with linear interpolation."""
    if np.all(s <= 0):
        return u
    out = np.empty_like(u)
    for val in np.unique(s):
        rows = s == val
        out[rows] = _shift(u[rows], float(val))
    return out


def _sim_nonlinear(
    model: str, p: dict, ue: np.ndarray, dt: float, integrate: bool, n_sub: int, hold: bool = False
):
    """RK4 of the rate-limited models; ``p`` values are scalars or per-row arrays."""
    nrow, n = ue.shape
    h = dt / n_sub
    ap, an = p["a_pos"], p["a_neg"]
    v = np.zeros(nrow)
    psi = np.zeros(nrow)
    out = np.empty((nrow, n))
    if model == "fo_lim":
        inv_tau = 1.0 / p["tau"]

        def f(v, i_, u):
            return np.minimum(np.maximum((u - v) * inv_tau, -an), ap), i_

    else:
        wn2 = p["wn"] ** 2
        tz = 2.0 * p["zeta"] * p["wn"]

        def f(v, i_, u):
            a_un = wn2 * i_ - tz * v
            # integrator freeze while limited; smoothed over a 1 % band so that the cost is
            # continuous in the parameters (a hard switch makes the cost surface jagged)
            over = np.maximum(a_un - ap, -a_un - an)
            gate = 1.0 - np.minimum(np.maximum(over / (SOFT_FREEZE * (ap + an)), 0.0), 1.0)
            return np.minimum(np.maximum(a_un, -an), ap), gate * (u - v)

    ii = np.zeros(nrow)
    for k in range(n - 1):
        out[:, k] = psi if integrate else v
        u0 = ue[:, k]
        du = 0.0 * u0 if hold else ue[:, k + 1] - u0
        for s in range(n_sub):
            ua = u0 + du * (s / n_sub)
            ub = u0 + du * ((s + 0.5) / n_sub)
            uc = u0 + du * ((s + 1) / n_sub)
            a1, i1 = f(v, ii, ua)
            a2, i2 = f(v + 0.5 * h * a1, ii + 0.5 * h * i1, ub)
            a3, i3 = f(v + 0.5 * h * a2, ii + 0.5 * h * i2, ub)
            a4, i4 = f(v + h * a3, ii + h * i3, uc)
            if integrate:
                psi = psi + h / 6.0 * (
                    v + 2 * (v + 0.5 * h * a1) + 2 * (v + 0.5 * h * a2) + (v + h * a3)
                )
            v = v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
            ii = ii + h / 6.0 * (i1 + 2 * i2 + 2 * i3 + i4)
    out[:, n - 1] = psi if integrate else v
    return out


def simulate_batch(
    model: str,
    p: dict,
    u: np.ndarray,
    dt: float,
    asym: bool = False,
    integrate: bool = False,
    n_sub: int = 4,
    hold: bool = False,
) -> np.ndarray:
    """Simulate a model for a batch of stick sequences ``u`` (n_windows, n) on the log grid.

    The stick is interpolated linearly between samples (exact first-order hold, default) or held
    constant over each sample interval (``hold=True``, zero-order hold).  ``p`` holds the named
    parameters (``K`` or ``K_up``/``K_dn``, ``tau`` or ``wn``/``zeta``, ``a_pos``/``a_neg``,
    optional ``delay`` [s]); values may be scalars or per-row arrays (used to evaluate several
    parameter vectors at once).  Returns the output ``y`` (deviation from the initial value, zero
    initial state) with the same shape as ``u``.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    if asym:
        ue = (
            np.where(u >= 0, np.asarray(p["K_up"])[..., None], np.asarray(p["K_dn"])[..., None]) * u
        )
    else:
        ue = np.asarray(p["K"])[..., None] * u
    ue = _shift_rows(ue, np.broadcast_to(np.asarray(p.get("delay", 0.0)) / dt, (ue.shape[0],)))
    nw, n = ue.shape
    if model in ("fo", "so"):
        a, b = _linear_matrices(model, p, integrate)
        phi, ga, gb = _foh(a, b, dt)
        nx = a.shape[0]
        x = np.zeros((nw, nx))
        out = np.zeros((nw, n))
        du = np.zeros((nw, n - 1)) if hold else np.diff(ue, axis=1) / dt
        for k in range(n - 1):
            out[:, k] = x[:, -1] if integrate else x[:, 0]
            x = x @ phi.T + np.outer(ue[:, k], ga) + np.outer(du[:, k], gb)
        out[:, n - 1] = x[:, -1] if integrate else x[:, 0]
        return out
    return _sim_nonlinear(model, p, ue, dt, integrate, n_sub, hold)


def simulate_channel(
    model: str,
    params: dict,
    t: np.ndarray,
    u: np.ndarray,
    channel: str,
    n_sub: int = 4,
    hold: bool = False,
) -> np.ndarray:
    """Simulate one channel on the time grid ``t`` (uniform) for the stick history ``u``."""
    ch = CHANNELS[channel]
    dt = float(np.median(np.diff(t)))
    return simulate_batch(model, params, u[None, :], dt, ch.asym, ch.integrate, n_sub, hold)[0]


# ---------------------------------------------------------------------------------- fitting
def param_names(model: str, channel: str, delay: bool, signs: tuple[bool, bool] = (True, True)):
    ch = CHANNELS[channel]
    names = []
    if ch.asym:
        if signs[0]:
            names.append("K_up")
        if signs[1]:
            names.append("K_dn")
    else:
        names.append("K")
    names += ["tau"] if model.startswith("fo") else ["wn", "zeta"]
    if model.endswith("_lim"):
        names += ["a_pos", "a_neg"] if ch.asym else ["a_pos"]
    if delay:
        names.append("delay")
    return names


def _expand(names: list[str], x: np.ndarray, channel: str) -> dict:
    p = dict(zip(names, (float(v) for v in x), strict=True))
    ch = CHANNELS[channel]
    if ch.asym:
        p.setdefault("K_up", p.get("K_dn", 1.0))
        p.setdefault("K_dn", p.get("K_up", 1.0))
    if "a_pos" in p and "a_neg" not in p:
        p["a_neg"] = p["a_pos"]
    return p


def _demeaned(d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove the per-window mean of the residual matrix ``d`` (zero outside the mask).

    The pre-step reference value of the output is only known to the noise of the pre-roll mean; it
    is profiled out analytically (variable projection) instead of being treated as exact.
    """
    cnt = mask.sum(axis=1, keepdims=True)
    mean = np.where(mask, d, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1)
    return np.where(mask, d - mean, 0.0)


@dataclass
class _Batch:
    u: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    dt: float
    windows: list[StepWindow]

    @classmethod
    def from_windows(cls, windows: list[StepWindow]) -> _Batch:
        n = max(w.n for w in windows)
        u = np.zeros((len(windows), n))
        y = np.zeros((len(windows), n))
        mask = np.zeros((len(windows), n), dtype=bool)
        for i, w in enumerate(windows):
            u[i, : w.n], y[i, : w.n], mask[i, : w.n] = w.u, w.y, True
        return cls(u, y, mask, windows[0].dt, windows)


def _pooled_lag1(resid: np.ndarray, mask: np.ndarray) -> float:
    num = den = 0.0
    for r, m in zip(resid, mask, strict=True):
        r = r[m]
        num += float(r[1:] @ r[:-1])
        den += float(r @ r)
    rho = float(np.clip(num / den if den > 0 else 0.0, 0.0, 0.9))
    return (1 + rho) / (1 - rho)


@dataclass
class FitResult:
    model: str
    names: list[str]
    x: np.ndarray
    cov: np.ndarray
    std: np.ndarray
    rss: float
    n: int
    aic: float
    bic: float
    aicc: float
    condition: float
    at_bound: list[bool]
    success: bool
    inflation: float

    @property
    def k(self) -> int:
        return len(self.names) + 1  # + noise variance

    def params(self, channel: str) -> dict:
        return _expand(self.names, self.x, channel)


def _initial_guess(batch: _Batch, channel: str, model: str, names: list[str]) -> np.ndarray:
    ch = CHANNELS[channel]
    ks_pos, ks_neg = [], []
    rates = []
    for w in batch.windows:
        sl = slice(w.i_on + int(0.6 * (w.i_off - w.i_on)), w.i_off)
        if sl.stop - sl.start < 2:
            sl = slice(max(w.i_off - 2, 0), w.i_off)
        if ch.integrate:
            tt = np.arange(sl.start, sl.stop) * w.dt
            rate = np.polyfit(tt, w.y[sl], 1)[0] if len(tt) > 1 else 0.0
        else:
            rate = float(np.mean(w.y[sl]))
        (ks_pos if w.amplitude > 0 else ks_neg).append(abs(rate / w.amplitude))
        k5 = max(1, int(round(0.5 / w.dt)))
        if w.n > 2 * k5:
            d1 = (w.y[k5:] - w.y[:-k5]) / (k5 * w.dt)  # rate (or acceleration for y = velocity)
            if ch.integrate:  # y is an angle: one more difference gives the acceleration
                d1 = (d1[k5:] - d1[:-k5]) / (k5 * w.dt)
            rates.append(np.max(np.abs(d1)))
    allk = ks_pos + ks_neg
    k_med = float(np.median(allk)) if allk else 1.0
    k_pos = float(np.median(ks_pos)) if ks_pos else k_med
    k_neg = float(np.median(ks_neg)) if ks_neg else k_med
    a0 = float(np.clip(0.8 * np.max(rates), 0.5, 100.0)) if rates else 5.0
    guess = {
        "K": k_med,
        "K_up": k_pos,
        "K_dn": k_neg,
        "tau": 0.7,
        "wn": 2.0,
        "zeta": 1.0,
        "a_pos": a0,
        "a_neg": a0,
        "delay": 0.1,
    }
    return np.array([guess[n] for n in names])


def fit_model(
    batch: _Batch,
    channel: str,
    model: str,
    delay: bool = False,
    x0: dict | None = None,
    n_sub: int = 4,
    starts: int = 1,
    hold: bool = False,
) -> FitResult:
    """Bounded NLS fit of one model to a batch of windows."""
    ch = CHANNELS[channel]
    amps = np.array([w.amplitude for w in batch.windows])
    signs = (bool(np.any(amps > 0)), bool(np.any(amps < 0)))
    names = param_names(model, channel, delay, signs)
    lo = np.array([BOUNDS[n][0] for n in names])
    hi = np.array([BOUNDS[n][1] for n in names])
    base = _initial_guess(batch, channel, model, names)
    if x0:
        base = np.array([x0.get(n, b) for n, b in zip(names, base, strict=True)])
    base = np.clip(base, lo * 1.001 + 1e-9, hi * 0.999)

    linear = not model.endswith("_lim")
    nw = len(batch.windows)

    def multi(xs: list[np.ndarray]) -> list[np.ndarray]:
        if linear:
            ps = [_expand(names, x, channel) for x in xs]
            ys = [
                simulate_batch(model, p, batch.u, batch.dt, ch.asym, ch.integrate, n_sub, hold)
                for p in ps
            ]
        else:
            ps = [_expand(names, x, channel) for x in xs]
            arr = {k: np.repeat([p[k] for p in ps], nw) for k in ps[0]}
            ysa = simulate_batch(
                model,
                arr,
                np.tile(batch.u, (len(xs), 1)),
                batch.dt,
                ch.asym,
                ch.integrate,
                n_sub,
                hold,
            )
            ys = [ysa[i * nw : (i + 1) * nw] for i in range(len(xs))]
        return [_demeaned(y - batch.y, batch.mask)[batch.mask] for y in ys]

    def fun(x):
        return multi([x])[0]

    def jac(x):
        h = 1e-3 * np.maximum(np.abs(x), 1e-2)
        h = np.where(x + h > hi, -h, h)
        xs = [x] + [x + np.eye(len(x))[i] * h[i] for i in range(len(x))]
        r = multi(xs)
        return np.column_stack([(r[i + 1] - r[0]) / h[i] for i in range(len(x))])

    # global stage: coarse grid over the dynamic parameters (the rate-limit kinks make the cost
    # non-convex), evaluated in one vectorised batch; the best grid points seed the local solver
    a0 = base[names.index("a_pos")] if "a_pos" in names else 1.0
    grids: dict[str, np.ndarray] = {}
    if "tau" in names:
        grids["tau"] = np.geomspace(0.1, 3.0, 9)
    if "wn" in names:
        grids["wn"] = np.geomspace(0.5, 6.0, 9)
        grids["zeta"] = np.array([0.7, 1.0, 1.6])
    if "a_pos" in names:
        grids["a_pos"] = a0 * np.array([0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0])
    keys = list(grids)
    mesh = np.array(np.meshgrid(*[grids[k] for k in keys], indexing="ij")).reshape(len(keys), -1).T
    xs = []
    for row in mesh:
        x = base.copy()
        for k, val in zip(keys, row, strict=True):
            x[names.index(k)] = val
        if "a_neg" in names:
            x[names.index("a_neg")] = x[names.index("a_pos")]
        xs.append(np.clip(x, lo * 1.001 + 1e-9, hi * 0.999))
    cost = []
    for i in range(0, len(xs), 64):
        cost += [float(r @ r) for r in multi(xs[i : i + 64])]
    order = np.argsort(cost)
    cand = [base] if not keys else []
    for i in order[: max(starts, 1)]:
        cand.append(xs[i])
    best = None
    for s0 in cand:
        sol = least_squares(fun, s0, jac=jac, bounds=(lo, hi), x_scale=np.maximum(np.abs(s0), 0.1))
        if best is None or sol.cost < best.cost:
            best = sol
    sol = best
    n = int(batch.mask.sum())
    rss = float(2 * sol.cost)
    resid = np.zeros_like(batch.y)
    resid[batch.mask] = sol.fun
    infl = _pooled_lag1(resid, batch.mask)
    cov = lsq_covariance(sol.jac, rss, n - nw, infl)  # nw offsets profiled out
    # numerical floor: RK4 sub-stepping, the smooth integrator-freeze band and the model form
    # bias the rate-limit parameters by up to ~0.5 %; never report less uncertainty than that
    cov = cov + np.diag((MODEL_FLOOR_REL * sol.x) ** 2)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    sv = np.linalg.svd(
        sol.jac * (1.0 / np.maximum(np.linalg.norm(sol.jac, axis=0), 1e-30)), compute_uv=False
    )
    cond = float(sv[0] / max(sv[-1], 1e-300))
    k = len(names) + 1
    ll = n * np.log(rss / n)
    at_bound = [
        bool(x <= lo_i + 1e-5 * (hi_i - lo_i) + 1e-6 or x >= hi_i - 1e-3 * hi_i)
        for x, lo_i, hi_i in zip(sol.x, lo, hi, strict=True)
    ]
    return FitResult(
        model,
        names,
        sol.x.copy(),
        cov,
        std,
        rss,
        n,
        ll + 2 * k,
        ll + k * np.log(n),
        ll + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1),
        cond,
        at_bound,
        bool(sol.success),
        infl,
    )


# ----------------------------------------------------------------------------- the result
@dataclass
class ResponseResult:
    """Identified closed-loop response of one (mode, channel)."""

    mode: str
    channel: str
    model: str
    delay_fitted: bool
    params: dict[str, Estimate]
    tau_eq: Estimate  # equivalent first-order time constant (mean residence time) [s]
    candidates: list[dict]
    criterion: str
    n_windows: int
    n_samples: int
    rms_residual: float
    rms_per_window: list[float]
    amplitudes: list[float]
    condition: float
    tilt: dict[str, Estimate] = field(default_factory=dict)
    peak_tilt_deg: float | None = None
    n_boot: int = 0
    warnings: list[str] = field(default_factory=list)

    def param_dict(self) -> dict[str, float]:
        d = {k: v.value for k, v in self.params.items()}
        ch = CHANNELS[self.channel]
        if ch.asym:
            d.setdefault("K_up", d.get("K_dn", 1.0))
            d.setdefault("K_dn", d.get("K_up", 1.0))
        if "a_pos" in d and "a_neg" not in d:
            d["a_neg"] = d["a_pos"]
        return d


def _tau_eq(model: str, fit: FitResult) -> Estimate:
    d = dict(zip(fit.names, fit.x, strict=True))
    if model.startswith("fo"):
        i = fit.names.index("tau")
        return Estimate(d["tau"], float(fit.std[i]), "s", method="gauss-newton")
    iw, iz = fit.names.index("wn"), fit.names.index("zeta")
    g = np.zeros(len(fit.names))
    g[iw], g[iz] = -2 * d["zeta"] / d["wn"] ** 2, 2.0 / d["wn"]
    return Estimate(
        2 * d["zeta"] / d["wn"], float(np.sqrt(max(g @ fit.cov @ g, 0))), "s", method="delta"
    )


def _units(name: str, channel: str) -> str:
    ch = CHANNELS[channel]
    if name.startswith("K"):
        return ch.unit
    return {"tau": "s", "wn": "rad/s", "zeta": "-", "delay": "s"}.get(
        name, f"{ch.unit}/s^2" if name.startswith("a_") else ""
    )


def fit_response(
    windows: list[StepWindow],
    channel: str,
    mode: str = "N",
    models: tuple[str, ...] = MODELS,
    delay: bool | str = False,
    criterion: str = "bic",
    n_boot: int = 0,
    rng: np.random.Generator | None = None,
    n_sub: int = 4,
    stick_interp: str = "linear",
) -> ResponseResult:
    """Fit candidate models to the windows of one (mode, channel) and select by AIC/BIC.

    Parameters
    ----------
    delay
        ``False``: no delay; ``True``: fit a pure delay in every candidate; ``'auto'``: fit both
        variants of every model and let the criterion decide.
    criterion
        ``'bic'`` (default), ``'aic'`` or ``'aicc'``.
    n_boot
        bootstrap replicates (resampling whole step windows) of the selected model.
    stick_interp
        ``'linear'`` (default): the stick is the piecewise-linear interpolation of its samples
        (analog sticks move over 0.1-0.5 s); ``'hold'``: constant between samples (use for logs
        whose stick channel is a held step signal).
    """
    hold = {"linear": False, "hold": True}[stick_interp]
    if not windows:
        raise ValueError("no step windows")
    batch = _Batch.from_windows(windows)
    variants = {False: [False], True: [True], "auto": [False, True]}[delay]
    fits: list[FitResult] = []
    delays: list[bool] = []
    seeds: dict[str, dict] = {}
    for model in sorted(models, key=MODELS.index):
        for dly in variants:
            seed = seeds.get(f"{model[:2]}{dly}", None)
            f = fit_model(batch, channel, model, dly, x0=seed, n_sub=n_sub, starts=2, hold=hold)
            fits.append(f)
            delays.append(dly)
            if not model.endswith("_lim"):
                seeds[f"{model[:2]}{dly}"] = dict(zip(f.names, f.x, strict=True))
            elif seed is None:
                seeds[f"{model[:2]}{dly}"] = dict(zip(f.names, f.x, strict=True))

    def score(f: FitResult) -> float:
        return {"bic": f.bic, "aic": f.aic, "aicc": f.aicc}[criterion]

    table = []
    for f, d in zip(fits, delays, strict=True):
        a_ok = True
        for nme, sd, xb, ab in zip(f.names, f.std, f.x, f.at_bound, strict=True):
            if nme.startswith("a_") and (ab or sd > abs(xb)):
                a_ok = False
        table.append(
            {
                "model": f.model,
                "delay": d,
                "k": f.k,
                "rss": f.rss,
                "rms": float(np.sqrt(f.rss / f.n)),
                "aic": f.aic,
                "bic": f.bic,
                "aicc": f.aicc,
                "limit_identified": a_ok,
            }
        )
    ok = [i for i, r in enumerate(table) if r["limit_identified"]] or list(range(len(fits)))
    best_i = min(ok, key=lambda i: score(fits[i]))
    best, best_d = fits[best_i], delays[best_i]
    for i, r in enumerate(table):
        r["delta_" + criterion] = score(fits[i]) - score(best)
        r["selected"] = i == best_i

    ch = CHANNELS[channel]
    p = best.params(channel)
    resid = _demeaned(
        simulate_batch(best.model, p, batch.u, batch.dt, ch.asym, ch.integrate, n_sub, hold)
        - batch.y,
        batch.mask,
    )
    rms_w = [float(np.sqrt(np.mean(resid[i, batch.mask[i]] ** 2))) for i in range(len(windows))]

    boot = None
    if n_boot > 0:
        rng = rng or np.random.default_rng(0)
        x0 = dict(zip(best.names, best.x, strict=True))
        rows = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(windows), len(windows))
            b = _Batch.from_windows([windows[i] for i in idx])
            try:
                fb = fit_model(b, channel, best.model, best_d, x0=x0, n_sub=n_sub, hold=hold)
            except Exception:  # pragma: no cover
                continue
            if fb.names != best.names:
                continue
            rows.append(fb.x)
        boot = np.array(rows) if len(rows) >= 10 else None

    params: dict[str, Estimate] = {}
    for i, nme in enumerate(best.names):
        ci = None
        if boot is not None:
            lo_b, hi_b = percentile_ci(boot[:, i])
            pad = 1.96 * MODEL_FLOOR_REL * abs(best.x[i])  # same numerical floor as the std
            ci = (lo_b - pad, hi_b + pad)
        params[nme] = Estimate(
            float(best.x[i]),
            float(best.std[i]),
            _units(nme, channel),
            ci,
            "gauss-newton+bootstrap" if ci else "gauss-newton",
        )
    res = ResponseResult(
        mode=mode,
        channel=channel,
        model=best.model,
        delay_fitted=best_d,
        params=params,
        tau_eq=_tau_eq(best.model, best),
        candidates=table,
        criterion=criterion,
        n_windows=len(windows),
        n_samples=best.n,
        rms_residual=float(np.sqrt(best.rss / best.n)),
        rms_per_window=rms_w,
        amplitudes=[w.amplitude for w in windows],
        condition=best.condition,
        n_boot=0 if boot is None else len(boot),
    )
    if best.model.endswith("_lim") is False and any(r["model"].endswith("_lim") for r in table):
        pass
    for nme, sd, xb, ab in zip(best.names, best.std, best.x, best.at_bound, strict=True):
        if ab:
            res.warnings.append(f"parameter {nme} at its bound")
        if nme in ("tau", "wn", "K", "K_up", "K_dn") and sd > 0.5 * abs(xb):
            res.warnings.append(f"parameter {nme} poorly determined (std > 50 %)")
    if channel in ("pitch", "roll"):
        res.tilt, res.peak_tilt_deg = tilt_gain(windows, best, channel, n_sub, hold)
    return res


def tilt_gain(
    windows: list[StepWindow], fit: FitResult, channel: str, n_sub: int = 4, hold: bool = False
):
    """Attitude-to-velocity relation: regress the logged thrust tilt on the model acceleration.

    ``a_tilt = c0 + c_acc * a_model + c_vel * v_model`` with ``a_tilt = -g tan(theta)`` (pitch) or
    ``g tan(phi)/cos(theta)`` (roll).  For a rigid vehicle with linear drag ``c_acc = 1`` and
    ``c_vel = (k_lin + 1/2 rho CdA |v|)/m``; ``c0`` is the trim offset.  Returns the estimates and
    the peak tilt angle [deg] observed (a lower bound of the tilt limit unless saturated).
    """
    ch = CHANNELS[channel]
    batch = _Batch.from_windows(windows)
    p = fit.params(channel)
    ys = simulate_batch(fit.model, p, batch.u, batch.dt, ch.asym, ch.integrate, n_sub, hold)
    rows, tgt = [], []
    for i, w in enumerate(windows):
        if w.tilt is None:
            continue
        v = ys[i, : w.n]
        a = np.gradient(v, w.dt)
        rows.append(np.column_stack([np.ones(w.n), a, v]))
        tgt.append(w.tilt)
    if not rows:
        return {}, None
    x = np.vstack(rows)
    y = np.concatenate(tgt)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ coef
    s2 = float(r @ r) / max(len(y) - 3, 1)
    infl = 1.0
    cov = s2 * np.linalg.pinv(x.T @ x) * infl
    sd = np.sqrt(np.diag(cov))
    est = {
        "c0": Estimate(float(coef[0]), float(sd[0]), "m/s^2"),
        "c_acc": Estimate(float(coef[1]), float(sd[1]), "-"),
        "c_vel": Estimate(float(coef[2]), float(sd[2]), "1/s"),
    }
    peak = float(np.degrees(np.max(np.abs(np.arctan(y / G)))))
    return est, peak


def identify_responses(
    logs: list[pd.DataFrame],
    segments: list[list[Segment]],
    channels: tuple[str, ...] = tuple(CHANNELS),
    modes: tuple[str, ...] | None = None,
    min_windows: int = 3,
    window_kwargs: dict | None = None,
    **fit_kwargs,
) -> dict[tuple[str, str], ResponseResult]:
    """Fit every (mode, channel) that has at least ``min_windows`` step windows.

    Returns a dict keyed by ``(mode, channel)``.
    """
    wins: dict[tuple[str, str], list[StepWindow]] = {}
    for i, (df, segs) in enumerate(zip(logs, segments, strict=True)):
        for w in extract_windows(df, segs, i, **(window_kwargs or {})):
            if w.channel in channels and (modes is None or w.mode in modes):
                wins.setdefault((w.mode, w.channel), []).append(w)
    out = {}
    for (mode, ch), lst in sorted(wins.items()):
        if len(lst) >= min_windows:
            out[(mode, ch)] = fit_response(lst, ch, mode, **fit_kwargs)
    return out
