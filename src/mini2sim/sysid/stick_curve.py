"""Stick shaping ("expo") of the DJI flight controller, identified from quasi-steady flight.

The equivalent autopilot maps a stick deflection ``s`` (after the dead band) to a command
``K_mode * f(s)`` with ``f(s) = (1 - e) s + e s^3`` (``AutopilotParams.stick_expo_h`` for
pitch/roll -> horizontal speed, ``stick_expo_yaw`` for yaw -> yaw rate, ``stick_expo_v`` for
throttle -> climb/descent rate).  ``K_mode`` is the full-stick value (``max_speed_h`` /
``max_yaw_rate_deg_s`` / ``max_climb`` and ``max_descent`` of the mode).

Real Mini 2 logs show that the curve is clearly not linear (half stick gives about a quarter
of the full yaw rate), which a step-response fit at one amplitude cannot see, and which makes
an open-loop replay drift in heading at every partial-stick turn.

Method: samples where the stick under test has been constant for ``hold_s`` seconds (the
response has settled), the other horizontal sticks are centred and the aircraft is airborne
in C/N/S.  The response is the yaw rate (derivative of the unwrapped logged yaw) or the
air-relative speed along the body x / y axis (ground velocity minus the wind estimate of the
log, if given).  ``K`` per mode and one shared ``e`` are fitted by bounded nonlinear least
squares; standard deviations come from the Jacobian and the residual variance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares

MODES = ("C", "N", "S")


@dataclass
class StickCurveFit:
    """Result of :func:`fit_stick_curve` for one channel."""

    channel: str  # "yaw" or "h"
    expo: float
    expo_std: float
    gain: dict[str, float]  # full-stick value per mode (deg/s for yaw, m/s for h and v)
    gain_std: dict[str, float]
    n: dict[str, int]
    rms_residual: float
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "channel": self.channel,
            "expo": self.expo,
            "expo_std": self.expo_std,
            "gain": dict(self.gain),
            "gain_std": dict(self.gain_std),
            "n": dict(self.n),
            "rms_residual": self.rms_residual,
            "warnings": list(self.warnings),
        }


def expo(s: np.ndarray, e: float) -> np.ndarray:
    """``(1 - e) s + e s^3``."""
    s = np.asarray(s, dtype=float)
    return (1.0 - e) * s + e * s**3


def _deadband(s: np.ndarray, db: float) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=float), -1.0, 1.0)
    out = np.sign(s) * (np.abs(s) - db) / (1.0 - db)
    out[np.abs(s) <= db] = 0.0
    return out


def _held(s: np.ndarray, n_hold: int, tol: float) -> np.ndarray:
    """True where ``s`` stayed within ``tol`` over the previous ``n_hold`` samples."""
    ser = pd.Series(s)
    rng = ser.rolling(n_hold + 1, min_periods=n_hold + 1)
    return ((rng.max() - rng.min()) <= tol).to_numpy()


def steady_samples(
    log: pd.DataFrame,
    channel: str,
    hold_s: float | None = None,
    tol: float = 0.03,
    others_max: float = 0.05,
    min_stick: float = 0.1,
    wind_ne: Sequence[float] | None = None,
    deadband: float = 0.03,
) -> pd.DataFrame:
    """Quasi-steady (stick, response, mode) samples of one log.

    ``channel`` is ``"yaw"`` (response: yaw rate [deg/s]), ``"h"`` (response: air-relative
    body-axis speed [m/s] for pitch and roll held one at a time) or ``"v"`` (response: climb
    rate [m/s]; the group label is ``"<mode>+"`` for climb and ``"<mode>-"`` for descent, which
    have separate full-stick gains).
    """
    t = log["t"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    mode = log["flight_mode"].to_numpy()
    fly = log["is_flying"].to_numpy(dtype=bool) & np.isin(mode, MODES)
    rows = []
    if channel == "yaw":
        n_hold = int(round((hold_s if hold_s is not None else 1.5) / dt))
        s = log["rc_yaw"].to_numpy(dtype=float)
        yaw = np.unwrap(log["yaw"].to_numpy(dtype=float))
        r = uniform_filter1d(np.degrees(np.gradient(yaw, dt)), 5)
        ok = fly & _held(s, n_hold, tol) & (np.abs(s) >= min_stick)
        rows.append(pd.DataFrame({"s": s[ok], "y": r[ok], "mode": mode[ok]}))
    elif channel == "h":
        n_hold = int(round((hold_s if hold_s is not None else 4.0) / dt))
        wn, we = (0.0, 0.0) if wind_ne is None else (float(wind_ne[0]), float(wind_ne[1]))
        vn = log["vel_n"].to_numpy(dtype=float) - wn
        ve = log["vel_e"].to_numpy(dtype=float) - we
        psi = log["yaw"].to_numpy(dtype=float)
        u = np.cos(psi) * vn + np.sin(psi) * ve
        v = -np.sin(psi) * vn + np.cos(psi) * ve
        yaw_still = np.abs(log["rc_yaw"].to_numpy(dtype=float)) <= others_max
        for name, other, resp in (("rc_pitch", "rc_roll", u), ("rc_roll", "rc_pitch", v)):
            s = log[name].to_numpy(dtype=float)
            o = log[other].to_numpy(dtype=float)
            ok = (
                fly
                & yaw_still
                & _held(s, n_hold, tol)
                & (np.abs(o) <= others_max)
                & (np.abs(s) >= min_stick)
            )
            rows.append(pd.DataFrame({"s": s[ok], "y": resp[ok], "mode": mode[ok]}))
    elif channel == "v":
        n_hold = int(round((hold_s if hold_s is not None else 1.2) / dt))
        s = log["rc_throttle"].to_numpy(dtype=float)
        climb = -log["vel_d"].to_numpy(dtype=float)
        ok = fly & _held(s, n_hold, tol) & (np.abs(s) >= min_stick)
        grp = np.array(
            [f"{m}{'+' if x > 0 else '-'}" for m, x in zip(mode[ok], s[ok], strict=True)]
        )
        rows.append(pd.DataFrame({"s": s[ok], "y": climb[ok], "mode": grp}))
    else:
        raise ValueError(f"unknown channel {channel!r}")
    out = pd.concat(rows, ignore_index=True)
    out["s_db"] = _deadband(out["s"].to_numpy(), deadband)
    return out


def fit_stick_curve(
    logs: Sequence[pd.DataFrame],
    channel: str,
    winds: Mapping[int, Sequence[float]] | None = None,
    min_samples: int = 20,
    deadband: float = 0.03,
    **kw,
) -> StickCurveFit:
    """Fit ``K_mode`` and a shared expo ``e`` for ``channel`` ("yaw", "h" or "v") over ``logs``.

    Modes with fewer than ``min_samples`` steady samples are left out.  The fit needs partial
    stick deflections: with only full-stick data ``e`` is not identifiable (reported as a
    warning, ``e = 0``).
    """
    parts = [
        steady_samples(
            lg,
            channel,
            wind_ne=None if winds is None else winds.get(i),
            deadband=deadband,
            **kw,
        )
        for i, lg in enumerate(logs)
    ]
    d = pd.concat(parts, ignore_index=True)
    groups = sorted(set(d["mode"]), key=lambda g: (MODES.index(g[0]), g))
    modes = [m for m in groups if (d["mode"] == m).sum() >= min_samples]
    warns: list[str] = []
    if not modes:
        raise ValueError(f"no steady {channel} samples in any mode")
    d = d[d["mode"].isin(modes)]
    s = d["s_db"].to_numpy()
    y = d["y"].to_numpy()
    idx = np.array([modes.index(m) for m in d["mode"]])
    partial = np.abs(s) < 0.85
    if partial.sum() < min_samples:
        warns.append("too few partial-stick samples: expo not identifiable, fixed at 0")

    def resid(p):
        e = p[0] if partial.sum() >= min_samples else 0.0
        return p[1:][idx] * expo(s, e) - y

    k0 = []
    for j in range(len(modes)):
        full = (idx == j) & (np.abs(s) > 0.9)
        k0.append(max(float(np.median(np.abs(y[full if full.any() else idx == j]))), 1e-3))
    p0 = np.r_[0.3, k0]
    lo = np.r_[0.0, [0.0] * len(modes)]
    hi = np.r_[1.0, [np.inf] * len(modes)]
    scale = float(np.std(y)) * 0.2 + 1e-6
    sol = least_squares(resid, p0, bounds=(lo, hi), loss="soft_l1", f_scale=scale)
    r = resid(sol.x)
    dof = max(len(r) - len(sol.x), 1)
    s2 = float(np.sum(r**2) / dof)
    try:
        cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
        std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:  # pragma: no cover
        std = np.full(len(sol.x), np.nan)
    e = float(sol.x[0]) if partial.sum() >= min_samples else 0.0
    if e <= 1e-6 or e >= 1.0 - 1e-6:
        warns.append(f"expo at its bound ({e:.2f})")
    return StickCurveFit(
        channel=channel,
        expo=e,
        expo_std=float(std[0]) if partial.sum() >= min_samples else float("nan"),
        gain={m: float(sol.x[1 + j]) for j, m in enumerate(modes)},
        gain_std={m: float(std[1 + j]) for j, m in enumerate(modes)},
        n={m: int((idx == j).sum()) for j, m in enumerate(modes)},
        rms_residual=float(np.sqrt(np.mean(r**2))),
        warnings=warns,
    )
