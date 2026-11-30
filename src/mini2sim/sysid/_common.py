"""Shared helpers of the identification estimators (statistics, windows, containers)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini2sim.logs.segment import Segment

G = 9.80665
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    """A scalar estimate with its 1-sigma uncertainty and a 95 % interval.

    ``std`` comes from the linearised (Jacobian / Gauss-Newton) covariance. ``boot_ci95`` is the
    bootstrap percentile interval (over legs / steps) when one was computed; ``interval`` returns it
    if present, otherwise the normal interval ``value +- 1.96 std``.
    """

    value: float
    std: float
    unit: str = ""
    boot_ci95: tuple[float, float] | None = None
    method: str = "jacobian"

    @property
    def normal_interval(self) -> tuple[float, float]:
        return (self.value - Z95 * self.std, self.value + Z95 * self.std)

    @property
    def interval(self) -> tuple[float, float]:
        return self.boot_ci95 if self.boot_ci95 is not None else self.normal_interval

    def contains(self, truth: float, k: float = 2.0) -> bool:
        """True if ``|value - truth| <= k * std`` (the 2-sigma consistency test)."""
        return abs(self.value - truth) <= k * self.std

    def to_dict(self) -> dict:
        lo, hi = self.normal_interval
        d = {
            "value": _f(self.value),
            "std": _f(self.std),
            "ci95_normal": [_f(lo), _f(hi)],
            "unit": self.unit,
            "method": self.method,
        }
        if self.boot_ci95 is not None:
            d["ci95_bootstrap"] = [_f(self.boot_ci95[0]), _f(self.boot_ci95[1])]
        return d


def _f(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def to_plain(obj):
    """Recursively convert numpy/dataclass containers to YAML-safe Python objects."""
    import dataclasses

    if isinstance(obj, Estimate):
        return obj.to_dict()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple | list):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_plain(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return to_plain(obj.item())
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def lsq_covariance(jac: np.ndarray, rss: float, n_obs: int, inflation: float = 1.0) -> np.ndarray:
    """Gauss-Newton covariance ``s^2 (J^T J)^+`` with ``s^2 = RSS / (n - p)``.

    ``jac`` is the Jacobian of the (weighted) residual vector; a pseudo-inverse is used so that
    rank-deficient problems return finite (huge) variances instead of raising.
    """
    p = jac.shape[1]
    dof = max(n_obs - p, 1)
    s2 = rss / dof
    return inflation * s2 * np.linalg.pinv(jac.T @ jac, rcond=1e-12)


def lag1_inflation(resid: np.ndarray) -> float:
    """Variance inflation ``(1 + rho)/(1 - rho)`` from the lag-1 autocorrelation of residuals."""
    r = np.asarray(resid, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 8:
        return 1.0
    r = r - r.mean()
    den = float(r @ r)
    if den <= 0:
        return 1.0
    rho = float(np.clip(r[1:] @ r[:-1] / den, 0.0, 0.9))
    return (1.0 + rho) / (1.0 - rho)


def n_eff(x: np.ndarray) -> float:
    """Effective sample size of a series with AR(1)-like correlation (>= 1)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return float(max(n, 1))
    return max(1.0, n / lag1_inflation(x))


def sem(x: np.ndarray) -> float:
    """Standard error of the mean of a (possibly autocorrelated) series."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    return float(np.std(x, ddof=1) / np.sqrt(n_eff(x)))


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1.0 - level) / 2.0
    lo, hi = np.nanpercentile(samples, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)


def circ_mean(angle: np.ndarray) -> float:
    angle = np.asarray(angle, dtype=float)
    return float(np.arctan2(np.mean(np.sin(angle)), np.mean(np.cos(angle))))


def rot2(psi: float) -> np.ndarray:
    """2-D rotation heading frame (forward, right) -> NED horizontal (north, east)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


def seg_slice(df: pd.DataFrame, seg: Segment, tail_fraction: float = 1.0) -> slice:
    """Index slice of the samples with ``t_start <= t < t_end`` (optionally only the tail)."""
    t = df["t"].to_numpy(dtype=float)
    i0 = int(np.searchsorted(t, seg.t_start - 1e-9, side="left"))
    i1 = int(np.searchsorted(t, seg.t_end - 1e-9, side="left"))
    if tail_fraction < 1.0:
        i0 = i0 + int(np.floor((1.0 - tail_fraction) * (i1 - i0)))
    return slice(i0, max(i1, i0 + 1))


def has_signal(df: pd.DataFrame, col: str, min_fraction: float = 0.5) -> bool:
    """True if column ``col`` exists and at least ``min_fraction`` of its samples are finite."""
    if col not in df.columns:
        return False
    v = df[col].to_numpy(dtype=float)
    return bool(np.mean(np.isfinite(v)) >= min_fraction)


def tilt_accel(roll: np.ndarray, pitch: np.ndarray, g_eff=G) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal thrust specific force in the heading frame ``(forward, right)`` [m/s^2].

    From the thrust vector ``-T z_b`` with ``z_b`` the body z axis expressed in a
    yaw-aligned frame, ``T cos(theta) cos(phi) = m g_eff`` gives::

        a_fwd   = -g_eff tan(theta)
        a_right =  g_eff tan(phi) / cos(theta)
    """
    a_f = -g_eff * np.tan(pitch)
    a_r = g_eff * np.tan(roll) / np.cos(pitch)
    return a_f, a_r
