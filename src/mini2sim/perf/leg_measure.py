"""Steady-window measurements for the flight map: cleaning, uncertainty, attitude offset, legs.

Physics in one paragraph: in steady level flight the thrust tilt balances the drag.  From the
logged attitude the horizontal thrust specific force is ``a_h`` (``T cos(theta) cos(phi) =
m g``, :func:`mini2sim.sysid._common.tilt_accel`); the drag along the air flow is
``D = m (a_h - dv/dt) . v_air_hat`` (``= m g tan(tilt)`` when steady).  Air velocity is ground
velocity minus the wind of the flight.  Electrical power is ``V_batt I_batt``.

Uncertainty of a window mean (type A) is the larger of two estimators:

* AR(1) (:func:`sem_ar1`): ``SEM = sigma / sqrt(N_eff)``, ``N_eff = N (1 - rho)/(1 + rho)``, with
  the lag-1 autocorrelation corrected for its small-sample bias (``+ (1 + 4 rho)/N``), clipped at
  0.98 (not 0.9 as :func:`mini2sim.sysid._common.n_eff`, which is optimistic for smooth signals),
  and the sample variance corrected for the part the correlated mean takes away;
* batch means (:func:`batch_sem`): blocks of ``batch_s`` (3 s), ``SEM = s_blocks /
  sqrt(n_blocks)``; nearly independent when the blocks are longer than the correlation time.

Battery fields are sample-and-held (about 2 Hz): the AR(1) estimator runs on one sample per
hold period.  A 16 s window cannot measure a correlation time of several seconds: for an AR(1)
of ``rho = 0.9`` between 32 battery updates the ``2 SEM`` interval covers the true mean about
84 % of the time (66 % with the uncorrected estimator), so the leg-to-leg scatter about the
fitted curves (Birge ratio, :mod:`mini2sim.perf.flight_map`) is the second safeguard.
Type B terms are rectangular, ``u = half-width / sqrt(3)``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini2sim.logs.segment import Segment
from mini2sim.sysid._common import G, n_eff, seg_slice, tilt_accel
from mini2sim.sysid.battery import _hold_length

C0 = 273.15  # canonical logs store the pack temperature in kelvin
KIN = ("vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw")


# ------------------------------------------------------------------------------ uncertainty
@dataclass(frozen=True)
class Quantity:
    """A measured mean with its standard uncertainties.

    ``u_a``: type A (scatter of the samples); ``u_b``: type B terms that differ from leg to leg
    (resolution, wind); ``u_corr``: type B terms common to every leg (current gain, mass,
    density, ``k_lin``, attitude offset), which shift all points together.
    """

    value: float
    u_a: float = 0.0
    u_b: float = 0.0
    u_corr: float = 0.0

    @property
    def u_c(self) -> float:
        """Combined standard uncertainty (root sum of squares)."""
        return float(np.sqrt(self.u_a**2 + self.u_b**2 + self.u_corr**2))

    @property
    def u95(self) -> float:
        """Expanded uncertainty, coverage factor 2 (about 95 %)."""
        return 2.0 * self.u_c

    @property
    def u_indep(self) -> float:
        """Uncertainty without the leg-to-leg correlated part (used for the curve shape)."""
        return float(np.hypot(self.u_a, self.u_b))

    def inflate_a(self, factor: float) -> Quantity:
        """Copy with ``u_a`` multiplied by ``factor`` (Birge ratio of the leg scatter)."""
        return dataclasses.replace(self, u_a=self.u_a * factor)


def rect_u(halfwidth: float) -> float:
    """Standard uncertainty of a rectangular distribution of half-width ``halfwidth``."""
    return float(halfwidth) / np.sqrt(3.0)


def quant_u(lsb: float) -> float:
    """Standard uncertainty of a quantiser with step ``lsb`` (rectangular, half-width lsb/2)."""
    return float(lsb) / np.sqrt(12.0)


def combine(*terms: float) -> float:
    """Root-sum-square of independent standard uncertainties."""
    return float(np.sqrt(np.sum(np.square(terms))))


def sem_neff(x: np.ndarray) -> float:
    """SEM ``s / sqrt(N_eff)``, ``N_eff = N (1 - rho1)/(1 + rho1)`` (NaN if < 2 samples)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    return float(np.std(x, ddof=1) / np.sqrt(n_eff(x)))


def sem_ar1(x: np.ndarray, clip: float = 0.98) -> float:
    """SEM of a correlated series from a bias-corrected AR(1) model (NaN if < 4 samples).

    ``rho = r1 + (1 + 4 r1)/N`` (Marriott-Pope correction of the lag-1 autocorrelation, which is
    biased low in short series), clipped to ``[0, clip]``; ``N_eff = N (1 - rho)/(1 + rho)``; the
    sample variance is scaled by ``(N - 1)/(N - N/N_eff)`` (around its own mean a correlated
    series looks less variable than it is).  On AR(1) series of 32 samples it is median-unbiased
    up to ``rho = 0.95``.  That scaling diverges as ``N_eff`` approaches 1, so the result is
    capped at the sample standard deviation: a window mean is never less certain than one sample.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return float("nan")
    xc = x - x.mean()
    ss = float(xc @ xc)
    if ss <= 0:
        return 0.0
    r1 = float(xc[1:] @ xc[:-1]) / ss
    rho = float(np.clip(r1 + (1.0 + 4.0 * r1) / n, 0.0, clip))
    ne = max(n * (1.0 - rho) / (1.0 + rho), 1.0)
    var = ss / (n - 1) * (n - 1) / max(n - n / ne, 1.0)
    return float(min(np.sqrt(var / ne), np.sqrt(ss / (n - 1))))


def held_sem(x: np.ndarray, hold: int | None = None) -> float:
    """SEM of a sample-and-held series, :func:`sem_ar1` on one sample per hold period.

    The repeats between two updates carry no new information; on the raw 10 Hz series they
    dominate the lag-1 autocorrelation, which hides the correlation of the underlying signal
    between updates and understates the SEM.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    h = _hold_length(x) if hold is None else max(int(hold), 1)
    return sem_ar1(x[::h])


def batch_sem(x: np.ndarray, block: int, min_blocks: int = 3) -> float:
    """Batch-means SEM: std of the means of consecutive blocks over ``sqrt(n_blocks)``."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    nb = len(x) // max(int(block), 1)
    if nb < min_blocks:
        return float("nan")
    means = x[: nb * block].reshape(nb, block).mean(axis=1)
    return float(np.std(means, ddof=1) / np.sqrt(nb))


def window_sem(x: np.ndarray, block: int, hold: int = 1) -> float:
    """Type-A SEM of a window mean: the larger of the AR(1) and batch-means estimates, never
    above the standard deviation of the independent (held) samples."""
    a = held_sem(x, hold)
    b = batch_sem(x, block)
    vals = [v for v in (a, b) if np.isfinite(v)]
    if not vals:
        return float("nan")
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)][:: max(int(hold), 1)]
    return float(min(max(vals), np.std(y, ddof=1))) if len(y) > 1 else float(max(vals))


# ------------------------------------------------------------------------------ cleaning
def prepare_log(df: pd.DataFrame, max_gap_s: float = 1.0) -> tuple[pd.DataFrame, dict]:
    """Copy of the log made safe for averaging, and what was changed.

    * kinematic gaps up to ``max_gap_s`` are interpolated (yaw unwrapped first); longer gaps
      stay NaN and the legs that contain them are rejected;
    * a negative median battery current (sign convention of the parser) is made positive;
    * a pack temperature whose median is below 100 is taken as degC and converted to kelvin.
    """
    out = df.copy()
    info = {"kin_filled": 0, "current_sign_flipped": False, "temp_celsius": False}
    dt = float(np.median(np.diff(out["t"].to_numpy(float)))) if len(out) > 1 else 0.1
    lim = max(int(round(max_gap_s / dt)), 1)
    for c in KIN:
        if c in out.columns:
            info["kin_filled"] += _fill(out, c, lim)
    if "batt_current" in out.columns:
        i = out["batt_current"].to_numpy(float)
        if np.isfinite(i).any() and np.nanmedian(i) < 0:
            out["batt_current"] = np.abs(i)
            info["current_sign_flipped"] = True
    if "batt_temp" in out.columns:
        tk = out["batt_temp"].to_numpy(float)
        if np.isfinite(tk).any() and np.nanmedian(tk) < 100.0:
            out["batt_temp"] = tk + C0
            info["temp_celsius"] = True
    return out, info


def _fill(df: pd.DataFrame, col: str, limit: int) -> int:
    """Interpolate interior NaN runs of ``col`` (up to ``limit`` samples); return how many."""
    x = df[col].to_numpy(float)
    bad = ~np.isfinite(x)
    if not bad.any() or bad.all():
        return 0
    y = x.copy()
    if col == "yaw":  # interpolate the unwrapped heading, wrap again
        good = np.flatnonzero(~bad)
        y[good] = np.unwrap(x[good])
    filled = pd.Series(y).interpolate(limit_area="inside").to_numpy(copy=True)
    filled[_long_runs(bad, limit)] = np.nan  # longer gaps stay gaps (not partly filled)
    if col == "yaw":
        filled = np.where(np.isfinite(filled), np.angle(np.exp(1j * filled)), np.nan)
    df[col] = filled
    return int(bad.sum() - (~np.isfinite(filled)).sum())


def _long_runs(bad: np.ndarray, limit: int) -> np.ndarray:
    """Mask of the samples in runs of ``bad`` longer than ``limit``."""
    out = np.zeros(len(bad), bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a > limit:
            out[a:b] = True
    return out


# ------------------------------------------------------------------------------ geometry
def thrust_accel_ned(roll, pitch, yaw) -> np.ndarray:
    """Horizontal thrust specific force in NED from the attitude (level flight, g_eff = g).

    :func:`mini2sim.sysid._common.tilt_accel` (``T cos(theta) cos(phi) = m g``) rotated by the
    heading: the same convention as the drag identification.
    """
    a_f, a_r = tilt_accel(roll, pitch, G)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * a_f - s * a_r, s * a_f + c * a_r], axis=-1)


def slope(t: np.ndarray, x: np.ndarray) -> float:
    """OLS slope (the mean ground acceleration over the window, removed from the balance)."""
    tc = t - t.mean()
    den = float(tc @ tc)
    return float(tc @ (x - x.mean()) / den) if den > 0 else 0.0


def circ_mean(a: np.ndarray) -> float:
    """Circular mean of angles [rad]."""
    return float(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))


def window(df: pd.DataFrame, seg: Segment) -> dict[str, np.ndarray]:
    """Finite samples of the kinematic columns (and t) inside the segment."""
    sl = seg_slice(df, seg)
    cols = {c: df[c].to_numpy(float)[sl] for c in ("t", *KIN)}
    ok = np.all([np.isfinite(v) for v in cols.values()], axis=0)
    return {c: v[ok] for c, v in cols.items()}


def spec_force(w: dict[str, np.ndarray]) -> np.ndarray:
    """Thrust specific force minus mean ground acceleration, per sample (NED) [m/s^2]."""
    a = thrust_accel_ned(w["roll"], w["pitch"], w["yaw"])
    return a - np.array([slope(w["t"], w["vel_n"]), slope(w["t"], w["vel_e"])])


# ------------------------------------------------------------------------------ attitude offset
@dataclass(frozen=True)
class AttitudeOffset:
    """Body-fixed roll/pitch offset of the logged attitude [rad] and its standard uncertainty."""

    roll: float = 0.0
    pitch: float = 0.0
    u_roll: float = 0.0
    u_pitch: float = 0.0
    n_hovers: int = 0
    heading_spread_deg: float = 0.0
    chi2_red: float = float("nan")
    calibrated: bool = False


def hover_block(df: pd.DataFrame, seg: Segment, block: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean NED thrust specific force of a hover, its per-component SEM, and its heading."""
    w = window(df, seg)
    a = spec_force(w)
    u = np.array([window_sem(a[:, k], block) for k in range(2)])
    return a.mean(axis=0), u, circ_mean(w["yaw"])


def estimate_offset(
    df: pd.DataFrame, hovers: list[Segment], block: int, prior_rad: float, min_spread_deg=90.0
) -> AttitudeOffset:
    """Attitude offset from hovers on several headings (``a_k = c + R(psi_k) e``, LS).

    In a hover the wind tilt ``c`` is fixed in north/east while a body-fixed offset of the
    logged angles, ``e = g (-d_pitch, d_roll)`` in the heading frame, turns with the yaw.  With
    headings spread by at least ``min_spread_deg`` both are separable; four headings 90 deg
    apart also keep the heading-dependent part of an anisotropic drag (a ``2 psi`` pattern)
    out of ``e``.  Otherwise the offset is zero with the ``prior_rad`` uncertainty.
    """
    blocks = [hover_block(df, s, block) for s in hovers]
    psi = np.array([b[2] for b in blocks])
    spread = _max_spread_deg(psi)
    if len(blocks) < 2 or spread < min_spread_deg:
        return AttitudeOffset(0.0, 0.0, prior_rad, prior_rad, len(blocks), spread)
    x, y, s = _offset_system(blocks)
    xw, yw = x / s[:, None], y / s
    cov0 = np.linalg.pinv(xw.T @ xw)
    sol = cov0 @ xw.T @ yw
    dof = len(y) - 4
    chi2 = float(np.sum((yw - xw @ sol) ** 2) / dof) if dof > 0 else float("nan")
    cov = cov0 * (max(chi2, 1.0) if dof > 0 else 1.0)
    u = np.sqrt(np.clip(np.diag(cov), 0, None)) / G
    return AttitudeOffset(
        roll=float(sol[3] / G), pitch=float(-sol[2] / G), u_roll=float(u[3]),
        u_pitch=float(u[2]), n_hovers=len(blocks), heading_spread_deg=spread,
        chi2_red=chi2, calibrated=True,
    )  # fmt: skip


def _offset_system(blocks):
    """Rows ``[1 0 cos -sin; 0 1 sin cos]`` per hover, observations and their sigmas."""
    rows, ys, ss = [], [], []
    for a, u, p in blocks:
        c, s = np.cos(p), np.sin(p)
        rows += [[1.0, 0.0, c, -s], [0.0, 1.0, s, c]]
        ys += list(a)
        ss += list(np.maximum(np.nan_to_num(u, nan=1e-3), 1e-4))
    return np.array(rows), np.array(ys), np.array(ss)


def _max_spread_deg(psi: np.ndarray) -> float:
    """Largest circular difference between any two headings [deg]."""
    if len(psi) < 2:
        return 0.0
    d = np.abs(np.angle(np.exp(1j * (psi[:, None] - psi[None, :]))))
    return float(np.degrees(d.max()))


def corrected(df: pd.DataFrame, off: AttitudeOffset) -> pd.DataFrame:
    """Copy of the log with the attitude offset removed from roll and pitch."""
    out = df.copy()
    out["roll"] = out["roll"] - off.roll
    out["pitch"] = out["pitch"] - off.pitch
    return out
