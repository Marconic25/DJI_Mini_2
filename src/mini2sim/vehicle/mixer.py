"""X-quad mixer: (thrust, Mx, My, Mz) <-> per-rotor thrust / speed.

For rotors at hub positions ``(x_i, y_i)`` with thrust ``T_i`` along ``-z_b`` and
spin sign ``s_i`` (+1 = counter-clockwise from above, reaction yaws the body +z)::

    T   =  sum T_i
    Mx  = -sum y_i T_i                      (roll,  right-wing-down positive)
    My  =  sum x_i T_i                      (pitch, nose-up positive)
    Mz  =  sum s_i (kQ/kT) T_i              (yaw,   nose-right positive)

i.e. ``[T, Mx, My, Mz]^T = A [T_1 .. T_4]^T``.  Allocation is ``T_i = A^-1 w``;
the speed command is ``w_i = sqrt(T_i / kT)`` (density scaling is the caller's job:
pass ``kt_eff = kT rho/rho0`` through ``sigma``).

Saturation handling (per-rotor thrust limits ``[T_min, T_max]``), priority
order: (1) yaw moment is scaled down first (down to zero); (2) if the roll/pitch
moments are still infeasible the collective is shifted (minimum change) to make
them feasible, and if that is not enough roll/pitch are scaled; (3) any remaining
violation is clipped.  Thrust is therefore preserved as far as possible and
roll/pitch authority is never sacrificed for yaw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import RotorParams


@dataclass(frozen=True)
class MixerResult:
    """Output of :meth:`Mixer.allocate`."""

    omega_cmd: np.ndarray
    thrusts: np.ndarray
    saturated: bool
    yaw_scale: float
    rp_scale: float


class Mixer:
    """Quad-X mixer built from rotor geometry."""

    def __init__(self, rotor: RotorParams, omega_min: float, omega_max: float):
        pos = rotor.positions
        self.kt = rotor.kt
        self.kq_over_kt = rotor.kq / rotor.kt
        s = np.asarray(rotor.spin_dir, dtype=float)
        self.matrix = np.vstack(
            [np.ones(4), -pos[:, 1], pos[:, 0], s * self.kq_over_kt],
        )
        self.inverse = np.linalg.inv(self.matrix)
        self.omega_min = omega_min
        self.omega_max = omega_max
        # scalar fast-path data
        self._inv = self.inverse.tolist()
        self._c = self.inverse[:, 0].tolist()
        self._wmin2 = omega_min**2
        self._wmax2 = omega_max**2

    def forward(self, thrusts: np.ndarray) -> np.ndarray:
        """Per-rotor thrusts -> ``[T, Mx, My, Mz]``."""
        return self.matrix @ np.asarray(thrusts, dtype=float)

    def thrust_limits(self, sigma: float = 1.0) -> tuple[float, float]:
        k = self.kt * sigma
        return k * self.omega_min**2, k * self.omega_max**2

    def allocate_unsaturated(self, wrench: np.ndarray) -> np.ndarray:
        """Exact inverse ``T_i = A^-1 [T, Mx, My, Mz]`` (no limits)."""
        return self.inverse @ np.asarray(wrench, dtype=float)

    def allocate(self, wrench: np.ndarray, sigma: float = 1.0) -> MixerResult:
        """Wrench ``[T, Mx, My, Mz]`` -> rotor speed commands with saturation handling.

        ``sigma = rho/rho0`` scales the effective ``kT`` (and ``kQ``) with density.
        """
        w = np.asarray(wrench, dtype=float)
        omega, thrusts, saturated, lam, mu = self.allocate_scalar(
            float(w[0]), float(w[1]), float(w[2]), float(w[3]), sigma
        )
        return MixerResult(
            np.array(omega), np.array(thrusts), bool(saturated), float(lam), float(mu)
        )

    def allocate_scalar(
        self, t: float, mx: float, my: float, mz: float, sigma: float = 1.0
    ) -> tuple[list[float], list[float], bool, float, float]:
        """Scalar-arithmetic core of :meth:`allocate` (no NumPy per-call overhead).

        Returns ``(omega_cmd, thrusts, saturated, yaw_scale, rp_scale)`` with plain
        lists; the algorithm is identical to the NumPy formulation (SIM-REQ-039).
        """
        k = self.kt * sigma
        tmin, tmax = k * self._wmin2, k * self._wmax2
        inv = self._inv
        c = self._c
        d = [r[1] * mx + r[2] * my for r in inv]
        e = [r[3] * mz for r in inv]
        mu, lam = 1.0, 1.0
        tol = 1e-12
        base = [ci * t + di for ci, di in zip(c, d, strict=True)]
        full = [b + ei for b, ei in zip(base, e, strict=True)]
        if _feasible(full, tmin, tmax, tol):
            thrusts = full
        else:
            if not _feasible(base, tmin, tmax, tol):
                # roll/pitch infeasible: shift the collective minimally, scale roll/pitch if needed
                mu = self._rp_scale(d, c, tmin, tmax)
                dd = [mu * di for di in d]
                lo = max((tmin - x) / ci for x, ci in zip(dd, c, strict=True))
                hi = min((tmax - x) / ci for x, ci in zip(dd, c, strict=True))
                t_adj = min(max(t, lo), hi) if lo <= hi else 0.5 * (lo + hi)
                base = [ci * t_adj + x for ci, x in zip(c, dd, strict=True)]
            lam = _max_scale(base, e, tmin, tmax) if _feasible(base, tmin, tmax, tol) else 0.0
            thrusts = [min(max(b + lam * ei, tmin), tmax) for b, ei in zip(base, e, strict=True)]
        omega = [math.sqrt(max(x, 0.0) / k) for x in thrusts]
        total = sum(thrusts)
        saturated = mu < 1.0 or lam < 1.0 or abs(total - t) > 1e-8 + 1e-5 * abs(t)
        return omega, thrusts, bool(saturated), float(lam), float(mu)

    @staticmethod
    def _rp_scale(d: list[float], c: list[float], tmin: float, tmax: float) -> float:
        """Largest roll/pitch scale for which a collective shift can make all rotors feasible.

        Need ``max_i (tmin - mu d_i)/c_i <= min_i (tmax - mu d_i)/c_i``; linear in ``mu``
        per pair, solve by bisection on [0, 1] (monotone in mu).
        """

        def ok(mu: float) -> bool:
            lo = max((tmin - mu * di) / ci for di, ci in zip(d, c, strict=True))
            hi = min((tmax - mu * di) / ci for di, ci in zip(d, c, strict=True))
            return lo <= hi + 1e-15

        if ok(1.0):
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if ok(mid):
                lo = mid
            else:
                hi = mid
        return lo


def _feasible(base: list[float], tmin: float, tmax: float, tol: float) -> bool:
    lo, hi = tmin - tol, tmax + tol
    for b in base:
        if b < lo or b > hi:
            return False
    return True


def _max_scale(base: list[float], delta: list[float], tmin: float, tmax: float) -> float:
    """Largest s in [0,1] with tmin <= base + s*delta <= tmax (0 if base infeasible)."""
    s = 1.0
    for b, dl in zip(base, delta, strict=True):
        if dl > 0:
            s = min(s, (tmax - b) / dl)
        elif dl < 0:
            s = min(s, (tmin - b) / dl)
    return min(max(s, 0.0), 1.0)
