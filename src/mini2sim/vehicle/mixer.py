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
        tmin, tmax = self.thrust_limits(sigma)
        inv = self.inverse
        c = inv[:, 0]  # response to unit collective
        d = inv[:, 1:3] @ w[1:3]  # roll/pitch part
        e = inv[:, 3] * w[3]  # yaw part
        t = w[0]
        mu, lam = 1.0, 1.0

        def feasible(base: np.ndarray, tol: float = 1e-12) -> bool:
            return bool(np.all(base >= tmin - tol) and np.all(base <= tmax + tol))

        def max_scale(base: np.ndarray, delta: np.ndarray) -> float:
            """Largest s in [0,1] with tmin <= base + s*delta <= tmax (0 if base infeasible)."""
            s = 1.0
            for b, dl in zip(base, delta, strict=True):
                if dl > 0:
                    s = min(s, (tmax - b) / dl)
                elif dl < 0:
                    s = min(s, (tmin - b) / dl)
            return float(np.clip(s, 0.0, 1.0))

        base = c * t + d
        if feasible(base + e):
            thrusts = base + e
        else:
            if not feasible(base):
                # roll/pitch infeasible: shift the collective minimally, scale roll/pitch if needed
                mu = self._rp_scale(d, c, tmin, tmax)
                dd = mu * d
                lo = np.max((tmin - dd) / c)
                hi = np.min((tmax - dd) / c)
                t_adj = float(np.clip(t, lo, hi)) if lo <= hi else 0.5 * (lo + hi)
                base = c * t_adj + dd
            lam = max_scale(base, e) if feasible(base) else 0.0
            thrusts = np.clip(base + lam * e, tmin, tmax)
        omega = np.sqrt(np.maximum(thrusts, 0.0) / (self.kt * sigma))
        saturated = mu < 1.0 or lam < 1.0 or not np.isclose(self.forward(thrusts)[0], t)
        return MixerResult(omega, thrusts, bool(saturated), float(lam), float(mu))

    @staticmethod
    def _rp_scale(d: np.ndarray, c: np.ndarray, tmin: float, tmax: float) -> float:
        """Largest roll/pitch scale for which a collective shift can make all rotors feasible.

        Need ``max_i (tmin - mu d_i)/c_i <= min_i (tmax - mu d_i)/c_i``; linear in ``mu``
        per pair, solve by bisection on [0, 1] (monotone in mu).
        """

        def ok(mu: float) -> bool:
            dd = mu * d
            return bool(np.max((tmin - dd) / c) <= np.min((tmax - dd) / c) + 1e-15)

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
