"""Frozen NumPy reference of the equivalent autopilot and the mixer (pre scalar rewrite).

Kept only so that ``test_scalar_equivalence`` can check the scalar hot paths in
``mini2sim.vehicle.autopilot`` / ``mixer`` against the original NumPy formulation (SIM-REQ-039).
Do not "optimise" this file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mini2sim.core.quaternion import quat_to_dcm, quat_to_euler, wrap_angle
from mini2sim.vehicle.autopilot import Sticks
from mini2sim.vehicle.params import G0, RHO0, RotorParams, VehicleParams


@dataclass(frozen=True)
class RefMixerResult:
    """Output of :meth:`Mixer.allocate`."""

    omega_cmd: np.ndarray
    thrusts: np.ndarray
    saturated: bool
    yaw_scale: float
    rp_scale: float


class RefMixer:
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

    def allocate(self, wrench: np.ndarray, sigma: float = 1.0) -> RefMixerResult:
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
        return RefMixerResult(omega, thrusts, bool(saturated), float(lam), float(mu))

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


def _wrap_pi(a: float) -> float:
    return float(wrap_angle(a))


def _vee(m: np.ndarray) -> np.ndarray:
    """Inverse of the hat map for a skew-symmetric 3x3 matrix."""
    return np.array([m[2, 1], m[0, 2], m[1, 0]])


def _deadband(x: float, db: float) -> float:
    x = float(np.clip(x, -1.0, 1.0))
    if abs(x) <= db:
        return 0.0
    return float(np.sign(x) * (abs(x) - db) / (1.0 - db))


class RefAutopilot:
    """Stateful equivalent flight controller; call :meth:`reset` then :meth:`step`."""

    def __init__(self, params: VehicleParams, mixer: RefMixer | None = None):
        self.p = params
        self.ap = params.autopilot
        self.mixer = mixer or RefMixer(params.rotor, params.motor.omega_min, params.motor.omega_max)
        self.mass = params.mass_properties.mass
        self.inertia = params.mass_properties.inertia
        self.diagnostics: dict[str, object] = {}
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, state: np.ndarray | None = None) -> None:
        """Clear integrators and hold latches; optionally initialise heading from ``state``."""
        self._int_v_h = np.zeros(2)
        self._int_v_d = 0.0
        self._int_rate = np.zeros(3)
        self._hold_h: np.ndarray | None = None
        self._hold_d: float | None = None
        self._psi_d: float | None = None
        if state is not None:
            q = np.asarray(state, dtype=float)[6:10]
            self._psi_d = quat_to_euler(q)[2]

    # ------------------------------------------------------------------- step
    def step(
        self,
        dt: float,
        state: np.ndarray,
        sticks: Sticks | Sequence[float],
        mode: str,
        rho: float = RHO0,
    ) -> np.ndarray:
        """Advance the controller by ``dt`` and return the four motor speed commands [rad/s].

        Parameters
        ----------
        state : 13-element rigid-body state (true state; no estimator in phase 1).
        sticks : :class:`Sticks` or ``(rc_pitch, rc_roll, rc_throttle, rc_yaw)``.
        mode : ``"C"``, ``"N"`` or ``"S"``.
        rho : air density used for the mixer (default ISA sea level).
        """
        ap, lim = self.ap, self.ap.modes[mode]
        x = np.asarray(state, dtype=float)
        pos, v_b, q, om = x[0:3], x[3:6], x[6:10], x[10:13]
        rot = quat_to_dcm(q)
        v = rot @ v_b
        psi = quat_to_euler(q)[2]
        if self._psi_d is None:
            self._psi_d = psi
        st = Sticks(*sticks)
        pitch, roll, thr, yaw_st = (
            _deadband(s, ap.stick_deadband)
            for s in (st.rc_pitch, st.rc_roll, st.rc_throttle, st.rc_yaw)
        )

        # ---- horizontal velocity command (NED) --------------------------------
        stick_h = np.array([pitch, roll])
        n = float(np.linalg.norm(stick_h))
        if n > 1.0:
            stick_h /= n
        speed_h = float(np.hypot(v[0], v[1]))
        if n > 0.0:
            self._hold_h = None
            vc_body = stick_h * lim.max_speed_h
            cpsi, spsi = np.cos(psi), np.sin(psi)
            v_cmd_h = np.array(
                [cpsi * vc_body[0] - spsi * vc_body[1], spsi * vc_body[0] + cpsi * vc_body[1]]
            )
        else:
            if self._hold_h is None and speed_h < ap.hold_latch_speed:
                self._hold_h = pos[:2].copy()
            if self._hold_h is None:
                v_cmd_h = np.zeros(2)
            else:
                v_cmd_h = ap.pos_h_gain * (self._hold_h - pos[:2])
                m = float(np.linalg.norm(v_cmd_h))
                if m > ap.hold_speed_max:
                    v_cmd_h *= ap.hold_speed_max / m

        # ---- vertical command (NED down positive) -------------------------------
        if thr != 0.0:
            self._hold_d = None
            v_cmd_d = -thr * (lim.max_climb if thr > 0 else lim.max_descent)
        else:
            if self._hold_d is None and abs(v[2]) < ap.hold_latch_speed:
                self._hold_d = float(pos[2])
            if self._hold_d is None:
                v_cmd_d = 0.0
            else:
                v_cmd_d = float(
                    np.clip(
                        ap.pos_v_gain * (self._hold_d - pos[2]),
                        -ap.hold_speed_max,
                        ap.hold_speed_max,
                    )
                )

        # ---- velocity loops (I-P) ------------------------------------------------
        kp_h, ki_h = 2 * ap.vel_h_zeta * ap.vel_h_wn, ap.vel_h_wn**2
        kp_v, ki_v = 2 * ap.vel_v_zeta * ap.vel_v_wn, ap.vel_v_wn**2

        int_h_new = self._int_v_h + (v_cmd_h - v[:2]) * dt
        a_h = ki_h * int_h_new - kp_h * v[:2]
        limited_h = False
        m = float(np.linalg.norm(a_h))
        if m > lim.max_accel_h:
            a_h *= lim.max_accel_h / m
            limited_h = True

        int_v_new = self._int_v_d + (v_cmd_d - v[2]) * dt
        a_d = ki_v * int_v_new - kp_v * v[2]
        a_d_c = float(np.clip(a_d, -ap.accel_v_up, ap.accel_v_down))
        limited_v = a_d_c != a_d
        a_d = a_d_c

        # tilt limit on the thrust vector
        a_up = G0 - a_d  # required specific force along local up, > 0
        max_h = a_up * np.tan(lim.max_tilt)
        m = float(np.linalg.norm(a_h))
        if m > max_h:
            a_h *= max_h / m
            limited_h = True

        if not limited_h:
            self._int_v_h = int_h_new
        if not limited_v:
            self._int_v_d = int_v_new

        # ---- thrust vector, collective --------------------------------------------
        f_ned = self.mass * np.array([a_h[0], a_h[1], a_d - G0])
        f_norm = float(np.linalg.norm(f_ned))
        thrust = max(float(f_ned @ (-rot[:, 2])), 0.0)

        # ---- attitude loop ----------------------------------------------------------
        r_cmd = yaw_st * lim.max_yaw_rate
        self._psi_d = _wrap_pi(self._psi_d + r_cmd * dt)
        err = _wrap_pi(self._psi_d - psi)
        err_max = np.deg2rad(ap.yaw_error_max_deg)
        err = float(np.clip(err, -err_max, err_max))
        self._psi_d = _wrap_pi(psi + err)

        z_b = -f_ned / f_norm
        x_c = np.array([np.cos(self._psi_d), np.sin(self._psi_d), 0.0])
        y_b = np.cross(z_b, x_c)
        y_b /= np.linalg.norm(y_b)
        x_b = np.cross(y_b, z_b)
        r_des = np.column_stack([x_b, y_b, z_b])
        e_r = 0.5 * _vee(r_des.T @ rot - rot.T @ r_des)
        k_att = np.array([ap.att_bw, ap.att_bw, ap.att_yaw_bw])
        omega_cmd = -k_att * e_r + rot.T @ np.array([0.0, 0.0, r_cmd])
        # the yaw-rate command (feed-forward + heading error) never exceeds the mode limit
        omega_cmd[2] = float(np.clip(omega_cmd[2], -lim.max_yaw_rate, lim.max_yaw_rate))

        # ---- body-rate PI -------------------------------------------------------------
        wn = np.array([ap.rate_wn, ap.rate_wn, ap.rate_yaw_wn])
        zeta = np.array([ap.rate_zeta, ap.rate_zeta, ap.rate_yaw_zeta])
        kp_r, ki_r = 2 * zeta * wn, wn**2
        rate_err = omega_cmd - om
        int_new = self._int_rate + rate_err * dt
        alpha_des = ki_r * int_new - kp_r * om  # I-P form (setpoint weight 0): no overshoot
        moment = self.inertia @ alpha_des + np.cross(om, self.inertia @ om)

        # ---- mixer ------------------------------------------------------------------------
        res = self.mixer.allocate(np.array([thrust, *moment]), sigma=rho / RHO0)
        if not res.saturated:
            self._int_rate = int_new
        self.diagnostics = {
            "v_cmd_ned": np.array([v_cmd_h[0], v_cmd_h[1], v_cmd_d]),
            "tilt_cmd": float(np.arccos(np.clip(z_b[2], -1, 1))),
            "thrust": thrust,
            "moment": moment,
            "mixer_saturated": res.saturated,
            "psi_d": self._psi_d,
        }
        return res.omega_cmd
