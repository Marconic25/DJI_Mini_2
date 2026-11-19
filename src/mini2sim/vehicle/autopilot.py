"""Equivalent DJI flight controller (closed-loop model, NOT DJI's firmware).

DJI's firmware is closed, so this module models the *closed-loop behaviour* seen
by the pilot: sticks + flight mode -> velocity commands -> cascaded loops -> motor
speed commands.  Its parameters are expressed as loop natural frequencies / damping
so that system identification can later tune them against flight logs.  In phase 1
the controller receives the **true** simulated state (no estimator/sensor model).

Stick semantics (``docs/CONVENTIONS.md``, all in [-1, 1]): ``rc_pitch`` +1 forward,
``rc_roll`` +1 right, ``rc_throttle`` +1 climb, ``rc_yaw`` +1 yaw right.

Architecture
------------
1. *Stick mapping* (after dead-band): horizontal velocity command in the
   yaw-aligned heading frame, ``v_h = V_max * [pitch, roll]`` (command vector
   norm limited to ``V_max``); vertical speed ``v_d = -throttle * V_climb`` for
   throttle >= 0 and ``-throttle * V_descent`` otherwise (NED down positive);
   yaw-rate command ``r = yaw * r_max``.
2. *Hold logic*: with zero horizontal sticks the command is zero until the ground
   speed drops below ``hold_latch_speed``; the position is then latched and a
   P loop (speed-limited) holds it.  Vertical hold is analogous (altitude latch).
   Heading hold is intrinsic: the heading command ``psi_d`` is the integral of the
   yaw-rate command.
3. *Velocity loops* (horizontal NED, vertical), I-P form with PI structure and
   setpoint weight 0 on P (no closed-loop zero, hence no overshoot)::

       a_cmd = Ki * integral(v_cmd - v) - Kp * v ,   Kp = 2 zeta wn ,  Ki = wn^2

   so that ``v/v_cmd = wn^2 / (s^2 + 2 zeta wn s + wn^2)`` for an ideal inner
   loop.  The horizontal acceleration is limited to the mode ``max_accel_h`` and
   the vertical one to ``accel_v_up/down``; integrators are frozen while limited
   (anti-windup).
4. *Thrust vector*: the specific force required is ``f = a_cmd - g`` (NED, g down),
   thrust vector ``F = m f``.  The tilt of ``F`` from vertical is limited to the
   mode ``max_tilt`` by scaling the horizontal part.  Collective
   ``T = F . (-z_b)`` (projected on the *actual* thrust axis).
5. *Attitude loop* (geometric, Lee et al. 2010): desired DCM ``R_d = [x_b y_b z_b]``
   with ``z_b = -F/|F|``, ``x_c = [cos psi_d, sin psi_d, 0]``, ``y_b = z_b x x_c``
   (normalised), ``x_b = y_b x z_b``.  Error
   ``e_R = 1/2 vee(R_d^T R - R^T R_d)``; body-rate command
   ``omega_c = -diag(K_att) e_R + R^T [0, 0, r_cmd]`` (yaw component clipped to the
   mode yaw-rate limit).
6. *Body-rate PI* (I-P form, setpoint weight 0 on the P term):
   ``domega_d = Ki int(omega_c - omega) - Kp omega`` with ``Kp = 2 zeta wn``,
   ``Ki = wn^2`` (per axis); moment
   ``M = I domega_d + omega x I omega``.
7. *Mixer*: wrench ``[T, Mx, My, Mz]`` -> rotor speed commands (see ``mixer``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from mini2sim.core.quaternion import quat_to_dcm, quat_to_euler, wrap_angle

from .mixer import Mixer
from .params import G0, RHO0, VehicleParams


class Sticks(NamedTuple):
    """Normalised RC stick inputs in [-1, 1] (Mode 2 semantics, CONVENTIONS.md)."""

    rc_pitch: float = 0.0
    rc_roll: float = 0.0
    rc_throttle: float = 0.0
    rc_yaw: float = 0.0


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


class EquivalentAutopilot:
    """Stateful equivalent flight controller; call :meth:`reset` then :meth:`step`."""

    def __init__(self, params: VehicleParams, mixer: Mixer | None = None):
        self.p = params
        self.ap = params.autopilot
        self.mixer = mixer or Mixer(params.rotor, params.motor.omega_min, params.motor.omega_max)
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
