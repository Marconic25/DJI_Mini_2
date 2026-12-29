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

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from mini2sim.core.quaternion import quat_to_euler

from .mixer import Mixer
from .params import G0, RHO0, VehicleParams

_TWO_PI = 2.0 * math.pi


class Sticks(NamedTuple):
    """Normalised RC stick inputs in [-1, 1] (Mode 2 semantics, CONVENTIONS.md)."""

    rc_pitch: float = 0.0
    rc_roll: float = 0.0
    rc_throttle: float = 0.0
    rc_yaw: float = 0.0


def _wrap_pi(a: float) -> float:
    """Wrap to ``(-pi, pi]`` (same expression as ``core.quaternion.wrap_angle``, scalar)."""
    return math.pi - ((math.pi - a) % _TWO_PI)


def _deadband(x: float, db: float) -> float:
    x = float(x)
    x = -1.0 if x < -1.0 else (1.0 if x > 1.0 else x)
    if abs(x) <= db:
        return 0.0
    return math.copysign(1.0, x) * (abs(x) - db) / (1.0 - db)


def _expo(x: float, e: float) -> float:
    """Stick shaping ``(1 - e) x + e x^3`` (odd, monotonic for ``0 <= e <= 1``, 1 at full stick)."""
    if e == 0.0:
        return x
    return (1.0 - e) * x + e * x * x * x


def _interp(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Linear interpolation, constant outside the range (scalar ``np.interp``)."""
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[-1]


def _yaw_of(q0: float, q1: float, q2: float, q3: float) -> float:
    """Yaw of the (normalised) quaternion; gimbal lock delegates to the core routine."""
    n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
    w, x, y, z = q0 / n, q1 / n, q2 / n, q3 / n
    if abs(2.0 * (w * y - z * x)) > 1.0 - 1e-12:
        return float(quat_to_euler(np.array([q0, q1, q2, q3]))[2])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class EquivalentAutopilot:
    """Stateful equivalent flight controller; call :meth:`reset` then :meth:`step`.

    The hot path (:meth:`step`) uses scalar ``float`` arithmetic only: the original
    NumPy formulation spent most of its time in per-call overhead on 3-vectors
    (``np.cross``, ``np.clip``, small allocations).  The algorithm is unchanged
    (SIM-REQ-039 checks equality with the NumPy reference to 1e-12).
    """

    def __init__(self, params: VehicleParams, mixer: Mixer | None = None):
        self.p = params
        self.ap = params.autopilot
        self.mixer = mixer or Mixer(params.rotor, params.motor.omega_min, params.motor.omega_max)
        self.mass = params.mass_properties.mass
        self.inertia = params.mass_properties.inertia
        self._inertia = self.inertia.tolist()
        self._diag: tuple | None = None
        ap = self.ap
        self._kp_h = 2 * ap.vel_h_zeta * ap.vel_h_wn
        self._ki_h = ap.vel_h_wn**2
        self._kp_v = 2 * ap.vel_v_zeta * ap.vel_v_wn
        self._ki_v = ap.vel_v_wn**2
        wn = (ap.rate_wn, ap.rate_wn, ap.rate_yaw_wn)
        zeta = (ap.rate_zeta, ap.rate_zeta, ap.rate_yaw_zeta)
        self._kp_r = tuple(2 * z * w for z, w in zip(zeta, wn, strict=True))
        self._ki_r = tuple(w**2 for w in wn)
        self._err_max = float(np.deg2rad(ap.yaw_error_max_deg))
        # drag-compensating acceleration per unit ground speed (``accel_limit_net``), horizontal,
        # at the hover rotor speed: a_c = (kq |v| + kl) v / m
        w_h = math.sqrt(self.mass * G0 / (4.0 * params.rotor.kt))
        self._kl_h = params.aero.rotor_drag_k * 4.0 * w_h / self.mass
        self._kq_h = 0.5 * RHO0 * 0.5 * (params.aero.cda[0] + params.aero.cda[1]) / self.mass
        self.reset()

    def _calm_drag(self, v0: float, v1: float) -> float:
        """Drag per unit mass and speed [1/s] that the wind correction leaves uncancelled."""
        return self.ap.stick_tilt_gain or self._kq_h * math.hypot(v0, v1) + self._kl_h

    def wind_push(self, d0: float, d1: float, v0: float, v1: float) -> tuple[float, float]:
        """Wind correction [m/s^2] for the measured drag ``d`` at the ground velocity ``v``.

        The drag felt in flight minus the drag the same ground speed would give in calm air is
        what the wind adds; ``wind_overcomp`` scales that part up.
        """
        kc = self._calm_drag(v0, v1)
        e = self.ap.wind_overcomp if self.ap.stick_tilt_gain > 0.0 else 0.0
        ka = self._kq_h * math.hypot(v0, v1) + self._kl_h if e else 0.0
        return d0 - kc * v0 + e * (d0 - ka * v0), d1 - kc * v1 + e * (d1 - ka * v1)

    # ------------------------------------------------------------------ state
    def reset(self, state: np.ndarray | None = None) -> None:
        """Clear integrators and hold latches; optionally initialise heading from ``state``."""
        self._ivh0 = 0.0
        self._ivh1 = 0.0
        self._int_v_d = 0.0
        self._ir0 = 0.0
        self._ir1 = 0.0
        self._ir2 = 0.0
        self._hold_h: tuple[float, float] | None = None
        self._hold_d: float | None = None
        self._psi_d: float | None = None
        self._r_ref = 0.0  # lagged yaw-rate command (``yaw_cmd_tau``)
        self._push = (0.0, 0.0)  # estimated wind push, N and E [m/s^2] (``brake_net_tau``)
        self._prev: tuple[float, ...] | None = None  # last velocity (NED), thrust / mass
        self._seeded = False  # integrators set from outside, command path not yet subtracted
        self._diag = None
        if state is not None:
            q = np.asarray(state, dtype=float)[6:10]
            self._psi_d = float(quat_to_euler(q)[2])

    @property
    def _int_v_h(self) -> np.ndarray:
        """Horizontal velocity-loop integrator (NED) [m]."""
        return np.array([self._ivh0, self._ivh1])

    def set_velocity_integrators(self, int_v_h, int_v_d: float) -> None:
        """Seed the velocity-loop integrators (e.g. warm start for windowed replay).

        Parameters
        ----------
        int_v_h : array_like, shape (2,)
            Horizontal (N, E) velocity-loop integrator state [m].
        int_v_d : float
            Vertical velocity-loop integrator state [m].
        """
        self._ivh0 = float(int_v_h[0])
        self._ivh1 = float(int_v_h[1])
        self._int_v_d = float(int_v_d)
        self._seeded = True

    @property
    def _int_rate(self) -> np.ndarray:
        """Body-rate loop integrators [rad]."""
        return np.array([self._ir0, self._ir1, self._ir2])

    @property
    def diagnostics(self) -> dict[str, object]:
        """Diagnostics of the last :meth:`step` (built lazily; empty before the first step)."""
        if self._diag is None:
            return {}
        vch0, vch1, vcd, tilt, thrust, mom, sat, psi_d = self._diag
        return {
            "v_cmd_ned": np.array([vch0, vch1, vcd]),
            "tilt_cmd": tilt,
            "thrust": thrust,
            "moment": np.array(mom),
            "mixer_saturated": sat,
            "psi_d": psi_d,
        }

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
        px, py, pz, ub, vb, wb, q0, q1, q2, q3, om0, om1, om2 = np.asarray(state, dtype=float)[
            :13
        ].tolist()
        # DCM body -> NED (quat_to_dcm, scalar), v = R v_b
        r00 = 1.0 - 2.0 * (q2 * q2 + q3 * q3)
        r01 = 2.0 * (q1 * q2 - q0 * q3)
        r02 = 2.0 * (q1 * q3 + q0 * q2)
        r10 = 2.0 * (q1 * q2 + q0 * q3)
        r11 = 1.0 - 2.0 * (q1 * q1 + q3 * q3)
        r12 = 2.0 * (q2 * q3 - q0 * q1)
        r20 = 2.0 * (q1 * q3 - q0 * q2)
        r21 = 2.0 * (q2 * q3 + q0 * q1)
        r22 = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
        v0 = r00 * ub + r01 * vb + r02 * wb
        v1 = r10 * ub + r11 * vb + r12 * wb
        v2 = r20 * ub + r21 * vb + r22 * wb
        psi = _yaw_of(q0, q1, q2, q3)
        if self._psi_d is None:
            self._psi_d = psi
        st = sticks if isinstance(sticks, Sticks) else Sticks(*sticks)
        db = ap.stick_deadband
        pitch = _expo(_deadband(st.rc_pitch, db), ap.stick_expo_h)
        roll = _expo(_deadband(st.rc_roll, db), ap.stick_expo_h)
        thr = _expo(_deadband(st.rc_throttle, db), ap.stick_expo_v)
        yaw_st = _expo(_deadband(st.rc_yaw, db), ap.stick_expo_yaw)
        if lim.yaw_curve:
            frac = (0.0, *lim.yaw_curve)
            yaw_st = math.copysign(_interp(abs(float(st.rc_yaw)), ap.yaw_knots, frac), st.rc_yaw)

        # ---- horizontal velocity command (NED) --------------------------------
        sh0, sh1 = pitch, roll
        if lim.stick_curve_h:  # measured curve of the mode, on each stick axis by itself
            knots, frac = ap.stick_knots, (0.0, *lim.stick_curve_h)
            sh0 = math.copysign(_interp(abs(float(st.rc_pitch)), knots, frac), pitch)
            sh1 = math.copysign(_interp(abs(float(st.rc_roll)), knots, frac), roll)
        n = math.sqrt(sh0 * sh0 + sh1 * sh1)
        if n > 1.0:
            sh0 /= n
            sh1 /= n
        if n > 0.0:
            self._hold_h = None
            vc0 = sh0 * lim.max_speed_h
            vc1 = sh1 * lim.max_speed_h
            cpsi, spsi = math.cos(psi), math.sin(psi)
            vch0 = cpsi * vc0 - spsi * vc1
            vch1 = spsi * vc0 + cpsi * vc1
        else:
            if self._hold_h is None and math.hypot(v0, v1) < ap.hold_latch_speed:
                self._hold_h = (px, py)
            if self._hold_h is None:
                vch0 = vch1 = 0.0
            else:
                vch0 = ap.pos_h_gain * (self._hold_h[0] - px)
                vch1 = ap.pos_h_gain * (self._hold_h[1] - py)
                m = math.sqrt(vch0 * vch0 + vch1 * vch1)
                if m > ap.hold_speed_max:
                    s = ap.hold_speed_max / m
                    vch0 *= s
                    vch1 *= s

        # ---- vertical command (NED down positive) -------------------------------
        if thr != 0.0:
            self._hold_d = None
            vcd = -thr * (lim.max_climb if thr > 0 else lim.max_descent)
        else:
            if self._hold_d is None and abs(v2) < ap.hold_latch_speed:
                self._hold_d = pz
            if self._hold_d is None:
                vcd = 0.0
            else:
                vcd = ap.pos_v_gain * (self._hold_d - pz)
                hs = ap.hold_speed_max
                vcd = -hs if vcd < -hs else (hs if vcd > hs else vcd)

        if ap.max_height > 0.0 and vcd < 0.0:  # soft height limit: slow the climb near the top
            vcd = max(vcd, -max(ap.height_limit_gain * (ap.max_height + pz), 0.0))

        # ---- wind push = thrust acceleration - measured acceleration - calm-air drag --------
        net = ap.brake_net_tau > 0.0
        if net and self._prev is not None:
            g = min(dt / ap.brake_net_tau, 1.0)
            (o0, o1, o2, ft), (b0, b1) = self._prev, self._push
            if ap.stick_tilt_gain > 0.0 and r22 > 0.1:  # what tilt and accelerometer tell
                ft = (G0 - (v2 - o2) / dt) / r22
            p0, p1 = self.wind_push(-ft * r02 - (v0 - o0) / dt, -ft * r12 - (v1 - o1) / dt, v0, v1)
            self._push = (b0 + (p0 - b0) * g, b1 + (p1 - b1) * g)

        # ---- velocity loops (I-P) ------------------------------------------------
        ki_h, kp_h = self._ki_h, self._kp_h
        b = ap.vel_h_cmd_weight if n > 0.0 else 0.0  # direct path of the stick command only
        if self._seeded:
            self._ivh0 -= kp_h * b * vch0 / ki_h
            self._ivh1 -= kp_h * b * vch1 / ki_h
            self._seeded = False
        ih0 = self._ivh0 + (vch0 - v0) * dt
        ih1 = self._ivh1 + (vch1 - v1) * dt
        ah0 = ki_h * ih0 + kp_h * (b * vch0 - v0)
        ah1 = ki_h * ih1 + kp_h * (b * vch1 - v1)
        limited_h = False
        braking = ap.brake_gain_h > 0.0 and n == 0.0 and self._hold_h is None
        if braking:  # stick release: brake law; the integrators track it (bumpless hand-over)
            ah0 = -ap.brake_gain_h * v0
            ah1 = -ap.brake_gain_h * v1
            m = math.sqrt(ah0 * ah0 + ah1 * ah1)
            lim_b = lim.max_decel_h if lim.max_decel_h > 0.0 else lim.max_accel_h
            if m > lim_b:
                ah0 *= lim_b / m
                ah1 *= lim_b / m
            if net:  # the drag already brakes: command only the rest, and balance the wind
                kc = self._calm_drag(v0, v1)
                ah0 += kc * v0 + self._push[0]
                ah1 += kc * v1 + self._push[1]
            ih0 = (ah0 + kp_h * v0) / ki_h
            ih1 = (ah1 + kp_h * v1) / ki_h
        tilt_law = ap.stick_tilt_gain > 0.0 and n > 0.0
        if tilt_law:  # push fixed to the nose, plus the wind correction; the drag sets the speed
            ah0 = ap.stick_tilt_gain * vch0 + self._push[0]
            ah1 = ap.stick_tilt_gain * vch1 + self._push[1]
        c0 = c1 = 0.0
        if ap.accel_limit_net and not braking and not tilt_law:  # balances the drag
            kc = self._kq_h * math.hypot(v0, v1) + self._kl_h
            c0, c1 = kc * v0 + self._push[0], kc * v1 + self._push[1]
        ah0 -= c0
        ah1 -= c1
        m = math.sqrt(ah0 * ah0 + ah1 * ah1)
        if not braking and not tilt_law and m > lim.max_accel_h:
            s = lim.max_accel_h / m
            ah0 *= s
            ah1 *= s
            limited_h = True
        ah0 += c0
        ah1 += c1

        iv_new = self._int_v_d + (vcd - v2) * dt
        a_d = self._ki_v * iv_new - self._kp_v * v2
        lo, hi = -ap.accel_v_up, ap.accel_v_down
        a_d_c = lo if a_d < lo else (hi if a_d > hi else a_d)
        limited_v = a_d_c != a_d
        a_d = a_d_c

        # tilt limit on the thrust vector
        a_up = G0 - a_d  # required specific force along local up, > 0
        if tilt_law or (braking and ap.stick_tilt_gain > 0.0):
            # the command is a tilt, atan(a / g), whatever thrust the vertical loop asks for
            ah0 *= a_up / G0
            ah1 *= a_up / G0
        if tilt_law and lim.side_tilt_deg > 0.0:
            side = ah1 * cpsi - ah0 * spsi
            top = a_up * math.tan(math.radians(lim.side_tilt_deg))
            over = side - min(max(side, -top), top)
            ah0 += over * spsi
            ah1 -= over * cpsi
        max_h = a_up * math.tan(lim.max_tilt)
        m = math.sqrt(ah0 * ah0 + ah1 * ah1)
        if m > max_h:
            s = max_h / m
            ah0 *= s
            ah1 *= s
            limited_h = True

        push = lim.push_tilt_deg > 0.0 and not braking and not tilt_law
        vc = math.hypot(vch0, vch1)
        if push and vc > 1e-6:  # less tilt to push forward than to brake or turn
            d0, d1 = vch0 / vc, vch1 / vc
            over = ah0 * d0 + ah1 * d1 - a_up * math.tan(lim.push_tilt(-vcd / lim.max_climb))
            if over > 0.0:
                ah0 -= over * d0
                ah1 -= over * d1
                limited_h = True

        if tilt_law:  # the integrators track the command (bumpless hand-over)
            self._ivh0 = (ah0 + kp_h * v0) / ki_h
            self._ivh1 = (ah1 + kp_h * v1) / ki_h
        elif not limited_h:
            self._ivh0 = ih0
            self._ivh1 = ih1
        elif push:  # freeze only what asks for more of the same, or a turn keeps the old direction
            e0, e1, m2 = vch0 - v0, vch1 - v1, ah0 * ah0 + ah1 * ah1
            more = max(e0 * ah0 + e1 * ah1, 0.0) / m2 if m2 > 0.0 else 0.0
            self._ivh0 += (e0 - more * ah0) * dt
            self._ivh1 += (e1 - more * ah1) * dt
        if not limited_v:
            self._int_v_d = iv_new

        # ---- thrust vector, collective --------------------------------------------
        mass = self.mass
        f0, f1, f2 = mass * ah0, mass * ah1, mass * (a_d - G0)
        f_norm = math.sqrt(f0 * f0 + f1 * f1 + f2 * f2)
        thrust = -(f0 * r02 + f1 * r12 + f2 * r22)  # f . (-z_b)
        if thrust < 0.0:
            thrust = 0.0
        self._prev = (v0, v1, v2, thrust / mass)

        # ---- attitude loop ----------------------------------------------------------
        r_cmd = yaw_st * lim.max_yaw_rate
        ym = lim.max_yaw_rate
        if ap.yaw_cmd_tau > 0.0:  # coasting: the reference slows down like the aircraft
            self._r_ref += (r_cmd - self._r_ref) * min(dt / ap.yaw_cmd_tau, 1.0)
            r_cmd = self._r_ref
            ym *= 1.2  # room to stay on the reference at full stick
        psi_d = _wrap_pi(self._psi_d + r_cmd * dt)
        err = _wrap_pi(psi_d - psi)
        em = self._err_max
        err = -em if err < -em else (em if err > em else err)
        psi_d = _wrap_pi(psi + err)
        self._psi_d = psi_d

        zb0, zb1, zb2 = -f0 / f_norm, -f1 / f_norm, -f2 / f_norm
        xc0, xc1 = math.cos(psi_d), math.sin(psi_d)
        # y_b = z_b x x_c (x_c has zero z component), normalised; x_b = y_b x z_b
        yb0, yb1, yb2 = -zb2 * xc1, zb2 * xc0, zb0 * xc1 - zb1 * xc0
        yn = math.sqrt(yb0 * yb0 + yb1 * yb1 + yb2 * yb2)
        yb0 /= yn
        yb1 /= yn
        yb2 /= yn
        xb0 = yb1 * zb2 - yb2 * zb1
        xb1 = yb2 * zb0 - yb0 * zb2
        xb2 = yb0 * zb1 - yb1 * zb0
        # e_R = 1/2 vee(Rd^T R - R^T Rd);  M_ij = (column i of Rd) . (column j of R)
        m21 = zb0 * r01 + zb1 * r11 + zb2 * r21
        m12 = yb0 * r02 + yb1 * r12 + yb2 * r22
        m02 = xb0 * r02 + xb1 * r12 + xb2 * r22
        m20 = zb0 * r00 + zb1 * r10 + zb2 * r20
        m10 = yb0 * r00 + yb1 * r10 + yb2 * r20
        m01 = xb0 * r01 + xb1 * r11 + xb2 * r21
        e0 = 0.5 * (m21 - m12)
        e1 = 0.5 * (m02 - m20)
        e2 = 0.5 * (m10 - m01)
        k_att, k_yaw = ap.att_bw, ap.att_yaw_bw
        oc0 = -k_att * e0 + r_cmd * r20
        oc1 = -k_att * e1 + r_cmd * r21
        oc2 = -k_yaw * e2 + r_cmd * r22
        # the yaw-rate command (feed-forward + heading error) never exceeds the mode limit
        oc2 = -ym if oc2 < -ym else (ym if oc2 > ym else oc2)

        # ---- body-rate PI -------------------------------------------------------------
        kp, ki = self._kp_r, self._ki_r
        n0 = self._ir0 + (oc0 - om0) * dt
        n1 = self._ir1 + (oc1 - om1) * dt
        n2 = self._ir2 + (oc2 - om2) * dt
        # I-P form (setpoint weight 0): no overshoot
        al0 = ki[0] * n0 - kp[0] * om0
        al1 = ki[1] * n1 - kp[1] * om1
        al2 = ki[2] * n2 - kp[2] * om2
        i00, i01, i02 = self._inertia[0]
        i10, i11, i12 = self._inertia[1]
        i20, i21, i22 = self._inertia[2]
        h0 = i00 * om0 + i01 * om1 + i02 * om2
        h1 = i10 * om0 + i11 * om1 + i12 * om2
        h2 = i20 * om0 + i21 * om1 + i22 * om2
        mx = i00 * al0 + i01 * al1 + i02 * al2 + (om1 * h2 - om2 * h1)
        my = i10 * al0 + i11 * al1 + i12 * al2 + (om2 * h0 - om0 * h2)
        mz = i20 * al0 + i21 * al1 + i22 * al2 + (om0 * h1 - om1 * h0)

        # ---- mixer ------------------------------------------------------------------------
        omega, _thrusts, saturated, _lam, _mu = self.mixer.allocate_scalar(
            thrust, mx, my, mz, rho / RHO0
        )
        if not saturated:
            self._ir0, self._ir1, self._ir2 = n0, n1, n2
        self._diag = (
            vch0,
            vch1,
            vcd,
            math.acos(min(1.0, max(-1.0, zb2))),
            thrust,
            (mx, my, mz),
            saturated,
            psi_d,
        )
        return np.array(omega)
