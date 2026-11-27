"""Fused (fast) plant derivative: rotors + airframe + 6-DoF EOM + motors + battery.

The reference path of the simulator composes ``Mini2Vehicle.forces_moments`` with
:func:`mini2sim.core.eom.rigid_body_derivative`, which spends most of its time in
NumPy overhead on 3-vectors (about 180 us per evaluation).  :class:`FusedPlant` evaluates
exactly the same equations with scalar arithmetic and constants hoisted out of the
loop (about 15 us); the equivalence is a unit test (``tests/sim/test_plant.py``) and the
reference path stays available in :class:`mini2sim.sim.Simulator` (``fused=False``).

Extended state ``s`` (length 19)::

    s[0:13]   rigid body (pos_ned, vel_body, quat, omega_body)   docs/CONVENTIONS.md
    s[13:17]  motor speeds [rad/s]
    s[17]     battery state of charge [-]
    s[18]     cumulative electrical energy drawn from the pack, E_el = integral P_el dt [J]

Equations (all in :mod:`mini2sim.vehicle` and :mod:`mini2sim.core.eom`; restated here)::

    v_rel   = v_body - R^T wind                         air-relative velocity, body axes
    T_i     = kT (rho/rho0) (w_i^2 - c_in w_i v_c / R_rot),  v_c = -v_rel,z  (>= 0)
    F       = [0,0,-sum T_i] - 1/2 rho CdA |v_rel| v_rel - k_d (sum w_i) [u_rel, v_rel, 0]
    M       = sum r_i x (-T_i z_b) + [0,0,sum s_i kQ (rho/rho0) w_i^2]
              + r_cp x F_par + [0,0,-h] x F_rotor-drag
    x_dot   = rigid_body_derivative(x, F, M)                              (gravity added there)
    w_dot   = (clip(w_cmd) - w) / tau_m
    P_el    = sum_i P_shaft,i(T_i, w_i, V_a, V_p) / eta + P_avionics   (vehicle.rotor_power)
    soc_dot = -I(soc, P_el) / (3600 Q),   E_el_dot = P_el      (see :mod:`mini2sim.sim.battery`)
"""

from __future__ import annotations

import math

import numpy as np

from mini2sim.core.eom import GRAVITY_NED
from mini2sim.vehicle.model import Mini2Vehicle
from mini2sim.vehicle.params import RHO0
from mini2sim.vehicle.rotor_power import RotorPowerModel

from .battery import BatteryModel

N_STATE = 19
SOC = 17
ENERGY = 18


class FusedPlant:
    """Scalar-arithmetic evaluation of the plant derivative (see module docstring)."""

    def __init__(self, vehicle: Mini2Vehicle, battery: BatteryModel):
        p = vehicle.params
        self.vehicle = vehicle
        self.battery = battery
        self.mass = vehicle.mass
        self.inertia = np.asarray(vehicle.inertia, dtype=float)
        self.inv_inertia = np.linalg.inv(self.inertia)
        self.gravity = GRAVITY_NED.copy()
        self._kt, self._kq = p.rotor.kt, p.rotor.kq
        self._gin = p.rotor.inflow_gain
        self._rrot = p.rotor.diameter / 2.0
        pos = p.rotor.positions
        self._rx = pos[:, 0].tolist()
        self._ry = pos[:, 1].tolist()
        self._spin = [float(s) for s in p.rotor.spin_dir]
        self._cda = tuple(float(c) for c in p.aero.cda)
        self._kd = p.aero.rotor_drag_k
        self._h = p.rotor.rotor_height
        self._cp = tuple(float(c) for c in p.aero.cp_offset)
        self._cp_zero = all(c == 0.0 for c in self._cp)
        self._tau = p.motor.tau
        self._wmin, self._wmax = p.motor.omega_min, p.motor.omega_max
        self._eta = p.battery.drive_efficiency
        self._pav = p.battery.avionics_power
        self.rotor_power = RotorPowerModel(p, vehicle.mass)
        self._shaft = self.rotor_power.shaft_power

    # ------------------------------------------------------------------ helpers
    def clip_command(self, cmd: np.ndarray) -> np.ndarray:
        """Saturate motor speed commands to ``[omega_min, omega_max]``."""
        return np.clip(cmd, self._wmin, self._wmax)

    def total_thrust(self, w: np.ndarray, rho: float) -> float:
        """Sum of rotor thrusts at zero inflow [N] (used by the ground model)."""
        return float(self._kt * rho / RHO0 * np.sum(np.square(w)))

    def electrical_power(self, s: np.ndarray, wind_ned: np.ndarray, rho: float) -> float:
        """Battery power [W] at state ``s`` (rigid body + motors), single rotor model."""
        return self.vehicle.electrical_power(s[13:17], rho, s[:13], wind_ned)

    # ------------------------------------------------------------------ derivative
    def derivative(
        self, s: np.ndarray, cmd: np.ndarray, wind_ned: np.ndarray, rho: float
    ) -> np.ndarray:
        """Time derivative of the extended state; ``cmd`` must already be clipped."""
        (_, _, _, u, v, w, qw, qx, qy, qz, p, q, r, w1, w2, w3, w4, soc, _) = s.tolist()
        gn, ge, gd = self.gravity.tolist()
        wn, we, wd = wind_ned.tolist() if isinstance(wind_ned, np.ndarray) else wind_ned

        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qw * qz)
        r02 = 2.0 * (qx * qz + qw * qy)
        r10 = 2.0 * (qx * qy + qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qw * qx)
        r20 = 2.0 * (qx * qz - qw * qy)
        r21 = 2.0 * (qy * qz + qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

        # air-relative velocity, body axes
        ua = u - (r00 * wn + r10 * we + r20 * wd)
        va = v - (r01 * wn + r11 * we + r21 * wd)
        wa = w - (r02 * wn + r12 * we + r22 * wd)

        # rotors
        sigma = rho / RHO0
        kts = self._kt * sigma
        kqs = self._kq * sigma
        ws = (w1, w2, w3, w4)
        if self._gin != 0.0:
            vc = -wa
            f = self._gin * vc / self._rrot
            thr = [max(kts * (wi * wi - wi * f), 0.0) for wi in ws]
        else:
            thr = [kts * wi * wi for wi in ws]
        sum_t = thr[0] + thr[1] + thr[2] + thr[3]
        mx = my = 0.0
        mz = 0.0
        for i in range(4):
            mx -= self._ry[i] * thr[i]
            my += self._rx[i] * thr[i]
            mz += self._spin[i] * kqs * ws[i] * ws[i]
        fz_rot = -sum_t

        # airframe
        half_rho = 0.5 * rho
        cx, cy, cz = self._cda
        fpx = -half_rho * cx * abs(ua) * ua
        fpy = -half_rho * cy * abs(va) * va
        fpz = -half_rho * cz * abs(wa) * wa
        kk = self._kd * (w1 + w2 + w3 + w4)
        frx = -kk * ua
        fry = -kk * va
        fx = fpx + frx
        fy = fpy + fry
        fz = fz_rot + fpz
        # rotor-plane drag moment: [0,0,-h] x [frx, fry, 0] = [h fry, -h frx, 0]
        mx += self._h * fry
        my -= self._h * frx
        if not self._cp_zero:
            ax, ay, az = self._cp
            mx += ay * fpz - az * fpy
            my += az * fpx - ax * fpz
            mz += ax * fpy - ay * fpx

        m = self.mass
        out = [0.0] * N_STATE
        out[0] = r00 * u + r01 * v + r02 * w
        out[1] = r10 * u + r11 * v + r12 * w
        out[2] = r20 * u + r21 * v + r22 * w
        out[3] = fx / m + (r00 * gn + r10 * ge + r20 * gd) - (q * w - r * v)
        out[4] = fy / m + (r01 * gn + r11 * ge + r21 * gd) - (r * u - p * w)
        out[5] = fz / m + (r02 * gn + r12 * ge + r22 * gd) - (p * v - q * u)
        out[6] = 0.5 * (-qx * p - qy * q - qz * r)
        out[7] = 0.5 * (qw * p + qy * r - qz * q)
        out[8] = 0.5 * (qw * q - qx * r + qz * p)
        out[9] = 0.5 * (qw * r + qx * q - qy * p)
        # omega_dot = I^-1 (M - omega x I omega)
        ii = self.inertia
        h0 = ii[0, 0] * p + ii[0, 1] * q + ii[0, 2] * r
        h1 = ii[1, 0] * p + ii[1, 1] * q + ii[1, 2] * r
        h2 = ii[2, 0] * p + ii[2, 1] * q + ii[2, 2] * r
        b0 = mx - (q * h2 - r * h1)
        b1 = my - (r * h0 - p * h2)
        b2 = mz - (p * h1 - q * h0)
        iv = self.inv_inertia
        out[10] = iv[0, 0] * b0 + iv[0, 1] * b1 + iv[0, 2] * b2
        out[11] = iv[1, 0] * b0 + iv[1, 1] * b1 + iv[1, 2] * b2
        out[12] = iv[2, 0] * b0 + iv[2, 1] * b1 + iv[2, 2] * b2
        # motors
        inv_tau = 1.0 / self._tau
        c1, c2, c3, c4 = cmd.tolist() if isinstance(cmd, np.ndarray) else cmd
        out[13] = (c1 - w1) * inv_tau
        out[14] = (c2 - w2) * inv_tau
        out[15] = (c3 - w3) * inv_tau
        out[16] = (c4 - w4) * inv_tau
        # battery: shaft power of the shared rotor model (induced, axial work, profile)
        shaft, v_p, v_a = self._shaft, math.hypot(ua, va), -wa
        p_el = (
            shaft(thr[0], w1, rho, v_a, v_p)
            + shaft(thr[1], w2, rho, v_a, v_p)
            + shaft(thr[2], w3, rho, v_a, v_p)
            + shaft(thr[3], w4, rho, v_a, v_p)
        ) / self._eta + self._pav
        out[SOC] = self.battery.soc_rate_scalar(soc, p_el)
        out[ENERGY] = p_el
        return np.array(out)

    # ------------------------------------------------------------------ reference
    def derivative_reference(
        self, s: np.ndarray, cmd: np.ndarray, wind_ned: np.ndarray, rho: float
    ) -> np.ndarray:
        """Same derivative composed from the vehicle model and the core EOM (slow, trusted)."""
        from mini2sim.core.eom import rigid_body_derivative

        veh = self.vehicle
        f, mom = veh.forces_moments(s[:13], s[13:17], rho, wind_ned)
        out = np.empty(N_STATE)
        out[:13] = rigid_body_derivative(s[:13], f, mom, veh.mass, veh.inertia, self.gravity)
        out[13:17] = veh.motor_derivative(s[13:17], cmd)
        p_el = veh.electrical_power(s[13:17], rho, s[:13], wind_ned)
        out[SOC] = self.battery.soc_rate_scalar(float(s[SOC]), p_el)
        out[ENERGY] = p_el
        return out
