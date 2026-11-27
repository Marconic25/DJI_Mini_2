"""``Mini2Vehicle``: the assembled DJI Mini 2 vehicle model.

Internal states are the four motor speeds ``w`` [rad/s] (rotor numbering in
``docs/CONVENTIONS.md``).  The rigid-body state (13 elements) is owned by the
simulator; this class maps ``(x_rb, w, rho, wind)`` to body-frame force and moment
about the CoM, **excluding gravity** (added by the EOM).

    F = F_rotor(w, rho) + F_aero(v_rel, rho, w),     v_rel = v_body - R^T wind_ned
    M = M_rotor(w, rho) + M_aero(v_rel, rho, w)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mini2sim.core.quaternion import quat_to_dcm

from .aero import airframe_force_moment
from .autopilot import EquivalentAutopilot
from .mixer import Mixer
from .params import G0, RHO0, VehicleParams, load_params
from .rotor import motor_derivative as _motor_derivative
from .rotor import rotor_force_moment, thrust_torque
from .rotor_power import RotorPowerModel


class Mini2Vehicle:
    """Vehicle model: rotors + motors + airframe aerodynamics + mixer + autopilot factory."""

    N_MOTORS = 4

    def __init__(self, params: VehicleParams | str | Path | None = None):
        if not isinstance(params, VehicleParams):
            params = load_params(params)
        self.params = params
        self.mass = params.mass_properties.mass
        self.inertia = params.mass_properties.inertia
        self.rotor_power = RotorPowerModel(params)
        self.mixer = Mixer(params.rotor, params.motor.omega_min, params.motor.omega_max)

    # ------------------------------------------------------------- dynamics
    def forces_moments(
        self,
        x_rb: np.ndarray,
        motor_speeds: np.ndarray,
        rho: float = RHO0,
        wind_ned: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame force [N] and moment [N m] about the CoM (gravity excluded)."""
        v_rel = self._air_relative(x_rb, wind_ned)
        p = self.params
        f_r, m_r = rotor_force_moment(motor_speeds, rho, p.rotor, v_climb=-v_rel[2])
        f_a, m_a = airframe_force_moment(v_rel, rho, motor_speeds, p.aero, p.rotor)
        return f_r + f_a, m_r + m_a

    @staticmethod
    def _air_relative(x_rb: np.ndarray, wind_ned: np.ndarray | None) -> np.ndarray:
        """Air-relative velocity ``v_body - R^T wind`` in body axes."""
        x = np.asarray(x_rb, dtype=float)
        wind = np.zeros(3) if wind_ned is None else np.asarray(wind_ned, dtype=float)
        return x[3:6] - quat_to_dcm(x[6:10]).T @ wind

    def motor_derivative(self, motor_speeds: np.ndarray, motor_cmds: np.ndarray) -> np.ndarray:
        """``dw/dt`` of the four motor speeds for speed commands ``motor_cmds``."""
        return _motor_derivative(motor_speeds, motor_cmds, self.params.motor)

    # ----------------------------------------------------------------- trim
    def hover_trim(self, rho: float = RHO0) -> tuple[np.ndarray, float]:
        """Hover motor speeds and thrust margin.

        ``w_h = sqrt(m g / (4 kT rho/rho0))``;  margin ``= T_max / (m g) - 1`` with
        ``T_max = 4 kT (rho/rho0) w_max^2`` (VEH-REQ-001 requires >= 0.30).
        """
        k = self.params.rotor.kt * rho / RHO0
        w_h = float(np.sqrt(self.mass * G0 / (4.0 * k)))
        margin = 4.0 * k * self.params.motor.omega_max**2 / (self.mass * G0) - 1.0
        return np.full(4, w_h), float(margin)

    def electrical_power(
        self,
        motor_speeds: np.ndarray,
        rho: float = RHO0,
        x_rb: np.ndarray | None = None,
        wind_ned: np.ndarray | None = None,
    ) -> float:
        """Battery power [W] = rotor shaft power / drive efficiency + avionics.

        Shaft power comes from the single rotor model (:mod:`mini2sim.vehicle.rotor_power`)
        at the air-relative velocity of the rigid-body state ``x_rb`` (hover, i.e. no
        relative velocity, when omitted).
        """
        w = np.asarray(motor_speeds, dtype=float)
        v_rel = np.zeros(3)
        if x_rb is not None:
            v_rel = self._air_relative(x_rb, wind_ned)
        v_a, v_p = -float(v_rel[2]), float(np.hypot(v_rel[0], v_rel[1]))
        thrust, _ = thrust_torque(w, rho, self.params.rotor, v_climb=v_a)
        total = sum(
            self.rotor_power.shaft_power(float(t), float(wi), rho, v_a, v_p)
            for t, wi in zip(thrust, w, strict=True)
        )
        return float(self.rotor_power.electrical_power(total))

    def hover_summary(self, rho: float = RHO0) -> dict[str, float]:
        """Momentum-theory sanity numbers at hover (see docs/vehicle_model.md).

        ``v_i = sqrt(T / (2 rho A))`` (per rotor, equal to the total-disk value),
        ``P_ideal = T v_i``, ``FM = P_ideal / P_shaft``.
        """
        w_h, margin = self.hover_trim(rho)
        thrust = self.mass * G0
        area = 4 * self.params.rotor.disk_area
        v_i = float(np.sqrt(thrust / (2 * rho * area)))
        p_ideal = thrust * v_i
        p_shaft = float(np.sum(self.params.rotor.kq * rho / RHO0 * w_h**3))
        p_el = self.electrical_power(w_h, rho)
        b = self.params.battery
        return {
            "omega_hover": float(w_h[0]),
            "rpm_hover": float(w_h[0] * 60 / (2 * np.pi)),
            "thrust_margin": margin,
            "v_induced": v_i,
            "p_ideal": float(p_ideal),
            "p_shaft": p_shaft,
            "figure_of_merit": float(p_ideal / p_shaft),
            "p_electrical": p_el,
            "hover_endurance_min": float(b.energy_wh * b.usable_fraction / p_el * 60.0),
            "spec_avg_power": float(b.energy_wh / (b.max_flight_time_min / 60.0)),
        }

    # ------------------------------------------------------------ autopilot
    def make_autopilot(self) -> EquivalentAutopilot:
        """New equivalent autopilot bound to this vehicle's parameters and mixer."""
        return EquivalentAutopilot(self.params, self.mixer)
