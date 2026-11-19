"""Rotor and motor model.

Per-rotor aerodynamic thrust and reaction torque (quasi-static) and a first-order
motor speed lag.

Equations
---------
Thrust and drag torque of rotor *i* spinning at ``w_i`` [rad/s] in density ``rho``::

    T_i = kT (rho / rho0) w_i^2  -  c_in kT (rho / rho0) w_i v_c / R     (optional)
    Q_i = kQ (rho / rho0) w_i^2

``v_c`` is the axial climb speed of the air relative to the rotor (positive when
the vehicle climbs through the air), ``R`` the rotor radius and ``c_in`` the
``inflow_gain`` (default 0: correction disabled).  The optional term is the
first-order loss of thrust at fixed speed with axial inflow,
``dCT/d(v_c/(w R)) < 0`` (momentum/blade-element theory, e.g. Leishman, *Principles
of Helicopter Aerodynamics*, ch. 3); it is clipped so that ``T_i >= 0``.

Reaction torque on the airframe about body z (down axis)::

    Mz_i = s_i Q_i,   s_i = +1 for a rotor that turns counter-clockwise seen from
                      above (the reaction yaws the body clockwise, i.e. +z)

Motor lag (speed command clipped to ``[w_min, w_max]``)::

    dw/dt = (clip(w_cmd) - w) / tau_m
"""

from __future__ import annotations

import numpy as np

from .params import RHO0, MotorParams, RotorParams


def thrust_torque(
    omega: np.ndarray, rho: float, rotor: RotorParams, v_climb: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Per-rotor thrust [N] and drag torque magnitude [N m] for speeds ``omega`` [rad/s]."""
    omega = np.asarray(omega, dtype=float)
    sigma = rho / RHO0
    thrust = rotor.kt * sigma * omega**2
    if rotor.inflow_gain != 0.0:
        thrust = thrust - rotor.inflow_gain * rotor.kt * sigma * omega * v_climb / (
            rotor.diameter / 2.0
        )
        thrust = np.maximum(thrust, 0.0)
    torque = rotor.kq * sigma * omega**2
    return thrust, torque


def rotor_force_moment(
    omega: np.ndarray, rho: float, rotor: RotorParams, v_climb: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Total rotor force and moment in body FRD axes about the CoM.

    ``F = [0, 0, -sum T_i]`` and, with hub positions ``r_i`` and thrust
    ``-T_i z_b``, ``M = sum r_i x (-T_i z_b) + [0, 0, sum s_i Q_i]``.
    """
    thrust, torque = thrust_torque(omega, rho, rotor, v_climb)
    pos = rotor.positions
    force = np.array([0.0, 0.0, -thrust.sum()])
    moment = np.zeros(3)
    for r, t in zip(pos, thrust, strict=True):
        moment += np.cross(r, np.array([0.0, 0.0, -t]))
    moment[2] += float(np.dot(rotor.spin_dir, torque))
    return force, moment


def clip_command(omega_cmd: np.ndarray, motor: MotorParams) -> np.ndarray:
    """Saturate a speed command to the motor limits."""
    return np.clip(np.asarray(omega_cmd, dtype=float), motor.omega_min, motor.omega_max)


def motor_derivative(omega: np.ndarray, omega_cmd: np.ndarray, motor: MotorParams) -> np.ndarray:
    """First-order motor lag ``dw/dt = (clip(w_cmd) - w) / tau``."""
    return (clip_command(omega_cmd, motor) - np.asarray(omega, dtype=float)) / motor.tau
