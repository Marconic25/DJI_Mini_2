"""Rotating-Earth 6-DoF equations of motion in ECI (NESC check-case harness).

This is deliberately **separate** from :mod:`mini2sim.core.eom` (flat-Earth NED,
used by the vehicle simulator). The state is the inertial-frame formulation::

    x = [ r_eci(3), v_eci(3), q_b2i(4), omega_bi_body(3) ]

* ``r_eci``, ``v_eci``   position / velocity of the CoM w.r.t. the inertial frame [m, m/s]
* ``q_b2i``              scalar-first quaternion, body -> ECI
* ``omega_bi_body``      body angular rate **w.r.t. the inertial frame**, body axes [rad/s]

Equations as implemented::

    r_dot     = v
    v_dot     = g_J2(r) + R_b2i F_aero_body / m                 (gravitation + aero)
    q_dot     = 1/2 q (x) [0, omega_bi]
    omega_dot = I^-1 ( M_aero - omega_bi x I omega_bi )

Gravitation only is applied here (the centrifugal and Coriolis accelerations
appear implicitly through the rotating-Earth outputs, i.e. in the inertial
formulation nothing needs to be added). Earth-relative quantities (ECEF
position, NED velocity, Euler angles w.r.t. NED, geodetic position, "local
gravity" = gravitation - omega_E x (omega_E x r)) are computed in
:func:`outputs` from the ECI state.

Aerodynamics for the NESC bodies (dimensional coefficients, ``qbar = rho V^2/2``,
``V`` = air-relative speed with the atmosphere co-rotating with the Earth, i.e.
``v_air = v_eci - omega_E x r``)::

    F = -qbar S C_D v_air / |v_air|              (drag along the air-relative velocity)
    L = qbar S b (C_lp p b/(2V) + C_lr r b/(2V))
    M = qbar S c  C_mq q c/(2V)
    N = qbar S b (C_np p b/(2V) + C_nr r b/(2V))

with ``(p, q, r)`` the body rate and ``V`` floored at 0.5 ft/s (value
prescribed by the NESC brick aerodynamic DAVE-ML model).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mini2sim.core.quaternion import (
    dcm_to_euler,
    quat_derivative,
    quat_to_dcm,
)
from mini2sim.env.atmosphere import atmosphere
from mini2sim.env.gravity import WGS84_OMEGA, j2_gravitation
from mini2sim.verification.nesc.geodesy import (
    FT,
    dcm_ecef_to_ned,
    dcm_eci_to_ecef,
    earth_rate_vector,
    ecef_to_geodetic,
    geodetic_to_ecef,
)

V_AERO_MIN = 0.5 * FT  # m/s, NESC brick aero model minimum airspeed for rate non-dimensionalisation


@dataclass(frozen=True)
class Body:
    """Mass properties (SI) and aerodynamic data of an NESC body."""

    name: str
    mass: float  # kg
    inertia: np.ndarray  # (3, 3) kg m^2 about the CoM
    s_ref: float = 0.0  # m^2
    b_ref: float = 0.0  # m
    c_ref: float = 0.0  # m
    cd: float = 0.0
    clp: float = 0.0
    clr: float = 0.0
    cmq: float = 0.0
    cnp: float = 0.0
    cnr: float = 0.0


def aero_forces_moments(t: float, x: np.ndarray, body: Body, delta_t: float = 0.0):
    """Aerodynamic force [N] and moment [N m] in body axes, plus air data.

    Returns ``(force_body, moment_body, air)`` with ``air`` a dict of the air
    data used (density, speed of sound, qbar, V, T, p).
    """
    r_i, v_i, q, w = x[0:3], x[3:6], x[6:10], x[10:13]
    omega_e = earth_rate_vector()
    v_air_i = v_i - np.cross(omega_e, r_i)  # atmosphere co-rotates with the Earth
    rot = quat_to_dcm(q)  # body -> ECI
    r_ecef = dcm_eci_to_ecef(t) @ r_i
    _, _, h = ecef_to_geodetic(r_ecef)
    atm = atmosphere(h, delta_T=delta_t)
    v = float(np.linalg.norm(v_air_i))
    qbar = 0.5 * float(atm.rho) * v * v
    air = {
        "density": float(atm.rho),
        "speed_of_sound": float(atm.a),
        "temperature": float(atm.T),
        "pressure": float(atm.p),
        "qbar": qbar,
        "airspeed": v,
        "height": h,
    }
    force = np.zeros(3)
    if body.cd != 0.0 and v > 0.0:
        v_air_b = rot.T @ v_air_i
        force = -qbar * body.s_ref * body.cd * v_air_b / v
    moment = np.zeros(3)
    if any((body.clp, body.clr, body.cmq, body.cnp, body.cnr)):
        vd = max(v, V_AERO_MIN)
        p, qq, r = w
        pb = p * body.b_ref / (2.0 * vd)
        qc = qq * body.c_ref / (2.0 * vd)
        rb = r * body.b_ref / (2.0 * vd)
        moment = np.array(
            [
                qbar * body.s_ref * body.b_ref * (body.clp * pb + body.clr * rb),
                qbar * body.s_ref * body.c_ref * (body.cmq * qc),
                qbar * body.s_ref * body.b_ref * (body.cnp * pb + body.cnr * rb),
            ]
        )
    return force, moment, air


def rotating_earth_derivative(
    t: float, x: np.ndarray, body: Body, delta_t: float = 0.0
) -> np.ndarray:
    """Time derivative of the ECI state ``x`` (see module docstring)."""
    force_b, moment_b, _ = aero_forces_moments(t, x, body, delta_t)
    r_i, v_i, q, w = x[0:3], x[3:6], x[6:10], x[10:13]
    rot = quat_to_dcm(q)
    inertia = body.inertia
    xdot = np.empty(13)
    xdot[0:3] = v_i
    xdot[3:6] = j2_gravitation(r_i) + rot @ force_b / body.mass
    xdot[6:10] = quat_derivative(q, w)
    xdot[10:13] = np.linalg.solve(inertia, moment_b - np.cross(w, inertia @ w))
    return xdot


def initial_state(
    lat_rad: float,
    lon_rad: float,
    h_m: float,
    vel_ned: np.ndarray,
    euler_rpy_ned: np.ndarray,
    omega_body_wrt_ned: np.ndarray,
) -> np.ndarray:
    """Build the ECI state at ``t = 0`` from NESC-style initial conditions.

    * Position: geodetic -> ECEF (= ECI at t = 0).
    * Velocity: ``v_eci = C_ned2ecef v_ned + omega_E x r`` (``v_ned`` Earth-relative).
    * Attitude: Euler 3-2-1 relative to NED -> body -> ECI via NED -> ECEF.
    * Rate: the NESC tables give body rates relative to the local (NED) frame
      (erratum to TM Vol. II p.56); the inertial rate is
      ``omega_bi = omega_b/ned + C_b<-ned omega_ned/eci`` with
      ``omega_ned/eci = omega_E`` (+ transport rate, negligible: the vehicle
      starts at rest relative to the Earth in cases 1-3).
    """
    from mini2sim.core.quaternion import dcm_to_quat, euler_to_dcm

    r = geodetic_to_ecef(lat_rad, lon_rad, h_m)
    c_ned2ecef = dcm_ecef_to_ned(lat_rad, lon_rad).T
    v_eci = c_ned2ecef @ np.asarray(vel_ned, dtype=float) + np.cross(earth_rate_vector(), r)
    c_b2ned = euler_to_dcm(*np.asarray(euler_rpy_ned, dtype=float))
    c_b2eci = c_ned2ecef @ c_b2ned
    q = dcm_to_quat(c_b2eci)
    w_ned_eci_in_ned = dcm_ecef_to_ned(lat_rad, lon_rad) @ earth_rate_vector(WGS84_OMEGA)
    w_bi = np.asarray(omega_body_wrt_ned, dtype=float) + c_b2ned.T @ w_ned_eci_in_ned
    return np.concatenate([r, v_eci, q, w_bi])


def outputs(t: float, x: np.ndarray, body: Body, delta_t: float = 0.0) -> dict[str, float]:
    """NESC-style output record (SI units; angles in rad) from the ECI state at time ``t``."""
    r_i, v_i, q, w = x[0:3], x[3:6], x[6:10], x[10:13]
    c_i2e = dcm_eci_to_ecef(t)
    r_e = c_i2e @ r_i
    lat, lon, h = ecef_to_geodetic(r_e)
    c_e2n = dcm_ecef_to_ned(lat, lon)
    v_e = c_i2e @ (v_i - np.cross(earth_rate_vector(), r_i))
    v_ned = c_e2n @ v_e
    c_b2n = c_e2n @ c_i2e @ quat_to_dcm(q)
    roll, pitch, yaw = dcm_to_euler(c_b2n)
    g_grav = j2_gravitation(r_i)
    force_b, moment_b, air = aero_forces_moments(t, x, body, delta_t)
    return {
        "time": t,
        "ge_pos": r_e,
        "ei_pos": r_i,
        "ei_vel": v_i,
        "fe_vel_ned": v_ned,
        "altitude": h,
        "latitude": lat,
        "longitude": lon,
        "local_gravity": float(np.linalg.norm(g_grav)),
        "euler": np.array([roll, pitch, yaw]),
        "omega_bi": w.copy(),
        "air": air,
        "force_body": force_b,
        "moment_body": moment_b,
    }
