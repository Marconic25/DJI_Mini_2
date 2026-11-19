"""Airframe aerodynamics: parasitic quadratic drag + linear rotor drag.

Standard multirotor model (Mahony, Kumar & Corke, "Multirotor Aerial Vehicles",
IEEE Robotics & Automation Magazine, 2012; Bangura & Mahony, "Nonlinear dynamic
modeling for high performance control of a quadrotor", ACRA 2012).

With the air-relative velocity in body axes ``v = v_body - R^T v_wind`` (u, v, w)::

    F_par   = -1/2 rho  (CdA_x |u| u,  CdA_y |v| v,  CdA_z |w| w)
    F_rotor = -k_d (sum_i w_i) (u, v, 0)             (blade flapping / induced drag)
    F       = F_par + F_rotor
    M       = r_cp x F_par + r_hub x F_rotor,        r_hub = (0, 0, -h_rotor)

The rotor drag is linear in air-relative horizontal speed and proportional to
the rotor speed sum; its line of action is the rotor plane, ``h_rotor`` above the
CoM, which yields the well-known nose-up pitching moment in forward flight.
Both forces oppose the relative velocity component by construction.
"""

from __future__ import annotations

import numpy as np

from .params import AeroParams, RotorParams


def airframe_force_moment(
    v_rel_body: np.ndarray,
    rho: float,
    omega: np.ndarray,
    aero: AeroParams,
    rotor: RotorParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Aerodynamic force [N] and moment [N m] in body axes about the CoM.

    Parameters
    ----------
    v_rel_body : velocity of the vehicle relative to the air, body axes [m/s].
    rho : air density [kg/m^3].
    omega : the four rotor speeds [rad/s].
    """
    v = np.asarray(v_rel_body, dtype=float)
    cda = np.asarray(aero.cda)
    f_par = -0.5 * rho * cda * np.abs(v) * v
    k = aero.rotor_drag_k * float(np.sum(omega))
    f_rot = np.array([-k * v[0], -k * v[1], 0.0])
    m = np.cross(np.asarray(aero.cp_offset), f_par) + np.cross(
        np.array([0.0, 0.0, -rotor.rotor_height]), f_rot
    )
    return f_par + f_rot, m
