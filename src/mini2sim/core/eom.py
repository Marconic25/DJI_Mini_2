"""Flat-Earth rigid-body equations of motion (NED world, FRD body).

State (see :mod:`mini2sim.core.state`)::

    x = [ pos_ned(3), vel_body(3), quat(4), omega_body(3) ]

Equations as implemented, for a body of constant mass ``m`` and inertia
tensor ``I`` about the centre of mass, with ``F`` / ``M`` the non-gravitational
force / moment in body axes and ``g_ned`` the gravity vector in NED::

    pos_dot   = R(q) v                                  (kinematics)
    v_dot     = F/m + R(q)^T g_ned - omega x v          (Newton, body axes)
    q_dot     = 1/2 q (x) [0, omega]                    (attitude kinematics)
    omega_dot = I^-1 ( M - omega x (I omega) )          (Euler)

``v`` is the velocity of the CoM w.r.t. the (inertial, flat) NED frame
expressed in body axes. The ``-omega x v`` term is the Coriolis-type term that
appears because ``v`` is differentiated in a rotating frame.
Gravity is added here and nowhere else (docs/CONVENTIONS.md).
"""

from __future__ import annotations

import numpy as np

from mini2sim.core.quaternion import quat_to_dcm

G0 = 9.80665
"""Standard gravity [m/s^2]."""

GRAVITY_NED = np.array([0.0, 0.0, G0])
"""Default gravity vector in NED (points down, +z)."""


def as_inertia_matrix(inertia: np.ndarray) -> np.ndarray:
    """Return a 3x3 inertia tensor from a 3-vector (principal moments) or a 3x3 array."""
    inertia = np.asarray(inertia, dtype=float)
    if inertia.shape == (3,):
        return np.diag(inertia)
    if inertia.shape == (3, 3):
        return inertia
    raise ValueError("inertia must be a 3-vector (Ixx, Iyy, Izz) or a 3x3 tensor")


def rigid_body_derivative(
    x: np.ndarray,
    force_body: np.ndarray,
    moment_body: np.ndarray,
    mass: float,
    inertia: np.ndarray,
    gravity_ned: np.ndarray = GRAVITY_NED,
) -> np.ndarray:
    """Time derivative of the 13-element rigid-body state.

    Parameters
    ----------
    x : (13,) state, layout above. The quaternion should be (close to) unit
        norm; renormalise between integration steps (see
        :func:`mini2sim.core.integrators.normalize_quaternion_hook`).
    force_body : (3,) total non-gravitational force at the CoM, body axes [N].
    moment_body : (3,) total moment about the CoM, body axes [N m].
    mass : vehicle mass [kg].
    inertia : (3,) principal moments or full (3, 3) tensor about the CoM [kg m^2].
        Products of inertia are supported.
    gravity_ned : (3,) gravity acceleration in NED [m/s^2], default ``[0, 0, 9.80665]``.

    Returns
    -------
    (13,) ``x_dot``.
    """
    x = np.asarray(x, dtype=float)
    mass = float(mass)
    inertia = np.asarray(inertia, dtype=float)
    if inertia.shape not in ((3,), (3, 3)):
        raise ValueError("inertia must be a 3-vector (Ixx, Iyy, Izz) or a 3x3 tensor")
    u, v, w = x[3], x[4], x[5]
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    p, q, r = x[10], x[11], x[12]
    fx, fy, fz = force_body
    mx, my, mz = moment_body
    gn, ge, gd = gravity_ned

    # Rotation matrix body -> NED (entries written out; hot path of every simulation).
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    xdot = np.empty(13)
    # pos_dot = R v
    xdot[0] = r00 * u + r01 * v + r02 * w
    xdot[1] = r10 * u + r11 * v + r12 * w
    xdot[2] = r20 * u + r21 * v + r22 * w
    # v_dot = F/m + R^T g - omega x v
    xdot[3] = fx / mass + (r00 * gn + r10 * ge + r20 * gd) - (q * w - r * v)
    xdot[4] = fy / mass + (r01 * gn + r11 * ge + r21 * gd) - (r * u - p * w)
    xdot[5] = fz / mass + (r02 * gn + r12 * ge + r22 * gd) - (p * v - q * u)
    # q_dot = 1/2 q (x) [0, omega]
    xdot[6] = 0.5 * (-qx * p - qy * q - qz * r)
    xdot[7] = 0.5 * (qw * p + qy * r - qz * q)
    xdot[8] = 0.5 * (qw * q - qx * r + qz * p)
    xdot[9] = 0.5 * (qw * r + qx * q - qy * p)
    # omega_dot = I^-1 (M - omega x I omega)
    if inertia.shape == (3,):
        ixx, iyy, izz = inertia
        xdot[10] = (mx - (q * izz * r - r * iyy * q)) / ixx
        xdot[11] = (my - (r * ixx * p - p * izz * r)) / iyy
        xdot[12] = (mz - (p * iyy * q - q * ixx * p)) / izz
    else:
        h = inertia @ np.array([p, q, r])
        rhs = np.array(
            [mx - (q * h[2] - r * h[1]), my - (r * h[0] - p * h[2]), mz - (p * h[1] - q * h[0])]
        )
        xdot[10:13] = np.linalg.solve(inertia, rhs)
    return xdot


# --------------------------------------------------------------------------- diagnostics
def rotational_kinetic_energy(omega_body: np.ndarray, inertia: np.ndarray) -> float:
    """``T = 1/2 omega^T I omega`` [J]."""
    w = np.asarray(omega_body, dtype=float)
    return 0.5 * float(w @ as_inertia_matrix(inertia) @ w)


def angular_momentum_ned(
    quat: np.ndarray, omega_body: np.ndarray, inertia: np.ndarray
) -> np.ndarray:
    """Angular momentum about the CoM expressed in the (inertial) NED frame: ``R (I omega)``."""
    w = np.asarray(omega_body, dtype=float)
    return quat_to_dcm(np.asarray(quat, dtype=float)) @ (as_inertia_matrix(inertia) @ w)


def translational_kinetic_energy(vel_body: np.ndarray, mass: float) -> float:
    """``1/2 m |v|^2`` [J] (body-axis norm equals NED norm)."""
    v = np.asarray(vel_body, dtype=float)
    return 0.5 * mass * float(v @ v)
