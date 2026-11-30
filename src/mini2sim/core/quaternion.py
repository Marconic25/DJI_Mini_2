"""Quaternion algebra and attitude conversions.

Conventions (docs/CONVENTIONS.md, binding)
------------------------------------------
* Scalar-first Hamilton quaternion ``q = [qw, qx, qy, qz]``.
* ``q`` represents the rotation **body -> NED**: ``v_ned = R(q) @ v_body``.
* Euler angles follow the aerospace 3-2-1 sequence (yaw psi, pitch theta,
  roll phi) with ``R = Rz(psi) Ry(theta) Rx(phi)``.

All functions accept arrays whose **last axis** is the component axis
(4 for quaternions, 3 for vectors, ``(3, 3)`` for DCMs) and broadcast over any
leading axes, so a whole trajectory can be converted in a single call.

Key equations
-------------
Hamilton product of ``p = [pw, pv]`` and ``q = [qw, qv]``::

    p (x) q = [ pw qw - pv . qv ,  pw qv + qw pv + pv x qv ]

Rotation matrix of a unit quaternion (body -> NED)::

    R = [[1-2(y^2+z^2),  2(xy - wz),    2(xz + wy)  ],
         [2(xy + wz),    1-2(x^2+z^2),  2(yz - wx)  ],
         [2(xz - wy),    2(yz + wx),    1-2(x^2+y^2)]]

Kinematics with body angular rate ``omega`` (body w.r.t. NED, body axes)::

    q_dot = 1/2 q (x) [0, omega] = 1/2 Omega(omega) q

    Omega(omega) = [[ 0, -p, -q, -r],
                    [ p,  0,  r, -q],
                    [ q, -r,  0,  p],
                    [ r,  q, -p,  0]]
"""

from __future__ import annotations

import numpy as np

_EPS = np.finfo(float).eps

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


# --------------------------------------------------------------------------- basics
def quat_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product ``p (x) q`` (apply ``q`` first, then ``p``)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    pw, px, py, pz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        axis=-1,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate ``[qw, -qx, -qy, -qz]`` (inverse for unit quaternions)."""
    q = np.asarray(q, dtype=float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return ``q / |q|``."""
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_norm_error(q: np.ndarray) -> np.ndarray:
    """``|q| - 1`` (drift metric used by SIM-REQ-001)."""
    return np.linalg.norm(np.asarray(q, dtype=float), axis=-1) - 1.0


def quat_canonical(q: np.ndarray) -> np.ndarray:
    """Return the representative of ``+-q`` with non-negative scalar part."""
    q = np.asarray(q, dtype=float)
    return np.where(q[..., :1] < 0.0, -q, q)


# --------------------------------------------------------------------------- DCM
def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Rotation matrix ``R`` (body -> NED) of quaternion ``q``.

    The quaternion is *not* renormalised; for a non-unit ``q`` the result is
    scaled by ``|q|^2`` on the off-diagonal parts. Pass a normalised ``q``.
    """
    q = np.asarray(q, dtype=float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.empty(q.shape[:-1] + (3, 3))
    r[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[..., 0, 1] = 2.0 * (x * y - w * z)
    r[..., 0, 2] = 2.0 * (x * z + w * y)
    r[..., 1, 0] = 2.0 * (x * y + w * z)
    r[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[..., 1, 2] = 2.0 * (y * z - w * x)
    r[..., 2, 0] = 2.0 * (x * z - w * y)
    r[..., 2, 1] = 2.0 * (y * z + w * x)
    r[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return r


def dcm_to_quat(r: np.ndarray) -> np.ndarray:
    """Quaternion (scalar >= 0) from a rotation matrix, Shepperd's method.

    Chooses the largest of ``{trace, R00, R11, R22}`` as pivot so that the
    result is accurate for rotations of any angle (including 180 deg).
    """
    r = np.asarray(r, dtype=float)
    batch = r.shape[:-2]
    rf = r.reshape((-1, 3, 3))
    out = np.empty((rf.shape[0], 4))
    for i, m in enumerate(rf):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        cand = np.array([tr, m[0, 0], m[1, 1], m[2, 2]])
        k = int(np.argmax(cand))
        if k == 0:
            s = 2.0 * np.sqrt(1.0 + tr)
            q = [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ]
        elif k == 1:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            q = [
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ]
        elif k == 2:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            q = [
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ]
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            q = [
                (m[1, 0] - m[0, 1]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                0.25 * s,
            ]
        out[i] = q
    out = quat_canonical(quat_normalize(out))
    return out.reshape(batch + (4,))


# --------------------------------------------------------------------------- Euler 3-2-1
def euler_to_quat(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Quaternion (body -> NED) from 3-2-1 Euler angles [rad].

    ``q = qz(psi) (x) qy(theta) (x) qx(phi)``.
    """
    roll, pitch, yaw = np.broadcast_arrays(
        np.asarray(roll, dtype=float), np.asarray(pitch, dtype=float), np.asarray(yaw, dtype=float)
    )
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        axis=-1,
    )


def dcm_to_euler(r: np.ndarray) -> np.ndarray:
    """3-2-1 Euler angles ``[roll, pitch, yaw]`` [rad] from a body -> NED DCM.

    ``pitch = -asin(R20)``; yaw and roll from ``atan2``. Within
    ``1e-9`` rad of gimbal lock (``|pitch| = pi/2``) the roll is set to zero
    and the yaw absorbs the combined rotation, so a round trip
    ``euler -> dcm -> euler`` reproduces the *rotation* (not necessarily the
    individual angles) there.
    """
    r = np.asarray(r, dtype=float)
    sp = np.clip(-r[..., 2, 0], -1.0, 1.0)
    pitch = np.arcsin(sp)
    cp = np.sqrt(np.maximum(r[..., 0, 0] ** 2 + r[..., 1, 0] ** 2, 0.0))
    locked = cp < 1e-9
    roll = np.where(locked, 0.0, np.arctan2(r[..., 2, 1], r[..., 2, 2]))
    yaw_free = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    # Locked: R = Rz(psi) Ry(+-pi/2) Rx(0); recover psi from the upper-right 2x2 block.
    yaw_locked = np.arctan2(-r[..., 0, 1], r[..., 1, 1])
    yaw = np.where(locked, yaw_locked, yaw_free)
    return np.stack([roll, pitch, yaw], axis=-1)


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """3-2-1 Euler angles ``[roll, pitch, yaw]`` [rad] of quaternion ``q``.

    Direct formula (avoids building the DCM)::

        phi   = atan2(2(wx + yz), 1 - 2(x^2 + y^2))
        theta = asin(2(wy - zx))
        psi   = atan2(2(wz + xy), 1 - 2(y^2 + z^2))

    Gimbal lock is handled by delegating to :func:`dcm_to_euler`.
    """
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinp = 2.0 * (w * y - z * x)
    locked = np.abs(sinp) > 1.0 - 1e-12
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    out = np.stack([roll, pitch, yaw], axis=-1)
    if np.any(locked):
        out_locked = dcm_to_euler(quat_to_dcm(q))
        out = np.where(locked[..., None], out_locked, out)
    return out


def euler_to_dcm(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """DCM body -> NED, ``R = Rz(psi) Ry(theta) Rx(phi)``."""
    return quat_to_dcm(euler_to_quat(roll, pitch, yaw))


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angle(s) to ``(-pi, pi]``."""
    a = np.asarray(a, dtype=float)
    return np.pi - np.mod(np.pi - a, 2.0 * np.pi)


# --------------------------------------------------------------------------- vectors
def rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` from body to NED: ``v_ned = q (x) [0, v] (x) q*``.

    Uses the Rodrigues form ``v + 2 w (u x v) + 2 u x (u x v)`` with
    ``u = q_vec``, valid for unit ``q``.
    """
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def rotate_vector_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` from NED to body: ``v_body = R(q)^T v_ned``."""
    return rotate_vector(quat_conjugate(q), v)


# --------------------------------------------------------------------------- kinematics
def omega_matrix(omega: np.ndarray) -> np.ndarray:
    """4x4 matrix ``Omega(omega)`` such that ``q_dot = 0.5 * Omega @ q``."""
    omega = np.asarray(omega, dtype=float)
    p, q, r = omega[..., 0], omega[..., 1], omega[..., 2]
    z = np.zeros_like(p)
    rows = [
        np.stack([z, -p, -q, -r], axis=-1),
        np.stack([p, z, r, -q], axis=-1),
        np.stack([q, -r, z, p], axis=-1),
        np.stack([r, q, -p, z], axis=-1),
    ]
    return np.stack(rows, axis=-2)


def quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """``q_dot = 1/2 q (x) [0, omega_body]`` (body rate w.r.t. NED, body axes)."""
    q = np.asarray(q, dtype=float)
    omega_body = np.asarray(omega_body, dtype=float)
    zero = np.zeros(omega_body.shape[:-1] + (1,))
    return 0.5 * quat_multiply(q, np.concatenate([zero, omega_body], axis=-1))


# --------------------------------------------------------------------------- rotation vectors
def quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map: unit quaternion of the rotation vector ``rotvec`` [rad].

    ``q = [cos(a/2), sin(a/2) n]`` with ``a = |rotvec|``. Uses a Taylor
    expansion of ``sin(a/2)/a`` for small angles (no 0/0).
    """
    rv = np.asarray(rotvec, dtype=float)
    a = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = a < 1e-8
    safe = np.where(small, 1.0, a)
    k = np.where(small, 0.5 - a * a / 48.0, np.sin(0.5 * safe) / safe)
    return np.concatenate([np.cos(0.5 * a), k * rv], axis=-1)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Logarithmic map: rotation vector [rad] of unit quaternion ``q`` (angle in [0, pi])."""
    q = quat_canonical(quat_normalize(q))
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, q[..., :1])
    small = s < 1e-12
    k = np.where(small, 2.0, angle / np.where(small, 1.0, s))
    return k * v


def small_angle_quat(dtheta: np.ndarray) -> np.ndarray:
    """First-order quaternion ``normalize([1, dtheta/2])`` for a small rotation vector."""
    dtheta = np.asarray(dtheta, dtype=float)
    one = np.ones(dtheta.shape[:-1] + (1,))
    return quat_normalize(np.concatenate([one, 0.5 * dtheta], axis=-1))


def quat_error_rotvec(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Rotation vector ``dtheta`` with ``q_est = q_ref (x) dq(dtheta)`` (reference body frame)."""
    dq = quat_multiply(quat_conjugate(q_ref), q_est)
    return quat_to_rotvec(dq)


def quat_step_exact(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    """Exact attitude update for a *constant* body rate over ``dt``: ``q (x) exp(omega dt)``."""
    return quat_multiply(q, quat_from_rotvec(np.asarray(omega_body, dtype=float) * dt))
