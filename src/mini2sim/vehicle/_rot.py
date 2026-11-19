"""Minimal rotation helpers (private to ``vehicle``).

Scalar-first Hamilton quaternions ``q = [qw, qx, qy, qz]`` representing the
rotation body -> NED, per ``docs/CONVENTIONS.md``. This module is a stand-in
that can be swapped for ``mini2sim.core.quaternion`` once that is available.
"""

from __future__ import annotations

import numpy as np


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Direction-cosine matrix R with ``v_ned = R @ v_body`` (q is normalised here)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_mult(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a (x) b`` (scalar-first)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Quaternion body -> NED from 3-2-1 Euler angles ``R = Rz(yaw) Ry(pitch) Rx(roll)``."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def dcm_to_euler(r: np.ndarray) -> tuple[float, float, float]:
    """3-2-1 Euler angles (roll, pitch, yaw) from a body -> NED DCM."""
    pitch = -np.arcsin(np.clip(r[2, 0], -1.0, 1.0))
    roll = np.arctan2(r[2, 1], r[2, 2])
    yaw = np.arctan2(r[1, 0], r[0, 0])
    return float(roll), float(pitch), float(yaw)


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """3-2-1 Euler angles (roll, pitch, yaw) from a body -> NED quaternion."""
    return dcm_to_euler(quat_to_dcm(q))


def wrap_pi(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return float(np.pi - np.mod(np.pi - a, 2 * np.pi))


def vee(m: np.ndarray) -> np.ndarray:
    """Inverse of the hat map for a skew-symmetric 3x3 matrix."""
    return np.array([m[2, 1], m[0, 2], m[1, 0]])
