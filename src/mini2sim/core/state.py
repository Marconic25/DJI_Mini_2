"""Rigid-body state container (binding contract, see docs/CONVENTIONS.md).

The 13-element state vector is laid out as::

    x = [ pos_ned(3), vel_body(3), quat(4), omega_body(3) ]

* ``pos_ned``    position of the centre of mass in the local NED frame [m]
* ``vel_body``   velocity of the CoM w.r.t. NED, expressed in body FRD axes (u, v, w) [m/s]
* ``quat``       scalar-first unit quaternion [qw, qx, qy, qz], rotation body -> NED
* ``omega_body`` angular velocity w.r.t. NED, in body axes (p, q, r) [rad/s]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STATE_SIZE = 13

POS = slice(0, 3)
VEL = slice(3, 6)
QUAT = slice(6, 10)
OMEGA = slice(10, 13)


def _vec(n: int):
    return field(default_factory=lambda: np.zeros(n))


@dataclass
class RigidBodyState:
    """Typed view of the 13-element rigid-body state vector."""

    pos_ned: np.ndarray = _vec(3)
    vel_body: np.ndarray = _vec(3)
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    omega_body: np.ndarray = _vec(3)

    def __post_init__(self) -> None:
        self.pos_ned = np.asarray(self.pos_ned, dtype=float).reshape(3)
        self.vel_body = np.asarray(self.vel_body, dtype=float).reshape(3)
        self.quat = np.asarray(self.quat, dtype=float).reshape(4)
        self.omega_body = np.asarray(self.omega_body, dtype=float).reshape(3)

    def to_vector(self) -> np.ndarray:
        """Return the state as a flat float64 array of length :data:`STATE_SIZE`."""
        return np.concatenate([self.pos_ned, self.vel_body, self.quat, self.omega_body])

    @classmethod
    def from_vector(cls, x: np.ndarray) -> RigidBodyState:
        """Build a state from a vector; only the first :data:`STATE_SIZE` entries are used."""
        x = np.asarray(x, dtype=float)
        if x.shape[0] < STATE_SIZE:
            raise ValueError(f"state vector must have at least {STATE_SIZE} entries")
        return cls(
            pos_ned=x[POS].copy(),
            vel_body=x[VEL].copy(),
            quat=x[QUAT].copy(),
            omega_body=x[OMEGA].copy(),
        )

    def copy(self) -> RigidBodyState:
        return RigidBodyState.from_vector(self.to_vector())
