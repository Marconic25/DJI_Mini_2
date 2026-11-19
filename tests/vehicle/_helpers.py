"""Closed-loop test helpers for the vehicle model.

Uses the core flat-Earth rigid-body EOM and RK4 step (``mini2sim.core``).
State: ``[pos(3), vel_body(3), quat(4), omega_body(3), motor_speeds(4)]``.
"""

from __future__ import annotations

import numpy as np

from mini2sim.core.eom import rigid_body_derivative
from mini2sim.core.integrators import rk4_step
from mini2sim.core.quaternion import euler_to_quat, quat_to_dcm
from mini2sim.vehicle import Mini2Vehicle, Sticks
from mini2sim.vehicle.params import RHO0


def derivative(veh: Mini2Vehicle, s: np.ndarray, cmd: np.ndarray, wind: np.ndarray, rho: float):
    x, w = s[:13], s[13:17]
    f, m = veh.forces_moments(x, w, rho, wind)
    d = np.empty_like(s)
    d[:13] = rigid_body_derivative(x, f, m, veh.mass, veh.inertia)
    d[13:17] = veh.motor_derivative(w, cmd)
    return d


def rk4(veh, s, cmd, dt, wind, rho):
    s = rk4_step(lambda _t, y: derivative(veh, y, cmd, wind, rho), 0.0, s, dt)
    s[6:10] /= np.linalg.norm(s[6:10])
    return s


def hover_state(veh: Mini2Vehicle, rho: float = RHO0, yaw: float = 0.0) -> np.ndarray:
    w_h, _ = veh.hover_trim(rho)
    s = np.zeros(17)
    s[6:10] = euler_to_quat(0.0, 0.0, yaw)
    s[13:17] = w_h
    return s


def simulate(
    veh,
    sticks_fn,
    mode,
    t_end,
    dt=0.004,
    s0=None,
    wind=(0.0, 0.0, 0.0),
    rho=RHO0,
    autopilot=None,
):
    """Closed-loop run; ``sticks_fn(t) -> Sticks``. Returns (t, history[n,17])."""
    ap = autopilot or veh.make_autopilot()
    s = hover_state(veh, rho) if s0 is None else s0.copy()
    ap.reset(s[:13])
    wind = np.asarray(wind, dtype=float)
    n = int(round(t_end / dt))
    hist = np.zeros((n + 1, 17))
    hist[0] = s
    for k in range(n):
        cmd = ap.step(dt, s[:13], sticks_fn(k * dt), mode, rho)
        s = rk4(veh, s, cmd, dt, wind, rho)
        hist[k + 1] = s
    return np.arange(n + 1) * dt, hist


def tilt_angle(q: np.ndarray) -> float:
    return float(np.arccos(np.clip(quat_to_dcm(q)[2, 2], -1, 1)))


def ned_velocity(hist: np.ndarray) -> np.ndarray:
    return np.array([quat_to_dcm(h[6:10]) @ h[3:6] for h in hist])


__all__ = ["Sticks", "simulate", "hover_state", "tilt_angle", "ned_velocity"]
