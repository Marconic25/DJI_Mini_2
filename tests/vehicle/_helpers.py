"""Private minimal flat-Earth 6-DoF EOM + RK4 for closed-loop vehicle tests.

Temporary stand-in for ``mini2sim.core`` (WP1); to be replaced by the real EOM.
State: ``[pos(3), vel_body(3), quat(4), omega_body(3), motor_speeds(4)]``.
"""

from __future__ import annotations

import numpy as np

from mini2sim.vehicle import Mini2Vehicle, Sticks
from mini2sim.vehicle import _rot as rot
from mini2sim.vehicle.params import G0, RHO0


def derivative(veh: Mini2Vehicle, s: np.ndarray, cmd: np.ndarray, wind: np.ndarray, rho: float):
    x, w = s[:13], s[13:17]
    v_b, q, om = x[3:6], x[6:10], x[10:13]
    f, m = veh.forces_moments(x, w, rho, wind)
    r = rot.quat_to_dcm(q)
    d = np.zeros_like(s)
    d[0:3] = r @ v_b
    d[3:6] = f / veh.mass + r.T @ np.array([0, 0, G0]) - np.cross(om, v_b)
    d[6:10] = 0.5 * rot.quat_mult(q, np.array([0.0, *om]))
    d[10:13] = np.linalg.solve(veh.inertia, m - np.cross(om, veh.inertia @ om))
    d[13:17] = veh.motor_derivative(w, cmd)
    return d


def rk4(veh, s, cmd, dt, wind, rho):
    k1 = derivative(veh, s, cmd, wind, rho)
    k2 = derivative(veh, s + 0.5 * dt * k1, cmd, wind, rho)
    k3 = derivative(veh, s + 0.5 * dt * k2, cmd, wind, rho)
    k4 = derivative(veh, s + dt * k3, cmd, wind, rho)
    s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s[6:10] /= np.linalg.norm(s[6:10])
    return s


def hover_state(veh: Mini2Vehicle, rho: float = RHO0, yaw: float = 0.0) -> np.ndarray:
    w_h, _ = veh.hover_trim(rho)
    s = np.zeros(17)
    s[6:10] = rot.quat_from_euler(0.0, 0.0, yaw)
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
    return float(np.arccos(np.clip(rot.quat_to_dcm(q)[2, 2], -1, 1)))


def ned_velocity(hist: np.ndarray) -> np.ndarray:
    return np.array([rot.quat_to_dcm(h[6:10]) @ h[3:6] for h in hist])


__all__ = ["Sticks", "simulate", "hover_state", "tilt_angle", "ned_velocity"]
