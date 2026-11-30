"""Steady-flight trim of the vehicle force model and rotor power.

Steady, unaccelerated flight in the vertical plane (zero roll, yaw and sideslip) with
air-relative velocity ``v_air = (V, 0, -Vz)`` in NED (``V`` horizontal airspeed along the
heading, ``Vz`` climb rate, positive up).  With pitch ``theta`` (nose up positive, so the
thrust vector is tilted forward by ``-theta`` when ``theta < 0``) the body-axis relative
velocity is ``u = V cos(theta) + Vz sin(theta)``, ``w = V sin(theta) - Vz cos(theta)``.
The model forces (``mini2sim.vehicle.aero``) and gravity give::

    F_par,x = -1/2 rho CdA_x |u| u          F_par,z = -1/2 rho CdA_z |w| w
    F_rot,x = -k_d (sum w_i) u              (linear rotor drag)
    z:  T = m g cos(theta) + F_par,z                              (total rotor thrust)
    x:  F_par,x + F_rot,x - m g sin(theta) = 0                    (solved for theta)
    M_aero = r_cp x F_par + (0, 0, -h) x F_rot  must be cancelled by the rotor moments

The rotor wrench ``[T, Mx, My, Mz] = [T, -M_aero]`` is allocated to the four rotors with the
mixer inverse, giving ``T_i`` and ``w_i = sqrt(T_i / (kT sigma))`` (inflow correction of
``vehicle.rotor`` included).  ``sum w_i`` couples back into the rotor drag, solved by
fixed-point iteration.  The residual of the full force/moment model is available through
:func:`trim_residual`.

Power
-----
Shaft power is the single rotor model of :mod:`mini2sim.vehicle.rotor_power` (the same code
the time-domain simulator uses for the battery energy), evaluated per rotor at the trimmed
``T_i`` and ``w_i``::

    P_shaft = sum_i [ kappa T_i v_i + T_i V_a + P_profile,i ]
    P_induced = kappa sum T_i v_i,  P_profile = (1 - phi) sum kQ sigma w_i^3 (1 + k_mu mu^2)
    P_electrical = P_shaft / eta + P_avionics

``V_a`` is the air-relative velocity component along the thrust axis and ``V_p`` the in-plane
component.  ``sum_i T_i V_a = P_parasitic + P_rotor_drag + P_climb`` follows from force
equilibrium (parasitic and rotor-drag work are reported separately for the decomposition).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from mini2sim.core.quaternion import euler_to_quat, quat_to_dcm
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import G0, RHO0, VehicleParams
from mini2sim.vehicle.rotor_power import RotorPowerModel

from .config import PerfConfig

_THETA_LO, _THETA_HI = -1.45, 0.5  # pitch bracket [rad]


@dataclass(frozen=True)
class TrimResult:
    """Steady-flight trim point (SI units)."""

    airspeed: float
    climb_rate: float
    converged: bool
    #: thrust vector tilt from vertical (nose-down pitch) [rad]
    tilt: float
    pitch: float
    thrust: float
    thrusts: np.ndarray = field(repr=False)
    omega: np.ndarray = field(repr=False)
    #: all rotor thrusts within [T(w_min), T(w_max)]
    feasible: bool
    #: ``T_max,rotor / max_i T_i - 1`` (thrust margin before the first rotor saturates)
    thrust_margin: float
    drag: float  # |F_aero,x| components sum along x [N] (parasitic + rotor drag)
    v_induced: float
    mu: float
    p_induced: float
    p_profile: float
    p_parasitic: float
    p_rotor_drag: float
    p_climb: float
    p_shaft: float
    p_electrical: float

    @property
    def tilt_deg(self) -> float:
        return math.degrees(self.tilt)


class TrimModel:
    """Trim and power of one parameter set in one environment (constants hoisted).

    Parameters
    ----------
    params : :class:`~mini2sim.vehicle.params.VehicleParams` (or a ``Mini2Vehicle``).
    config : :class:`~mini2sim.perf.config.PerfConfig` (density, battery temperature).
    mass : optional mass override [kg] (payload studies).
    """

    def __init__(
        self,
        params: VehicleParams | Mini2Vehicle,
        config: PerfConfig | None = None,
        mass: float | None = None,
    ):
        if isinstance(params, Mini2Vehicle):
            self.vehicle = params
            params = params.params
        else:
            self.vehicle = Mini2Vehicle(params)
        self.params = params
        self.config = config or PerfConfig()
        cfg = self.config
        self.rho = cfg.rho
        self.sigma = self.rho / RHO0
        self.mass = float(params.mass_properties.mass if mass is None else mass)
        self.weight = self.mass * G0
        rot, aero, bat = params.rotor, params.aero, params.battery
        self.kt = rot.kt * self.sigma
        self.kq = rot.kq * self.sigma
        self.a_in = rot.inflow_gain / (rot.diameter / 2.0)
        self.radius = rot.diameter / 2.0
        self.area_rotor = rot.disk_area
        self.height = rot.rotor_height
        self.cda = aero.cda
        self.kd = aero.rotor_drag_k
        self.cp = aero.cp_offset
        self.eta = bat.drive_efficiency
        self.p_av = bat.avionics_power
        self.w_min = params.motor.omega_min
        self.w_max = params.motor.omega_max
        self.t_min = self.kt * self.w_min**2
        self.t_max = self.kt * self.w_max**2
        self.inv = self.vehicle.mixer.inverse.tolist()
        self.rotor_power = RotorPowerModel(params, self.mass)
        self.kappa = self.rotor_power.kappa

    # ------------------------------------------------------------------ rotor speeds
    def _omega_from_thrust(self, t_i: float, v_c: float) -> float:
        """Speed for rotor thrust ``t_i`` (inverts ``T = kT (w^2 - a w v_c)``)."""
        t_i = max(t_i, 0.0)
        a = self.a_in * v_c
        if a == 0.0:
            return math.sqrt(t_i / self.kt)
        return 0.5 * (a + math.sqrt(a * a + 4.0 * t_i / self.kt))

    def _state(self, theta: float, v: float, vz: float):
        """Forces and rotor allocation at pitch ``theta``: returns the dict of intermediates."""
        s, c = math.sin(theta), math.cos(theta)
        u = c * v + s * vz
        w = s * v - c * vz
        rho = self.rho
        fpx = -0.5 * rho * self.cda[0] * abs(u) * u
        fpz = -0.5 * rho * self.cda[2] * abs(w) * w
        thrust = self.weight * c + fpz  # m g cos(theta) + F_par,z
        cx, cy, cz = self.cp
        v_c = -w  # axial climb speed seen by the rotors (body z down)
        sw = 4.0 * self._omega_from_thrust(thrust / 4.0, v_c)
        inv = self.inv
        for _ in range(6):
            frx = -self.kd * sw * u
            m_x = cy * fpz
            m_y = cz * fpx - cx * fpz - self.height * frx
            m_z = -cy * fpx
            wrench = (thrust, -m_x, -m_y, -m_z)
            t_i = [sum(r[j] * wrench[j] for j in range(4)) for r in inv]
            om = [self._omega_from_thrust(x, v_c) for x in t_i]
            sw_new = sum(om)
            if abs(sw_new - sw) < 1e-12 * max(sw_new, 1.0):
                sw = sw_new
                break
            sw = sw_new
        frx = -self.kd * sw * u
        return {
            "u": u,
            "w": w,
            "fpx": fpx,
            "fpz": fpz,
            "frx": frx,
            "thrust": thrust,
            "t_i": t_i,
            "omega": om,
            "x_res": fpx + frx - self.weight * s,
        }

    # ------------------------------------------------------------------ solver
    def solve(self, airspeed: float, climb_rate: float = 0.0) -> TrimResult:
        """Trim at horizontal airspeed ``airspeed`` and climb rate ``climb_rate`` [m/s]."""
        v, vz = float(airspeed), float(climb_rate)
        converged = True
        try:
            theta = brentq(
                lambda th: self._state(th, v, vz)["x_res"], _THETA_LO, _THETA_HI, xtol=1e-13
            )
        except ValueError:  # no equilibrium below ~83 deg tilt: drag exceeds the weight
            theta, converged = _THETA_LO, False
        st = self._state(theta, v, vz)
        return self._result(theta, v, vz, st, converged)

    def _result(self, theta: float, v: float, vz: float, st: dict, converged: bool) -> TrimResult:
        om, t_i = st["omega"], st["t_i"]
        u, w = st["u"], st["w"]
        s, c = math.sin(theta), math.cos(theta)
        feasible = bool(min(t_i) >= self.t_min - 1e-12 and max(t_i) <= self.t_max + 1e-12)
        margin = self.t_max / max(max(t_i), 1e-12) - 1.0
        p_par = -(st["fpx"] * u + st["fpz"] * w)
        p_rd = -st["frx"] * u
        p_climb = self.weight * vz
        # rotor power: one model, per rotor (shared with the time-domain simulator)
        thrust = st["thrust"]
        v_a = v * (-s) + vz * c  # air-relative velocity component along the thrust axis
        v_p = math.sqrt(max(v * v + vz * vz - v_a * v_a, 0.0))
        rp = self.rotor_power
        p_ind = p_prof = p_shaft = vi_sum = 0.0
        for t_k, w_k in zip(t_i, om, strict=True):
            ind, ax, prof, vi = rp.terms(t_k, w_k, self.rho, v_a, v_p)
            p_ind += ind
            p_prof += prof
            p_shaft += max(ind + ax, 0.0) + prof
            vi_sum += vi
        v_i = vi_sum / 4.0
        omega_mean = sum(om) / 4.0
        mu = v_p / (omega_mean * self.radius) if omega_mean > 0 else 0.0
        p_el = rp.electrical_power(p_shaft)
        return TrimResult(
            airspeed=v,
            climb_rate=vz,
            converged=converged,
            tilt=-theta,
            pitch=theta,
            thrust=thrust,
            thrusts=np.array(t_i),
            omega=np.array(om),
            feasible=feasible,
            thrust_margin=margin,
            drag=-(st["fpx"] + st["frx"]),
            v_induced=v_i,
            mu=mu,
            p_induced=p_ind,
            p_profile=p_prof,
            p_parasitic=p_par,
            p_rotor_drag=p_rd,
            p_climb=p_climb,
            p_shaft=p_shaft,
            p_electrical=p_el,
        )


def trim_flight(
    params: VehicleParams | Mini2Vehicle,
    airspeed: float,
    climb_rate: float = 0.0,
    config: PerfConfig | None = None,
    mass: float | None = None,
) -> TrimResult:
    """One-shot trim (see :class:`TrimModel`; build a ``TrimModel`` to solve many points)."""
    return TrimModel(params, config, mass).solve(airspeed, climb_rate)


def trim_state(model: TrimModel, trim: TrimResult) -> tuple[np.ndarray, np.ndarray]:
    """Rigid-body state ``x_rb`` (13) and rotor speeds (4) of a trim, heading north.

    The NED position is the origin; use for residual checks and as the initial state of the
    time-domain cross-check.
    """
    x = np.zeros(13)
    theta = trim.pitch
    x[6:10] = euler_to_quat(0.0, theta, 0.0)
    s, c = math.sin(theta), math.cos(theta)
    v, vz = trim.airspeed, trim.climb_rate
    x[3] = c * v + s * vz
    x[5] = s * v - c * vz
    return x, trim.omega.copy()


def trim_residual(model: TrimModel, trim: TrimResult) -> np.ndarray:
    """Net force [N] (3) and moment [N m] (3) of the full vehicle model at the trim.

    ``F = F_rotor + F_aero + m g R^T e_z`` evaluated with ``Mini2Vehicle.forces_moments``;
    zero at an equilibrium.  Independent of the scalar code in :class:`TrimModel`.
    """
    x, w = trim_state(model, trim)
    f, m = model.vehicle.forces_moments(x, w, model.rho)
    q = x[6:10]
    g_body = quat_to_dcm(q).T @ np.array([0.0, 0.0, model.mass * G0])
    return np.concatenate([f + g_body, m])
