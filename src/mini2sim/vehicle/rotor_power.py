"""Rotor shaft-power model shared by the simulator and the performance analysis.

One model, one implementation: :class:`RotorPowerModel` turns the per-rotor thrust ``T_i``,
speed ``w_i`` and the air-relative velocity of the vehicle into shaft power.  The time-domain
simulator (:mod:`mini2sim.sim.plant`, battery energy) and the steady-flight trim
(:mod:`mini2sim.perf.trim`, power-required curve) both call it, so they cannot disagree.

Per rotor, with disc area ``A``, ``v_h = sqrt(T / (2 rho A))`` the hover induced velocity,
``V_a`` the air-relative velocity along the thrust axis (positive when the vehicle moves
along the thrust vector, i.e. climbs for a level disc) and ``V_p`` the in-plane component::

    P_induced = kappa T v_i                  v_i = nu v_h        (kappa: non-ideal inflow factor)
    P_axial   = T V_a                        work against the climb / parasitic load
    P_profile = (1 - phi) kQ sigma w^3 (1 + k_mu mu^2),     mu = V_p / (w R)
    P_shaft   = max(P_induced + P_axial, 0) + P_profile

``nu`` is the Glauert inflow ``nu sqrt(y^2 + (x + nu)^2) = 1`` (``x = V_a / v_h``,
``y = V_p / v_h``) for climb and forward flight.  In descent it is blended into the
empirical vortex-ring-state fit of Johnson / Leishman (``-2 <= x < 0``)::

    nu = 1 - 1.125 x - 1.372 x^2 - 1.718 x^3 - 0.655 x^4

with a weight that fades out with in-plane speed (``exp(-(y/0.8)^2)``) and with ``x`` towards
0, and into the windmill-brake momentum solution ``nu = -x/2 - sqrt(x^2/4 - 1)`` below
``x = -2``.  ``phi`` is the induced share of the hover shaft power, so that at hover
``P_shaft = 4 kQ sigma w_h^3`` exactly (the calibration of the vehicle: ``kQ`` is the hover
torque coefficient).  In steady flight ``sum_i T_i V_a`` equals the parasitic plus rotor-drag
plus climb work, which is how the performance analysis reports the decomposition.

Electrical power is ``P_shaft / eta + P_avionics``.
"""

from __future__ import annotations

import math

from .params import G0, RHO0, VehicleParams

#: width of the in-plane-speed weight of the vortex-ring fit, in units of ``v_h``
VRS_SPEED_SCALE = 0.8


def _smoothstep(t: float) -> float:
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return t * t * (3.0 - 2.0 * t)


def inflow_ratio(x: float, y: float) -> float:
    """Normalised induced velocity ``nu = v_i / v_h`` for ``x = V_a/v_h`` and ``y = V_p/v_h``."""
    if y < 0.0:
        y = -y
    xe = x if x > -2.0 else -2.0
    # Glauert: nu * sqrt(y^2 + (xe + nu)^2) = 1, Newton from the right of the stationary point
    v = max(1.0, 0.5 - xe)
    y2 = y * y
    for _ in range(12):
        s = xe + v
        u = math.sqrt(y2 + s * s)
        g = v * u - 1.0
        dg = u + v * s / u
        if dg <= 1e-9:
            break
        dv = g / dg
        v -= dv
        if abs(dv) < 1e-10:
            break
    if x >= 0.0:
        return v
    w_p = math.exp(-((y / VRS_SPEED_SCALE) ** 2))
    if x < -2.0:
        wb = 0.5 * x * -1.0  # = -x/2
        ww = wb - math.sqrt(max(wb * wb - 1.0, 0.0))
        return (1.0 - w_p) * v + w_p * ww
    poly = 1.0 + x * (-1.125 + x * (-1.372 + x * (-1.718 + x * -0.655)))
    b = w_p * _smoothstep(-x / 0.3)
    return (1.0 - b) * v + b * poly


class RotorPowerModel:
    """Shaft and electrical power of the four rotors of one vehicle (see module docstring)."""

    def __init__(self, params: VehicleParams, mass: float | None = None):
        rot, bat = params.rotor, params.battery
        self.params = params
        self.mass = float(params.mass_properties.mass if mass is None else mass)
        self.kt, self.kq = rot.kt, rot.kq
        self.kappa, self.k_mu = rot.kappa, rot.k_mu
        self.area = rot.disk_area
        self.radius = rot.diameter / 2.0
        self.eta = bat.drive_efficiency
        self.p_avionics = bat.avionics_power
        # hover calibration (independent of density): induced share of the hover shaft power
        weight = self.mass * G0
        v_h = math.sqrt(weight / 4.0 / (2.0 * RHO0 * self.area))
        w_h = math.sqrt(weight / (4.0 * self.kt))
        self.phi = min(0.95, self.kappa * weight * v_h / (4.0 * self.kq * w_h**3))

    def terms(
        self, thrust: float, omega: float, rho: float, v_a: float, v_p: float
    ) -> tuple[float, float, float, float]:
        """One rotor: ``(P_induced, P_axial, P_profile, v_i)`` [W, W, W, m/s]."""
        if thrust <= 0.0:
            thrust = 0.0
            v_h = 0.0
            v_i = 0.0
        else:
            v_h = math.sqrt(thrust / (2.0 * rho * self.area))
            v_i = v_h * inflow_ratio(v_a / v_h, v_p / v_h)
        mu = v_p / (omega * self.radius) if omega > 0.0 else 0.0
        p_prof = (1.0 - self.phi) * self.kq * rho / RHO0 * omega**3 * (1.0 + self.k_mu * mu * mu)
        return self.kappa * thrust * v_i, thrust * v_a, p_prof, v_i

    def shaft_power(self, thrust: float, omega: float, rho: float, v_a: float, v_p: float) -> float:
        """Shaft power of one rotor [W]."""
        p_ind, p_ax, p_prof, _ = self.terms(thrust, omega, rho, v_a, v_p)
        p = p_ind + p_ax
        return (p if p > 0.0 else 0.0) + p_prof

    def electrical_power(self, p_shaft_total: float) -> float:
        """Battery power [W] for a total shaft power [W]."""
        return p_shaft_total / self.eta + self.p_avionics
