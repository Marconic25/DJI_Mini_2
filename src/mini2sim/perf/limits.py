"""Wind-penetration limit per flight mode and climb capability.

Wind penetration
----------------
The autopilot commands *ground* velocity, so in a steady headwind ``W`` holding ground speed
``V_g`` needs air speed ``V = V_g + W``.  The trim solver gives the thrust-vector tilt and the
rotor thrusts at every airspeed; the largest air speed a mode can fly is the smallest of

* the tilt limit: ``tilt(V) = max_tilt`` (mode value, tilt of the thrust vector from vertical),
* the acceleration limit of the equivalent autopilot: its horizontal specific-force command is
  capped at ``max_accel_h`` and in steady flight equals the horizontal thrust component,
  ``T(V) sin(tilt(V)) / m <= max_accel_h`` (a property of the *model* of the flight controller,
  identified from stick steps, not necessarily of the real aircraft),
* the rotor limit: the most loaded rotor reaches ``T(w_max)``.

The aircraft makes good a positive ground speed in headwinds up to this *maximum air speed*,
``W_pen = V_air,max`` (the time-domain simulation reproduces it, see the tests); the same
number without the acceleration cap (``v_air_max_tilt_cap``) is the envelope that the tilt cap and
the rotors alone would allow; the commanded mode speed ``V_cmd`` can still be held up to
``V_air,max - V_cmd``.  Ground speed versus headwind is ``min(V_cmd, V_air,max - W)``.

Climb
-----
Vertical climb trim (``V = 0``) gives thrust ``T(Vz) = m g + 1/2 rho CdA_z Vz^2``; the climb
rate available is the ``Vz`` at which the most loaded rotor reaches ``T(w_max)`` (thrust
limit) or the electrical power reaches the battery's maximum transferable power at the
landing-reserve state of charge (power limit), whichever is smaller; reported against the
mode climb limit together with the thrust margin at the mode limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

from mini2sim.vehicle.params import ModeLimits, VehicleParams

from .battery import max_power_w
from .trim import TrimModel

V_SEARCH_MAX = 80.0


@dataclass(frozen=True)
class WindPenetration:
    """Maximum air speed and the resulting wind-penetration figures of one mode."""

    mode: str
    v_tilt: float  # air speed at the tilt limit [m/s]
    v_accel: float  # air speed at the autopilot's horizontal acceleration limit [m/s]
    v_thrust: float  # air speed at the rotor-speed limit [m/s]
    v_air_max: float  # min of the three = max headwind with positive ground speed [m/s]
    limiter: str  # "tilt", "accel" or "thrust"
    v_air_max_tilt_cap: float  # min(v_tilt, v_thrust): without the acceleration cap [m/s]
    v_cmd: float  # mode commanded ground speed [m/s]
    headwind_hold_cmd: float  # max headwind at which v_cmd can still be held [m/s]

    def ground_speed(self, headwind) -> float:
        """Ground speed in a steady headwind (zero if the wind exceeds the limit)."""
        return max(min(self.v_cmd, self.v_air_max - headwind), 0.0)


def _first_crossing(fun, hi: float = V_SEARCH_MAX) -> float:
    """Root of the increasing function ``fun`` on [0, hi] (inf if never positive)."""
    if fun(0.0) >= 0.0:
        return 0.0
    if fun(hi) < 0.0:
        return math.inf
    return float(brentq(fun, 0.0, hi, xtol=1e-6))


def max_airspeed(model: TrimModel, limits: ModeLimits) -> dict[str, float | str]:
    """Air speeds at the tilt / acceleration / rotor limits of one mode and the binding one."""
    tilt_lim = limits.max_tilt

    def g_tilt(v: float) -> float:
        r = model.solve(v)
        return (r.tilt - tilt_lim) if r.converged else 1.0

    def g_accel(v: float) -> float:
        r = model.solve(v)
        if not r.converged:
            return 1.0
        return r.thrust * math.sin(r.tilt) / model.mass - limits.max_accel_h

    def g_thrust(v: float) -> float:
        r = model.solve(v)
        return (1.0 - model.t_max / max(r.thrusts.max(), 1e-12)) if r.converged else 1.0

    v_t, v_a, v_w = _first_crossing(g_tilt), _first_crossing(g_accel), _first_crossing(g_thrust)
    cands = {"accel": v_a, "tilt": v_t, "thrust": v_w}
    why = min(cands, key=cands.get)
    return {
        "v_tilt": v_t,
        "v_accel": v_a,
        "v_thrust": v_w,
        "v_air_max": cands[why],
        "limiter": why,
        "v_air_max_tilt_cap": min(v_t, v_w),
    }


def wind_penetration(
    params: VehicleParams | TrimModel,
    config=None,
    modes: tuple[str, ...] = ("C", "N", "S"),
    mass: float | None = None,
) -> dict[str, WindPenetration]:
    """Wind-penetration limit of each flight mode (see module docstring)."""
    model = params if isinstance(params, TrimModel) else TrimModel(params, config, mass)
    out = {}
    for m in modes:
        lim = model.params.autopilot.modes[m]
        d = max_airspeed(model, lim)
        out[m] = WindPenetration(
            m,
            d["v_tilt"],
            d["v_accel"],
            d["v_thrust"],
            d["v_air_max"],
            d["limiter"],
            d["v_air_max_tilt_cap"],
            lim.max_speed_h,
            d["v_air_max"] - lim.max_speed_h,
        )
    return out


@dataclass(frozen=True)
class ClimbCapability:
    """Climb rate available (vertical climb at the given density) against a mode limit."""

    mode: str
    mode_limit: float  # commanded max climb [m/s]
    vz_thrust: float  # climb rate at the rotor-speed limit [m/s]
    vz_power: float  # climb rate at the battery power limit [m/s]
    vz_max: float
    limiter: str
    thrust_margin_at_limit: float  # 1 - T_i,max / T(w_max) at the mode climb limit
    power_at_limit: float  # electrical power at the mode climb limit [W]


def climb_capability(
    params: VehicleParams | TrimModel,
    config=None,
    modes: tuple[str, ...] = ("C", "N", "S"),
    mass: float | None = None,
) -> dict[str, ClimbCapability]:
    """Climb rate available per mode (thrust and battery power limits)."""
    model = params if isinstance(params, TrimModel) else TrimModel(params, config, mass)
    bat = model.params.battery
    cfg = model.config
    p_cap = max_power_w(bat, 1.0 - bat.usable_fraction, cfg)

    def g_thrust(vz: float) -> float:
        r = model.solve(0.0, vz)
        return 1.0 - model.t_max / max(r.thrusts.max(), 1e-12)

    def g_power(vz: float) -> float:
        return model.solve(0.0, vz).p_electrical - p_cap

    vz_t = _first_crossing(g_thrust, 40.0)
    vz_p = _first_crossing(g_power, 40.0)
    vz = min(vz_t, vz_p)
    out = {}
    for m in modes:
        lim = model.params.autopilot.modes[m]
        r = model.solve(0.0, lim.max_climb)
        out[m] = ClimbCapability(
            m,
            lim.max_climb,
            vz_t,
            vz_p,
            vz,
            "thrust" if vz_t <= vz_p else "power",
            model.t_max / max(r.thrusts.max(), 1e-12) - 1.0,
            r.p_electrical,
        )
    return out
