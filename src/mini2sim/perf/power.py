"""Power-required curves and the best-endurance / best-range speeds.

With electrical power ``P(V)`` (from :mod:`mini2sim.perf.trim`) at constant energy ``E``:

* endurance ``t = E / P(V)``, maximal at the minimum of ``P`` (best-endurance speed ``V_be``);
* range over the ground ``R = (V - V_w) t = E (V - V_w) / P(V)`` with ``V_w`` the headwind
  component (negative for a tailwind): best-range speed ``V_br`` minimises
  ``P(V) / (V - V_w)``, i.e. the tangent from the point ``(V_w, 0)`` to the power curve.
  For no wind this is the tangent from the origin.

Both optima are found on a coarse grid and refined by bounded scalar minimisation;
``at_limit`` flags an optimum on the search boundary (the search range is
``[v_min, config.v_max]``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from mini2sim.vehicle.params import VehicleParams

from .config import PerfConfig
from .trim import TrimModel

CURVE_COLUMNS = (
    "airspeed",
    "climb_rate",
    "tilt_deg",
    "thrust",
    "omega_mean",
    "p_induced",
    "p_profile",
    "p_parasitic",
    "p_rotor_drag",
    "p_climb",
    "p_shaft",
    "p_electrical",
    "p_electrical_sim",
    "thrust_margin",
    "feasible",
)


def power_curve(
    params: VehicleParams | TrimModel,
    speeds,
    climb_rate: float = 0.0,
    config: PerfConfig | None = None,
    mass: float | None = None,
) -> pd.DataFrame:
    """Trim every airspeed in ``speeds`` [m/s] and return the power breakdown table [W]."""
    model = params if isinstance(params, TrimModel) else TrimModel(params, config, mass)
    rows = []
    for v in np.atleast_1d(np.asarray(speeds, dtype=float)):
        r = model.solve(float(v), climb_rate)
        rows.append(
            (
                r.airspeed,
                r.climb_rate,
                r.tilt_deg,
                r.thrust,
                float(r.omega.mean()),
                r.p_induced,
                r.p_profile,
                r.p_parasitic,
                r.p_rotor_drag,
                r.p_climb,
                r.p_shaft,
                r.p_electrical,
                r.p_electrical_sim,
                r.thrust_margin,
                r.feasible,
            )
        )
    return pd.DataFrame(rows, columns=list(CURVE_COLUMNS))


@dataclass(frozen=True)
class SpeedOptimum:
    """An optimal speed with the objective value there."""

    speed: float
    power: float  # electrical power at the optimum [W]
    value: float  # objective: P [W] (endurance) or P / (V - V_w) [J/m] (range)
    at_limit: bool


def _minimise(
    fun, lo: float, hi: float, n_grid: int = 33, xtol: float = 1e-4
) -> tuple[float, float, bool]:
    grid = np.linspace(lo, hi, n_grid)
    vals = np.array([fun(float(v)) for v in grid])
    i = int(np.argmin(vals))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(fun, bounds=(a, b), method="bounded", options={"xatol": xtol})
    x, f = float(res.x), float(res.fun)
    if vals[i] < f:  # the optimum is a grid end point
        x, f = float(grid[i]), float(vals[i])
    at_limit = bool(x <= lo + 2e-3 or x >= hi - 2e-3)
    return x, f, at_limit


def best_endurance_speed(
    params: VehicleParams | TrimModel,
    config: PerfConfig | None = None,
    v_min: float = 0.0,
    v_max: float | None = None,
    mass: float | None = None,
) -> SpeedOptimum:
    """Airspeed of minimum electrical power (maximum endurance)."""
    model = params if isinstance(params, TrimModel) else TrimModel(params, config, mass)
    hi = model.config.v_max if v_max is None else v_max

    def p(v: float) -> float:
        return model.solve(v).p_electrical

    v, f, lim = _minimise(p, v_min, hi)
    return SpeedOptimum(v, f, f, lim)


def best_range_speed(
    params: VehicleParams | TrimModel,
    headwind: float = 0.0,
    config: PerfConfig | None = None,
    v_max: float | None = None,
    mass: float | None = None,
) -> SpeedOptimum:
    """Airspeed minimising ``P / (V - V_w)`` with headwind ``V_w`` [m/s] (negative = tailwind).

    The search starts at ``max(V_w, 0) + 0.25 m/s`` (no progress over the ground at or below
    the wind speed) and ends at ``v_max`` (default: ``config.v_max``).
    """
    model = params if isinstance(params, TrimModel) else TrimModel(params, config, mass)
    hi = model.config.v_max if v_max is None else v_max
    lo = max(headwind, 0.0) + 0.25
    if lo >= hi:
        return SpeedOptimum(hi, model.solve(hi).p_electrical, float("inf"), True)

    def j(v: float) -> float:
        return model.solve(v).p_electrical / (v - headwind)

    v, f, lim = _minimise(j, lo, hi)
    return SpeedOptimum(v, model.solve(v).p_electrical, f, lim)
