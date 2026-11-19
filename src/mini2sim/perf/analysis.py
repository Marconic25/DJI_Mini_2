"""Performance summary, endurance/range curves and sensitivity studies.

:func:`analyze_performance` returns one flat ``dict[str, float]`` of the headline numbers
(used as the Monte Carlo analysis function through :class:`PerfAnalysis`);
:func:`endurance_range_curve` and :func:`sensitivity_table` produce the tables behind the
figures of ``scripts/run_performance.py``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini2sim.vehicle.params import VehicleParams

from .battery import endurance_s
from .config import PerfConfig
from .limits import climb_capability, wind_penetration
from .power import best_endurance_speed, best_range_speed, power_curve
from .trim import TrimModel

HEADWIND_CASE = 5.0  # [m/s] headwind / tailwind used for the wind variants of the best-range speed


def endurance_range_curve(
    params: VehicleParams | TrimModel,
    speeds,
    config: PerfConfig | None = None,
    headwind: float = 0.0,
    mass: float | None = None,
) -> pd.DataFrame:
    """Power, endurance [min] and ground range [km] versus airspeed (constant-power discharge)."""
    model = params if isinstance(params, TrimModel) else TrimModel(params, config, mass)
    df = power_curve(model, speeds)
    bat = model.params.battery
    t = np.array([endurance_s(bat, p, model.config) for p in df["p_electrical"]])
    df["endurance_min"] = t / 60.0
    df["ground_speed"] = df["airspeed"] - headwind
    df["range_km"] = np.maximum(df["ground_speed"], 0.0) * t / 1000.0
    df["energy_per_m"] = df["p_electrical"] / np.maximum(df["ground_speed"], 1e-9)  # [J/m]
    return df


def analyze_performance(
    params: VehicleParams, config: PerfConfig | None = None, mass: float | None = None
) -> dict[str, float]:
    """Headline performance numbers of one parameter set (SI units, minutes and km as named)."""
    cfg = config or PerfConfig()
    model = TrimModel(params, cfg, mass)
    bat = params.battery
    hover = model.solve(0.0)
    t_hover = endurance_s(bat, hover.p_electrical, cfg)
    out: dict[str, float] = {
        "hover_power_w": hover.p_electrical,
        "hover_power_sim_w": hover.p_electrical_sim,
        "hover_induced_w": hover.p_induced,
        "hover_profile_w": hover.p_profile,
        "hover_endurance_min": t_hover / 60.0,
        "hover_thrust_margin": hover.thrust_margin,
    }
    be = best_endurance_speed(model)
    t_be = endurance_s(bat, be.power, cfg)
    out.update(
        v_best_endurance=be.speed,
        p_min_w=be.power,
        best_endurance_min=t_be / 60.0,
        endurance_gain_pct=100.0 * (t_be / t_hover - 1.0),
    )
    for tag, w in (("", 0.0), ("_hw", HEADWIND_CASE), ("_tw", -HEADWIND_CASE)):
        br = best_range_speed(model, headwind=w)
        t = endurance_s(bat, br.power, cfg)
        out[f"v_best_range{tag}"] = br.speed
        out[f"best_range{tag}_km"] = (br.speed - w) * t / 1000.0
    # range when limited to the Normal-mode speed (mode caps the ground speed, no wind)
    n_lim = params.autopilot.modes["N"].max_speed_h
    p_n = model.solve(n_lim).p_electrical
    out["range_at_mode_n_limit_km"] = n_lim * endurance_s(bat, p_n, cfg) / 1000.0
    for m, wp in wind_penetration(model).items():
        out[f"wind_penetration_{m}"] = wp.v_air_max
        out[f"wind_penetration_tiltcap_{m}"] = wp.v_air_max_tilt_cap
        out[f"headwind_hold_cmd_{m}"] = wp.headwind_hold_cmd
    for m, cc in climb_capability(model).items():
        out[f"climb_thrust_margin_{m}"] = cc.thrust_margin_at_limit
        out[f"climb_power_{m}"] = cc.power_at_limit
    cc = climb_capability(model, modes=("S",))["S"]
    out["climb_rate_available"] = cc.vz_max
    return {k: float(v) for k, v in out.items()}


@dataclass(frozen=True)
class PerfAnalysis:
    """Picklable Monte Carlo analysis function: ``(params, sample, seed) -> outputs``.

    Entries of ``sample`` named ``perf.<field>`` override fields of the base
    :class:`PerfConfig` (e.g. ``perf.kappa``).
    """

    config: PerfConfig = dataclasses.field(default_factory=PerfConfig)

    def __call__(
        self, params: VehicleParams, sample: Mapping[str, float], seed: int = 0
    ) -> dict[str, float]:
        over = {k[5:]: float(v) for k, v in sample.items() if k.startswith("perf.")}
        return analyze_performance(params, self.config.replace(**over))


def sensitivity_table(params: VehicleParams, config: PerfConfig | None = None) -> pd.DataFrame:
    """One-at-a-time sensitivity of the headline numbers (hover, best endurance, best range).

    Rows: ISA + dT (density), battery temperature, payload mass and headwind
    (headwind only changes the best-range columns).
    """
    cfg = config or PerfConfig()
    m0 = params.mass_properties.mass
    cases: list[tuple[str, float, PerfConfig, float | None, float]] = []
    for d_t in (-20.0, -10.0, 0.0, 10.0, 20.0):
        cases.append(("isa_dT_K", d_t, cfg.replace(delta_t=d_t), None, 0.0))
    for alt in (0.0, 1000.0, 2000.0, 3000.0):
        cases.append(("altitude_m", alt, cfg.replace(altitude_m=alt), None, 0.0))
    for temp in (0.0, 10.0, 25.0, 40.0):
        cases.append(("battery_temp_C", temp, cfg.replace(battery_temp_c=temp), None, 0.0))
    for dm in (0.0, 0.02, 0.04, 0.06):
        cases.append(("payload_kg", dm, cfg, m0 + dm, 0.0))
    for w in (-5.0, 0.0, 5.0, 10.0):
        cases.append(("headwind_ms", w, cfg, None, w))
    rows = []
    for name, val, c, mass, w in cases:
        model = TrimModel(params, c, mass)
        bat = params.battery
        hover = model.solve(0.0)
        be = best_endurance_speed(model)
        br = best_range_speed(model, headwind=w)
        t_br = endurance_s(bat, br.power, c)
        rows.append(
            {
                "factor": name,
                "value": val,
                "rho": model.rho,
                "hover_power_w": hover.p_electrical,
                "hover_endurance_min": endurance_s(bat, hover.p_electrical, c) / 60.0,
                "v_best_endurance": be.speed,
                "best_endurance_min": endurance_s(bat, be.power, c) / 60.0,
                "v_best_range": br.speed,
                "best_range_km": (br.speed - w) * t_br / 1000.0,
                "thrust_margin": hover.thrust_margin,
            }
        )
    return pd.DataFrame(rows)
