"""Scenario files (YAML) and :func:`run_scenario`.

A scenario fully specifies a simulated flight: vehicle (nominal parameters plus
optional overrides), initial condition, environment (ISA offset, home altitude, wind),
input schedule (sticks and flight modes), duration and output rates.  Packaged
scenarios live in ``mini2sim/sim/scenarios/*.yaml``; see ``docs/simulator.md``.

Schema (all keys optional except ``inputs``; defaults in brackets)::

    name: str
    description: str
    seed: int                    # [0] seeds Dryden turbulence (unless a wind entry has its own)
    vehicle:
      params: path/to/params.yaml          # [packaged nominal]
      overrides: {section: {field: value}} # e.g. {rotor: {kt: 6.5e-7}}
    sim: {dt: 0.002, autopilot_rate_hz: 125, truth_rate_hz: 100, fused: true}
    environment: {home_altitude: 0.0, atmosphere_dT: 0.0}
    initial: {height: 10.0, north: 0, east: 0, yaw_deg: 0, speed_ned: [0,0,0],
              soc: 1.0, on_ground: false}
    wind:                                   # list, summed
      - {type: constant, speed: 3.0, from_deg: 270}          # or ned: [n, e, d]
      - {type: shear, speed: 3.0, from_deg: 270, h_ref: 10, alpha: 0.143}
      - {type: dryden, w20: 2.0, altitude: 30, airspeed: 5, dt: 0.01, seed: 7}
    inputs: [actions]                       # see below
    duration: float                         # [length of the input schedule]
    output_rate_hz: 10                      # rate of the log produced by the helpers
    noise: {...}                            # SensorNoise overrides for make_synthetic_log

Input actions (each ``mode`` defaults to the last mode given, initially ``N``)::

    {do: hold, dur: 60, kind: hover}
    {do: step, axis: rc_pitch, amp: 0.5, dur: 4, rest: 6}
    {do: step, axis: rc_pitch, amps: [0.25, 0.5, 1.0], both_signs: true, dur: 4, rest: 6}
    {do: doublet, axis: rc_roll, amp: 0.5, pulse: 1.5, rest: 6}
    {do: 3211, axis: rc_pitch, amp: 0.5, unit: 1.0, rest: 6}
    {do: ramp, axis: rc_pitch, from: 0, to: 1, dur: 20}
    {do: cruise, amp: 0.5, dur: 14}
    {do: climb, amp: -1.0, dur: 8}
    {do: turn, angle_deg: 180, rest: 6}
    {do: multi, profile: {rc_pitch: [0.5, 0.5], rc_yaw: [0.3, 0.3]}, dur: 5}
    {do: legs, amps: [0.25, 0.5], rest: 8}  # out-and-back legs with 180 deg turns
    {do: test_plan}                         # all cards (FT-01..FT-07), see inputs.test_plan_actions
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mini2sim.env.wind import CompositeWind, ConstantWind, DrydenTurbulence, PowerLawShear
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import VehicleParams, load_params, params_from_dict, params_to_dict

from . import inputs as inp
from .simulator import SimResult, Simulator

SCENARIO_DIR = Path(__file__).parent / "scenarios"


# ---------------------------------------------------------------------- loading
def list_scenarios() -> list[str]:
    """Names of the packaged scenarios."""
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def load_scenario(spec: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Return the scenario dict for a packaged name, a YAML path or a mapping (copied)."""
    if isinstance(spec, Mapping):
        return copy.deepcopy(dict(spec))
    path = Path(spec)
    if not path.suffix and (SCENARIO_DIR / f"{path.name}.yaml").exists():
        path = SCENARIO_DIR / f"{path.name}.yaml"
    elif not path.exists() and (SCENARIO_DIR / path.name).exists():
        path = SCENARIO_DIR / path.name
    with open(path, encoding="utf-8") as fh:
        out = yaml.safe_load(fh)
    if not isinstance(out, dict):
        raise ValueError(f"scenario {path} is not a mapping")
    out.setdefault("name", path.stem)
    return out


# ---------------------------------------------------------------------- builders
def _deep_update(base: dict, upd: Mapping) -> dict:
    for k, v in upd.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def apply_overrides(params: VehicleParams, overrides: Mapping[str, Any] | None) -> VehicleParams:
    """Copy of ``params`` with nested ``{section: {field: value}}`` overrides applied."""
    if not overrides:
        return params
    d = params_to_dict(params)
    unknown = [k for k in overrides if k not in d]
    if unknown:
        raise ValueError(f"unknown parameter sections in overrides: {unknown}")
    return params_from_dict(_deep_update(d, overrides))


def build_vehicle(spec: Mapping[str, Any]) -> Mini2Vehicle:
    v = spec.get("vehicle", {}) or {}
    params = load_params(v.get("params"))
    return Mini2Vehicle(apply_overrides(params, v.get("overrides")))


def _wind_ned(entry: Mapping[str, Any]) -> np.ndarray:
    if "ned" in entry:
        return np.asarray(entry["ned"], dtype=float)
    return ConstantWind.from_speed_direction(
        float(entry["speed"]), float(entry["from_deg"])
    ).wind_ned


def build_wind(entries, seed: int = 0):
    """Wind model (or None) from the ``wind`` list of a scenario."""
    if not entries:
        return None
    if isinstance(entries, Mapping):
        entries = [entries]
    models = []
    for i, e in enumerate(entries):
        kind = e["type"]
        if kind == "constant":
            models.append(ConstantWind(_wind_ned(e)))
        elif kind == "shear":
            models.append(
                PowerLawShear(
                    _wind_ned(e),
                    h_ref=float(e.get("h_ref", 10.0)),
                    alpha=float(e.get("alpha", 1.0 / 7.0)),
                    h_min=float(e.get("h_min", 1.0)),
                )
            )
        elif kind == "dryden":
            heading = np.deg2rad(float(e.get("heading_deg", 0.0)))
            models.append(
                DrydenTurbulence.low_altitude(
                    float(e.get("altitude", 30.0)),
                    float(e["w20"]),
                    float(e.get("airspeed", 5.0)),
                    float(e.get("dt", 0.01)),
                    seed=int(e.get("seed", seed + i)),
                    heading_rad=heading,
                )
            )
        else:
            raise ValueError(f"unknown wind type {kind!r}")
    return models[0] if len(models) == 1 else CompositeWind(*models)


def build_actions(items, params: VehicleParams) -> list[inp.Action]:
    """Expand the ``inputs`` list of a scenario into actions."""
    acts: list[inp.Action] = []
    mode = "N"
    for it in items:
        it = dict(it)
        do = it.pop("do")
        mode = it.pop("mode", mode)
        rest = float(it.get("rest", 0.0))
        if do == "hold":
            acts.append(inp.hold(float(it["dur"]), mode, it.get("kind", "rest")))
        elif do == "step":
            amps = it.get("amps", [it["amp"]] if "amp" in it else None)
            if amps is None:
                raise ValueError("step needs amp or amps")
            signs = (1.0, -1.0) if it.get("both_signs") else (1.0,)
            for a in amps:
                for s in signs:
                    acts += inp.step(it["axis"], s * float(a), float(it["dur"]), mode, rest)
        elif do == "doublet":
            acts += inp.doublet(it["axis"], float(it["amp"]), float(it["pulse"]), mode, rest)
        elif do == "3211":
            acts += inp.three_two_one_one(
                it["axis"], float(it["amp"]), float(it["unit"]), mode, rest
            )
        elif do == "ramp":
            acts.append(
                inp.ramp(it["axis"], float(it["from"]), float(it["to"]), float(it["dur"]), mode)
            )
            if rest:
                acts.append(inp.hold(rest, mode))
        elif do == "cruise":
            acts.append(inp.cruise(float(it["amp"]), float(it.get("dur", 14.0)), mode))
            if rest:
                acts.append(inp.hold(rest, mode))
        elif do == "climb":
            acts.append(inp.climb(float(it["amp"]), float(it.get("dur", 8.0)), mode))
            if rest:
                acts.append(inp.hold(rest, mode))
        elif do == "turn":
            acts += inp.turn(float(it["angle_deg"]), mode, params, float(it.get("amp", 1.0)), rest)
        elif do == "multi":
            prof = {a: tuple(map(float, v)) for a, v in it["profile"].items()}
            acts.append(inp.multi(prof, float(it["dur"]), mode, it.get("kind", "free")))
            if rest:
                acts.append(inp.hold(rest, mode))
        elif do == "legs":
            for amp in it["amps"]:
                for _ in range(2):
                    acts.append(inp.cruise(float(amp), float(it.get("dur", 14.0)), mode))
                    acts.append(inp.hold(float(it.get("rest", 8.0)), mode))
                    acts += inp.turn(180.0, mode, params, rest=float(it.get("turn_rest", 6.0)))
        elif do == "test_plan":
            acts += inp.test_plan_actions(
                params,
                hover_dur=float(it.get("hover_dur", 61.7)),
                final_hover=float(it.get("final_hover", 30.0)),
                modes=tuple(it.get("modes", ("N", "S"))),
            )
        else:
            raise ValueError(f"unknown input action {do!r}")
    return acts


def build_schedule(spec: Mapping[str, Any], params: VehicleParams) -> inp.Schedule:
    acts = build_actions(spec["inputs"], params)
    return inp.Schedule.from_actions(acts, float(spec.get("rise_time", inp.DEFAULT_RISE_TIME)))


def build_simulator(spec: Mapping[str, Any]) -> Simulator:
    sim = spec.get("sim", {}) or {}
    env = spec.get("environment", {}) or {}
    return Simulator(
        build_vehicle(spec),
        wind=build_wind(spec.get("wind"), int(spec.get("seed", 0))),
        atmosphere_dT=float(env.get("atmosphere_dT", 0.0)),
        dt=float(sim.get("dt", 0.002)),
        autopilot_rate_hz=float(sim.get("autopilot_rate_hz", 125.0)),
        home_altitude=float(env.get("home_altitude", 0.0)),
        fused=bool(sim.get("fused", True)),
    )


def run_scenario(spec: str | Path | Mapping[str, Any]) -> SimResult:
    """Run a scenario (packaged name, YAML path or dict) and return the :class:`SimResult`.

    ``result.meta['scenario']`` holds the resolved scenario dict, ``result.meta['schedule']``
    the :class:`~mini2sim.sim.inputs.Schedule` (truth labels via ``.segments()``),
    and ``result.meta['output_rate_hz']`` the requested log rate.
    """
    sc = load_scenario(spec)
    simulator = build_simulator(sc)
    params = simulator.vehicle.params
    schedule = build_schedule(sc, params)
    init = sc.get("initial", {}) or {}
    x0 = simulator.initial_state(
        height=float(init.get("height", 10.0)),
        pos_ne=(float(init.get("north", 0.0)), float(init.get("east", 0.0))),
        yaw=float(np.deg2rad(init.get("yaw_deg", 0.0))),
        vel_ned=tuple(init.get("speed_ned", (0.0, 0.0, 0.0))),
        soc=float(init.get("soc", 1.0)),
        on_ground=bool(init.get("on_ground", False)),
    )
    period = simulator.substeps * simulator.dt
    duration = float(sc.get("duration", schedule.duration))
    duration = round(duration / period) * period
    # extend the schedule's last value if the scenario is longer (sample() clamps at the end)
    truth_rate = float((sc.get("sim", {}) or {}).get("truth_rate_hz", 100.0))
    res = simulator.run(
        duration,
        schedule,
        x0=x0,
        record_rate_hz=truth_rate,
        truth_params={"scenario": sc.get("name"), "seed": int(sc.get("seed", 0))},
    )
    res.meta.update(
        scenario=sc,
        schedule=schedule,
        output_rate_hz=float(sc.get("output_rate_hz", 10.0)),
        seed=int(sc.get("seed", 0)),
    )
    return res
