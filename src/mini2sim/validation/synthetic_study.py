# ruff: noqa: E501
"""Synthetic stand-in for the real-flight campaign: truth vehicle, identification, validation.

The workflow that will be applied to real DJI logs is exercised end to end on data the simulator
produces from a *known, perturbed truth vehicle*:

1. ``truth``: the nominal parameters perturbed by :data:`TRUTH_OVERRIDES` (drag area +-20 %, rotor
   drag -30 %, mass +5 %, velocity-loop bandwidth +20 %, battery capacity -5 %) -- unknown to the
   identification, which starts from the nominal file and only sees logs and the measured mass;
2. identification flight: ``full_test_plan`` (or a reduced plan for fast tests) in constant wind,
   10 Hz, noise-free and with the DJI-like sensor model of :mod:`mini2sim.sim.synthetic`;
3. :func:`mini2sim.sysid.identify` -> :func:`to_vehicle_params`;
4. held-out validation flight: ``free_validation_flight`` (same wind plus Dryden turbulence the
   identification never saw) replayed with the *identified* parameters and the *identified* wind.

Everything is cached per process, so the tests and the report generator share one run.
"""

from __future__ import annotations

import copy
import functools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mini2sim.env.atmosphere import atmosphere
from mini2sim.sim.scenario import apply_overrides, load_scenario, run_scenario
from mini2sim.sim.simulator import SimResult
from mini2sim.sim.synthetic import SensorNoise, make_synthetic_log
from mini2sim.sysid import IdentificationConfig, IdentificationResult, identify, to_vehicle_params
from mini2sim.vehicle.params import G0, RHO0, VehicleParams, load_params

#: Perturbations of the nominal vehicle that define the truth (``vehicle.overrides`` of a scenario).
TRUTH_OVERRIDES: dict = {
    "aero": {
        "cda": [0.0065 * 1.2, 0.0080 * 1.2, 0.0200 * 1.2],  # drag area +20 %
        "rotor_drag_k": 5.0e-6 * 0.7,  # rotor drag -30 %
    },
    "mass_properties": {"mass": 0.242 * 1.05},  # +5 % (e.g. an accessory)
    "autopilot": {"vel_h_wn": 1.6 * 1.2},  # horizontal velocity-loop bandwidth +20 %
    "battery": {"capacity_mah": 2250.0 * 0.95},  # -5 % (aged pack)
}
#: Mean wind of the identification and validation flights [m/s, from_deg].
WIND_SPEED, WIND_FROM_DEG = 2.0, 250.0
STICK_DEADBAND = 0.03  # nominal controller dead-band, a (documented) input of the identification
ID_NOISE_SEED, VAL_NOISE_SEED = 1, 11

#: Reduced identification plan (about 200 s) for the fast tests: N mode, pitch steps and cruise legs.
REDUCED_INPUTS: list[dict] = [
    {"do": "hold", "dur": 20.0, "kind": "hover", "mode": "N"},
    {"do": "step", "axis": "rc_pitch", "amps": [0.5, 1.0], "both_signs": True, "dur": 4.0, "rest": 5.0},
    {"do": "legs", "amps": [0.5, 1.0], "dur": 12.0, "rest": 6.0, "turn_rest": 4.0},
]  # fmt: skip


def truth_params() -> VehicleParams:
    """The perturbed truth vehicle."""
    return apply_overrides(load_params(), TRUTH_OVERRIDES)


def truth_wind_ned() -> tuple[float, float]:
    """Mean wind (north, east) [m/s] the air moves towards."""
    to = np.radians(WIND_FROM_DEG + 180.0)
    return float(WIND_SPEED * np.cos(to)), float(WIND_SPEED * np.sin(to))


def identification_scenario(plan: str = "full") -> dict:
    """Scenario dict of the identification flight: ``plan`` = ``'full'`` or ``'reduced'``."""
    sc = load_scenario("full_test_plan")
    if plan == "reduced":
        sc["name"] = "reduced_test_plan"
        sc["inputs"] = copy.deepcopy(REDUCED_INPUTS)
    elif plan != "full":
        raise ValueError("plan must be 'full' or 'reduced'")
    sc["vehicle"] = {"overrides": copy.deepcopy(TRUTH_OVERRIDES)}
    sc["wind"] = [{"type": "constant", "speed": WIND_SPEED, "from_deg": WIND_FROM_DEG}]
    return sc


def validation_scenario(max_duration: float | None = None) -> dict:
    """``free_validation_flight`` from the truth vehicle (optionally cut to ``max_duration`` s)."""
    sc = load_scenario("free_validation_flight")
    sc["vehicle"] = {"overrides": copy.deepcopy(TRUTH_OVERRIDES)}
    if max_duration is not None:
        sc["duration"] = float(max_duration)
    return sc


def hover_endurance_scenario(duration: float = 240.0, soc: float = 0.6) -> dict:
    """Hover from the truth vehicle at the given SOC (VAL-REQ-002 synthetic data), calm air."""
    return {
        "name": "hover_endurance",
        "vehicle": {"overrides": copy.deepcopy(TRUTH_OVERRIDES)},
        "initial": {"height": 30.0, "soc": soc},
        "inputs": [{"do": "hold", "dur": float(duration), "kind": "hover", "mode": "N"}],
        "output_rate_hz": 10,
    }


def identification_config(**kw) -> IdentificationConfig:
    """Identification settings for the synthetic study (body-axis drag, known dead-band)."""
    base = dict(
        drag_body_axes=True,
        response_stick_deadband=STICK_DEADBAND,
        drag_n_boot=0,
        response_n_boot=0,
        rho=float(atmosphere(40.0).rho),
        seed=0,
    )
    base.update(kw)
    return IdentificationConfig(**base)


@dataclass
class Study:
    """All artefacts of one synthetic study run."""

    plan: str
    truth: VehicleParams
    base: VehicleParams
    mass_kg: float
    id_res: SimResult
    val_res: SimResult
    id_logs: dict[str, pd.DataFrame] = field(default_factory=dict)  # 'clean' / 'noisy'
    val_logs: dict[str, pd.DataFrame] = field(default_factory=dict)
    ident: dict[str, IdentificationResult] = field(default_factory=dict)
    params: dict[str, VehicleParams] = field(default_factory=dict)
    wind: dict[str, tuple[float, float]] = field(default_factory=dict)


@functools.lru_cache(maxsize=4)
def run_study(
    plan: str = "reduced",
    val_duration: float | None = None,
    variants: tuple[str, ...] = ("clean", "noisy"),
    n_boot: int = 0,
) -> Study:
    """Simulate, identify and map to vehicle parameters (cached; see the module docstring)."""
    truth = truth_params()
    base = load_params()
    id_res = run_scenario(identification_scenario(plan))
    val_res = run_scenario(validation_scenario(val_duration))
    st = Study(plan, truth, base, truth.mass, id_res, val_res)
    noise = SensorNoise()
    for v in variants:
        if v == "clean":
            st.id_logs[v] = id_res.to_flight_log(10.0)
            st.val_logs[v] = val_res.to_flight_log(10.0)
        else:
            st.id_logs[v] = make_synthetic_log(id_res, 10.0, noise, seed=ID_NOISE_SEED)
            st.val_logs[v] = make_synthetic_log(val_res, 10.0, noise, seed=VAL_NOISE_SEED)
        extra = {"response_models": ("so_lim",)} if plan == "reduced" else {}
        cfg = identification_config(drag_n_boot=n_boot, response_n_boot=n_boot, **extra)
        res = identify([st.id_logs[v]], truth.mass, cfg, names=[f"synthetic_{plan}_{v}"])
        st.ident[v] = res
        st.params[v] = to_vehicle_params(res, base)
        w = res.drag.wind[0]
        st.wind[v] = (w[0].value, w[1].value)
    return st


# ------------------------------------------------------------------------------ truth values
def truth_hover_speed(p: VehicleParams, rho: float = RHO0) -> float:
    """Hover rotor speed [rad/s] of parameters ``p`` at density ``rho``."""
    return float(np.sqrt(p.mass * G0 / (4.0 * p.rotor.kt * rho / RHO0)))


def truth_table(st: Study, variant: str) -> pd.DataFrame:
    """Truth versus identified for the quantities that have a truth value in the model.

    Columns: ``name``, ``kind`` (``direct`` = the identified quantity is a model parameter;
    ``derived`` = a function of model parameters, computed from the truth parameters),
    ``truth``, ``value``, ``std``, ``err_pct``, ``z`` (error in sigma), ``unit``, ``note``.
    """
    from mini2sim.validation.metrics import hover_power

    res = st.ident[variant]
    p = res.parameters
    t = st.truth
    rho = res.config.rho
    w_h = truth_hover_speed(t, rho)
    wn, we = truth_wind_ned()
    rows: list[tuple] = []

    def add(name, key, truth, kind, unit, note=""):
        if key in p:
            rows.append((name, key, kind, truth, p[key].value, p[key].std, unit, note))

    add("CdA_x", "drag.cda_x", t.aero.cda[0], "direct", "m^2")
    add(
        "k_lin = k_d sum(omega_hover)",
        "drag.k_lin",
        t.aero.rotor_drag_k * 4.0 * w_h,
        "derived",
        "N/(m/s)",
        "rotor drag at the hover rotor speed",
    )
    add("wind north", "wind.log0.north", wn, "direct", "m/s", "scenario wind")
    add("wind east", "wind.log0.east", we, "direct", "m/s", "scenario wind")
    add("battery capacity", "battery.capacity_ah", t.battery.capacity_mah / 1000.0, "direct", "Ah")
    add("R_int", "battery.r_int", t.battery.internal_resistance, "direct", "ohm")
    add(
        "hover power",
        "hover.power",
        hover_power(t, rho, (wn, we)),
        "derived",
        "W",
        "truth model, hover in the scenario wind",
    )
    for m, lim in t.autopilot.modes.items():
        add(f"{m} max speed K (cruise)", f"cruise.{m}.K", lim.max_speed_h, "direct", "m/s")
        for ch in ("pitch", "roll"):
            add(f"{m} {ch} K (steps)", f"response.{m}/{ch}.K", lim.max_speed_h, "direct", "m/s")
        add(f"{m} K_up", f"response.{m}/throttle.K_up", lim.max_climb, "direct", "m/s")
        add(f"{m} K_dn", f"response.{m}/throttle.K_dn", lim.max_descent, "direct", "m/s")
        add(
            f"{m} yaw K",
            f"response.{m}/yaw.K",
            float(np.radians(lim.max_yaw_rate_deg_s)),
            "direct",
            "rad/s",
        )
    df = pd.DataFrame(
        rows, columns=["name", "key", "kind", "truth", "value", "std", "unit", "note"]
    )
    df["err_pct"] = 100.0 * (df["value"] - df["truth"]) / df["truth"]
    df["z"] = (df["value"] - df["truth"]) / df["std"].where(df["std"] > 0, np.nan)
    return df


# ------------------------------------------------------------------------------ closed loop
#: manoeuvres (calm air, mode N) used to compare the closed-loop response of two parameter sets
CLOSED_LOOP_CASES: dict[str, tuple[str, list[dict]]] = {
    "pitch 0.5": ("u", [{"do": "hold", "dur": 2.0, "kind": "hover", "mode": "N"},
                        {"do": "step", "axis": "rc_pitch", "amp": 0.5, "dur": 6.0, "rest": 4.0}]),
    "roll 0.5": ("v", [{"do": "hold", "dur": 2.0, "kind": "hover", "mode": "N"},
                       {"do": "step", "axis": "rc_roll", "amp": 0.5, "dur": 6.0, "rest": 4.0}]),
    "throttle 0.5": ("climb", [{"do": "hold", "dur": 2.0, "kind": "hover", "mode": "N"},
                               {"do": "step", "axis": "rc_throttle", "amp": 0.5, "dur": 4.0, "rest": 4.0}]),
    "yaw 0.5": ("r", [{"do": "hold", "dur": 2.0, "kind": "hover", "mode": "N"},
                      {"do": "step", "axis": "rc_yaw", "amp": 0.5, "dur": 4.0, "rest": 4.0}]),
}  # fmt: skip


def simulate_params(params: VehicleParams, inputs: list[dict], height: float = 30.0) -> SimResult:
    """Calm-air simulation of ``inputs`` (scenario input actions) with parameters ``params``."""
    from mini2sim.sim.scenario import build_schedule
    from mini2sim.sim.simulator import Simulator
    from mini2sim.vehicle import Mini2Vehicle

    sim = Simulator(Mini2Vehicle(params))
    sch = build_schedule({"inputs": inputs}, params)
    period = sim.substeps * sim.dt
    dur = round(sch.duration / period) * period
    return sim.run(dur, sch, x0=sim.initial_state(height=height), record_rate_hz=50.0)


def _signal(res: SimResult, name: str) -> tuple[np.ndarray, np.ndarray]:
    tr = res.truth
    y = -tr["vel_d"].to_numpy() if name == "climb" else tr[name].to_numpy()
    return tr["t"].to_numpy(), y


@functools.lru_cache(maxsize=8)
def _truth_case(case: str) -> tuple[np.ndarray, np.ndarray]:
    return _signal(
        simulate_params(truth_params(), CLOSED_LOOP_CASES[case][1]), CLOSED_LOOP_CASES[case][0]
    )


def closed_loop_comparison(params: VehicleParams, cases=None) -> pd.DataFrame:
    """Closed-loop response of ``params`` against the truth vehicle on step manoeuvres.

    For each case the same stick history is flown by both vehicles; the table gives the peak of
    the truth response, the peak and RMS of the difference and both as a percentage of the truth
    peak.  This is the test of the *effective* parameters (closed-loop gains, accelerations
    limits) whose truth is not a model parameter.
    """
    rows = []
    for case in cases or CLOSED_LOOP_CASES:
        name, inputs = CLOSED_LOOP_CASES[case]
        t, y_t = _truth_case(case)
        _, y_i = _signal(simulate_params(params, inputs), name)
        d = y_i - y_t
        peak = float(np.max(np.abs(y_t - y_t[0])))
        rows.append(
            {
                "case": case,
                "signal": name,
                "truth_peak": peak,
                "err_peak": float(np.max(np.abs(d))),
                "err_rms": float(np.sqrt(np.mean(d**2))),
                "err_peak_pct": 100.0 * float(np.max(np.abs(d))) / peak,
                "err_rms_pct": 100.0 * float(np.sqrt(np.mean(d**2))) / peak,
            }
        )
    return pd.DataFrame(rows).set_index("case")


def measured_tau_eq(params: VehicleParams, channel: str = "pitch", amp: float = 0.2) -> float:
    """Equivalent first-order time constant of the simulated closed loop [s].

    Mean residence time ``tau_eq = int (1 - y/y_ss) dt`` of a small stick step (amplitude below
    every limit, calm air), minus the half stick-slew time; this is the simulator-measured truth
    of the *effective* ``tau_eq`` reported by :mod:`mini2sim.sysid.response`.
    """
    sig = {
        "pitch": ("rc_pitch", "u"),
        "roll": ("rc_roll", "v"),
        "throttle": ("rc_throttle", "climb"),
    }
    axis, name = sig[channel]
    inputs = [
        {"do": "hold", "dur": 2.0, "kind": "hover", "mode": "N"},
        {"do": "step", "axis": axis, "amp": amp, "dur": 14.0, "rest": 0.0},
    ]
    res = simulate_params(params, inputs)
    t, y = _signal(res, name)
    i0 = int(np.searchsorted(t, 2.0))
    y = y - np.mean(y[: i0 - 5])
    seg = slice(i0, int(np.searchsorted(t, 16.0)))
    y_ss = float(np.mean(y[int(np.searchsorted(t, 14.0)) : seg.stop]))
    integral = float(np.trapezoid(1.0 - y[seg] / y_ss, t[seg]))
    return integral - 0.5 * amp * 0.15  # stick slew: full stick in 0.15 s
