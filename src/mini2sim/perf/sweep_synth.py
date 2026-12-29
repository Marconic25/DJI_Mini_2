"""Simulated speed sweep flown like the flight plan, as a DJI-like log (truth tests, demos).

The plan (``docs/flight_day_runbook.md``): a hover on four headings (15 s each, 90 deg yaw
turns between them, for the attitude offset), then out-and-back legs at ground speeds
6, 12, 2, 10, 4, 14, 8 m/s (interleaved so that a slow drift of the battery or the wind does
not look like a trend with speed) and 6 m/s again as a drift check.  Legs last 20 s in C/N and
25 s in S (8 m/s and faster).  Optional extras: light Dryden turbulence and a body-fixed
roll/pitch offset added to the logged attitude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: truth of the synthetic sweep: drag +20 %, rotor drag -30 %, a stronger induced/profile power,
#: speed limits of the calibrated model (C / N / S); mass equal to the nominal take-off mass
SWEEP_TRUTH_OVERRIDES: dict = {
    "aero": {"cda": [0.0078, 0.0096, 0.024], "rotor_drag_k": 3.5e-6},
    "rotor": {"kappa": 1.25, "k_mu": 5.5},
    "autopilot": {"modes": {"C": {"max_speed_h": 6.0}, "N": {"max_speed_h": 7.6},
                            "S": {"max_speed_h": 15.4}}},
}  # fmt: skip
#: flight-plan order of the leg pairs (ground speed, m/s); the last 6 is the drift check
SWEEP_SPEEDS = (6.0, 12.0, 2.0, 10.0, 4.0, 14.0, 8.0, 6.0)
#: modes of the plan: up to 4 m/s in C, 6 m/s in N, 8 m/s and faster in S
PLAN_MODES = {2.0: "C", 4.0: "C", 6.0: "N"}
HOVER_HEADINGS = 4


def sweep_mode(v: float) -> str:
    """Flight mode of the plan for ground speed ``v`` (S from 8 m/s)."""
    return PLAN_MODES.get(float(v), "S")


def leg_seconds(mode: str, c_n: float = 20.0, s: float = 25.0) -> float:
    """Leg duration of the plan: 20 s in C/N, 25 s in S (longer transient at high speed)."""
    return s if mode == "S" else c_n


def _hover_inputs(hover_s: float) -> list[dict]:
    """Hover on four headings 90 deg apart and turn back to the start heading."""
    out: list[dict] = []
    for _ in range(HOVER_HEADINGS):
        out += [
            {"do": "hold", "dur": hover_s, "kind": "hover", "mode": "N"},
            {"do": "turn", "angle_deg": 90.0, "rest": 4.0, "mode": "N"},
        ]
    return out


def _wind_entries(speed: float, from_deg: float, w20: float, seed: int, height: float):
    """Constant wind, plus light Dryden turbulence when ``w20 > 0`` (as the test design)."""
    out = [{"type": "constant", "speed": speed, "from_deg": from_deg}]
    if w20 > 0:
        to_deg = (from_deg + 180.0) % 360.0  # turbulence axes along the mean wind
        out.append({"type": "dryden", "w20": w20, "altitude": height, "airspeed": 8.0,
                    "dt": 0.01, "seed": seed + 101, "heading_deg": to_deg})  # fmt: skip
    return out


def sweep_scenario(
    speeds=SWEEP_SPEEDS,
    wind_speed: float = 3.0,
    wind_from_deg: float = 180.0,
    hover_s: float = 15.0,
    height: float = 30.0,
    seed: int = 3,
    w20: float = 0.0,
    leg_s: tuple[float, float] = (20.0, 25.0),
) -> dict:
    """Scenario dict of the planned sweep (multi-heading hover, interleaved out-and-back legs).

    The stick amplitude of each leg inverts the controller's stick law ``V = V_max (|u| - db) /
    (1 - db)`` (dead band ``db``, no expo) so that the commanded *ground* speed is ``v``; the
    pilot only uses forward stick (the segmenter accepts only ``rc_pitch > 0`` cruises) and turns
    with a full yaw step.
    """
    from mini2sim.sim.scenario import apply_overrides
    from mini2sim.vehicle.params import load_params

    p = apply_overrides(load_params(), SWEEP_TRUTH_OVERRIDES)
    db = p.autopilot.stick_deadband
    inputs = _hover_inputs(hover_s)
    for v in speeds:
        m = sweep_mode(v)
        amp = db + (v / p.autopilot.modes[m].max_speed_h) * (1.0 - db)
        for _ in range(2):
            inputs += [
                {"do": "cruise", "amp": float(amp), "dur": leg_seconds(m, *leg_s), "mode": m},
                {"do": "hold", "dur": 6.0, "mode": m},
                {"do": "turn", "angle_deg": 180.0, "rest": 5.0, "mode": m},
            ]
    return {
        "name": "speed_sweep", "seed": seed, "initial": {"height": height, "soc": 0.95},
        "vehicle": {"overrides": SWEEP_TRUTH_OVERRIDES},
        "wind": _wind_entries(wind_speed, wind_from_deg, w20, seed, height),
        "inputs": inputs, "output_rate_hz": 10,
    }  # fmt: skip


def synthetic_sweep(
    noise_seed: int = 5, offset_deg: tuple[float, float] = (0.0, 0.0), **kw
) -> tuple[pd.DataFrame, object, dict]:
    """Simulated sweep as a DJI-like log: ``(log, truth_params, scenario)``.

    Full 6-DoF simulator of the truth vehicle (:data:`SWEEP_TRUTH_OVERRIDES`), sensor model of
    :func:`mini2sim.sim.synthetic.make_synthetic_log` (10 Hz, quantised attitude and speeds,
    battery fields held at 2 Hz with 0.1 A current noise).  ``offset_deg = (roll, pitch)`` is
    added to the logged attitude (a body-fixed mounting/levelling error of the attitude
    estimate).  ``kw`` goes to :func:`sweep_scenario`.
    """
    from mini2sim.sim.scenario import apply_overrides, run_scenario
    from mini2sim.sim.synthetic import SensorNoise, make_synthetic_log
    from mini2sim.vehicle.params import load_params

    sc = sweep_scenario(**kw)
    df = make_synthetic_log(run_scenario(sc), 10.0, SensorNoise(), seed=noise_seed)
    df["roll"] = df["roll"] + np.radians(offset_deg[0])
    df["pitch"] = df["pitch"] + np.radians(offset_deg[1])
    return df, apply_overrides(load_params(), SWEEP_TRUTH_OVERRIDES), sc
