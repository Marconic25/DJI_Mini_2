"""Shared (session-scoped) simulation runs for the simulator tests."""

import pytest

from mini2sim.sim.scenario import run_scenario

COMPACT_PLAN = {
    "name": "compact_plan",
    "seed": 11,
    "initial": {"height": 40.0},
    "inputs": [
        {"do": "hold", "dur": 12.0, "kind": "hover", "mode": "N"},
        {
            "do": "step",
            "axis": "rc_pitch",
            "amps": [0.5],
            "both_signs": True,
            "dur": 4.0,
            "rest": 6.0,
        },
        {
            "do": "step",
            "axis": "rc_roll",
            "amps": [0.5],
            "both_signs": True,
            "dur": 4.0,
            "rest": 6.0,
        },
        {
            "do": "step",
            "axis": "rc_throttle",
            "amps": [0.5],
            "both_signs": True,
            "dur": 3.0,
            "rest": 6.0,
        },
        {
            "do": "step",
            "axis": "rc_yaw",
            "amps": [0.5],
            "both_signs": True,
            "dur": 3.0,
            "rest": 6.0,
        },
        {"do": "legs", "amps": [0.5], "dur": 14.0, "rest": 8.0, "turn_rest": 6.0},
        {
            "do": "step",
            "axis": "rc_pitch",
            "amps": [1.0],
            "both_signs": True,
            "dur": 4.0,
            "rest": 6.0,
            "mode": "S",
        },
        {"do": "climb", "amp": 1.0, "dur": 8.0, "rest": 6.0, "mode": "N"},
        {"do": "climb", "amp": -1.0, "dur": 8.0, "rest": 6.0},
        {"do": "hold", "dur": 14.0, "kind": "hover"},
    ],
}


@pytest.fixture(scope="session")
def hover_result():
    return run_scenario("hover_60s")


@pytest.fixture(scope="session")
def takeoff_result():
    return run_scenario("takeoff_landing")


@pytest.fixture(scope="session")
def compact_result():
    """Compact test-plan flight (every manoeuvre kind, ~170 s)."""
    return run_scenario(COMPACT_PLAN)
