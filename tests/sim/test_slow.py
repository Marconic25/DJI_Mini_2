"""Long-running simulator tests (marked slow): full test plan, run time, all scenarios."""

import time

import numpy as np
import pytest

from mini2sim.logs.schema import validate_flight_log
from mini2sim.logs.segment import segment_flight
from mini2sim.sim import scenario as sc
from mini2sim.sim.synthetic import SensorNoise, make_synthetic_log


@pytest.mark.slow
@pytest.mark.req("LOG-REQ-002", "LOG-REQ-003", "SIM-REQ-030")
def test_full_test_plan_synthetic_log_segments_completely():
    res = sc.run_scenario("full_test_plan")
    truth = res.meta["schedule"].segments()
    assert len(truth) == 76 and res.duration > 900.0
    for seed, nz in ((0, SensorNoise()), (1, SensorNoise.none())):
        log = make_synthetic_log(res, 10.0, nz, seed=seed)
        validate_flight_log(log)
        found = segment_flight(log)
        moves = [s for s in found if s.kind != "hover"]
        assert [s.kind for s in moves] == [s.kind for s in truth]
        for tr, fo in zip(truth, moves, strict=True):
            assert abs(fo.t_start - tr.t_start) <= 0.5 and abs(fo.t_end - tr.t_end) <= 0.5
            assert fo.axis == tr.axis and fo.metadata["mode"] == tr.metadata["mode"]
        assert sum(s.kind == "hover" for s in found) == 2
        # opposite-heading leg pairs: courses differ by 180 deg
        legs = [s for s in found if s.kind == "cruise"]
        for a, b in zip(legs[0::2], legs[1::2], strict=True):
            d = np.angle(np.exp(1j * (b.metadata["course"] - a.metadata["course"])))
            assert abs(abs(d) - np.pi) < np.deg2rad(15.0)


@pytest.mark.slow
@pytest.mark.req("SIM-REQ-037")
def test_600s_scenario_runs_in_under_60s():
    spec = {
        "name": "perf",
        "initial": {"height": 30.0},
        "wind": [{"type": "dryden", "w20": 2.0, "altitude": 30.0, "seed": 1}],
        "inputs": [
            {"do": "hold", "dur": 20.0, "kind": "hover"},
            {"do": "legs", "amps": [0.25, 0.5, 0.75, 1.0], "dur": 14.0, "rest": 8.0},
            {"do": "step", "axis": "rc_roll", "amps": [0.5], "both_signs": True, "dur": 4.0,
             "rest": 6.0},
            {"do": "hold", "dur": 600.0 - 20 - 4 * 2 * 41.2 - 20.0, "kind": "rest"},
        ],
        "duration": 600.0,
    }  # fmt: skip
    t0 = time.perf_counter()
    res = sc.run_scenario(spec)
    wall = time.perf_counter() - t0
    assert res.duration == pytest.approx(600.0)
    print(f"600 s scenario: {wall:.1f} s wall")
    assert wall < 60.0


@pytest.mark.slow
@pytest.mark.req("SIM-REQ-030", "LOG-REQ-003")
@pytest.mark.parametrize("name", sorted(set(sc.list_scenarios()) - {"full_test_plan"}))
def test_every_packaged_scenario_runs_and_logs_validate(name):
    res = sc.run_scenario(name)
    assert np.isfinite(res.truth.drop(columns=["flight_mode"]).to_numpy(dtype=float)).all()
    assert res.truth["pos_d"].max() <= 1e-12
    validate_flight_log(res.to_flight_log(res.meta["output_rate_hz"]))
    validate_flight_log(make_synthetic_log(res, res.meta["output_rate_hz"], seed=2))
