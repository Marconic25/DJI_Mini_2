"""Scenario files and run_scenario."""

import numpy as np
import pytest

from mini2sim.env.wind import CompositeWind, ConstantWind, DrydenTurbulence, PowerLawShear
from mini2sim.sim import scenario as sc
from mini2sim.vehicle import load_params

EXPECTED = {
    "hover_60s",
    "steps_pitch_N",
    "steps_pitch_S",
    "cruise_legs_N",
    "climb_descent",
    "full_test_plan",
    "free_validation_flight",
    "takeoff_landing",
}


def test_packaged_scenarios_are_listed_and_parse():
    assert EXPECTED <= set(sc.list_scenarios())
    params = load_params()
    for name in sc.list_scenarios():
        spec = sc.load_scenario(name)
        assert spec["name"] == name and spec.get("description")
        sched = sc.build_schedule(spec, params)
        assert sched.duration > 10.0
        sc.build_wind(spec.get("wind"), 0)
        assert sc.load_scenario(f"{name}.yaml")["name"] == name


@pytest.mark.req("SIM-REQ-030")
def test_run_hover_scenario_by_name_and_path(hover_result, tmp_path):
    assert hover_result.meta["scenario"]["name"] == "hover_60s"
    assert hover_result.meta["output_rate_hz"] == 10.0
    assert hover_result.meta["schedule"].duration == 60.0
    p = tmp_path / "mini.yaml"
    p.write_text(
        "name: mini\ninitial: {height: 12}\ninputs:\n  - {do: hold, dur: 2.0}\n"
        "  - {do: step, axis: rc_yaw, amp: 0.5, dur: 1.0, rest: 1.0}\n"
    )
    res = sc.run_scenario(p)
    assert res.duration == pytest.approx(4.0)
    assert res.truth["pos_d"].iloc[0] == pytest.approx(-12.0)
    assert res.truth["r"].abs().max() > 0.3
    assert res.meta["truth_params"]["scenario"] == "mini"


def test_wind_builder_types():
    assert sc.build_wind(None) is None
    w = sc.build_wind([{"type": "constant", "speed": 4.0, "from_deg": 270}])
    assert isinstance(w, ConstantWind)
    np.testing.assert_allclose(w.wind_ned, [0.0, 4.0, 0.0], atol=1e-12)  # from west -> towards east
    w = sc.build_wind(
        [
            {"type": "constant", "ned": [1, 0, 0]},
            {"type": "shear", "speed": 3, "from_deg": 0, "h_ref": 10, "alpha": 0.2},
            {"type": "dryden", "w20": 2.0, "altitude": 20, "seed": 4},
        ]
    )
    assert isinstance(w, CompositeWind)
    assert [type(m) for m in w.models] == [ConstantWind, PowerLawShear, DrydenTurbulence]
    with pytest.raises(ValueError):
        sc.build_wind([{"type": "tornado"}])


def test_param_overrides_change_the_vehicle():
    spec = {
        "vehicle": {"overrides": {"rotor": {"kt": 7.0e-7}, "motor": {"tau": 0.05}}},
        "inputs": [{"do": "hold", "dur": 1.0}],
    }
    veh = sc.build_vehicle(spec)
    assert veh.params.rotor.kt == 7.0e-7 and veh.params.motor.tau == 0.05
    assert veh.params.rotor.kq == load_params().rotor.kq  # others untouched
    with pytest.raises(ValueError):
        sc.apply_overrides(load_params(), {"warp_drive": {"x": 1}})
    res = sc.run_scenario({**spec, "initial": {"height": 5.0}})
    assert res.truth["w1"].iloc[0] < Simulator_hover_w()  # lower hover speed with larger kt
    assert res.meta["truth_params"]["vehicle"]["rotor"]["kt"] == 7.0e-7


def Simulator_hover_w():
    from mini2sim.vehicle import Mini2Vehicle

    return float(Mini2Vehicle().hover_trim()[0][0])


def test_bad_action_raises():
    with pytest.raises(ValueError):
        sc.build_actions([{"do": "backflip"}], load_params())
    with pytest.raises(ValueError):
        sc.build_actions([{"do": "step", "axis": "rc_pitch", "dur": 1.0}], load_params())
