"""End-to-end pipeline, provenance and parameter mapping (ID-REQ-001, -004, -005)."""

import numpy as np
import pytest
import yaml

from mini2sim.sysid.pipeline import (
    IdentificationConfig,
    identify,
    save_result,
    to_vehicle_params,
)
from mini2sim.vehicle.params import load_params, params_to_dict

from ._gen import BatteryTruth, DragTruth, cruise_log, response_log, standard_legs, step_schedule

MASS = 0.242
TRUTH_RESP = {
    "pitch": dict(model="so_lim", K=11.0, wn=1.5, zeta=0.9, a_pos=3.5),
    "roll": dict(model="so_lim", K=11.0, wn=1.7, zeta=0.95, a_pos=3.5),
    "throttle": dict(model="so_lim", K_up=3.2, K_dn=2.6, wn=2.8, zeta=0.9, a_pos=3.0, a_neg=2.5),
    "yaw": dict(model="fo_lim", K=1.2, tau=0.35, a_pos=8.0),
}


@pytest.fixture(scope="module")
def run():
    bt, tr = BatteryTruth(), DragTruth(cda_x=0.0072, k_lin=0.015)
    cruise, _ = cruise_log(
        standard_legs(modes=("N", "S")),
        wind=(1.5, -0.5),
        truth=tr,
        battery=bt,
        seed=21,
        lead_in=60.0,
    )
    steps, _ = response_log(step_schedule(), truth=TRUTH_RESP, seed=22)
    cfg = IdentificationConfig(
        drag_n_boot=30, response_models=("fo", "so_lim"), seed=5, rated_capacity_ah=2.25
    )
    res = identify([cruise, steps], MASS, cfg, names=["cruise.json", "steps.json"])
    return res, bt, tr


@pytest.mark.req("ID-REQ-001")
def test_pipeline_recovers_truth_within_uncertainty(run):
    res, bt, tr = run
    p = res.parameters
    checks = {
        "drag.cda_x": tr.cda_x,
        "drag.k_lin": tr.k_lin,
        "wind.log0.north": 1.5,
        "wind.log0.east": -0.5,
        "response.N/pitch.K": 11.0,
        "response.N/pitch.wn": 1.5,
        "response.N/pitch.a_pos": 3.5,
        "response.N/roll.K": 11.0,
        "response.N/throttle.K_up": 3.2,
        "response.N/throttle.K_dn": 2.6,
        "response.N/yaw.K": 1.2,
        "battery.r_int": bt.r_int,
        "battery.capacity_ah": bt.capacity_ah,
    }
    for k, truth in checks.items():
        assert p[k].contains(truth, 3.0), (k, p[k], truth)
        assert p[k].value == pytest.approx(truth, rel=0.05, abs=0.05), k
    assert p["hover.power"].contains(bt.power(np.hypot(1.5, 0.5)), 3.0)
    assert res.hover.wind[0][0].contains(1.5, 3.0) and res.hover.wind[0][1].contains(-0.5, 3.0)
    assert res.response["N/pitch"].model == "so_lim"
    assert res.response["N/yaw"].model in ("fo", "so_lim")
    assert res.drag.n_boot > 20 and p["drag.cda_x"].boot_ci95 is not None


@pytest.mark.req("ID-REQ-004")
def test_provenance_and_yaml(run, tmp_path):
    res, _, _ = run
    out = tmp_path / "result.yaml"
    save_result(res, out)
    d = yaml.safe_load(out.read_text())
    prov = d["provenance"]
    assert [lg["name"] for lg in prov["logs"]] == ["cruise.json", "steps.json"]
    assert prov["mass_kg"] == MASS and prov["seed"] == 5 and prov["created_utc"].endswith("Z")
    assert d["config"]["drag_n_boot"] == 30
    kinds = {s["kind"] for s in prov["segments_detected"]}
    assert {"cruise", "step", "hover"} <= kinds
    used = prov["segments_used"]
    by = {u["used_by"].split(":")[0] for u in used}
    assert {"drag", "hover", "response", "battery"} <= by
    n_drag = sum(u["used_by"] == "drag" for u in used)
    assert n_drag == res.drag.n_legs == 12
    # every used segment refers to a log index that exists, with its time interval
    assert all(0 <= u["log"] < 2 for u in used)
    assert all("t_start" in u for u in used if u["kind"] in ("cruise", "hover", "step"))
    # uncertainties are stored with the values
    e = d["parameters"]["drag.cda_x"]
    assert {"value", "std", "ci95_normal", "ci95_bootstrap", "unit"} <= set(e)
    assert e["ci95_normal"][0] < e["value"] < e["ci95_normal"][1]
    assert d["drag"]["cda_x"]["std"] > 0 and len(d["drag"]["legs"]) == 12


@pytest.mark.req("ID-REQ-005")
def test_mapping_to_vehicle_params(run):
    res, bt, tr = run
    base = load_params()
    before = params_to_dict(base)
    new = to_vehicle_params(res, base)
    assert params_to_dict(base) == before  # base untouched
    log = {m["param"]: m for m in new.extra["sysid_mapping"]}
    assert new.aero.cda[0] == pytest.approx(tr.cda_x, rel=0.05)
    assert new.aero.cda[1] == pytest.approx(tr.cda_x * 0.008 / 0.0065, rel=0.05)
    assert log["aero.cda[0]"]["kind"] == "direct"
    assert log["aero.rotor_drag_k"]["kind"] == "effective"
    # k_lin = k_d * sum(omega_hover)
    w_h = np.sqrt(MASS * 9.80665 / (4 * base.rotor.kt))
    assert new.aero.rotor_drag_k * 4 * w_h == pytest.approx(tr.k_lin, rel=0.1)
    n = new.autopilot.modes["N"]
    # the generator's cruise legs fly VMAX['N'] = 10 m/s per unit stick while its steps use K = 11;
    # the steady-state cruise speed is preferred over the step fit for max_speed_h
    assert n.max_speed_h == pytest.approx(10.0, rel=0.03)
    assert log["autopilot.modes.N.max_speed_h"]["source"] == "cruise steady-state speed"
    assert n.max_climb == pytest.approx(3.2, rel=0.05) and n.max_descent == pytest.approx(
        2.6, rel=0.05
    )
    assert n.max_yaw_rate_deg_s == pytest.approx(np.degrees(1.2), rel=0.03)
    assert n.max_accel_h == pytest.approx(3.5, rel=0.05)
    assert new.autopilot.vel_h_wn == pytest.approx(1.5, rel=0.05)
    assert new.autopilot.vel_v_wn == pytest.approx(2.8, rel=0.08)
    assert new.autopilot.accel_v_up == pytest.approx(3.0, rel=0.1)
    assert new.battery.capacity_mah == pytest.approx(2250.0, rel=0.03)
    # modes that were not flown stay at their base values
    assert new.autopilot.modes["C"] == base.autopilot.modes["C"]
    assert all(
        m["kind"] in ("direct", "effective", "assumed ratio", "skipped") for m in log.values()
    )
    # the identified set is still a valid parameter file
    assert params_to_dict(new)["aero"]["cda"][0] == pytest.approx(tr.cda_x, rel=0.05)


@pytest.mark.req("ID-REQ-005")
def test_poorly_determined_parameters_are_not_mapped():
    # one cruise leg per speed on a single heading: drag not identifiable -> CdA not mapped
    df, _ = cruise_log(
        standard_legs(amps=(0.5, 1.0), headings=(0.0,), pairs=2), wind=(3.0, 0.0), seed=1
    )
    res = identify([df], MASS, IdentificationConfig(drag_n_boot=0))
    assert any("opposite" in w for w in res.warnings)
    base = load_params()
    new = to_vehicle_params(res, base)
    assert new.aero.cda == base.aero.cda


@pytest.mark.req("ID-REQ-001")
def test_pipeline_on_wp2_kinematic_log_and_missing_data():
    import synth_log as sl

    df, _ = sl.plan_flight(seed=0, noise=False)
    cfg = IdentificationConfig(drag_n_boot=0, response_models=("fo",), response_stick_interp="hold")
    res = identify([df], MASS, cfg)
    assert res.battery is None  # no battery columns in the kinematic log
    assert res.parameters["response.N/pitch.K"].value == pytest.approx(sl.VH["N"], rel=0.03)
    assert res.parameters["response.S/pitch.K"].value == pytest.approx(sl.VH["S"], rel=0.03)
    assert res.parameters["response.N/throttle.K_dn"].value == pytest.approx(sl.V_DESC, rel=0.03)
    assert res.hover is not None and res.hover.power is None
    with pytest.raises(ValueError):
        identify([], MASS)


@pytest.mark.req("ID-REQ-005")
def test_response_at_bound_is_not_mapped_to_global_gain(run):
    """A response whose fit hit a parameter bound (e.g. a yaw fit on turn-arounds) must not set
    a global autopilot gain: the base value is kept and the skip is recorded."""
    import copy

    res = copy.deepcopy(run[0])
    yaw = res.get_response("N", "yaw")
    yaw.warnings.append("parameter tau at its bound")
    base = load_params()
    new = to_vehicle_params(res, base)
    assert new.autopilot.rate_yaw_wn == base.autopilot.rate_yaw_wn
    skipped = [m for m in new.extra["sysid_mapping"] if m["kind"] == "skipped"]
    assert any(m["param"] == "autopilot.rate_yaw" and "at bound" in m["source"] for m in skipped)
    # without the warning the same result maps the yaw gain
    assert to_vehicle_params(run[0], base).autopilot.rate_yaw_wn != base.autopilot.rate_yaw_wn
