"""Synthetic end-to-end validation: identified model against a held-out flight with turbulence.

VAL-REQ-001's threshold is TBD (real flights); here the same *machinery* is exercised on synthetic
data.  VAL-REQ-003 is the synthetic requirement with a provisional threshold, VAL-REQ-002 the
endurance prediction.
"""

import numpy as np
import pytest

from mini2sim.validation.demo import VAL_REQ_003_THRESHOLD_M, endurance_comparison
from mini2sim.validation.metrics import (
    error_vs_horizon,
    horizon_table,
    window_peak_statistic,
)
from mini2sim.validation.replay import replay


@pytest.mark.req("VAL-REQ-003")
def test_identified_model_replays_heldout_flight_with_turbulence(fast_study, ident_replays):
    stat = window_peak_statistic(ident_replays[20.0], "pos_h", 95.0)
    assert stat < VAL_REQ_003_THRESHOLD_M, stat
    # the identification must pay off against the nominal model without wind knowledge
    nominal = replay(fast_study.val_logs["noisy"], fast_study.base, None, window_s=20.0)
    assert stat < window_peak_statistic(nominal, "pos_h", 95.0)
    e = ident_replays[20.0].error
    assert np.sqrt((e["vel_h"] ** 2).mean()) < 0.6 and np.sqrt((e["pos_d"] ** 2).mean()) < 1.0
    assert np.degrees(np.sqrt((e["roll"] ** 2).mean())) < 5.0


@pytest.mark.req("VAL-REQ-001")
def test_error_growth_with_horizon_is_characterised(ident_replays):
    """Machinery of VAL-REQ-001 on synthetic data (its threshold stays TBD for real flights)."""
    ev = error_vs_horizon(ident_replays[20.0], ("pos_h", "vel_h"), bin_s=2.0)
    early, late = ev["pos_h_rmse"].iloc[:2].mean(), ev["pos_h_rmse"].iloc[-3:].mean()
    assert late > early  # the model drifts away from the log as the horizon grows
    tab = horizon_table(ident_replays)
    assert list(tab.index) == ["20 s"]
    assert (tab["peak_max"] >= tab["peak_p95"]).all() and (tab["peak_p95"] >= tab["peak_p50"]).all()


@pytest.mark.req("VAL-REQ-002")
def test_hover_endurance_prediction_on_synthetic_hover(fast_study):
    e = endurance_comparison(fast_study.params["noisy"], duration=80.0, soc_span=0.04)
    err = (e["predicted_s"] - e["measured_s"]) / e["measured_s"]
    assert abs(err) < 0.10, e
    # the nominal model (capacity 5 % too high, mass 5 % too low) is worse than the identified one
    nom = endurance_comparison(fast_study.base, duration=80.0, soc_span=0.04)
    assert abs(err) <= abs((nom["predicted_s"] - nom["measured_s"]) / nom["measured_s"]) + 0.01


@pytest.mark.slow
@pytest.mark.req("VAL-REQ-003", "VAL-REQ-002", "VAL-REQ-001")
def test_full_study_demo_report(tmp_path):
    """Full plan + full 138 s flight, all horizons, endurance 100 % -> 20 %, report files."""
    from mini2sim.sim.scenario import run_scenario
    from mini2sim.validation.demo import run_demo
    from mini2sim.validation.metrics import predict_hover_endurance
    from mini2sim.validation.synthetic_study import hover_endurance_scenario

    out = run_demo(tmp_path, plan="full")
    v = {x.id: x for x in out["verdicts"]}
    assert v["VAL-REQ-003"].verdict == "PASS", v["VAL-REQ-003"]
    assert v["VAL-REQ-002"].verdict == "PASS", v["VAL-REQ-002"]
    assert v["VAL-REQ-001"].verdict == "NOT EVALUATED"
    assert (tmp_path / "report.md").exists() and (tmp_path / "error_vs_horizon.png").exists()
    # endurance to the 20 % reserve from a full pack, simulated hover as the 'measurement'
    st = out["study"]
    res = run_scenario(hover_endurance_scenario(1700.0, soc=1.0))
    tr = res.truth
    t20 = float(tr["t"][tr["batt_soc"] <= 0.2].iloc[0])
    pred = predict_hover_endurance(st.params["noisy"], 1.0, 0.2)["endurance_s"]
    assert abs(pred - t20) / t20 < 0.10, (pred, t20)
