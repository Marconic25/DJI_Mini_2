"""Replay mechanics and self-consistency on the synthetic validation flight."""

import numpy as np
import pytest

from mini2sim.validation.metrics import window_peak_statistic
from mini2sim.validation.replay import replay, replay_horizons
from mini2sim.validation.synthetic_study import truth_wind_ned


def test_window_structure_and_horizons(fast_study):
    log = fast_study.val_logs["clean"]
    r = replay(log, fast_study.truth, truth_wind_ned(), window_s=10.0)
    e = r.error
    assert r.window_s == 10.0 and r.meta["n_windows"] == len(r.window_starts)
    assert e["horizon"].min() == 0.0 and e["horizon"].max() <= 10.0 + 1e-9
    # every compared log sample appears exactly once and the samples are the log's own
    assert np.all(np.diff(r.t) > 0)
    assert set(np.round(r.t, 6)) <= set(np.round(log["t"].to_numpy(), 6))
    # window starts are re-initialised from the log: error at horizon 0 is the init-fit error
    h0 = e[e["horizon"] == 0.0]
    assert h0["pos_h"].max() < 0.2 and h0["vel_h"].max() < 0.2


@pytest.mark.req("VAL-REQ-004")
def test_replay_with_truth_reproduces_noise_free_log(fast_study):
    """Truth vehicle + exact mean wind + noise-free log: only the unseen turbulence is left."""
    log = fast_study.val_logs["clean"]
    r = replay(log, fast_study.truth, truth_wind_ned(), window_s=20.0)
    assert window_peak_statistic(r, "pos_h", 95.0) < 1.5
    e = r.error
    assert np.sqrt((e["pos_h"] ** 2).mean()) < 0.6
    assert np.degrees(np.abs(e["roll"]).max()) < 15.0


def test_warm_start_removes_reinitialisation_transient(fast_study):
    log = fast_study.val_logs["clean"]
    kw = dict(window_s=20.0, t_start=20.0, t_end=40.0)
    warm = replay(log, fast_study.truth, truth_wind_ned(), warm_start=True, **kw)
    cold = replay(log, fast_study.truth, truth_wind_ned(), warm_start=False, **kw)
    assert warm.error["vel_h"].iloc[:30].max() < cold.error["vel_h"].iloc[:30].max()
    assert warm.error["pos_h"].max() < cold.error["pos_h"].max()


def test_replay_horizons_and_range_options(fast_study):
    log = fast_study.val_logs["clean"]
    rs = replay_horizons(log, fast_study.truth, truth_wind_ned(), horizons=(10.0, None),
                         t_start=10.0, t_end=30.0)  # fmt: skip
    assert set(rs) == {10.0, None}
    assert rs[None].t[0] == pytest.approx(10.0) and rs[None].t[-1] == pytest.approx(30.0)
    assert rs[10.0].meta["n_windows"] == 2
    assert rs[None].meta["n_windows"] == 1


def test_replay_rejects_bad_logs(fast_study):
    log = fast_study.val_logs["clean"].copy()
    log.loc[log.index[10:], "t"] += 0.05  # a gap
    with pytest.raises(ValueError, match="uniform"):
        replay(log, fast_study.truth)
    grounded = fast_study.val_logs["clean"].copy()
    grounded["is_flying"] = False
    with pytest.raises(ValueError, match="airborne"):
        replay(grounded, fast_study.truth)
