"""Replay export for the 3D viewer (mini2sim.viz)."""

import json

import numpy as np
import pytest

from mini2sim.validation.replay import replay
from mini2sim.validation.synthetic_study import truth_wind_ned
from mini2sim.viz.export import export_replay


@pytest.mark.req("VIZ-REQ-001")
def test_export_replay_grid_nulls_and_error(fast_study, tmp_path):
    log = fast_study.val_logs["noisy"]
    reps = {
        "open loop": replay(log, fast_study.truth, truth_wind_ned(), window_s=None, t_end=30.0),
        "re-sync every 10 s": replay(
            log, fast_study.truth, truth_wind_ned(), window_s=10.0, t_end=30.0
        ),
    }
    p = export_replay(log, reps, tmp_path / "f.json", title="t")
    d = json.loads(p.read_text())
    n = len(log)
    assert d["n"] == n and len(d["real"]["pos_n"]) == n
    assert "geo" not in d and "lat" not in d["real"]
    for s, (k, r) in zip(d["sims"], reps.items(), strict=True):
        assert s["label"] == k and len(s["pos_n"]) == n
        assert s["window_starts"] == pytest.approx(list(r.window_starts), abs=0.01)
        # simulated samples only where the replay runs, null elsewhere
        valid = np.array([v is not None for v in s["pos_n"]])
        assert valid.sum() == len(r.t)
        err = np.array([v for v in s["err_h"] if v is not None])
        assert err == pytest.approx(r.error["pos_h"].to_numpy(), abs=0.006)
    if "lat" in log:
        p2 = export_replay(log, reps, tmp_path / "g.json", include_geo=True)
        assert "geo" in json.loads(p2.read_text())
