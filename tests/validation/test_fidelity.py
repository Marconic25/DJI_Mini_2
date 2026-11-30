"""Simulator-fidelity metrics: error versus horizon and stick steps against tolerances."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mini2sim.validation.fidelity import (
    LITERATURE,
    horizon_figure,
    horizon_profile,
    step_events,
    step_fidelity,
    step_metrics,
    steps_figure,
)
from mini2sim.validation.synthetic_study import truth_wind_ned


def _stick_log(pitch, yaw=None, dt=0.1):
    n = len(pitch)
    z = np.zeros(n)
    return pd.DataFrame(
        {"t": np.arange(n) * dt, "rc_pitch": pitch, "rc_roll": z, "rc_throttle": z,
         "rc_yaw": z if yaw is None else yaw, "flight_mode": ["N"] * n,
         "is_flying": np.ones(n, bool)}
    )  # fmt: skip


@pytest.mark.req("VAL-REQ-010")
def test_step_events_onset_and_release():
    s = np.r_[np.zeros(20), np.full(60, 0.8), np.zeros(40)]
    ev = step_events(_stick_log(s))
    assert [(e.channel, e.kind) for e in ev] == [("pitch", "onset"), ("pitch", "release")]
    assert ev[0].t == pytest.approx(2.0) and ev[0].stick == pytest.approx(0.8)
    assert ev[0].duration == pytest.approx(6.0)  # runs while the stick is held
    assert ev[1].t == pytest.approx(8.0)
    # another stick moving during the step disqualifies it
    yaw = np.r_[np.zeros(40), np.full(80, 0.5)]
    assert step_events(_stick_log(s, yaw), channels=("pitch",)) == []


@pytest.mark.req("VAL-REQ-010")
def test_step_metrics_of_first_order_and_overshooting_responses():
    t = np.arange(-5, 81) * 0.1
    tau, a = 1.2, 4.0
    y = np.where(t > 0, a * (1 - np.exp(-np.clip(t, 0, None) / tau)), 0.0)
    m = step_metrics(t, y, "onset")
    assert m["steady"] == pytest.approx(a, rel=0.01)
    assert m["time"] == pytest.approx(tau, abs=0.1)
    assert m["overshoot"] == pytest.approx(0.0, abs=0.01)
    # second order, zeta 0.5: overshoot exp(-pi zeta / sqrt(1 - zeta^2)) = 16.3 %
    wn, z = 3.0, 0.5
    wd = wn * np.sqrt(1 - z**2)
    tp = np.clip(t, 0, None)
    y2 = np.where(
        t > 0,
        1 - np.exp(-z * wn * tp) * (np.cos(wd * tp) + z / np.sqrt(1 - z**2) * np.sin(wd * tp)),
        0,
    )  # noqa: E501
    assert step_metrics(t, y2, "onset")["overshoot"] == pytest.approx(0.163, abs=0.02)
    # release of the first-order response: 90 % settled after tau ln 10
    m = step_metrics(t, np.where(t > 0, a - y, a), "release")
    assert m["time"] == pytest.approx(tau * np.log(10), abs=0.1)


@pytest.mark.req("VAL-REQ-010")
def test_truth_model_passes_and_wrong_speed_limit_fails(fast_study):
    log = fast_study.val_logs["clean"]
    ok = step_fidelity(log, fast_study.truth, truth_wind_ned())
    assert len(ok.table) >= 1 and ok.table["pass"].all()
    ap = fast_study.truth.autopilot
    slow = {m: dataclasses.replace(lim, max_speed_h=0.7 * lim.max_speed_h)
            for m, lim in ap.modes.items()}  # fmt: skip
    bad = fast_study.truth.replace(autopilot=dataclasses.replace(ap, modes=slow))
    ko = step_fidelity(log, bad, truth_wind_ned())
    assert not ko.table["pass_steady"].any()


@pytest.mark.req("VAL-REQ-010")
def test_horizon_profile_and_figures(ident_replays, fast_study, tmp_path):
    r = ident_replays[20.0]
    prof = horizon_profile(r, bin_s=1.0)
    assert prof.index[0] == pytest.approx(1.0) and prof.index[-1] == pytest.approx(20.0)
    assert prof["n"].sum() == int((r.error["horizon"] > 1e-9).sum())  # horizon 0 left out
    # the error grows with the horizon and the yaw column is in degrees
    assert prof["pos_h_p50"].iloc[-1] > prof["pos_h_p50"].iloc[0]
    e = r.error
    sel = (e["horizon"] > 0) & (e["horizon"] <= 1.0)
    assert prof["yaw_mae"].iloc[0] == pytest.approx(np.degrees(np.abs(e["yaw"][sel]).mean()))
    pooled = horizon_profile([r, r], bin_s=1.0)
    assert (pooled["n"] == 2 * prof["n"]).all()
    assert any(x["horizon_s"] == 0.5 for x in LITERATURE)
    assert horizon_figure(prof, tmp_path / "h.png").stat().st_size > 10_000
    fid = step_fidelity(fast_study.val_logs["clean"], fast_study.truth, truth_wind_ned())
    assert steps_figure(fid, tmp_path / "s.png").stat().st_size > 10_000
