"""Replay mechanics and self-consistency on the synthetic validation flight."""

import dataclasses
import importlib

import numpy as np
import pytest

from mini2sim.sim.inputs import AXES, Schedule
from mini2sim.sim.simulator import Simulator
from mini2sim.validation.metrics import window_peak_statistic
from mini2sim.validation.replay import replay, replay_horizons
from mini2sim.validation.synthetic_study import truth_wind_ned
from mini2sim.vehicle import Mini2Vehicle

R = importlib.import_module("mini2sim.validation.replay")  # the package exports a function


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


@pytest.mark.req("VAL-REQ-011")
@pytest.mark.parametrize("tau", [0.0, 0.24])
@pytest.mark.parametrize("stick", [1.0, 0.6])
def test_window_starting_in_a_turn_keeps_turning(stick, tau):
    """Replaying the second half of a turn with the true model gives the heading of the log."""
    veh = Mini2Vehicle()
    ap = dataclasses.replace(
        veh.params.autopilot, yaw_cmd_tau=tau, rate_yaw_wn=20.0 if tau else 8.0
    )
    veh = Mini2Vehicle(veh.params.replace(autopilot=ap))
    # stick edges on the 10 Hz log samples: the log cannot represent a faster release
    t = np.array([0.0, 0.9, 1.0, 2.9, 3.0, 9.0])
    sticks = np.zeros((6, 4))
    sticks[2:4, AXES.index("rc_yaw")] = stick
    log = Simulator(veh).run(9.0, Schedule.from_table(t, sticks, "S")).to_flight_log(10.0)
    err = replay(log, veh.params, window_s=6.0, t_start=2.0, t_end=8.0).error
    # the legacy law keeps a hidden heading reference that the log does not show: approximate start
    assert np.degrees(err["yaw"].abs().max()) < (3.0 if tau else 10.0)


@pytest.mark.req("VAL-REQ-012")
def test_camera_level_modes():
    out = R.camera_level_modes(["N", "N", "S", "C"], [0.0, -20.0, 0.0, 0.0], {"C", "N", "S", "N0"})
    assert out == ["N0", "N", "S", "C"]
    with pytest.raises(ValueError):
        R.camera_level_modes(["N"], [0.0, 0.0], {"N0"})


@pytest.mark.req("VAL-REQ-012")
def test_held_heading_uses_past_samples_only():
    t = np.arange(0.0, 20.0, 0.1)
    yaw, stick = np.full(t.size, 3.1), np.zeros(t.size)
    yaw[120:] = -3.0  # shaken at the window start and later
    stick[20:30] = 0.5
    assert R._held_heading(t, yaw, stick, 120) == pytest.approx(3.1)
    assert R._held_heading(t, yaw, stick, 35) is None  # 0.6 s after the last yaw input


@pytest.mark.req("VAL-REQ-012")
def test_held_sticks_keep_the_area_of_a_short_pulse():
    """With a convex stick curve a linear ramp between samples loses part of a one-sample pulse."""
    veh = Mini2Vehicle()
    s = np.zeros((101, 4))
    s[30, AXES.index("rc_yaw")] = 1.0
    log = Simulator(veh).run(10.0, None, "S").to_flight_log(10.0)
    log["rc_yaw"] = s[:, 3]
    ap = dataclasses.replace(veh.params.autopilot, stick_expo_yaw=0.55)
    p = veh.params.replace(autopilot=ap)
    turn = [
        abs(replay(log, p, t_start=1.0, t_end=9.0, hold_sticks=h).sim["yaw"].iloc[-1])
        for h in (False, True)
    ]
    assert np.degrees(turn[1]) == pytest.approx(0.1 * ap.modes["S"].max_yaw_rate_deg_s, rel=0.05)
    assert turn[0] < 0.85 * turn[1]


@pytest.mark.req("VEH-REQ-024")
def test_low_battery_modes():
    out = R.low_battery_modes(["S", "S", "N"], [0.5, 0.1, 0.1], {"S", "SL", "N"})
    assert out == ["S", "SL", "N"]


@pytest.mark.req("VAL-REQ-013")
def test_start_in_a_manoeuvre_uses_the_measured_acceleration(fast_study):
    """Windows cut in the middle of a speed change start with the right thrust."""
    log = fast_study.val_logs["clean"]
    acc = np.hypot(np.gradient(log["vel_n"], log["t"]), np.gradient(log["vel_e"], log["t"]))
    fly = (log["t"] > 5.0) & (log["t"] < log["t"].iloc[-1] - 8.0)
    starts = log["t"][fly].to_numpy()[np.argsort(-acc[fly.to_numpy()])]
    picked: list[float] = []
    for t0 in starts:  # the four hardest starts, at least 5 s apart
        if all(abs(t0 - p) > 5.0 for p in picked):
            picked.append(float(t0))
        if len(picked) == 4:
            break

    def err(on):
        kw = dict(window_s=2.0, init_acceleration=on)
        rs = [
            replay(log, fast_study.truth, truth_wind_ned(), t_start=t0, t_end=t0 + 2.0, **kw)
            for t0 in picked
        ]
        return np.mean([r.error["pos_h"].iloc[-1] for r in rs])

    assert err(True) < 0.5 * err(False)


@pytest.mark.req("VAL-REQ-013")
def test_wind_profile_is_evaluated_at_the_start_height(fast_study):
    class Shear:
        def velocity_ned(self, t, pos):
            return np.array([-0.2 * pos[2], 0.0, 0.0])

    log = fast_study.val_logs["clean"]
    t0 = 20.0
    h = -float(np.interp(t0, log["t"], log["pos_d"]))
    kw = dict(window_s=0.5, t_start=t0, t_end=t0 + 0.5, min_window_s=0.3)
    a = replay(log, fast_study.truth, Shear(), **kw).error["vel_h"].max()
    b = replay(log, fast_study.truth, (0.2 * h, 0.0), **kw).error["vel_h"].max()
    assert a == pytest.approx(b, abs=0.02)
