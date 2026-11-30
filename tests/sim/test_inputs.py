"""Stick / mode schedule builders and the flight-test-plan layout."""

import sys
from pathlib import Path

import numpy as np
import pytest

from mini2sim.sim import inputs as inp
from mini2sim.vehicle import Sticks, load_params

sys.path.insert(0, str(Path(__file__).parents[1] / "logs"))
import synth_log  # noqa: E402  (WP2 kinematic generator: reference manoeuvre list)


def test_step_is_slew_limited_and_holds_amplitude():
    s = inp.Schedule.from_actions([inp.hold(1.0), *inp.step("rc_pitch", 0.5, 2.0, "N", 1.0)])
    t = np.array(
        [0.5, 1.0, 1.0 + 0.25 * 0.15, 1.0 + 0.075 + 0.01, 2.0, 2.99, 3.0, 3.0 + 0.0749, 4.5]
    )
    pitch = s.sample(t)[:, 0]
    np.testing.assert_allclose(pitch[:2], 0.0, atol=1e-12)
    assert pitch[2] == pytest.approx(0.25)  # 0.15 s per full-stick unit: 0.5 reached after 0.075 s
    assert pitch[3] == pytest.approx(0.5)
    assert pitch[4] == pytest.approx(0.5) and pitch[5] == pytest.approx(0.5)
    assert 0.0 < pitch[7] < 0.5  # release ramp
    assert pitch[8] == pytest.approx(0.0)
    # other axes untouched
    assert np.all(s.sample(t)[:, 1:] == 0.0)
    assert s.duration == pytest.approx(4.0)


def test_schedule_call_returns_sticks_and_modes_switch():
    acts = [inp.hold(2.0, "N"), *inp.step("rc_yaw", -1.0, 1.0, "S", 1.0)]
    s = inp.Schedule.from_actions(acts)
    st = s(2.5)
    assert isinstance(st, Sticks) and st.rc_yaw == pytest.approx(-1.0)
    assert s.mode_at([0.0, 1.99, 2.0, 2.5, 3.9]) == ["N", "N", "S", "S", "S"]


def test_doublet_and_3211_shapes():
    s = inp.Schedule.from_actions(inp.doublet("rc_roll", 0.4, 1.0, "N", 1.0))
    r = s.sample(np.array([0.6, 1.6, 2.5]))[:, 1]
    np.testing.assert_allclose(r, [0.4, -0.4, 0.0], atol=1e-9)
    s = inp.Schedule.from_actions(inp.three_two_one_one("rc_pitch", 0.3, 1.0, "N", 0.0))
    t = np.array([1.5, 3.5, 5.5, 6.5])  # centres of the 3, 2, 1, 1 pulses (3+2+1+1 = 7 s)
    np.testing.assert_allclose(s.sample(t)[:, 0], [0.3, -0.3, 0.3, -0.3], atol=1e-9)
    assert s.duration == pytest.approx(7.0)


def test_ramp_is_linear():
    s = inp.Schedule.from_actions([inp.ramp("rc_pitch", 0.0, 1.0, 10.0)])
    t = np.linspace(0.5, 10.0, 20)
    np.testing.assert_allclose(s.sample(t)[:, 0], t / 10.0, atol=1e-9)


def test_from_table_and_constant():
    s = inp.Schedule.from_table(
        [0, 1, 2], [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], ["N", "S", "S"]
    )
    assert s.sample(0.5)[0, 0] == pytest.approx(0.5)
    assert s.mode_at([0.5, 1.5]) == ["N", "S"]
    c = inp.Schedule.constant(5.0, "C")
    assert np.all(c.sample(np.linspace(0, 5, 11)) == 0) and c.mode_at(3.0) == ["C"]
    with pytest.raises(ValueError):
        inp.Schedule.from_table([0, 0], [[0] * 4] * 2)
    with pytest.raises(ValueError):
        inp.Schedule.from_actions([inp.hold(-1.0)])


def test_sticks_never_exceed_unit_range_for_overlapping_transitions():
    acts = [*inp.step("rc_pitch", 1.0, 0.05, "N"), *inp.step("rc_pitch", -1.0, 0.05, "N")]
    s = inp.Schedule.from_actions(acts)
    v = s.sample(np.linspace(0, s.duration, 50))
    assert np.all(np.abs(v) <= 1.0)


def test_turn_duration_matches_mode_yaw_rate():
    p = load_params()
    (a,) = inp.turn(180.0, "N", p)
    assert a.dur == pytest.approx(np.pi / np.deg2rad(60.0))
    (b,) = inp.turn(-90.0, "S", p, amp=0.5)
    assert b.amplitude < 0 and b.dur == pytest.approx(np.pi / 2 / (0.5 * np.deg2rad(130.0)))


def test_truth_segments_report_kinds_and_times():
    acts = [
        inp.hold(5.0, "N", "hover"),
        *inp.step("rc_pitch", 0.5, 4.0, "N", 6.0),
        inp.cruise(0.5, 14.0, "S"),
    ]
    s = inp.Schedule.from_actions(acts)
    segs = s.segments()
    assert [x.kind for x in segs] == ["step", "cruise"]
    assert (segs[0].t_start, segs[0].t_end) == (5.0, 9.0)
    assert segs[1].metadata == {"amplitude": 0.5, "mode": "S"}
    assert [x.kind for x in s.segments(["hover"])] == ["hover"]


def test_test_plan_matches_wp2_manoeuvre_list():
    """Same manoeuvres, order, amplitudes and modes as WP2's kinematic generator."""
    ours = [
        (a.kind, a.axis, round(a.amplitude, 6), a.mode)
        for a in inp.test_plan_actions(load_params())
        if a.kind in ("step", "cruise", "climb", "descent")
    ]
    ref = [
        (it.kind, it.axis, round(it.amp, 6), it.mode)
        for it in synth_log.plan_schedule()
        if it.kind in ("step", "cruise", "climb", "descent")
    ]
    assert ours == ref
    kinds = {a.kind for a in inp.test_plan_actions(load_params())}
    assert {"hover", "rest", "step", "cruise", "climb", "descent"} <= kinds
