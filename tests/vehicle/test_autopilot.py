"""Closed-loop tests of the equivalent autopilot with a private flat-Earth EOM (VEH-REQ-002)."""

import numpy as np
import pytest

from mini2sim.core.quaternion import quat_to_euler
from mini2sim.vehicle import Mini2Vehicle, Sticks

from ._helpers import hover_state, ned_velocity, simulate, tilt_angle

VEH = Mini2Vehicle()
LIM = VEH.params.autopilot.modes
DT = 0.01
_cache: dict = {}


def run(key, sticks, mode, t_end, **kw):
    """Cached closed-loop run returning (t, hist, v_ned, tilt[rad])."""
    k = (key, mode, t_end, tuple(sorted((a, str(b)) for a, b in kw.items())))
    if k not in _cache:
        fn = sticks if callable(sticks) else (lambda t: sticks)
        t, h = simulate(VEH, fn, mode, t_end, dt=DT, **kw)
        tilt = np.array([tilt_angle(x[6:10]) for x in h])
        _cache[k] = (t, h, ned_velocity(h), tilt)
    return _cache[k]


@pytest.mark.req("VEH-REQ-002")
@pytest.mark.parametrize("mode", ["C", "N", "S"])
def test_full_forward_stick_speed_and_tilt_limits(mode):
    lim = LIM[mode]
    t, h, v, tilt = run("fwd", Sticks(rc_pitch=1.0), mode, 14.0)
    speed = np.hypot(v[:, 0], v[:, 1])
    assert speed.max() <= lim.max_speed_h * 1.01  # no overshoot beyond the mode limit
    assert speed[-1] == pytest.approx(lim.max_speed_h, rel=0.02)  # reaches it
    assert tilt.max() <= lim.max_tilt + np.deg2rad(1.0)
    assert abs(v[:, 2]).max() < 0.3  # altitude held while accelerating
    # heading unchanged: velocity along north
    assert abs(v[-1, 1]) < 0.05


@pytest.mark.req("VEH-REQ-002")
@pytest.mark.parametrize("mode", ["C", "N", "S"])
def test_full_climb_and_descent_rates(mode):
    lim = LIM[mode]
    _, _, v, tilt = run("climb", Sticks(rc_throttle=1.0), mode, 7.0)
    assert -v[-1, 2] == pytest.approx(lim.max_climb, rel=0.02)
    assert (-v[:, 2]).max() <= lim.max_climb * 1.01
    assert tilt.max() < np.deg2rad(1.0)
    _, _, v, _ = run("desc", Sticks(rc_throttle=-1.0), mode, 7.0)
    assert v[-1, 2] == pytest.approx(lim.max_descent, rel=0.02)
    assert v[:, 2].max() <= lim.max_descent * 1.01


@pytest.mark.req("VEH-REQ-002")
def test_directions_and_diagonal_respect_speed_limit():
    lim = LIM["N"]
    for key, st, direction in (
        ("back", Sticks(rc_pitch=-1.0), np.array([-1.0, 0.0])),
        ("right", Sticks(rc_roll=1.0), np.array([0.0, 1.0])),
        ("diag", Sticks(rc_pitch=1.0, rc_roll=1.0), np.array([1.0, 1.0]) / np.sqrt(2)),
    ):
        _, _, v, tilt = run(key, st, "N", 14.0)
        speed = np.hypot(v[:, 0], v[:, 1])
        assert speed.max() <= lim.max_speed_h * 1.01
        assert np.allclose(v[-1, :2], direction * lim.max_speed_h, atol=0.2)
        assert tilt.max() <= lim.max_tilt + np.deg2rad(1.0)


@pytest.mark.req("VEH-REQ-002")
def test_combined_full_inputs_in_sport_mode_stay_within_limits():
    lim = LIM["S"]
    _, h, v, tilt = run("combo", Sticks(1.0, 0.0, 1.0, 1.0), "S", 10.0)
    assert np.hypot(v[:, 0], v[:, 1]).max() <= lim.max_speed_h * 1.01
    assert (-v[:, 2]).max() <= lim.max_climb * 1.01
    assert tilt.max() <= lim.max_tilt + np.deg2rad(1.5)
    assert np.all(h[:, 13:] <= VEH.params.motor.omega_max + 1e-6)


@pytest.mark.req("VEH-REQ-002")
@pytest.mark.parametrize("mode", ["C", "N", "S"])
def test_yaw_rate_limit(mode):
    lim = LIM[mode]
    _, h, _, _ = run("yaw", Sticks(rc_yaw=1.0), mode, 6.0)
    r = h[:, 12]
    assert r[-1] == pytest.approx(lim.max_yaw_rate, rel=0.03)
    assert r.max() <= lim.max_yaw_rate * 1.05


@pytest.mark.req("VEH-REQ-002")
def test_zero_sticks_hover_hold():
    _, h, v, tilt = run("hold", Sticks(), "N", 10.0)
    assert np.abs(h[:, :3]).max() < 1e-3
    assert np.abs(v).max() < 1e-3
    assert tilt.max() < 1e-3


@pytest.mark.req("VEH-REQ-002")
def test_zero_sticks_holds_position_against_wind():
    """5 m/s north wind: position error stays small, settles to < 0.2 m."""
    wind = (5.0, 2.0, 0.0)
    _, h, _, tilt = run("windhold", Sticks(), "N", 30.0, wind=wind)
    assert np.hypot(h[:, 0], h[:, 1]).max() < 1.5
    assert np.hypot(h[-1, 0], h[-1, 1]) < 0.2
    assert abs(h[-1, 2]) < 0.2
    assert tilt.max() < LIM["N"].max_tilt


@pytest.mark.req("VEH-REQ-002")
def test_stick_release_brakes_and_holds():
    def sticks(t):
        return Sticks(rc_pitch=1.0) if t < 8.0 else Sticks()

    _, h, v, tilt = run("release", sticks, "N", 30.0)
    assert np.hypot(v[-1, 0], v[-1, 1]) < 0.05
    # holds a fixed point after braking: position at the end stable
    assert np.linalg.norm(h[-1, :2] - h[-300, :2]) < 0.05
    assert tilt.max() <= LIM["N"].max_tilt + np.deg2rad(1.0)


@pytest.mark.req("VEH-REQ-002")
def test_ground_speed_limit_with_headwind():
    """Limits apply to ground speed: 4 m/s headwind, full forward stick -> 10 m/s ground speed."""
    lim = LIM["N"]
    _, _, v, _ = run("headwind", Sticks(rc_pitch=1.0), "N", 16.0, wind=(-4.0, 0.0, 0.0))
    assert v[-1, 0] == pytest.approx(lim.max_speed_h, rel=0.02)
    assert np.hypot(v[:, 0], v[:, 1]).max() <= lim.max_speed_h * 1.02


def test_heading_frame_sticks_rotate_with_yaw():
    """Forward stick with the nose pointing East moves the vehicle East."""
    s0 = hover_state(VEH, yaw=np.pi / 2)
    t, h = simulate(VEH, lambda t: Sticks(rc_pitch=1.0), "N", 12.0, dt=DT, s0=s0)
    v = ned_velocity(h)[-1]
    assert v[1] == pytest.approx(LIM["N"].max_speed_h, rel=0.02) and abs(v[0]) < 0.1
    assert quat_to_euler(h[-1, 6:10])[2] == pytest.approx(np.pi / 2, abs=0.02)


def test_reset_clears_state():
    ap = VEH.make_autopilot()
    s = hover_state(VEH)
    for _ in range(50):
        ap.step(DT, s[:13], Sticks(rc_pitch=1.0), "N")
    assert np.any(ap._int_v_h != 0)
    ap.reset()
    assert np.all(ap._int_v_h == 0) and ap._hold_h is None and ap._psi_d is None
