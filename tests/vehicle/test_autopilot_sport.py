"""Opt-in autopilot laws from the Sport flight: direct command path, soft height limit."""

import dataclasses

import numpy as np
import pytest

from mini2sim.vehicle import Mini2Vehicle, Sticks

from ._helpers import hover_state, ned_velocity, simulate

BASE = Mini2Vehicle().params


def _veh(**kw) -> Mini2Vehicle:
    return Mini2Vehicle(
        dataclasses.replace(BASE, autopilot=dataclasses.replace(BASE.autopilot, **kw))
    )


@pytest.mark.req("VEH-REQ-025")
def test_direct_path_shortens_the_turn_lag_and_keeps_the_speed():
    def lag_and_speed(b):
        veh = _veh(vel_h_cmd_weight=b, accel_limit_net=True, vel_h_wn=0.85, vel_h_zeta=1.3)
        turn = lambda t: Sticks(0.5, 0.0, 0.0, 0.6 if t > 20.0 else 0.0)  # noqa: E731
        _, h = simulate(veh, turn, "S", 26.0, dt=0.01)
        v = ned_velocity(h)
        q = h[-1, 6:10]
        psi = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        lag = np.angle(np.exp(1j * (psi - np.arctan2(v[-1, 1], v[-1, 0]))))
        return lag, np.hypot(*v[2000, :2])

    (l0, v0), (l1, v1) = lag_and_speed(0.0), lag_and_speed(0.3)
    assert 0.0 < l1 < l0 - np.radians(5.0)
    assert v1 == pytest.approx(v0, rel=0.01)


@pytest.mark.req("VEH-REQ-025")
def test_warm_start_does_not_jump():
    veh = _veh(vel_h_cmd_weight=0.3)
    s = hover_state(veh)[:13]

    def first_tilt_rate(b):
        ap = _veh(vel_h_cmd_weight=b).make_autopilot()
        ap.reset(s)
        ap.set_velocity_integrators((0.0, 0.0), 0.0)
        return ap.step(0.008, s, Sticks(1.0, 0.0, 0.0, 0.0), "S")

    np.testing.assert_allclose(first_tilt_rate(0.3), first_tilt_rate(0.0), rtol=1e-9)


@pytest.mark.req("VEH-REQ-026")
def test_height_limit_slows_the_climb_only():
    kw = dict(accel_v_up=4.5, accel_v_down=4.5, vel_v_wn=5.0, height_limit_gain=0.7)
    veh = _veh(max_height=30.0, **kw)  # as in flight
    s = hover_state(veh)
    s[2] = -20.0
    t, h = simulate(veh, lambda t: Sticks(0, 0, 1.0 if t < 14 else -1.0, 0), "S", 18.0, 0.01, s)
    up, climb = -h[:, 2], -ned_velocity(h)[:, 2]
    assert up.max() < 30.5
    assert up[t <= 14].max() > 29.0
    near = (up > 27.0) & (up < 28.0) & (t < 14)  # measured: 2.4 m/s with 2-3 m left
    assert np.median(climb[near]) == pytest.approx(2.4, abs=0.4)
    assert climb[-1] == pytest.approx(-veh.params.autopilot.modes["S"].max_descent, rel=0.05)
