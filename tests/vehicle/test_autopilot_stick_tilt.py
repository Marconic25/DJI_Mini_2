"""Stick-to-tilt law found in the flights of 24 and 26 December."""

import dataclasses

import numpy as np
import pytest

from mini2sim.vehicle import Mini2Vehicle, Sticks

from ._helpers import ned_velocity, simulate

BASE = Mini2Vehicle().params
GAIN, SPEED = 0.38, 16.2
G0 = 9.80665


def _veh(side=0.0, tilt=38.0, **kw) -> Mini2Vehicle:
    ap = BASE.autopilot
    s = dataclasses.replace(
        ap.modes["S"],
        max_speed_h=SPEED,
        max_tilt_deg=tilt,
        side_tilt_deg=side,
        max_accel_h=1.0,
        max_decel_h=7.0,
    )
    kw = dict(stick_tilt_gain=GAIN, brake_net_tau=0.4, brake_gain_h=1.7, att_bw=11.0) | kw
    ap = dataclasses.replace(ap, modes=ap.modes | {"S": s}, rate_wn=30.0, **kw)
    return Mini2Vehicle(dataclasses.replace(BASE, autopilot=ap))


def _body(h):
    """Heading, forward and rightward ground speed, forward and side tilt of the last sample."""
    q0, q1, q2, q3 = h[-1, 6:10]
    psi = np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2**2 + q3**2))
    v = ned_velocity(h)[-1]
    z = -2 * (q1 * q3 + q0 * q2), -2 * (q2 * q3 - q0 * q1), 1 - 2 * (q1**2 + q2**2)
    c, s = np.cos(psi), np.sin(psi)
    fwd = (c * z[0] + s * z[1]) / z[2], (-s * z[0] + c * z[1]) / z[2]
    return c * v[0] + s * v[1], -s * v[0] + c * v[1], *np.degrees(np.arctan(fwd))


@pytest.mark.req("VEH-REQ-027")
@pytest.mark.parametrize("wind", [0.0, 3.0, -3.0])
def test_ground_speed_does_not_depend_on_the_wind(wind):
    _, h = simulate(
        _veh(tilt=60.0), lambda t: Sticks(1, 0, 0, 0), "S", 30.0, 0.01, wind=(wind, 0, 0)
    )
    assert _body(h)[0] == pytest.approx(SPEED, rel=0.01)


@pytest.mark.req("VEH-REQ-027")
def test_push_stays_along_the_nose_in_a_turn():
    turn = lambda t: Sticks(1, 0, 0, 0.35 if t > 12 else 0)  # noqa: E731
    _, h = simulate(_veh(), turn, "S", 24.0, dt=0.01)
    _, side_speed, fwd_tilt, side_tilt = _body(h)
    assert abs(side_speed) > 3.0  # slips outwards, nothing corrects it
    assert abs(side_tilt) < 0.25 * fwd_tilt


@pytest.mark.req("VEH-REQ-027")
def test_tilt_limits_include_the_wind_correction():
    _, h = simulate(
        _veh(tilt=36.0), lambda t: Sticks(1, 0, 0, 0), "S", 20.0, 0.01, wind=(-8.0, 0, 0)
    )
    v, _, tilt, _ = _body(h)
    assert tilt == pytest.approx(36.0, abs=0.7) and v < 0.9 * SPEED
    _, h = simulate(_veh(side=25.0), lambda t: Sticks(0, 1, 0, 0), "S", 20.0, 0.01)
    assert _body(h)[3] == pytest.approx(25.0, abs=0.7)


@pytest.mark.req("VEH-REQ-027")
def test_release_stops_and_holds():
    _, h = simulate(
        _veh(), lambda t: Sticks(float(t < 6), 0, 0, 0), "S", 16.0, 0.01, wind=(0, 3.0, 0)
    )
    assert np.hypot(*ned_velocity(h)[-1, :2]) < 0.1
