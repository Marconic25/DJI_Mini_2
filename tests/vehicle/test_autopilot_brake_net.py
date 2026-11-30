"""Opt-in autopilot refinements found by the open-loop drift study: braking law, net-accel limit."""

import dataclasses

import numpy as np
import pytest

from mini2sim.vehicle import Mini2Vehicle, Sticks
from mini2sim.vehicle.params import RHO0

from ._helpers import hover_state, ned_velocity, simulate

BASE = Mini2Vehicle().params


def _veh(**ap_kw) -> Mini2Vehicle:
    ap = BASE.autopilot
    modes = dict(ap.modes)
    modes["S"] = dataclasses.replace(modes["S"], max_decel_h=7.0)
    ap = dataclasses.replace(ap, modes=modes, **ap_kw)
    return Mini2Vehicle(dataclasses.replace(BASE, autopilot=ap))


def _release(veh, mode="N", t_fwd=12.0, t_end=20.0):
    fn = lambda t: Sticks(rc_pitch=1.0 if t < t_fwd else 0.0)  # noqa: E731
    t, h = simulate(veh, fn, mode, t_end, dt=0.01)
    v = np.hypot(*ned_velocity(h)[:, :2].T)
    return t, v, h


@pytest.mark.req("VEH-REQ-021")
def test_legacy_defaults_unchanged():
    ap = BASE.autopilot
    assert ap.brake_gain_h == 0.0 and ap.accel_limit_net is False
    assert all(m.max_decel_h == 0.0 for m in ap.modes.values())


@pytest.mark.req("VEH-REQ-021")
def test_brake_law_stops_faster_and_hands_over_to_hold():
    t, v0, _ = _release(_veh())
    t, v1, h1 = _release(_veh(brake_gain_h=2.0))
    k = int(round(12.0 / 0.01))
    t10 = lambda v: np.argmax(v[k:] < 0.1 * v[k]) * 0.01  # noqa: E731
    assert t10(v1) < 0.85 * t10(v0)
    assert v1[-1] < 0.05  # held, no residual creep
    # no overshoot of the stopping point beyond a metre once the hold has latched
    assert abs(h1[-1, 0] - h1[-300, 0]) < 1.0


@pytest.mark.req("VEH-REQ-021")
def test_net_accel_limit_reaches_stick_speed_in_headwind():
    wind = (-3.0, 0.0, 0.0)  # towards south: a headwind for a northbound aircraft
    lim = BASE.autopilot.modes["S"]
    sticks = lambda t: Sticks(rc_pitch=1.0)  # noqa: E731
    out = {}
    for net in (False, True):
        veh = _veh(accel_limit_net=net)
        t, h = simulate(veh, sticks, "S", 25.0, dt=0.01, wind=wind, s0=hover_state(veh, RHO0))
        out[net] = np.hypot(*ned_velocity(h)[-1, :2])
    assert out[True] == pytest.approx(lim.max_speed_h, rel=0.03)
    assert out[False] < out[True] - 0.3  # the legacy limit lets the headwind slow it down
