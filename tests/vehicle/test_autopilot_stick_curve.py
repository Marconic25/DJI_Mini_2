"""Opt-in autopilot laws from the December flight: per-mode stick curve, lagged yaw command."""

import dataclasses

import numpy as np
import pytest

from mini2sim.core.quaternion import quat_to_euler
from mini2sim.vehicle import Mini2Vehicle, Sticks
from mini2sim.vehicle.params import params_from_dict, params_to_dict

from ._helpers import ned_velocity, simulate

BASE = Mini2Vehicle().params
KNOTS = (0.03, 0.5, 1.0)


def _veh(curve=(0.2, 1.0), **ap_kw) -> Mini2Vehicle:
    ap = BASE.autopilot
    modes = dict(ap.modes)
    modes["N"] = dataclasses.replace(modes["N"], stick_curve_h=curve, max_speed_h=8.0)
    ap = dataclasses.replace(ap, modes=modes, stick_knots=KNOTS, accel_limit_net=True, **ap_kw)
    return Mini2Vehicle(dataclasses.replace(BASE, autopilot=ap))


@pytest.mark.req("VEH-REQ-022")
def test_legacy_defaults_unchanged():
    ap = BASE.autopilot
    assert ap.stick_knots == () and ap.yaw_cmd_tau == 0.0
    assert all(m.stick_curve_h == () for m in ap.modes.values())


@pytest.mark.req("VEH-REQ-022")
@pytest.mark.parametrize(
    "pitch, roll, forward, right",
    [(0.5, 0.0, 1.6, 0.0), (0.0, -0.5, 0.0, -1.6), (0.75, 0.5, 4.8, 1.6), (1.0, 1.0, 5.657, 5.657)],
)
def test_steady_speed_follows_the_table_on_each_axis(pitch, roll, forward, right):
    t, h = simulate(_veh(), lambda t: Sticks(pitch, roll, 0.0, 0.0), "N", 14.0, dt=0.01)
    v = ned_velocity(h)[-1, :2]
    assert np.hypot(*v) == pytest.approx(np.hypot(forward, right), rel=0.02)
    assert v == pytest.approx([forward, right], abs=0.1)


@pytest.mark.req("VEH-REQ-022")
@pytest.mark.parametrize("stick", [0.6, 1.0])
def test_heading_does_not_swing_back_after_release(stick):
    def swing(tau):
        sticks = lambda t: Sticks(0.0, 0.0, 0.0, stick if t < 1.5 else 0.0)  # noqa: E731
        t, h = simulate(
            _veh(yaw_cmd_tau=tau, rate_yaw_wn=20.0 if tau else 8.0), sticks, "S", 5.0, dt=0.005
        )
        yaw = np.degrees(np.unwrap(quat_to_euler(np.asarray(h)[:, 6:10])[:, 2]))
        return yaw.max() - yaw[-1]

    assert swing(0.24) < 1.5
    assert swing(0.24) < swing(0.0)


@pytest.mark.req("VEH-REQ-022")
def test_round_trip_through_the_parameter_file():
    p = _veh(yaw_cmd_tau=0.24).params
    assert params_from_dict(params_to_dict(p)).autopilot == p.autopilot


@pytest.mark.req("VEH-REQ-023")
def test_yaw_curve_and_extra_mode_variant():
    ap = BASE.autopilot
    n = dataclasses.replace(ap.modes["N"], yaw_curve=(0.3, 1.0), max_yaw_rate_deg_s=50.0)
    slow = dataclasses.replace(n, max_speed_h=0.8 * n.max_speed_h)
    ap = dataclasses.replace(ap, modes={**ap.modes, "N": n, "N0": slow}, yaw_knots=KNOTS)
    veh = Mini2Vehicle(dataclasses.replace(BASE, autopilot=ap))
    _, h = simulate(veh, lambda t: Sticks(0.0, 0.0, 0.0, 0.5), "N", 4.0, dt=0.01)
    assert np.degrees(np.asarray(h)[-1, 12]) == pytest.approx(15.0, rel=0.02)
    _, h = simulate(veh, lambda t: Sticks(1.0, 0.0, 0.0, 0.0), "N0", 14.0, dt=0.01)
    assert np.hypot(*ned_velocity(h)[-1, :2]) == pytest.approx(slow.max_speed_h, rel=0.02)


@pytest.mark.req("VEH-REQ-023")
def test_net_brake_does_not_depend_on_the_wind():
    from mini2sim.env.wind import ConstantWind
    from mini2sim.sim.inputs import Schedule
    from mini2sim.sim.simulator import Simulator

    def stop(tau, wind):
        """Distance flown after the release at 8 s, and speed 10 s later."""
        s = np.array([[1.0, 0, 0, 0]] * 2 + [[0.0] * 4] * 2)
        ap = dataclasses.replace(
            BASE.autopilot, brake_net_tau=tau, brake_gain_h=1.7, accel_limit_net=True
        )
        veh = Mini2Vehicle(dataclasses.replace(BASE, autopilot=ap))
        sim = Simulator(veh, wind=ConstantWind((wind, 0.0, 0.0)))
        r = sim.run(18.0, Schedule.from_table([0.0, 8.0, 8.1, 18.0], s, "N"))
        x = r.sample(np.array([8.0, 11.0, 18.0]))
        return x["pos_n"][1] - x["pos_n"][0], np.hypot(x["vel_n"], x["vel_e"])[2]

    def spread(tau):
        (d1, v1), (d2, v2) = stop(tau, 3.0), stop(tau, -3.0)
        assert max(v1, v2) < 0.05
        return abs(d1 - d2) / (0.5 * (d1 + d2))

    net, legacy = spread(0.4), spread(0.0)
    assert net < 0.1
    assert net < 0.5 * legacy


@pytest.mark.req("VEH-REQ-024")
def test_push_tilt_limits_the_climb_but_not_the_brake():
    s = dataclasses.replace(
        BASE.autopilot.modes["S"], max_tilt_deg=36.0, push_tilt_deg=36.0, push_tilt_climb_deg=20.0
    )
    ap = dataclasses.replace(BASE.autopilot, modes={**BASE.autopilot.modes, "S": s})
    veh = Mini2Vehicle(dataclasses.replace(BASE, autopilot=ap))

    def tilt(thr):
        _, h = simulate(veh, lambda t: Sticks(1.0, 0.0, thr, 0.0), "S", 8.0, dt=0.01)
        q = np.asarray(h)[-1, 6:10]
        return np.degrees(np.arccos(1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2))), ned_velocity(h)[-1]

    climb, v_climb = tilt(1.0)
    level, v_level = tilt(0.0)
    assert climb == pytest.approx(20.0, abs=1.0)
    assert np.hypot(*v_level[:2]) > np.hypot(*v_climb[:2]) + 1.0
    assert -v_climb[2] == pytest.approx(s.max_climb, rel=0.05)
    assert level > climb + 3.0
    assert s.push_tilt(0.5) == pytest.approx(np.radians(28.0))
