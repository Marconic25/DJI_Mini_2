"""Wind penetration per mode and climb capability (PERF-REQ-005)."""

import dataclasses

import numpy as np
import pytest

from mini2sim.env.wind import ConstantWind
from mini2sim.perf import PerfConfig, TrimModel, climb_capability, wind_penetration
from mini2sim.sim.simulator import Simulator
from mini2sim.vehicle import Mini2Vehicle, Sticks

PARAMS = Mini2Vehicle().params
MODEL = TrimModel(PARAMS)


@pytest.mark.req("PERF-REQ-005")
def test_wind_penetration_is_the_smallest_of_tilt_accel_and_thrust_limited_speeds():
    wp = wind_penetration(MODEL)
    for m, w in wp.items():
        lim = PARAMS.autopilot.modes[m]
        assert w.v_air_max == min(w.v_tilt, w.v_accel, w.v_thrust)
        r = MODEL.solve(w.v_air_max)
        if w.limiter == "accel":
            assert r.thrust * np.sin(r.tilt) / MODEL.mass == pytest.approx(lim.max_accel_h)
        elif w.limiter == "tilt":
            assert r.tilt == pytest.approx(lim.max_tilt, abs=1e-6)
        assert w.v_air_max_tilt_cap == pytest.approx(min(w.v_tilt, w.v_thrust))
        assert w.headwind_hold_cmd == pytest.approx(w.v_air_max - lim.max_speed_h)
        assert w.ground_speed(0.0) == lim.max_speed_h
        assert w.ground_speed(w.v_air_max + 1.0) == 0.0
    # the tilt cap alone is the same in C and N, the acceleration caps order the modes
    assert wp["C"].v_tilt == pytest.approx(wp["N"].v_tilt)
    assert wp["C"].v_air_max < wp["N"].v_air_max < wp["S"].v_air_max
    # payload: weight grows faster than drag, so the tilt-limited speed rises, rotor reserve falls
    heavy = wind_penetration(TrimModel(PARAMS, mass=0.30))
    assert heavy["N"].v_tilt > wp["N"].v_tilt and heavy["N"].v_thrust < wp["N"].v_thrust


@pytest.mark.req("PERF-REQ-005")
def test_wind_penetration_switches_to_the_rotor_limit_with_large_tilt_and_accel_caps():
    modes = dict(PARAMS.autopilot.modes)
    modes["N"] = dataclasses.replace(modes["N"], max_tilt_deg=80.0, max_accel_h=40.0)
    p = PARAMS.replace(autopilot=dataclasses.replace(PARAMS.autopilot, modes=modes))
    w = wind_penetration(TrimModel(p), modes=("N",))["N"]
    r = TrimModel(p).solve(w.v_air_max)
    assert w.limiter == "thrust" and w.v_air_max == pytest.approx(w.v_thrust)
    assert r.thrusts.max() == pytest.approx(TrimModel(p).t_max, rel=1e-6)
    assert r.tilt_deg < 80.0


def _hold_in_headwind(wind_speed, mode="N", t_end=45.0):
    """Full forward stick against a steady headwind; mean ground speed over the last 10 s."""
    sim = Simulator(Mini2Vehicle(PARAMS), wind=ConstantWind([-wind_speed, 0.0, 0.0]))
    x0 = sim.initial_state(height=100.0)
    res = sim.run(
        t_end,
        sticks=lambda _t: Sticks(rc_pitch=1.0),
        modes=mode,
        x0=x0,
        record_rate_hz=50.0,
    )
    s = res.truth[res.truth["t"] >= t_end - 10.0]
    return float(s["vel_n"].mean()), float(np.degrees(-s["pitch"].mean())), s


@pytest.mark.req("PERF-REQ-005")
@pytest.mark.parametrize("margin", [-2.0, 2.0])
def test_time_domain_ground_speed_at_the_computed_headwind_limit(margin):
    w_pen = wind_penetration(MODEL, modes=("N",))["N"].v_air_max
    vg, tilt, _ = _hold_in_headwind(w_pen + margin)
    lim = PARAMS.autopilot.modes["N"]
    # the acceleration cap binds before the tilt cap; ground speed = V_air,max - W
    r = MODEL.solve(w_pen)
    assert tilt == pytest.approx(r.tilt_deg, abs=0.3) and tilt < np.degrees(lim.max_tilt)
    assert vg == pytest.approx(-margin, abs=0.3)
    if margin < 0:
        assert vg > 0.0
    else:
        assert vg < 0.0


@pytest.mark.req("PERF-REQ-005")
def test_climb_capability_exceeds_the_mode_limits():
    cc = climb_capability(MODEL)
    for c in cc.values():
        assert c.vz_max > c.mode_limit
        assert c.vz_max == min(c.vz_thrust, c.vz_power)
        assert 0.0 < c.thrust_margin_at_limit
        # at the mode limit the trim is feasible and the thrust margin is the reported one
        r = MODEL.solve(0.0, c.mode_limit)
        assert r.feasible and r.thrust_margin == pytest.approx(c.thrust_margin_at_limit)
        assert r.p_electrical == pytest.approx(c.power_at_limit)
    # at the thrust-limited climb rate the first rotor is at w_max
    c = cc["S"]
    r = MODEL.solve(0.0, c.vz_thrust)
    assert r.thrusts.max() == pytest.approx(MODEL.t_max, rel=1e-6)
    # thin air or heavy payload reduce the margin
    hot = climb_capability(TrimModel(PARAMS, PerfConfig(altitude_m=3000.0, delta_t=20.0)))
    assert hot["S"].vz_thrust < c.vz_thrust
    assert hot["S"].thrust_margin_at_limit < c.thrust_margin_at_limit
