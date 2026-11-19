"""Trim solver: equilibrium of the full model and agreement with the time-domain simulation."""

import numpy as np
import pytest

from mini2sim.env.wind import ConstantWind
from mini2sim.perf import PerfConfig, TrimModel, trim_residual
from mini2sim.perf.config import isa_density
from mini2sim.perf.trim import trim_state
from mini2sim.sim.simulator import Simulator
from mini2sim.vehicle import Mini2Vehicle, Sticks
from mini2sim.vehicle.params import RHO0

PARAMS = Mini2Vehicle().params


@pytest.mark.req("PERF-REQ-002")
@pytest.mark.parametrize("v,vz", [(0.0, 0.0), (5.0, 0.0), (12.0, 0.0), (8.0, 2.0), (0.0, 4.0)])
@pytest.mark.parametrize("dt_k", [0.0, 20.0])
def test_trim_is_an_equilibrium_of_the_vehicle_model(v, vz, dt_k):
    """Net force and moment of ``Mini2Vehicle.forces_moments`` + gravity vanish at the trim."""
    model = TrimModel(PARAMS, PerfConfig(delta_t=dt_k))
    r = model.solve(v, vz)
    assert r.converged and r.feasible
    res = trim_residual(model, r)
    assert np.max(np.abs(res)) < 1e-9


@pytest.mark.req("PERF-REQ-002")
def test_trim_hover_matches_vehicle_hover_numbers():
    veh = Mini2Vehicle()
    for rho_cfg in (PerfConfig(), PerfConfig(altitude_m=1500.0, delta_t=10.0)):
        model = TrimModel(PARAMS, rho_cfg)
        r = model.solve(0.0)
        w_h, margin = veh.hover_trim(model.rho)
        assert r.omega == pytest.approx(w_h, rel=1e-9)
        assert r.p_electrical_sim == pytest.approx(veh.electrical_power(w_h, model.rho), rel=1e-9)
        assert r.thrust_margin == pytest.approx(margin, rel=1e-9)
        # the momentum power model is calibrated on the hover power of the force model
        assert r.p_electrical == pytest.approx(r.p_electrical_sim, rel=1e-9)
    s = veh.hover_summary(RHO0)
    r0 = TrimModel(PARAMS).solve(0.0)
    assert r0.p_electrical == pytest.approx(s["p_electrical"], rel=1e-6)
    assert r0.v_induced == pytest.approx(s["v_induced"], rel=1e-6)


@pytest.mark.req("PERF-REQ-002")
def test_trim_unsolvable_when_drag_exceeds_weight_is_flagged():
    r = TrimModel(PARAMS).solve(200.0)
    assert not r.converged


# ---------------------------------------------------------------- time-domain cross-check
def _steady(
    v_air,
    vz,
    mode,
    dt_k=0.0,
    wind_head=0.0,
    t_end=28.0,
    height=120.0,
    params=PARAMS,
):
    """Fly the closed-loop simulator to steady state at air speed ``v_air`` and return the
    averages of the last 6 s (tilt, mean rotor speed, electrical power, mean altitude)."""
    lim = params.autopilot.modes[mode]
    v_ground = v_air - wind_head
    db = params.autopilot.stick_deadband

    def raw(frac):  # inverse of the autopilot's dead-band mapping
        return 0.0 if frac == 0.0 else np.sign(frac) * (db + (1.0 - db) * abs(frac))

    stick = Sticks(rc_pitch=raw(v_ground / lim.max_speed_h), rc_throttle=raw(vz / lim.max_climb))
    wind = ConstantWind([-wind_head, 0.0, 0.0]) if wind_head else None
    sim = Simulator(Mini2Vehicle(params), wind=wind, atmosphere_dT=dt_k)
    model = TrimModel(params, PerfConfig(altitude_m=height, delta_t=dt_k))
    r0 = model.solve(v_air, vz)
    x0 = sim.initial_state(height=height)
    xb, w = trim_state(model, r0)
    x0[3:6], x0[6:10], x0[13:17] = xb[3:6], xb[6:10], w
    res = sim.run(t_end, sticks=lambda _t: stick, modes=mode, x0=x0, record_rate_hz=50.0)
    tr = res.truth
    s = tr[tr["t"] >= t_end - 6.0]
    out = {
        "tilt": float(np.degrees(-s["pitch"].mean())),
        "omega": float(s[["w1", "w2", "w3", "w4"]].to_numpy().mean()),
        "p_el": float(s["p_el"].mean()),
        "alt": float(-s["pos_d"].mean()),
        "airspeed": float(s["airspeed"].mean()),
    }
    return out


CASES = [
    # (air speed, climb rate, mode, dT, headwind)
    (4.0, 0.0, "N", 0.0, 0.0),
    (8.0, 0.0, "N", 0.0, 0.0),
    (10.0, 0.0, "N", 20.0, 0.0),
    (14.0, 0.0, "S", 0.0, 0.0),
    (6.0, 2.0, "N", 0.0, 0.0),
    (10.0, 0.0, "N", 0.0, 4.0),
]


@pytest.mark.req("PERF-REQ-002")
@pytest.mark.parametrize("v,vz,mode,dt_k,hw", CASES)
def test_trim_agrees_with_time_domain_simulation_within_2_percent(v, vz, mode, dt_k, hw):
    sim = _steady(v, vz, mode, dt_k, hw)
    # trim in the simulator's own power model at the mean altitude of the averaging window
    model = TrimModel(
        PARAMS, PerfConfig(altitude_m=sim["alt"], delta_t=dt_k, power_model="simulator")
    )
    tr = model.solve(v, vz)
    assert sim["airspeed"] == pytest.approx(np.hypot(v, vz), rel=0.01)
    assert sim["tilt"] == pytest.approx(tr.tilt_deg, rel=0.02, abs=0.05)
    assert sim["omega"] == pytest.approx(tr.omega.mean(), rel=0.02)
    assert sim["p_el"] == pytest.approx(tr.p_electrical_sim, rel=0.02)
    assert isa_density(sim["alt"], dt_k) == pytest.approx(model.rho)
