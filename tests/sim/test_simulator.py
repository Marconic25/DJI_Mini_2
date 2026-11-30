"""Simulator behaviour: station keeping, energy budget, determinism, ground, density."""

import numpy as np
import pytest

from mini2sim.core.quaternion import euler_to_quat
from mini2sim.env.atmosphere import atmosphere
from mini2sim.env.wind import ConstantWind, DrydenTurbulence
from mini2sim.logs.schema import validate_flight_log
from mini2sim.sim import Simulator
from mini2sim.sim.inputs import Schedule, step


# ---------------------------------------------------------------- SIM-REQ-030
@pytest.mark.req("SIM-REQ-030")
def test_noise_free_log_passes_schema_and_has_metadata(hover_result):
    log = hover_result.to_flight_log(10.0)
    validate_flight_log(log)
    assert log.attrs["source"] == "synthetic"
    assert log.attrs["sample_rate"] == 10.0
    assert log.attrs["truth_params"]["vehicle"]["mass_properties"]["mass"] > 0.2
    assert len(log) == 601 and log["t"].iloc[-1] == pytest.approx(60.0)
    assert log["is_flying"].all()
    assert set(log["flight_mode"]) == {"N"}
    assert log["batt_soc"].between(0, 1).all()


@pytest.mark.req("SIM-REQ-030")
def test_log_rates_and_truth_columns(hover_result):
    for rate in (1.0, 4.0, 10.0, 25.0):
        log = hover_result.to_flight_log(rate)
        validate_flight_log(log)
        assert np.allclose(np.diff(log["t"]), 1.0 / rate)
    cols = set(hover_result.truth.columns)
    assert {"t", "pos_n", "q0", "w1", "p_el", "e_el", "rho", "airspeed", "on_ground"} <= cols
    assert hover_result.truth["t"].iloc[1] == pytest.approx(0.01)  # truth_rate_hz = 100


# ---------------------------------------------------------------- SIM-REQ-031
@pytest.mark.req("SIM-REQ-031")
def test_hover_holds_position_60s_without_wind(hover_result):
    d = hover_result.truth
    assert d["t"].iloc[-1] == pytest.approx(60.0)
    assert np.hypot(d["pos_n"], d["pos_e"]).max() < 0.1
    assert np.abs(d["pos_d"] + 30.0).max() < 0.1
    assert np.abs(d[["roll", "pitch"]]).to_numpy().max() < np.deg2rad(0.5)
    q = d[["q0", "q1", "q2", "q3"]].to_numpy()
    assert np.abs(np.linalg.norm(q, axis=1) - 1).max() < 1e-12


@pytest.mark.req("SIM-REQ-031")
def test_disturbed_hover_returns_to_rest():
    sim = Simulator()
    x = sim.initial_state(height=20.0, vel_ned=(1.0, 0.5, 0.0))
    x[6:10] = euler_to_quat(0.05, -0.04, 0.3)
    d = sim.run(40.0, x0=x, record_rate_hz=50).truth
    assert np.hypot(d["vel_n"], d["vel_e"]).iloc[-1] < 0.05
    assert abs(d["vel_d"].iloc[-1]) < 0.05
    assert abs(d["pos_d"].iloc[-1] + 20.0) < 0.1
    assert np.hypot(d["pos_n"], d["pos_e"]).iloc[-1] < 3.0  # decelerates, then latches


@pytest.mark.req("SIM-REQ-031")
def test_hover_in_steady_wind_stays_close_and_tilts_into_wind():
    sim = Simulator(wind=ConstantWind([0.0, 3.0, 0.0]))  # blowing towards east
    d = sim.run(40.0, x0=sim.initial_state(height=20.0), record_rate_hz=50).truth
    assert np.hypot(d["pos_n"], d["pos_e"]).max() < 1.0
    # drag towards east is balanced by tilting the thrust towards west: roll left (negative)
    assert d["roll"].iloc[-1] < -np.deg2rad(1.0)
    assert d["airspeed"].iloc[-1] == pytest.approx(3.0, abs=0.05)


# ---------------------------------------------------------------- SIM-REQ-032
@pytest.mark.req("SIM-REQ-032")
def test_energy_budget_closes(compact_result):
    d = compact_result.truth
    batt = Simulator().battery
    t = d["t"].to_numpy()
    soc = d["batt_soc"].to_numpy()
    e_chem = float(batt.chemical_energy(soc[0]) - batt.chemical_energy(soc[-1]))
    loss = np.trapezoid(d["batt_current"].to_numpy() ** 2 * batt.resistance, t)
    e_el = d["e_el"].iloc[-1]
    assert e_el > 5000.0  # a substantial flight
    assert e_chem == pytest.approx(e_el + loss, rel=0.01)
    assert e_el == pytest.approx(np.trapezoid(d["p_el"].to_numpy(), t), rel=0.01)
    # terminal energy delivered = integral of V I
    e_term = np.trapezoid((d["batt_voltage"] * d["batt_current"]).to_numpy(), t)
    assert e_term == pytest.approx(e_el, rel=0.01)


@pytest.mark.req("SIM-REQ-032")
def test_hover_power_and_endurance_plausible(hover_result):
    d = hover_result.truth
    p = d["p_el"].mean()
    assert 25.0 < p < 45.0  # DJI spec average power ~33 W
    drain = d["batt_soc"].iloc[0] - d["batt_soc"].iloc[-1]
    endurance_min = 1.0 / (drain / 60.0) / 60.0
    assert 24.0 < endurance_min < 36.0  # spec: 31 min


# ---------------------------------------------------------------- SIM-REQ-033
def _dryden_run(seed):
    sim = Simulator(
        wind=DrydenTurbulence.low_altitude(20.0, 3.0, 5.0, 0.01, seed=seed, heading_rad=0.5)
    )
    sched = Schedule.from_actions(step("rc_pitch", 0.4, 4.0, "N", 4.0))
    return sim.run(8.0, sched, x0=sim.initial_state(height=20.0), record_rate_hz=100)


@pytest.mark.req("SIM-REQ-033")
def test_same_seed_identical_truth_and_rerun_of_same_simulator():
    a, b = _dryden_run(5), _dryden_run(5)
    assert a.truth.equals(b.truth)
    c = _dryden_run(6)
    assert not a.truth.equals(c.truth)
    assert np.abs(c.truth["wind_n"] - a.truth["wind_n"]).max() > 0.05
    # the same Simulator object reset the wind: a second run reproduces the first
    sim = Simulator(wind=DrydenTurbulence.low_altitude(20.0, 3.0, 5.0, 0.01, seed=5))
    sched = Schedule.constant(3.0)
    x0 = sim.initial_state(height=20.0)
    r1, r2 = sim.run(3.0, sched, x0=x0), sim.run(3.0, sched, x0=x0)
    assert r1.truth.equals(r2.truth)


@pytest.mark.req("SIM-REQ-033")
def test_turbulence_perturbs_the_flight():
    calm = Simulator().run(5.0, x0=Simulator().initial_state(height=20.0), record_rate_hz=50)
    gusty = _dryden_run(1)
    assert gusty.truth["airspeed"].std() > 0.1
    assert calm.truth["airspeed"].max() == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------- SIM-REQ-034
@pytest.mark.req("SIM-REQ-034")
def test_takeoff_flight_landing_ground_model(takeoff_result):
    d = takeoff_result.truth
    assert d["pos_d"].max() <= 1e-12  # never below the ground plane
    assert d["on_ground"].iloc[0] and d["on_ground"].iloc[-1]
    assert not d["on_ground"].all() and d["on_ground"].any()
    # parked: zero velocity, level
    parked = d[d["on_ground"]]
    assert (
        np.abs(parked[["vel_n", "vel_e", "vel_d", "p", "q", "r", "roll", "pitch"]]).to_numpy().max()
        < 1e-9
    )
    # lifts off only after the climb command, flies, and lands
    first_air = d.index[~d["on_ground"]][0]
    assert d["t"][first_air] > 1.5
    assert -d["pos_d"].max() == pytest.approx(0.0, abs=1e-9)
    assert -d["pos_d"].min() > 8.0
    log = takeoff_result.to_flight_log(10.0)
    assert (~log["is_flying"]).iloc[0] and (~log["is_flying"]).iloc[-1] and log["is_flying"].any()


@pytest.mark.req("SIM-REQ-034")
def test_parked_vehicle_with_idle_motors_stays_put():
    sim = Simulator()
    d = sim.run(2.0, x0=sim.initial_state(height=0.0), record_rate_hz=50).truth
    assert d["on_ground"].all()
    assert np.abs(d[["pos_n", "pos_e", "pos_d"]]).to_numpy().max() < 1e-9


@pytest.mark.req("SIM-REQ-034")
def test_descent_into_ground_is_stopped():
    sim = Simulator()
    x = sim.initial_state(height=1.0, vel_ned=(0.0, 0.0, 3.0))
    d = sim.run(6.0, x0=x, record_rate_hz=100).truth
    assert d["pos_d"].max() <= 1e-12
    assert d["pos_d"].iloc[-1] == 0.0


# ---------------------------------------------------------------- SIM-REQ-038
@pytest.mark.req("SIM-REQ-038")
def test_step_response_insensitive_to_dt():
    sched = Schedule.from_actions(step("rc_pitch", 0.6, 4.0, "N", 6.0))
    res = []
    for dt in (0.002, 0.001):
        sim = Simulator(dt=dt, autopilot_rate_hz=125.0)
        res.append(sim.run(10.0, sched, x0=sim.initial_state(height=20.0), record_rate_hz=50).truth)
    a, b = res
    assert np.abs(a["pos_n"] - b["pos_n"]).max() < 0.02
    assert np.abs(a["pitch"] - b["pitch"]).max() < 2e-3
    assert a["pos_n"].iloc[-1] > 5.0


@pytest.mark.req("SIM-REQ-038")
def test_density_follows_isa_and_changes_hover_speed():
    out = {}
    for h0, dT in ((0.0, 0.0), (2000.0, 0.0), (0.0, 20.0)):
        sim = Simulator(home_altitude=h0, atmosphere_dT=dT)
        d = sim.run(2.0, x0=sim.initial_state(height=50.0), record_rate_hz=50).truth
        out[(h0, dT)] = d
        rho_isa = float(atmosphere(h0 + 50.0, dT).rho)
        assert d["rho"].iloc[0] == pytest.approx(rho_isa, rel=1e-12)
        assert abs(d["pos_d"].iloc[-1] + 50.0) < 0.05  # hover trim uses the local density
    w = {k: v["w1"].iloc[-1] for k, v in out.items()}
    assert w[(2000.0, 0.0)] > w[(0.0, 0.0)] * 1.05
    assert w[(0.0, 20.0)] > w[(0.0, 0.0)]
    assert out[(2000.0, 0.0)]["p_el"].iloc[-1] > out[(0.0, 0.0)]["p_el"].iloc[-1]


# ---------------------------------------------------------------- inputs / API
def test_callable_inputs_and_per_tick_modes():
    sim = Simulator()
    x0 = sim.initial_state(height=30.0)
    d = sim.run(
        6.0,
        sticks=lambda t: (0.5, 0.0, 0.0, 0.0) if 1.0 <= t < 4.0 else (0.0, 0.0, 0.0, 0.0),
        modes=lambda t: "S" if t >= 3.0 else "N",
        x0=x0,
        record_rate_hz=50,
    ).truth
    assert d["vel_n"].max() > 2.0
    assert d["flight_mode"].iloc[0] == "N" and d["flight_mode"].iloc[-1] == "S"
    assert d["rc_pitch"].max() == 0.5


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        Simulator(autopilot_rate_hz=200.0)  # 2.5 physics steps per tick
    sim = Simulator()
    with pytest.raises(ValueError):
        sim.run(1.003)
    with pytest.raises(ValueError):
        sim.run(1.0, record_rate_hz=70.0)
    with pytest.raises(ValueError):
        sim.run(1.0, modes="X")
    with pytest.raises(ValueError):
        sim.run(1.0, x0=np.zeros(5))


def test_final_state_can_seed_next_run(hover_result):
    sim = Simulator()
    x = hover_result.final_state
    assert x.shape == (19,)
    d = sim.run(1.0, x0=x, record_rate_hz=10).truth
    assert d["batt_soc"].iloc[0] == pytest.approx(x[17])
    assert d["pos_d"].iloc[0] == pytest.approx(-30.0)


def test_resampling_interpolates_attitude_on_the_short_arc():
    sim = Simulator()
    x = sim.initial_state(height=10.0, yaw=np.deg2rad(179.0))
    res = sim.run(1.0, sticks=lambda t: (0, 0, 0, 1.0), x0=x, record_rate_hz=100)
    s = res.sample(np.linspace(0.0, 1.0, 37))
    steps = np.diff(np.unwrap(s["yaw"].to_numpy()))
    assert np.all(steps > 0) and steps.max() < 0.1  # continuous through +-180 deg, no jump
    assert np.abs(s["yaw"]).max() <= np.pi
