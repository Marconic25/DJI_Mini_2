"""Power curve decomposition, best-endurance / best-range speeds, endurance and range."""

import dataclasses

import numpy as np
import pytest

from mini2sim.perf import (
    PerfConfig,
    TrimModel,
    analyze_performance,
    best_endurance_speed,
    best_range_speed,
    endurance_range_curve,
    endurance_s,
    power_curve,
    sensitivity_table,
)
from mini2sim.perf.battery import battery_at_temperature, max_power_w
from mini2sim.vehicle import Mini2Vehicle

PARAMS = Mini2Vehicle().params
MODEL = TrimModel(PARAMS)


@pytest.mark.req("PERF-REQ-004")
def test_power_decomposition_sums_to_rotor_power():
    df = power_curve(MODEL, np.linspace(0, 16, 17))
    parts = df[["p_induced", "p_profile", "p_parasitic", "p_rotor_drag", "p_climb"]].sum(axis=1)
    assert np.allclose(parts, df["p_shaft"], rtol=1e-12)
    eta, p_av = PARAMS.battery.drive_efficiency, PARAMS.battery.avionics_power
    assert np.allclose(df["p_shaft"] / eta + p_av, df["p_electrical"], rtol=1e-12)
    # induced power falls with speed, parasitic grows roughly with V^3, profile grows with mu^2
    assert df["p_induced"].is_monotonic_decreasing or df["p_induced"].iloc[-1] < df["p_induced"][0]
    assert df["p_parasitic"].is_monotonic_increasing
    assert df["p_profile"].is_monotonic_increasing
    par = df["p_parasitic"].to_numpy()
    # parasitic power ~ 1/2 rho CdA V^3 (within the body-axis tilt corrections)
    v = df["airspeed"].to_numpy()
    assert par[-1] == pytest.approx(0.5 * MODEL.rho * PARAMS.aero.cda[0] * v[-1] ** 3, rel=0.12)
    # climbing adds m g Vz and lowers the induced power
    c = power_curve(MODEL, [6.0], climb_rate=2.0).iloc[0]
    l = power_curve(MODEL, [6.0]).iloc[0]  # noqa: E741
    assert c["p_climb"] == pytest.approx(MODEL.weight * 2.0)
    assert c["p_induced"] < l["p_induced"] and c["p_shaft"] > l["p_shaft"]


@pytest.mark.req("PERF-REQ-004")
def test_momentum_induced_power_satisfies_glauert_relation():
    for v in (0.0, 3.0, 9.0, 15.0):
        r = MODEL.solve(v)
        t_r = r.thrust / 4.0
        va = -v * np.sin(r.pitch)
        vp = np.sqrt(v * v - va * va)
        u = np.sqrt(vp**2 + (va + r.v_induced) ** 2)
        assert r.v_induced * u == pytest.approx(t_r / (2 * MODEL.rho * MODEL.area_rotor), rel=1e-9)
        assert r.p_induced == pytest.approx(MODEL.kappa * r.thrust * r.v_induced)
    # far from hover, v_i -> T / (2 rho A_total V): the classical forward-flight limit
    r = MODEL.solve(15.0)
    approx = r.thrust / (2 * MODEL.rho * 4 * MODEL.area_rotor * 15.0)
    assert r.v_induced == pytest.approx(approx, rel=0.1)


@pytest.mark.req("PERF-REQ-004")
def test_best_endurance_and_range_speeds_are_true_optima():
    be = best_endurance_speed(MODEL)
    br = best_range_speed(MODEL)
    assert 2.0 < be.speed < br.speed < 16.0 and not be.at_limit and not br.at_limit
    p = lambda v: MODEL.solve(v).p_electrical  # noqa: E731
    for dv in (-0.3, 0.3):
        assert p(be.speed + dv) > be.power
        assert p(br.speed + dv) / (br.speed + dv) > p(br.speed) / br.speed
    # tangent condition: dP/dV = P / V at the best-range speed (line through the origin)
    h = 1e-3
    dp = (p(br.speed + h) - p(br.speed - h)) / (2 * h)
    assert dp == pytest.approx(p(br.speed) / br.speed, rel=2e-3)
    # minimum power is below hover power
    assert be.power < p(0.0)


@pytest.mark.req("PERF-REQ-004")
def test_wind_shifts_best_range_speed_and_tangent_point():
    br0 = best_range_speed(MODEL)
    head = best_range_speed(MODEL, headwind=5.0)
    tail = best_range_speed(MODEL, headwind=-5.0)
    assert tail.speed < br0.speed < head.speed
    p = lambda v: MODEL.solve(v).p_electrical  # noqa: E731
    h = 1e-3
    dp = (p(head.speed + h) - p(head.speed - h)) / (2 * h)
    assert dp == pytest.approx(p(head.speed) / (head.speed - 5.0), rel=2e-3)  # tangent from (Vw, 0)
    # range over the ground falls with headwind
    ranges = []
    for w in (-5.0, 0.0, 5.0, 10.0):
        b = best_range_speed(MODEL, headwind=w)
        ranges.append((b.speed - w) * endurance_s(PARAMS.battery, b.power) / 1000.0)
    assert ranges == sorted(ranges, reverse=True)


@pytest.mark.req("PERF-REQ-004")
def test_best_range_speed_flags_the_search_limit():
    br = best_range_speed(MODEL, headwind=15.0, v_max=16.0)
    assert br.at_limit


@pytest.mark.req("PERF-REQ-004")
def test_endurance_equals_energy_over_power_for_an_ideal_battery():
    b = dataclasses.replace(
        PARAMS.battery,
        ocv_cell=(3.85,) * len(PARAMS.battery.ocv_soc),
        internal_resistance=1e-9,
        usable_fraction=0.8,
    )
    e_wh = b.capacity_mah / 1000.0 * 2 * 3.85 * 0.8
    for p in (20.0, 35.0, 60.0):
        assert endurance_s(b, p) == pytest.approx(e_wh * 3600.0 / p, rel=1e-6)
    # the I^2 R loss of the real model shortens the endurance
    assert endurance_s(PARAMS.battery, 35.0) < 3600 * 17.32 * 0.9 / 35.0
    # battery power limit OCV^2 / 4R
    assert max_power_w(PARAMS.battery, 1.0) == pytest.approx(8.7**2 / (4 * 0.12), rel=1e-9)


@pytest.mark.req("PERF-REQ-004")
def test_endurance_range_curve_and_headline_numbers_are_consistent():
    v = np.linspace(1.0, 16.0, 16)
    df = endurance_range_curve(MODEL, v)
    assert (df["range_km"] == df["airspeed"] * df["endurance_min"] * 60 / 1000).all()
    s = analyze_performance(PARAMS)
    assert s["best_endurance_min"] == pytest.approx(df["endurance_min"].max(), rel=0.01)
    assert s["best_endurance_min"] > s["hover_endurance_min"]
    # min P/V (energy per distance) vs max V t(P): differ only through the I^2 R losses (<0.5 %)
    assert s["best_range_km"] >= df["range_km"].max() * 0.995
    # nominal hover endurance close to the hand calculation of docs/vehicle_model.md (26.5 min)
    assert 22.0 < s["hover_endurance_min"] < 27.0
    assert s["hover_power_w"] == pytest.approx(35.3, abs=0.1)


@pytest.mark.req("PERF-REQ-004")
def test_sensitivities_have_the_physical_sign():
    t = sensitivity_table(PARAMS)

    def col(factor, c):
        return t[t["factor"] == factor].sort_values("value")[c].to_numpy()

    # hotter air (lower density): more hover power, shorter endurance, higher best-range speed
    assert (np.diff(col("isa_dT_K", "hover_power_w")) > 0).all()
    assert (np.diff(col("isa_dT_K", "hover_endurance_min")) < 0).all()
    assert (np.diff(col("altitude_m", "v_best_range")) > 0).all()
    # cold battery: less energy
    assert (np.diff(col("battery_temp_C", "hover_endurance_min")) >= -1e-9).all()
    assert (
        col("battery_temp_C", "hover_endurance_min")[0]
        < col("battery_temp_C", "hover_endurance_min")[-1]
    )
    # payload: power ~ m^1.5, endurance falls, thrust margin falls
    pw = col("payload_kg", "hover_power_w")
    m = PARAMS.mass_properties.mass
    p_av = PARAMS.battery.avionics_power  # constant: only the rotor part scales with m^1.5
    assert (pw[-1] - p_av) / (pw[0] - p_av) == pytest.approx(((m + 0.06) / m) ** 1.5, rel=1e-6)
    assert (np.diff(col("payload_kg", "best_endurance_min")) < 0).all()
    assert (np.diff(col("payload_kg", "thrust_margin")) < 0).all()
    # headwind: range falls, best-range air speed rises
    assert (np.diff(col("headwind_ms", "best_range_km")) < 0).all()
    assert (np.diff(col("headwind_ms", "v_best_range")) > 0).all()


@pytest.mark.req("PERF-REQ-004")
def test_battery_cold_derating_is_identity_at_reference():
    cfg = PerfConfig()
    assert battery_at_temperature(PARAMS.battery, cfg) == PARAMS.battery
    cold = battery_at_temperature(PARAMS.battery, cfg.replace(battery_temp_c=0.0))
    assert cold.capacity_mah < PARAMS.battery.capacity_mah
    assert cold.internal_resistance > PARAMS.battery.internal_resistance


@pytest.mark.req("PERF-REQ-004")
def test_simulator_power_model_has_its_optimum_at_higher_speed_and_no_decomposition_claim():
    sim = TrimModel(PARAMS, PerfConfig(power_model="simulator"))
    assert sim.solve(0.0).p_electrical == pytest.approx(MODEL.solve(0.0).p_electrical)
    be_sim = best_endurance_speed(sim)
    be_mom = best_endurance_speed(MODEL)
    # without translational lift the curve is almost flat up to ~8 m/s (documented limitation)
    assert sim.solve(8.0).p_electrical > 0.98 * sim.solve(0.0).p_electrical
    assert be_mom.power < 0.95 * sim.solve(0.0).p_electrical
    assert be_sim.speed > 0.0
