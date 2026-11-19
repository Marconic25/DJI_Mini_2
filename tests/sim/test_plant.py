"""Fused plant == reference composition (SIM-REQ-035) and battery model checks."""

import dataclasses

import numpy as np
import pytest

from mini2sim.core.quaternion import quat_normalize
from mini2sim.sim.battery import BatteryModel
from mini2sim.sim.plant import ENERGY, SOC, FusedPlant
from mini2sim.sim.scenario import apply_overrides
from mini2sim.sim.simulator import Simulator
from mini2sim.vehicle import Mini2Vehicle, load_params
from mini2sim.vehicle.params import MassProperties


def _random_states(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = np.zeros(19)
        s[0:3] = rng.normal(0, 10, 3)
        s[3:6] = rng.normal(0, 5, 3)
        s[6:10] = quat_normalize(rng.normal(size=4))
        s[10:13] = rng.normal(0, 2, 3)
        s[13:17] = rng.uniform(300, 1300, 4)
        s[SOC] = rng.uniform(0.0, 1.0)
        out.append(s)
    return out


def _vehicles():
    base = load_params()
    yield Mini2Vehicle(base)
    # exercise every optional term: inflow correction, CP offset, product of inertia
    p = apply_overrides(
        base, {"rotor": {"inflow_gain": 0.8}, "aero": {"cp_offset": [0.004, -0.002, -0.01]}}
    )
    p = p.replace(mass_properties=dataclasses.replace(p.mass_properties, ixz=2e-5))
    assert isinstance(p.mass_properties, MassProperties)
    yield Mini2Vehicle(p)


@pytest.mark.req("SIM-REQ-035")
@pytest.mark.parametrize("veh", list(_vehicles()), ids=["nominal", "all_terms"])
def test_fused_derivative_equals_reference(veh):
    plant = FusedPlant(veh, BatteryModel(veh.params.battery))
    rng = np.random.default_rng(3)
    for s in _random_states(60):
        cmd = rng.uniform(150, 1350, 4)
        wind = rng.normal(0, 4, 3)
        rho = rng.uniform(0.9, 1.25)
        a = plant.derivative(s, cmd, wind, rho)
        b = plant.derivative_reference(s, cmd, wind, rho)
        scale = np.maximum(np.abs(b), 1.0)
        assert np.max(np.abs(a - b) / scale) < 1e-9


@pytest.mark.req("SIM-REQ-035")
def test_closed_loop_reference_and_fused_paths_agree():
    from mini2sim.sim.inputs import Schedule, step

    sched = Schedule.from_actions(
        [*step("rc_pitch", 0.6, 3.0, "N", 1.0), *step("rc_yaw", 0.5, 1.0, "N", 1.0)]
    )
    runs = []
    for fused in (True, False):
        sim = Simulator(fused=fused)
        runs.append(sim.run(6.0, sched, x0=sim.initial_state(height=20.0), record_rate_hz=50))
    a, b = (r.truth for r in runs)
    for c in ("pos_n", "pos_e", "pos_d", "yaw", "batt_soc"):
        assert np.max(np.abs(a[c].to_numpy() - b[c].to_numpy())) < 1e-6
    assert a["pos_n"].abs().max() > 3.0  # the manoeuvre actually moved the aircraft


def test_plant_state_layout_and_hover_equilibrium():
    veh = Mini2Vehicle()
    plant = FusedPlant(veh, BatteryModel(veh.params.battery))
    sim = Simulator(veh)
    x = sim.initial_state(height=5.0)
    d = plant.derivative(x, x[13:17], np.zeros(3), sim.air_density(5.0))
    np.testing.assert_allclose(d[:13], 0.0, atol=1e-9)  # hover trim is an equilibrium
    assert d[ENERGY] == pytest.approx(veh.electrical_power(x[13:17], sim.air_density(5.0)))
    assert d[SOC] < 0


# ------------------------------------------------------------------ battery
def test_battery_ocv_energy_matches_spec():
    p = load_params().battery
    b = BatteryModel(p)
    assert b.nominal_energy_wh == pytest.approx(p.energy_wh, rel=0.01)
    assert b.ocv(1.0) == pytest.approx(2 * 4.35)
    assert b.ocv(0.0) == pytest.approx(2 * 3.20)
    soc = np.linspace(0, 1, 200)
    assert np.all(np.diff(b.ocv(soc)) > 0)
    assert b.ocv(1.5) == b.ocv(1.0) and b.ocv(-0.2) == b.ocv(0.0)


def test_battery_current_solves_power_balance_and_limits():
    b = BatteryModel(load_params().battery)
    for soc in (0.1, 0.5, 1.0):
        for power in (5.0, 35.0, 90.0):
            i = float(b.current(soc, power))
            v = float(b.ocv(soc)) - i * b.resistance
            assert v * i == pytest.approx(power, rel=1e-9)
            # scalar fast path agrees with the vector one
            assert b.soc_rate_scalar(soc, power) == pytest.approx(-i / b.capacity_as, rel=1e-12)
    # demand above the maximum transferable power is limited to OCV / (2R)
    huge = float(b.ocv(0.5)) ** 2 / (4 * b.resistance) * 2
    assert float(b.current(0.5, huge)) == pytest.approx(float(b.ocv(0.5)) / (2 * b.resistance))


def test_battery_chemical_energy_integral():
    b = BatteryModel(load_params().battery)
    s = np.linspace(0, 1, 20001)
    ref = b.capacity_as * np.trapezoid(b.ocv(s), s)
    assert b.chemical_energy(1.0) - b.chemical_energy(0.0) == pytest.approx(ref, rel=1e-6)
    assert b.chemical_energy(0.4) == pytest.approx(
        b.capacity_as * np.trapezoid(b.ocv(s[s <= 0.4]), s[s <= 0.4]), rel=1e-4
    )


def test_battery_rejects_bad_curve():
    p = load_params().battery
    with pytest.raises(ValueError):
        BatteryModel(
            dataclasses.replace(p, ocv_soc=(0.0, 0.5, 0.4, 1.0), ocv_cell=(3, 3.5, 3.6, 4))
        )
    with pytest.raises(ValueError):
        BatteryModel(dataclasses.replace(p, ocv_soc=(0.1, 1.0), ocv_cell=(3.0, 4.0)))
