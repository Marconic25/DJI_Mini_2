"""Single rotor power model shared by simulator and performance analysis (WP8)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mini2sim.perf import PerfConfig, TrimModel
from mini2sim.sim.battery import BatteryModel
from mini2sim.sim.plant import ENERGY, FusedPlant
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import G0, RHO0
from mini2sim.vehicle.rotor_power import RotorPowerModel, inflow_ratio

VEH = Mini2Vehicle()
PARAMS = VEH.params
RP = RotorPowerModel(PARAMS)


def _glauert_residual(x, y):
    nu = inflow_ratio(x, y)
    return nu * math.sqrt(y * y + (x + nu) ** 2) - 1.0


@pytest.mark.req("VEH-REQ-010")
def test_plant_energy_rate_and_trim_power_use_the_same_model():
    plant = FusedPlant(VEH, BatteryModel(PARAMS.battery))
    assert plant.rotor_power.__class__ is RotorPowerModel
    for v, vz in ((0.0, 0.0), (6.0, 0.0), (12.0, 1.5)):
        tm = TrimModel(PARAMS, PerfConfig())
        tr = tm.solve(v, vz)
        x = np.zeros(19)
        x[6] = 1.0
        x[13:17] = tr.omega
        th = tr.pitch
        x[6:10] = [math.cos(th / 2), 0.0, math.sin(th / 2), 0.0]
        x[3] = math.cos(th) * v + math.sin(th) * vz
        x[5] = math.sin(th) * v - math.cos(th) * vz
        d = plant.derivative(x, tr.omega, np.zeros(3), tm.rho)
        assert d[ENERGY] == pytest.approx(tr.p_electrical, rel=1e-9)
        assert plant.electrical_power(x, np.zeros(3), tm.rho) == pytest.approx(
            tr.p_electrical, rel=1e-9
        )
        assert d[ENERGY] == pytest.approx(
            VEH.electrical_power(tr.omega, tm.rho, x[:13], np.zeros(3)), rel=1e-9
        )


@pytest.mark.req("VEH-REQ-011")
@pytest.mark.parametrize("rho", [1.225, 1.05, 0.9])
@pytest.mark.parametrize("mass", [None, 0.26])
def test_hover_power_is_exactly_the_calibrated_shaft_power(rho, mass):
    rp = RotorPowerModel(PARAMS, mass)
    m = rp.mass
    sigma = rho / RHO0
    w_h = math.sqrt(m * G0 / (4.0 * PARAMS.rotor.kt * sigma))
    p = sum(rp.shaft_power(m * G0 / 4.0, w_h, rho, 0.0, 0.0) for _ in range(4))
    assert p == pytest.approx(4.0 * PARAMS.rotor.kq * sigma * w_h**3, rel=1e-12)
    assert VEH.electrical_power(np.full(4, VEH.hover_trim(RHO0)[0][0])) == pytest.approx(
        RotorPowerModel(PARAMS).electrical_power(
            4.0 * PARAMS.rotor.kq * VEH.hover_trim(RHO0)[0][0] ** 3
        ),
        rel=1e-12,
    )


@pytest.mark.req("VEH-REQ-012")
def test_glauert_inflow_satisfies_momentum_relation_and_limits():
    assert inflow_ratio(0.0, 0.0) == pytest.approx(1.0, abs=1e-12)
    for x in (0.0, 0.3, 1.0, 3.0):
        for y in (0.0, 0.2, 1.0, 3.0):
            assert abs(_glauert_residual(x, y)) < 1e-8
    # axial climb closed form: nu = -x/2 + sqrt(x^2/4 + 1)
    for x in (0.5, 1.0, 2.5):
        assert inflow_ratio(x, 0.0) == pytest.approx(-x / 2 + math.sqrt(x * x / 4 + 1), abs=1e-9)
    ys = np.linspace(0.0, 4.0, 30)
    nu = [inflow_ratio(0.0, y) for y in ys]
    assert all(b < a for a, b in zip(nu, nu[1:], strict=False))


@pytest.mark.req("VEH-REQ-013")
def test_descent_blend_is_continuous_bounded_and_reaches_windmill_branch():
    xs = np.linspace(-4.0, 0.5, 2000)
    for y in (0.0, 0.4, 1.5):
        nu = np.array([inflow_ratio(x, y) for x in xs])
        assert np.all(nu > 0.0) and np.all(nu < 3.0)
        assert np.max(np.abs(np.diff(nu))) < 0.08  # no jumps at 2000 points
    # low in-plane speed: Johnson/Leishman polynomial
    x = -1.0
    poly = 1.0 - 1.125 * x - 1.372 * x**2 - 1.718 * x**3 - 0.655 * x**4
    assert inflow_ratio(x, 0.0) == pytest.approx(poly, rel=1e-9)
    # high in-plane speed: Glauert
    assert inflow_ratio(-1.0, 5.0) == pytest.approx(inflow_ratio(0.0, 5.0), rel=0.25)
    assert abs(_glauert_residual(-0.8, 5.0)) < 1e-8
    # windmill brake below x = -2
    assert inflow_ratio(-3.0, 0.0) == pytest.approx(1.5 - math.sqrt(1.25), abs=1e-9)


@pytest.mark.req("VEH-REQ-014")
def test_axial_work_profile_growth_and_no_energy_recovery():
    rho, t, w = RHO0, 0.6, 700.0
    base = RP.terms(t, w, rho, 0.0, 0.0)
    assert RP.terms(t, w, rho, 2.0, 0.0)[1] == pytest.approx(t * 2.0)
    mu = 8.0 / (w * PARAMS.rotor.diameter / 2.0)
    prof = RP.terms(t, w, rho, 0.0, 8.0)[2]
    assert prof == pytest.approx(base[2] * (1.0 + PARAMS.rotor.k_mu * mu * mu), rel=1e-12)
    # fast descent at constant thrust never returns power
    for va in (-1.0, -3.0, -8.0, -20.0):
        p_ind, p_ax, p_prof, _ = RP.terms(t, w, rho, va, 0.0)
        assert RP.shaft_power(t, w, rho, va, 0.0) == pytest.approx(max(p_ind + p_ax, 0.0) + p_prof)
        assert RP.shaft_power(t, w, rho, va, 0.0) >= p_prof - 1e-12
    # simulator battery power grows with climb rate at constant thrust and speed
    x = np.zeros(13)
    x[6] = 1.0
    w4 = np.full(4, 700.0)
    powers = []
    for vz in (0.0, 1.0, 3.0):
        x[5] = -vz
        powers.append(VEH.electrical_power(w4, RHO0, x, np.zeros(3)))
    assert powers[0] < powers[1] < powers[2]
