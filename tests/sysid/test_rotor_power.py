"""Identification of the rotor power factors kappa, k_mu from the power curve (ID-REQ-007)."""

import dataclasses

import numpy as np
import pytest

from mini2sim.perf.config import PerfConfig
from mini2sim.perf.trim import TrimModel
from mini2sim.sysid.pipeline import (
    IdentificationConfig,
    _hover_air_speed,
    identify,
    to_vehicle_params,
)
from mini2sim.vehicle.params import load_params

from ._gen import BatteryTruth, DragTruth, cruise_log, standard_legs

MASS = 0.242
KAPPA_TRUE, K_MU_TRUE = 1.3, 6.0
WIND = (1.5, -0.5)


def _truth_params():
    p = load_params()
    p = p.replace(mass_properties=dataclasses.replace(p.mass_properties, mass=MASS))
    return p.replace(rotor=dataclasses.replace(p.rotor, kappa=KAPPA_TRUE, k_mu=K_MU_TRUE))


@pytest.fixture(scope="module")
def run():
    truth = _truth_params()
    model = TrimModel(truth, PerfConfig())
    grid = np.linspace(0.0, 20.0, 81)
    pw = np.array([model.solve(v).p_electrical for v in grid])
    bt = BatteryTruth(power_fn=lambda v: float(np.interp(v, grid, pw)))
    log, _ = cruise_log(
        standard_legs(modes=("N", "S"), amps=(0.25, 0.5, 0.75, 1.0)),
        wind=WIND,
        truth=DragTruth(),
        battery=bt,
        seed=31,
        lead_in=60.0,
    )
    cfg = IdentificationConfig(
        drag_n_boot=20,
        response_models=("fo",),
        seed=3,
        power_powers=(0, 1, 2, 3),
    )
    res = identify([log], MASS, cfg)
    return res, truth, model


@pytest.mark.req("ID-REQ-007")
def test_kappa_k_mu_recovered(run):
    res, _, _ = run
    p = res.parameters
    assert "rotor.kappa" in p and "rotor.k_mu" in p
    for name, true in (("rotor.kappa", KAPPA_TRUE), ("rotor.k_mu", K_MU_TRUE)):
        e = p[name]
        assert np.isfinite(e.std) and e.std > 0
        assert e.contains(true, 2.0) or abs(e.value - true) <= 0.15 * true, (name, e, true)
    assert abs(p["rotor.kappa"].value - KAPPA_TRUE) <= 0.15 * KAPPA_TRUE
    assert abs(p["rotor.k_mu"].value - K_MU_TRUE) <= 0.15 * K_MU_TRUE


@pytest.mark.req("ID-REQ-007")
def test_mapped_into_vehicle_params_and_power_curve_matches(run):
    res, truth, model = run
    base = load_params()
    out = to_vehicle_params(res, base)
    assert out.rotor.kappa == pytest.approx(KAPPA_TRUE, rel=0.15)
    assert out.rotor.k_mu == pytest.approx(K_MU_TRUE, rel=0.15)
    assert out.rotor.kappa != base.rotor.kappa
    mapped = {m["param"] for m in out.extra["sysid_mapping"]}
    assert {"rotor.kappa", "rotor.k_mu"} <= mapped
    # the identified vehicle reproduces the true power curve
    m2 = TrimModel(out, PerfConfig())
    for v in (0.0, 4.0, 8.0, 12.0):
        assert m2.solve(v).p_electrical == pytest.approx(model.solve(v).p_electrical, rel=0.03)
    assert out.battery.drive_efficiency == pytest.approx(truth.battery.drive_efficiency, rel=0.05)


@pytest.mark.req("ID-REQ-007")
def test_hover_air_speed_uses_estimated_wind(run):
    res, _, _ = run
    assert _hover_air_speed(res) == pytest.approx(np.hypot(*WIND), abs=0.5)
    assert _hover_air_speed(res) > 0.5  # air-relative, not the zero ground speed


@pytest.mark.req("ID-REQ-007")
def test_nominal_kept_without_speed_span():
    """Hover-only data: no forward flight, kappa and k_mu are not identified."""
    bt = BatteryTruth()
    log, _ = cruise_log([], truth=DragTruth(), battery=bt, seed=1, lead_in=60.0)
    res = identify([log], MASS, IdentificationConfig(drag_n_boot=10, response_models=("fo",)))
    assert "rotor.kappa" not in res.parameters
    base = load_params()
    out = to_vehicle_params(res, base)
    assert out.rotor.kappa == base.rotor.kappa and out.rotor.k_mu == base.rotor.k_mu
