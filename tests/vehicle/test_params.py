"""Parameter loading, YAML round trip and provenance of the nominal file."""

import re

import numpy as np
import pytest
import yaml

from mini2sim.vehicle.params import (
    NOMINAL_PATH,
    load_params,
    params_from_dict,
    params_to_dict,
    save_params,
)


def test_nominal_loads_and_has_all_modes():
    p = load_params()
    assert set(p.autopilot.modes) == {"C", "N", "S"}
    assert p.mass < 0.249
    assert p.rotor.spin_dir == (1, 1, -1, -1)
    s = p.autopilot.modes["S"]
    assert (s.max_speed_h, s.max_climb, s.max_descent) == (16.0, 5.0, 3.5)
    n = p.autopilot.modes["N"]
    assert (n.max_speed_h, n.max_climb, n.max_descent) == (10.0, 3.0, 3.0)
    c = p.autopilot.modes["C"]
    assert (c.max_speed_h, c.max_climb, c.max_descent) == (6.0, 2.0, 1.5)
    assert p.battery.energy_wh == pytest.approx(
        p.battery.capacity_mah * 1e-3 * p.battery.nominal_voltage, rel=1e-3
    )


def test_yaml_round_trip(tmp_path):
    p = load_params()
    f = tmp_path / "p.yaml"
    save_params(p, f)
    q = load_params(f)
    assert q == p
    assert params_from_dict(params_to_dict(p)) == p


def test_unknown_key_rejected():
    d = params_to_dict(load_params())
    d["rotor"]["bogus"] = 1.0
    with pytest.raises(ValueError):
        params_from_dict(d)


def test_every_number_has_provenance_comment():
    """Each numeric value line in the nominal YAML carries a source:/assumption: comment."""
    num = re.compile(r"^\s*[\w]+:\s*(\[[^\]]*\]|-?[\d.]+(e-?\d+)?)\s*(#.*)?$", re.I)
    checked = 0
    for line in NOMINAL_PATH.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = num.match(line)
        if m and re.search(r"\d", m.group(1)):
            checked += 1
            comment = m.group(3) or ""
            assert re.search(r"(source|assumption):", comment), f"no provenance: {line!r}"
    assert checked > 40


def test_inertia_matches_point_mass_breakdown():
    p = load_params()
    bd = p.inertia_breakdown
    assert bd is not None
    assert bd.total_mass() == pytest.approx(p.mass, abs=1e-6)
    ixx, iyy, izz = bd.diagonal_inertia(p.rotor.arm_length)
    mp = p.mass_properties
    for yaml_val, calc in ((mp.ixx, ixx), (mp.iyy, iyy), (mp.izz, izz)):
        assert yaml_val == pytest.approx(calc, rel=5e-3)
    # physical consistency: triangle inequality for a rigid body
    assert mp.izz <= mp.ixx + mp.iyy
    assert np.all(np.linalg.eigvalsh(mp.inertia) > 0)


def test_yaml_is_valid_yaml_dict():
    assert isinstance(yaml.safe_load(NOMINAL_PATH.read_text()), dict)
