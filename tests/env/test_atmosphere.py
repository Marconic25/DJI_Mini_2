"""ISA / US-1976 troposphere tests against tabulated values (SIM-REQ-020)."""

import numpy as np
import pytest

from mini2sim.env.atmosphere import (
    atmosphere,
    geometric_to_geopotential,
    geopotential_to_geometric,
)

# U.S. Standard Atmosphere, 1976 (NOAA-S/T 76-1562 / NASA-TM-X-74335), tabulated by
# geopotential altitude H [m]: T [K] (exactly 288.15 - 6.5 H/1000) and p [Pa]
# (rounded to 6 significant digits). Density is checked via the geometric table below.
TABLE_GEOPOTENTIAL = [
    # H,     T,       p
    (0, 288.150, 101325.0),
    (1000, 281.650, 89874.6),
    (2000, 275.150, 79495.2),
    (3000, 268.650, 70108.5),
    (4000, 262.150, 61640.2),
    (5000, 255.650, 54019.9),
    (6000, 249.150, 47181.0),
    (7000, 242.650, 41060.7),
    (8000, 236.150, 35599.8),
    (9000, 229.650, 30742.4),
    (10000, 223.150, 26436.2),
    (11000, 216.650, 22632.0),
]
# Same standard, Table I by geometric altitude Z [m]: T [K], p [Pa], rho [kg/m^3].
TABLE_GEOMETRIC = [
    (0, 288.150, 101325.0, 1.2250),
    (1000, 281.651, 89876.3, 1.1117),
    (2000, 275.154, 79501.4, 1.0066),
    (3000, 268.659, 70121.1, 0.90925),
    (4000, 262.166, 61660.4, 0.81935),
    (5000, 255.676, 54048.3, 0.73643),
    (6000, 249.187, 47217.6, 0.66011),
    (7000, 242.700, 41105.2, 0.59002),
    (8000, 236.215, 35651.6, 0.52579),
    (9000, 229.733, 30800.7, 0.46706),
    (10000, 223.252, 26499.9, 0.41351),
]


@pytest.mark.req("SIM-REQ-020")
@pytest.mark.parametrize("H,T,p", TABLE_GEOPOTENTIAL)
def test_isa_vs_table_geopotential(H, T, p):
    s = atmosphere(H, altitude_type="geopotential")
    assert s.T == pytest.approx(T, rel=1e-3)
    assert s.p == pytest.approx(p, rel=1e-3)
    assert s.rho == pytest.approx(p / (287.05287 * T), rel=1e-3)


@pytest.mark.req("SIM-REQ-020")
@pytest.mark.parametrize("Z,T,p,rho", TABLE_GEOMETRIC)
def test_isa_vs_table_geometric(Z, T, p, rho):
    s = atmosphere(Z)  # default altitude_type = geometric
    assert s.T == pytest.approx(T, rel=1e-3)
    assert s.p == pytest.approx(p, rel=1e-3)
    assert s.rho == pytest.approx(rho, rel=1e-3)


def test_sea_level_constants():
    s = atmosphere(0.0)
    assert s.a == pytest.approx(340.294, rel=1e-5)
    assert s.mu == pytest.approx(1.7894e-5, rel=1e-4)
    assert s.rho == pytest.approx(1.2250, rel=1e-4)


def test_vectorised_and_monotonic():
    h = np.linspace(0, 10000, 101)
    s = atmosphere(h)
    assert s.rho.shape == h.shape
    assert np.all(np.diff(s.p) < 0) and np.all(np.diff(s.rho) < 0) and np.all(np.diff(s.T) < 0)
    np.testing.assert_allclose(s.p, s.rho * 287.05287 * s.T, rtol=1e-12)


def test_geopotential_roundtrip():
    h = np.array([0.0, 100.0, 5000.0, 10000.0])
    np.testing.assert_allclose(
        geopotential_to_geometric(geometric_to_geopotential(h)), h, rtol=1e-12
    )
    # at 500 m the difference is < 5 cm
    assert abs(500.0 - float(geometric_to_geopotential(500.0))) < 0.05


def test_temperature_offset():
    cold, std, hot = (atmosphere(300.0, delta_T=d) for d in (-20.0, 0.0, 20.0))
    assert hot.T - std.T == pytest.approx(20.0)
    assert hot.rho < std.rho < cold.rho
    # sea level: rho ~ 1/T at fixed p0
    sl = atmosphere(0.0, delta_T=15.0)
    assert sl.rho == pytest.approx(101325.0 / (287.05287 * 303.15), rel=1e-12)
    assert sl.p == pytest.approx(101325.0)
    # zero offset reproduces ISA exactly
    np.testing.assert_allclose(atmosphere(1234.0, delta_T=0.0).p, atmosphere(1234.0).p)


def test_out_of_range_raises():
    with pytest.raises(ValueError):
        atmosphere(12000.0)
    with pytest.raises(ValueError):
        atmosphere(0.0, altitude_type="bogus")
