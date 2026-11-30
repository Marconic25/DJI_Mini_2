"""Geodetic <-> ECEF <-> NED tests (LOG-REQ-010)."""

import numpy as np
import pytest

from mini2sim.logs.geodesy import (
    WGS84_A,
    WGS84_B,
    ecef_to_geodetic,
    geodetic_to_ecef,
    geodetic_to_ned,
    ned_rotation,
    ned_to_geodetic,
)

d2r = np.deg2rad


@pytest.mark.req("LOG-REQ-010")
def test_ecef_known_points():
    # equator / prime meridian, north pole
    np.testing.assert_allclose(geodetic_to_ecef(0.0, 0.0, 0.0), [WGS84_A, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        geodetic_to_ecef(np.pi / 2, 0.0, 0.0), [0.0, 0.0, WGS84_B], atol=1e-6
    )
    np.testing.assert_allclose(
        geodetic_to_ecef(0.0, np.pi / 2, 100.0), [0.0, WGS84_A + 100, 0.0], atol=1e-6
    )


@pytest.mark.req("LOG-REQ-010")
def test_published_reference_example_enu2geodetic():
    """MATLAB ``enu2geodetic`` / pymap3d documentation example.

    Reference point lat 42 deg, lon -82 deg, h 200 m; target at azimuth 33 deg,
    elevation 70 deg, slant range 1000 m, i.e. ENU = (186.277521, 286.842228,
    939.692621) m. Published result: lat 42.002582 deg, lon -81.997752 deg,
    h 1139.7018 m. NED = (N, E, -U).
    """
    az, el, rng = d2r(33.0), d2r(70.0), 1000.0
    e = rng * np.cos(el) * np.sin(az)
    n = rng * np.cos(el) * np.cos(az)
    u = rng * np.sin(el)
    assert (e, n, u) == pytest.approx((186.277521, 286.842228, 939.692621), abs=1e-6)
    lat, lon, h = ned_to_geodetic(n, e, -u, d2r(42.0), d2r(-82.0), 200.0)
    # published to 6 decimals in degrees (0.1 m): compare to 5e-7 deg
    assert np.rad2deg(lat) == pytest.approx(42.002582, abs=1e-6)
    assert np.rad2deg(lon) == pytest.approx(-81.997752, abs=1e-6)
    assert h == pytest.approx(1139.7018, abs=1e-3)
    # forward direction reproduces the ENU vector to 1 mm
    n2, e2, d2 = geodetic_to_ned(lat, lon, h, d2r(42.0), d2r(-82.0), 200.0)
    np.testing.assert_allclose([n2, e2, d2], [n, e, -u], atol=1e-3)


@pytest.mark.req("LOG-REQ-010")
def test_equator_closed_form_chord_and_tangent_plane_drop():
    """At the equator, 1 deg east of the origin: ECEF = a (cos 1, sin 1, 0), origin (a, 0, 0).

    NED: n = 0, e = a sin(1 deg), d = a (1 - cos(1 deg)) (tangent plane lies above the surface).
    """
    n, e, d = geodetic_to_ned(0.0, d2r(1.0), 0.0, 0.0, 0.0, 0.0)
    assert n == pytest.approx(0.0, abs=1e-6)
    assert e == pytest.approx(WGS84_A * np.sin(d2r(1.0)), abs=1e-6)
    assert d == pytest.approx(WGS84_A * (1.0 - np.cos(d2r(1.0))), abs=1e-6)
    assert d > 900.0  # ~972 m: proves this is not a flat-Earth approximation


@pytest.mark.req("LOG-REQ-010")
def test_meridian_arc_at_equator_small_step():
    # 1 arc-second north at the equator: meridian radius of curvature M = a (1 - e^2)
    e2 = 1 - (WGS84_B / WGS84_A) ** 2
    m = WGS84_A * (1 - e2)
    dphi = d2r(1.0 / 3600.0)
    n, e, d = geodetic_to_ned(dphi, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert n == pytest.approx(m * dphi, rel=1e-8)
    assert e == pytest.approx(0.0, abs=1e-9)


@pytest.mark.req("LOG-REQ-010")
def test_rotation_is_orthonormal_right_handed():
    r = ned_rotation(d2r(47.0), d2r(8.0))
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(r) == pytest.approx(1.0)
    # a point straight up (ellipsoid normal) has NED = (0, 0, -h)
    lat, lon = d2r(47.0), d2r(8.0)
    n, e, d = geodetic_to_ned(lat, lon, 123.0, lat, lon, 0.0)
    np.testing.assert_allclose([n, e, d], [0.0, 0.0, -123.0], atol=1e-6)


@pytest.mark.req("LOG-REQ-010")
@pytest.mark.parametrize("lat0", [-89.0, -45.0, 0.0, 47.0, 89.5])
def test_round_trip_ned_geodetic_ecef(lat0):
    rng = np.random.default_rng(1)
    n = rng.uniform(-5e3, 5e3, 50)
    e = rng.uniform(-5e3, 5e3, 50)
    d = rng.uniform(-500, 100, 50)
    lat, lon, h = ned_to_geodetic(n, e, d, d2r(lat0), d2r(13.0), 300.0)
    n2, e2, d2_ = geodetic_to_ned(lat, lon, h, d2r(lat0), d2r(13.0), 300.0)
    np.testing.assert_allclose(n2, n, atol=1e-6)
    np.testing.assert_allclose(e2, e, atol=1e-6)
    np.testing.assert_allclose(d2_, d, atol=1e-6)


@pytest.mark.req("LOG-REQ-010")
def test_ecef_geodetic_round_trip_including_poles():
    lat = d2r(np.array([90.0, -90.0, 89.9, 0.0, 45.0, -33.3]))
    lon = d2r(np.array([0.0, 10.0, 20.0, 30.0, 40.0, -170.0]))
    h = np.array([10.0, 5000.0, 100.0, -50.0, 0.0, 300.0])
    lat2, lon2, h2 = ecef_to_geodetic(*geodetic_to_ecef(lat, lon, h))
    np.testing.assert_allclose(lat2, lat, atol=1e-12)
    np.testing.assert_allclose(h2, h, atol=1e-6)
    np.testing.assert_allclose(np.cos(lon2), np.cos(lon), atol=1e-12)
