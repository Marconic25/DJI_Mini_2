"""Gravity model tests."""

import numpy as np
import pytest

from mini2sim.env import gravity as G


def test_constant_gravity():
    np.testing.assert_array_equal(G.constant_gravity_ned(), [0, 0, 9.80665])
    np.testing.assert_array_equal(G.constant_gravity_ned(9.81), [0, 0, 9.81])


def test_wgs84_normal_gravity_reference_values():
    # Defining values of WGS-84 (NIMA TR8350.2): equator and pole normal gravity.
    assert G.wgs84_normal_gravity(0.0) == pytest.approx(9.7803253359, abs=1e-9)
    assert G.wgs84_normal_gravity(np.pi / 2) == pytest.approx(9.8321849378, abs=1e-9)
    # 45 deg latitude: 9.80619 m/s^2 (textbook Somigliana value)
    assert G.wgs84_normal_gravity(np.radians(45.0)) == pytest.approx(9.80619, abs=2e-5)


def test_free_air_gradient():
    g0 = G.wgs84_normal_gravity(np.radians(45.0), 0.0)
    g1 = G.wgs84_normal_gravity(np.radians(45.0), 1000.0)
    assert (g0 - g1) / 1000.0 == pytest.approx(3.086e-6, rel=0.01)  # ~ -3.086 mGal/m


def test_j2_reduces_to_inverse_square_on_far_field_and_equator_value():
    r = np.array([G.WGS84_A + 1000.0, 0.0, 0.0])
    a = G.j2_gravitation(r)
    mag = np.linalg.norm(a)
    inv_sq = G.WGS84_GM / np.linalg.norm(r) ** 2
    # at the equator J2 increases the pull by ~ 1.5 J2 (a/r)^2 ~ 0.16 %
    assert mag / inv_sq == pytest.approx(1.0 + 1.5 * G.WGS84_J2, rel=2e-3)
    far = G.j2_gravitation(np.array([1e9, 0.0, 0.0]))
    assert np.linalg.norm(far) == pytest.approx(G.WGS84_GM / 1e18, rel=1e-6)


def test_j2_axisymmetric_and_plausible_surface_gravity():
    r = np.array([G.WGS84_A, 0.0, 0.0])
    g_eq = np.linalg.norm(G.j2_gravitation(r)) - G.WGS84_OMEGA**2 * G.WGS84_A
    assert g_eq == pytest.approx(G.WGS84_GAMMA_E, abs=2e-3)  # gravitation - centrifugal
    a1 = G.j2_gravitation(np.array([4e6, 3e6, 5e6]))
    a2 = G.j2_gravitation(np.array([5e6, 0.0, 5e6]))
    assert np.linalg.norm(a1) == pytest.approx(np.linalg.norm(a2), rel=1e-12)


def test_j2_gravitation_is_gradient_of_potential():
    """a = grad U with U = GM/r [1 - J2 (a/r)^2 (3 z^2/r^2 - 1)/2] (finite differences)."""

    def potential(r):
        rn = np.linalg.norm(r)
        return (
            G.WGS84_GM
            / rn
            * (1.0 - G.WGS84_J2 * (G.WGS84_A / rn) ** 2 * (3.0 * (r[2] / rn) ** 2 - 1.0) / 2.0)
        )

    r0 = np.array([4.0e6, -3.0e6, 4.5e6])
    h = 1.0
    grad = np.array([(potential(r0 + h * e) - potential(r0 - h * e)) / (2 * h) for e in np.eye(3)])
    np.testing.assert_allclose(G.j2_gravitation(r0), grad, rtol=1e-7)
