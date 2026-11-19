"""Gravity models.

* :func:`constant_gravity_ned` - flat-Earth constant gravity (used by the 6-DoF
  vehicle simulation).
* :func:`wgs84_normal_gravity` - WGS-84 normal gravity (Somigliana closed form
  on the ellipsoid + free-air height correction), the *total* gravity
  (gravitation + centrifugal) at the Earth's surface.
* :func:`j2_gravitation` - J2 gravitational acceleration vector, used by the
  NESC rotating-Earth harness (:mod:`mini2sim.verification.nesc`).

WGS-84 constants are from NIMA TR8350.2 (3rd ed. amendment 1/2000).
"""

from __future__ import annotations

import numpy as np

G0 = 9.80665
"""Standard gravity [m/s^2]."""

# WGS-84 defining and derived constants
WGS84_A = 6378137.0  # m, semi-major axis
WGS84_F = 1.0 / 298.257223563  # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared
WGS84_OMEGA = 7.292115e-5  # rad/s, Earth rotation rate
WGS84_GM = 3.986004418e14  # m^3/s^2
WGS84_GAMMA_E = 9.7803253359  # m/s^2, normal gravity at the equator
WGS84_GAMMA_P = 9.8321849378  # m/s^2, normal gravity at the poles
WGS84_K = (WGS84_B * WGS84_GAMMA_P - WGS84_A * WGS84_GAMMA_E) / (WGS84_A * WGS84_GAMMA_E)
WGS84_M = WGS84_OMEGA**2 * WGS84_A**2 * WGS84_B / WGS84_GM
WGS84_J2 = 1.08262998905e-3  # un-normalised second zonal harmonic


def constant_gravity_ned(g: float = G0) -> np.ndarray:
    """Gravity vector ``[0, 0, g]`` in NED [m/s^2]."""
    return np.array([0.0, 0.0, g])


def wgs84_normal_gravity(lat_rad, h_m=0.0):
    """Normal gravity magnitude [m/s^2] at geodetic latitude ``lat_rad``, height ``h_m``.

    On the ellipsoid (Somigliana)::

        gamma(phi) = gamma_e (1 + k sin^2 phi) / sqrt(1 - e^2 sin^2 phi)

    with ``k = (b gamma_p - a gamma_e) / (a gamma_e)``. Height correction
    (second-order free-air, NIMA TR8350.2 eq. 4-3)::

        gamma(h) = gamma(phi) [1 - 2/a (1 + f + m - 2 f sin^2 phi) h + 3 h^2 / a^2]

    with ``m = omega^2 a^2 b / GM``. Valid for |h| << a (error < 1e-6 m/s^2 up
    to ~20 km altitude). Includes the centrifugal contribution.
    """
    lat = np.asarray(lat_rad, dtype=float)
    h = np.asarray(h_m, dtype=float)
    s2 = np.sin(lat) ** 2
    gamma0 = WGS84_GAMMA_E * (1.0 + WGS84_K * s2) / np.sqrt(1.0 - WGS84_E2 * s2)
    corr = 1.0 - 2.0 / WGS84_A * (1.0 + WGS84_F + WGS84_M - 2.0 * WGS84_F * s2) * h
    corr = corr + 3.0 * h * h / WGS84_A**2
    return gamma0 * corr


def j2_gravitation(
    r_ecef: np.ndarray, gm: float = WGS84_GM, j2: float = WGS84_J2, a: float = WGS84_A
):
    """J2 gravitational acceleration [m/s^2] at Earth-centred position ``r`` [m].

    The potential ``U = GM/r [1 - J2 (a/r)^2 (3 sin^2 phi_c - 1)/2]`` (``phi_c``
    geocentric latitude, ``sin phi_c = z/r``) is axisymmetric about the polar
    axis, so the same expression applies in ECEF and in ECI (whose z-axes
    coincide). Gradient::

        a_x = -GM x / r^3 [1 + 3/2 J2 (a/r)^2 (1 - 5 z^2/r^2)]
        a_y = -GM y / r^3 [1 + 3/2 J2 (a/r)^2 (1 - 5 z^2/r^2)]
        a_z = -GM z / r^3 [1 + 3/2 J2 (a/r)^2 (3 - 5 z^2/r^2)]

    This is *gravitation only* (no centrifugal term).
    """
    r = np.asarray(r_ecef, dtype=float)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    rn = np.linalg.norm(r, axis=-1)
    k = 1.5 * j2 * (a / rn) ** 2
    zr2 = (z / rn) ** 2
    c = -gm / rn**3
    return np.stack(
        [
            c * x * (1.0 + k * (1.0 - 5.0 * zr2)),
            c * y * (1.0 + k * (1.0 - 5.0 * zr2)),
            c * z * (1.0 + k * (3.0 - 5.0 * zr2)),
        ],
        axis=-1,
    )
