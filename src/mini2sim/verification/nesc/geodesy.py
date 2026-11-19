"""WGS-84 geodesy and frame transformations for the NESC rotating-Earth harness.

Frames
------
* ECI: Earth-centred inertial. Its x-axis coincides with the ECEF x-axis at
  ``t = 0`` (Greenwich sidereal angle ``GAST_0 = 0``; the NESC cases begin with
  the Earth-fixed and inertial frames aligned), z along the rotation axis.
* ECEF: Earth-centred Earth-fixed, rotating at ``WGS84_OMEGA`` about z.
* NED: local north-east-down tangent frame at the *geodetic* latitude/longitude.

ECI -> ECEF is ``Rz(theta)`` with ``theta = omega_E t``::

    C_ecef<-eci = [[ cos th, sin th, 0],
                   [-sin th, cos th, 0],
                   [ 0,      0,      1]]

Not used by the flat-Earth simulator (conventions: WGS-84/ECEF/ECI only in
``logs/`` and ``verification/nesc/``).
"""

from __future__ import annotations

import numpy as np

from mini2sim.env.gravity import WGS84_A, WGS84_E2, WGS84_OMEGA

FT = 0.3048  # m per ft (exact)
SLUG = 14.5939029372  # kg per slug
SLUG_FT2 = SLUG * FT * FT  # kg m^2 per slug ft^2
LBF = 4.4482216152605  # N per lbf


def geodetic_to_ecef(lat_rad: float, lon_rad: float, h_m: float) -> np.ndarray:
    """ECEF position [m] from geodetic latitude, longitude, ellipsoidal height."""
    s, c = np.sin(lat_rad), np.cos(lat_rad)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s * s)
    return np.array(
        [
            (n + h_m) * c * np.cos(lon_rad),
            (n + h_m) * c * np.sin(lon_rad),
            (n * (1.0 - WGS84_E2) + h_m) * s,
        ]
    )


def ecef_to_geodetic(r_ecef: np.ndarray, iterations: int = 6) -> tuple[float, float, float]:
    """Geodetic ``(lat, lon, h)`` [rad, rad, m] from ECEF position by fixed-point iteration.

    Iterates ``lat = atan2(z + e^2 N sin(lat), p)`` (converges to < 1e-15 rad in a
    few iterations for |h| << a).
    """
    x, y, z = (float(v) for v in r_ecef)
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    h = 0.0
    for _ in range(iterations):
        s = np.sin(lat)
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s * s)
        h = p / np.cos(lat) - n if abs(lat) < 1.4 else z / s - n * (1.0 - WGS84_E2)
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    return float(lat), float(lon), float(h)


def dcm_ecef_to_ned(lat_rad: float, lon_rad: float) -> np.ndarray:
    """Rotation matrix taking ECEF components to NED components."""
    sl, cl = np.sin(lat_rad), np.cos(lat_rad)
    so, co = np.sin(lon_rad), np.cos(lon_rad)
    return np.array(
        [
            [-sl * co, -sl * so, cl],
            [-so, co, 0.0],
            [-cl * co, -cl * so, -sl],
        ]
    )


def dcm_eci_to_ecef(t: float, omega_e: float = WGS84_OMEGA) -> np.ndarray:
    """Rotation matrix taking ECI components to ECEF components at time ``t`` [s]."""
    th = omega_e * t
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def earth_rate_vector(omega_e: float = WGS84_OMEGA) -> np.ndarray:
    """Earth rotation vector ``[0, 0, omega_E]`` (ECI or ECEF components)."""
    return np.array([0.0, 0.0, omega_e])
