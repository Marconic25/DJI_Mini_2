"""WGS-84 geodetic <-> ECEF <-> local NED conversions (exact, ellipsoidal).

No flat-Earth approximation is used. All angles are in **radians**, all
lengths in **metres**, heights are *ellipsoidal* heights above the WGS-84
ellipsoid.

Equations
---------
Prime-vertical radius of curvature ``N(phi) = a / sqrt(1 - e2 sin^2 phi)``::

    x = (N + h) cos(phi) cos(lam)
    y = (N + h) cos(phi) sin(lam)
    z = (N (1 - e2) + h) sin(phi)

The ECEF -> NED rotation at a reference point ``(phi0, lam0)`` has the rows
(north, east, down) expressed in ECEF::

    n = [-sin(phi0) cos(lam0), -sin(phi0) sin(lam0),  cos(phi0)]
    e = [-sin(lam0),            cos(lam0),            0        ]
    d = [-cos(phi0) cos(lam0), -cos(phi0) sin(lam0), -sin(phi0)]

and ``ned = R @ (ecef - ecef0)``. The inverse of the geodetic conversion uses
Bowring's iteration (converged to < 1e-9 m in 3-4 iterations for all
terrestrial points).
"""

from __future__ import annotations

import numpy as np

#: WGS-84 semi-major axis [m]
WGS84_A = 6_378_137.0
#: WGS-84 flattening
WGS84_F = 1.0 / 298.257223563
#: first eccentricity squared
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
#: semi-minor axis [m]
WGS84_B = WGS84_A * (1.0 - WGS84_F)


def _prime_vertical_radius(lat):
    return WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)


def geodetic_to_ecef(lat, lon, h):
    """Geodetic (rad, rad, m) -> ECEF ``(x, y, z)`` in metres (broadcasting)."""
    lat, lon, h = np.broadcast_arrays(
        np.asarray(lat, dtype=float), np.asarray(lon, dtype=float), np.asarray(h, dtype=float)
    )
    n = _prime_vertical_radius(lat)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return x, y, z


def ecef_to_geodetic(x, y, z, tol: float = 1e-14, max_iter: int = 20):
    """ECEF (m) -> geodetic ``(lat [rad], lon [rad], h [m])`` (Bowring iteration)."""
    x, y, z = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    )
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))  # initial guess

    def height(lat):
        n = _prime_vertical_radius(lat)
        c, s = np.cos(lat), np.sin(lat)
        # near the poles p/cos(lat) is ill-conditioned: use the z-based form there
        polar = np.abs(c) < 0.5
        h_eq = p / np.where(polar, 1.0, c) - n
        h_pol = z / np.where(polar, s, 1.0) - n * (1.0 - WGS84_E2)
        return np.where(polar, h_pol, h_eq), n

    for _ in range(max_iter):
        h, n = height(lat)
        lat_new = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
        done = np.max(np.abs(lat_new - lat)) < tol
        lat = lat_new
        if done:
            break
    h, _ = height(lat)
    return lat, lon, h


def ned_rotation(lat0: float, lon0: float) -> np.ndarray:
    """Rotation matrix ``R`` such that ``v_ned = R @ v_ecef`` at ``(lat0, lon0)`` [rad]."""
    sp, cp = np.sin(lat0), np.cos(lat0)
    sl, cl = np.sin(lon0), np.cos(lon0)
    return np.array(
        [
            [-sp * cl, -sp * sl, cp],
            [-sl, cl, 0.0],
            [-cp * cl, -cp * sl, -sp],
        ]
    )


def geodetic_to_ned(lat, lon, h, lat0: float, lon0: float, h0: float = 0.0):
    """Geodetic position -> local NED ``(n, e, d)`` [m] about ``(lat0, lon0, h0)``.

    Exact (ECEF based). Note that for points displaced horizontally from the
    origin ``d`` is *not* ``-(h - h0)``: the local tangent plane drops away
    from the ellipsoid (about 7.8 cm per km of horizontal distance).
    """
    x, y, z = geodetic_to_ecef(lat, lon, h)
    x0, y0, z0 = geodetic_to_ecef(lat0, lon0, h0)
    r = ned_rotation(lat0, lon0)
    dx, dy, dz = x - x0, y - y0, z - z0
    n = r[0, 0] * dx + r[0, 1] * dy + r[0, 2] * dz
    e = r[1, 0] * dx + r[1, 1] * dy + r[1, 2] * dz
    d = r[2, 0] * dx + r[2, 1] * dy + r[2, 2] * dz
    return n, e, d


def ned_to_geodetic(n, e, d, lat0: float, lon0: float, h0: float = 0.0):
    """Local NED ``(n, e, d)`` [m] about ``(lat0, lon0, h0)`` -> geodetic (rad, rad, m)."""
    n, e, d = np.broadcast_arrays(
        np.asarray(n, dtype=float), np.asarray(e, dtype=float), np.asarray(d, dtype=float)
    )
    r = ned_rotation(lat0, lon0)
    # R is orthonormal -> inverse is the transpose
    dx = r[0, 0] * n + r[1, 0] * e + r[2, 0] * d
    dy = r[0, 1] * n + r[1, 1] * e + r[2, 1] * d
    dz = r[0, 2] * n + r[1, 2] * e + r[2, 2] * d
    x0, y0, z0 = geodetic_to_ecef(lat0, lon0, h0)
    return ecef_to_geodetic(x0 + dx, y0 + dy, z0 + dz)
