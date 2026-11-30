"""International Standard Atmosphere (US Standard Atmosphere 1976), troposphere.

Valid for geopotential altitudes ``-5000 m <= H <= 11000 m`` (one linear
temperature layer, ``L = 6.5 K/km``). The Mini 2 operates below ~0.5 km, so a
single layer is all that is required.

Altitude handling
-----------------
The hydrostatic equation is written in **geopotential** altitude ``H``::

    H = r0 h / (r0 + h),     r0 = 6 356 766 m       (US-1976 effective radius)

where ``h`` is geometric altitude above mean sea level. :func:`atmosphere`
accepts either (``altitude_type="geometric"`` is the default because flight
logs and the simulator carry geometric/MSL altitude). Below 500 m the
difference ``h - H`` is < 4 cm / 0.01 %, but it is kept for correctness.

Equations (``T0 = 288.15 K``, ``p0 = 101 325 Pa``, ``g0 = 9.80665 m/s^2``,
``R = 287.05287 J/(kg K)``, ``gamma = 1.4``)::

    T(H)   = T0 + dT - L H
    p(H)   = p0 (T(H) / (T0 + dT)) ^ (g0 / (R L))
    rho    = p / (R T)
    a      = sqrt(gamma R T)
    mu     = beta T^1.5 / (T + S)           (Sutherland, beta = 1.458e-6, S = 110.4 K)

Temperature offset (ISA + dT)
-----------------------------
``delta_T`` shifts the whole temperature profile by a constant while keeping
the sea-level *pressure* at ``p0`` and the same lapse rate. The hydrostatic
relation is re-integrated with the offset profile (the closed form above), so
pressure *altitude* and density altitude differ as on a real hot/cold day. For
``delta_T = 0`` the result is exactly ISA. Density therefore falls with
``delta_T`` as ``~ 1/(T0 + dT)`` at sea level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_AIR = 287.05287  # J/(kg K), specific gas constant for dry air (US-1976)
GAMMA = 1.4
G0 = 9.80665
T0 = 288.15  # K, ISA sea-level temperature
P0 = 101325.0  # Pa, ISA sea-level pressure
LAPSE = 0.0065  # K/m, troposphere lapse rate
R_EARTH_EFF = 6356766.0  # m, US-1976 effective Earth radius for geopotential altitude
H_MIN = -5000.0
H_MAX = 11000.0
SUTHERLAND_BETA = 1.458e-6  # kg/(m s K^0.5)
SUTHERLAND_S = 110.4  # K


@dataclass(frozen=True)
class AtmosphereState:
    """Atmospheric properties (SI). Fields are scalars or arrays matching the input altitude."""

    temperature: np.ndarray  # K
    pressure: np.ndarray  # Pa
    density: np.ndarray  # kg/m^3
    speed_of_sound: np.ndarray  # m/s
    viscosity: np.ndarray  # Pa s (dynamic)

    @property
    def T(self):  # noqa: N802
        return self.temperature

    @property
    def p(self):
        return self.pressure

    @property
    def rho(self):
        return self.density

    @property
    def a(self):
        return self.speed_of_sound

    @property
    def mu(self):
        return self.viscosity


def geometric_to_geopotential(h_m):
    """Geopotential altitude ``H = r0 h / (r0 + h)`` [m] from geometric altitude ``h`` [m]."""
    h = np.asarray(h_m, dtype=float)
    return R_EARTH_EFF * h / (R_EARTH_EFF + h)


def geopotential_to_geometric(H_m):  # noqa: N803
    """Geometric altitude ``h = r0 H / (r0 - H)`` [m] from geopotential altitude ``H`` [m]."""
    H = np.asarray(H_m, dtype=float)  # noqa: N806
    return R_EARTH_EFF * H / (R_EARTH_EFF - H)


def atmosphere(
    altitude_m,
    delta_T: float = 0.0,  # noqa: N803
    altitude_type: str = "geometric",
    sea_level_pressure: float = P0,
) -> AtmosphereState:
    """ISA troposphere properties at ``altitude_m``.

    Parameters
    ----------
    altitude_m : scalar or array, altitude above MSL [m].
    delta_T : temperature offset ``ISA + dT`` [K]; default 0 (standard day).
    altitude_type : ``"geometric"`` (default) or ``"geopotential"``.
    sea_level_pressure : pressure at ``H = 0`` [Pa]; default ISA 101 325 Pa
        (use the QNH-like value to model a non-standard pressure day).

    Raises
    ------
    ValueError
        if the geopotential altitude is outside ``[-5000, 11000]`` m.
    """
    if altitude_type == "geometric":
        H = geometric_to_geopotential(altitude_m)  # noqa: N806
    elif altitude_type == "geopotential":
        H = np.asarray(altitude_m, dtype=float)  # noqa: N806
    else:
        raise ValueError("altitude_type must be 'geometric' or 'geopotential'")
    if np.any(H < H_MIN) or np.any(H > H_MAX):
        raise ValueError(f"altitude outside troposphere model range [{H_MIN}, {H_MAX}] m")

    t_sl = T0 + delta_T
    temp = t_sl - LAPSE * H
    exponent = G0 / (R_AIR * LAPSE)
    p = sea_level_pressure * (temp / t_sl) ** exponent
    rho = p / (R_AIR * temp)
    a = np.sqrt(GAMMA * R_AIR * temp)
    mu = SUTHERLAND_BETA * temp**1.5 / (temp + SUTHERLAND_S)
    return AtmosphereState(temp, p, rho, a, mu)
