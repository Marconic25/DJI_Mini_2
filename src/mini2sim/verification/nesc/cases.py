"""NESC atmospheric check-case definitions (cases 1-3).

Source: NASA/TM-2015-218675 "Six-Degree-of-Freedom Simulation Check-Cases"
(Vol. I-II, Murri, Jackson et al.) and the NESC Academy web pages
https://nescacademy.nasa.gov/flightsim/2015 (``/bodies``, ``/atmospheric/acc01..03``).
Imperial inputs are converted to SI at this boundary.

* Case 1 - dropped sphere, dragless (``C_D = 0``), J2 gravity, WGS-84 rotating
  Earth, US-1976 atmosphere (no wind), from 30 000 ft MSL at lat = lon = 0,
  body axes aligned with NED, inertial body rate 0 (relative to NED:
  ``-0.004178073 deg/s`` roll = minus the Earth rate), 30 s.
* Case 2 - tumbling brick, dragless and undamped, same site/atmosphere/gravity,
  rate relative to NED ``[9.995821927, 20, 30] deg/s`` (inertial ``[10, 20, 30]``), 30 s.
* Case 3 - as case 2 with aerodynamic rate damping ``C_lp = C_mq = C_nr = -1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mini2sim.verification.nesc.geodesy import FT, SLUG, SLUG_FT2
from mini2sim.verification.nesc.rotating_earth import Body

DEG = np.pi / 180.0


def sphere_body(cd: float = 0.0) -> Body:
    """NESC atmospheric spheroid: 1 slug, I = 3.6 slug ft^2 (isotropic), S = 0.1963495 ft^2."""
    i = 3.6 * SLUG_FT2
    return Body("atmospheric_sphere", 1.0 * SLUG, np.eye(3) * i, s_ref=0.1963495 * FT**2, cd=cd)


def brick_body(cd: float = 0.0, damping: float = 0.0) -> Body:
    """NESC brick (8 x 4 x 2.25 in). ``damping`` scales C_lp = C_mq = C_nr (0 or -1 in the TM)."""
    inertia = np.diag([0.001894220, 0.006211019, 0.007194665]) * SLUG_FT2
    return Body(
        "brick",
        0.155404754 * SLUG,
        inertia,
        s_ref=0.22222 * FT**2,
        b_ref=0.33333 * FT,
        c_ref=0.66667 * FT,
        cd=cd,
        clp=damping,
        cmq=damping,
        cnr=damping,
    )


@dataclass(frozen=True)
class NescCase:
    """Initial conditions and models of an NESC atmospheric case."""

    number: int
    title: str
    body: Body
    lat_deg: float
    lon_deg: float
    alt_ft: float
    vel_ned_ft_s: tuple[float, float, float]
    euler_rpy_deg: tuple[float, float, float]
    rate_wrt_ned_deg_s: tuple[float, float, float]  # (p, q, r) body w.r.t. NED, body axes
    duration_s: float
    reference_file: str  # CSV in mini2sim/verification/nesc/data


CASES: dict[int, NescCase] = {
    1: NescCase(
        1,
        "Dropped sphere, dragless",
        sphere_body(cd=0.0),
        0.0,
        0.0,
        30000.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (-0.004178073, 0.0, 0.0),
        30.0,
        "atmos_01_ref.csv",
    ),
    2: NescCase(
        2,
        "Tumbling brick, dragless",
        brick_body(cd=0.0, damping=0.0),
        0.0,
        0.0,
        30000.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (9.995821927, 20.0, 30.0),
        30.0,
        "atmos_02_ref.csv",
    ),
    3: NescCase(
        3,
        "Tumbling brick, dragless, with aerodynamic damping",
        brick_body(cd=0.0, damping=-1.0),
        0.0,
        0.0,
        30000.0,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (9.995821927, 20.0, 30.0),
        30.0,
        "atmos_03_ref.csv",
    ),
}
