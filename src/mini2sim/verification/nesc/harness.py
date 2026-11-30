"""Run NESC check-cases with the rotating-Earth EOM and compare with reference data.

Typical use::

    from mini2sim.verification.nesc.harness import run_case, load_reference, compare
    result = run_case(1)                       # DataFrame in NESC column names/units
    report = compare(1, result)                # per-variable error vs. tolerance
    assert report.passed

Output columns follow the NESC output specification (feet, degrees, slug...),
so they are directly comparable with the reference CSVs.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np
import pandas as pd

from mini2sim.core.integrators import integrate_fixed, normalize_quaternion_hook
from mini2sim.verification.nesc.cases import CASES, DEG, NescCase
from mini2sim.verification.nesc.geodesy import FT, LBF, SLUG
from mini2sim.verification.nesc.rotating_earth import (
    initial_state,
    outputs,
    rotating_earth_derivative,
)

NMI = 1852.0  # m per nautical mile
KELVIN_TO_RANKINE = 1.8


def _to_frame(case: NescCase, t: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    rows = []
    for ti, xi in zip(t, x, strict=True):
        o = outputs(ti, xi, case.body)
        air = o["air"]
        euler_deg = o["euler"] / DEG
        w_deg = o["omega_bi"] / DEG
        qbar = air["qbar"]
        rows.append(
            {
                "time": ti,
                "gePosition_ft_X": o["ge_pos"][0] / FT,
                "gePosition_ft_Y": o["ge_pos"][1] / FT,
                "gePosition_ft_Z": o["ge_pos"][2] / FT,
                "eiPosition_ft_X": o["ei_pos"][0] / FT,
                "eiPosition_ft_Y": o["ei_pos"][1] / FT,
                "eiPosition_ft_Z": o["ei_pos"][2] / FT,
                "eiVelocity_ft_s_X": o["ei_vel"][0] / FT,
                "eiVelocity_ft_s_Y": o["ei_vel"][1] / FT,
                "eiVelocity_ft_s_Z": o["ei_vel"][2] / FT,
                "feVelocity_ft_s_X": o["fe_vel_ned"][0] / FT,
                "feVelocity_ft_s_Y": o["fe_vel_ned"][1] / FT,
                "feVelocity_ft_s_Z": o["fe_vel_ned"][2] / FT,
                "altitudeMsl_ft": o["altitude"] / FT,
                "longitude_deg": o["longitude"] / DEG,
                "latitude_deg": o["latitude"] / DEG,
                "localGravity_ft_s2": o["local_gravity"] / FT,
                "eulerAngle_deg_Yaw": euler_deg[2],
                "eulerAngle_deg_Pitch": euler_deg[1],
                "eulerAngle_deg_Roll": euler_deg[0],
                "bodyAngularRateWrtEi_deg_s_Roll": w_deg[0],
                "bodyAngularRateWrtEi_deg_s_Pitch": w_deg[1],
                "bodyAngularRateWrtEi_deg_s_Yaw": w_deg[2],
                "speedOfSound_ft_s": air["speed_of_sound"] / FT,
                "airDensity_slug_ft3": air["density"] * FT**3 / SLUG,
                "ambientPressure_lbf_ft2": air["pressure"] * FT**2 / LBF,
                "ambientTemperature_dgR": air["temperature"] * KELVIN_TO_RANKINE,
                "aero_bodyForce_lbf_X": o["force_body"][0] / LBF,
                "aero_bodyForce_lbf_Y": o["force_body"][1] / LBF,
                "aero_bodyForce_lbf_Z": o["force_body"][2] / LBF,
                "aero_bodyMoment_ftlbf_L": o["moment_body"][0] / (LBF * FT),
                "aero_bodyMoment_ftlbf_M": o["moment_body"][1] / (LBF * FT),
                "aero_bodyMoment_ftlbf_N": o["moment_body"][2] / (LBF * FT),
                "mach": air["airspeed"] / air["speed_of_sound"],
                "dynamicPressure_lbf_ft2": qbar * FT**2 / LBF,
                "trueAirspeed_nmi_h": air["airspeed"] * 3600.0 / NMI,
            }
        )
    return pd.DataFrame(rows)


def run_case(case: int | NescCase, dt: float = 0.05, sample_dt: float = 0.1) -> pd.DataFrame:
    """Integrate an NESC case with fixed-step RK4 and return the NESC-format output table.

    Parameters
    ----------
    case : case number (1, 2, 3) or a :class:`NescCase`.
    dt : integration step [s] (must divide ``sample_dt``).
    sample_dt : output interval [s] (reference files use 0.1 s).
    """
    nc = CASES[case] if isinstance(case, int) else case
    x0 = initial_state(
        nc.lat_deg * DEG,
        nc.lon_deg * DEG,
        nc.alt_ft * FT,
        np.array(nc.vel_ned_ft_s) * FT,
        np.array(nc.euler_rpy_deg) * DEG,
        np.array(nc.rate_wrt_ned_deg_s) * DEG,
    )
    store_every = int(round(sample_dt / dt))
    if abs(store_every * dt - sample_dt) > 1e-12:
        raise ValueError("dt must divide sample_dt")
    t, x = integrate_fixed(
        lambda ti, xi: rotating_earth_derivative(ti, xi, nc.body),
        x0,
        0.0,
        nc.duration_s,
        dt,
        post_step=normalize_quaternion_hook(),
        store_every=store_every,
    )
    return _to_frame(nc, t, x)


def load_reference(case: int) -> pd.DataFrame:
    """Reference trajectory shipped in ``mini2sim/verification/nesc/data`` (see its README)."""
    fname = CASES[case].reference_file
    with resources.files("mini2sim.verification.nesc").joinpath("data", fname).open("r") as fh:
        return pd.read_csv(fh)


# Euler-angle columns compared modulo 360 deg.
ANGLE_COLUMNS = {"eulerAngle_deg_Yaw", "eulerAngle_deg_Pitch", "eulerAngle_deg_Roll"}


@dataclass
class VariableComparison:
    name: str
    max_abs_error: float
    tolerance: float
    final_error: float

    @property
    def passed(self) -> bool:
        return self.max_abs_error <= self.tolerance


@dataclass
class ComparisonReport:
    case: int
    variables: list[VariableComparison]

    @property
    def passed(self) -> bool:
        return all(v.passed for v in self.variables)

    def failures(self) -> list[VariableComparison]:
        return [v for v in self.variables if not v.passed]

    def as_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "variable": v.name,
                    "max_abs_error": v.max_abs_error,
                    "tolerance": v.tolerance,
                    "final_error": v.final_error,
                    "passed": v.passed,
                }
                for v in self.variables
            ]
        )


def compare(
    case: int,
    result: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    tolerances: dict[str, float] | None = None,
    scale: float = 1.0,
) -> ComparisonReport:
    """Compare a result table with the reference, variable by variable.

    ``tolerances`` defaults to :data:`mini2sim.verification.nesc.tolerances.TOLERANCES`
    for the case; every entry is an absolute tolerance on the maximum absolute
    difference over all common time samples (angles compared modulo 360 deg).
    ``scale`` multiplies all tolerances.
    """
    from mini2sim.verification.nesc.tolerances import TOLERANCES

    ref = load_reference(case) if reference is None else reference
    tol = TOLERANCES[case] if tolerances is None else tolerances
    n = min(len(ref), len(result))
    out = []
    for name, tl in tol.items():
        a = result[name].to_numpy()[:n]
        b = ref[name].to_numpy()[:n]
        d = a - b
        if name in ANGLE_COLUMNS:
            d = (d + 180.0) % 360.0 - 180.0
        out.append(
            VariableComparison(name, float(np.max(np.abs(d))), tl * scale, float(abs(d[-1])))
        )
    return ComparisonReport(case, out)
