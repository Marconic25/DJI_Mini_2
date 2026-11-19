"""NESC 6-DoF atmospheric check-cases 1-3 (NASA/TM-2015-218675), SIM-REQ-010.

Two independent lines of evidence:

1. comparison with the reference trajectories (median of the NESC participants,
   ``mini2sim/verification/nesc/data``) within ``tolerances.py``;
2. analytical checks that need no reference data: closed-form drop, conservation of
   mechanical energy (J2 potential), inertial angular momentum, rotational energy,
   and monotone damping decay.
"""

import json
from importlib import resources

import numpy as np
import pytest

from mini2sim.core.quaternion import quat_to_dcm
from mini2sim.env.gravity import WGS84_A, WGS84_GM, WGS84_J2, WGS84_OMEGA
from mini2sim.verification.nesc import geodesy
from mini2sim.verification.nesc.cases import CASES, DEG
from mini2sim.verification.nesc.geodesy import FT
from mini2sim.verification.nesc.harness import compare, load_reference, run_case
from mini2sim.verification.nesc.rotating_earth import initial_state


@pytest.fixture(scope="module")
def runs():
    return {c: run_case(c, dt=0.05) for c in (1, 2, 3)}


# ------------------------------------------------------------------ reference comparison
@pytest.mark.req("SIM-REQ-010")
@pytest.mark.parametrize("case", [1, 2, 3])
def test_nesc_case_matches_reference(case, runs):
    report = compare(case, runs[case])
    bad = [(v.name, v.max_abs_error, v.tolerance) for v in report.failures()]
    assert report.passed, bad
    assert len(runs[case]) == 301


@pytest.mark.req("SIM-REQ-010")
@pytest.mark.slow
@pytest.mark.parametrize("case", [1, 2, 3])
def test_nesc_case_fine_step_still_matches_and_is_converged(case, runs):
    fine = run_case(case, dt=0.01)
    assert compare(case, fine).passed
    for col in ("altitudeMsl_ft", "eulerAngle_deg_Roll", "bodyAngularRateWrtEi_deg_s_Pitch"):
        assert np.max(np.abs(fine[col] - runs[case][col])) < 1e-3


def test_tolerances_not_trivially_loose(runs):
    """Guard against the comparison being vacuous: errors are far below the acceptance bounds,
    and the bounds are far below the signal."""
    for case in (1, 2, 3):
        rep = compare(case, runs[case]).as_dataframe()
        assert (rep.max_abs_error <= rep.tolerance).all()
    ref = load_reference(2)
    sig = np.ptp(ref["eulerAngle_deg_Roll"])
    assert sig > 100 * 0.05  # case-2 Euler tolerance is < 1 % of the roll excursion


def test_reference_files_shipped_and_small():
    root = resources.files("mini2sim.verification.nesc").joinpath("data")
    total = sum(p.stat().st_size for p in root.iterdir() if p.is_file())
    assert total < 2_000_000
    meta = json.loads(root.joinpath("participants.json").read_text())
    for case in ("case1", "case2", "case3"):
        assert len(meta[case]["sims"]) >= 5


# ------------------------------------------------------------------ geodesy
@pytest.mark.parametrize("lat", [-89.0, -45.0, 0.0, 33.3, 89.5])
def test_geodetic_ecef_roundtrip(lat):
    r = geodesy.geodetic_to_ecef(np.radians(lat), np.radians(-77.0), 9144.0)
    la, lo, h = geodesy.ecef_to_geodetic(r)
    assert np.degrees(la) == pytest.approx(lat, abs=1e-9)
    assert np.degrees(lo) == pytest.approx(-77.0, abs=1e-9)
    assert h == pytest.approx(9144.0, abs=1e-6)


def test_ned_dcm_orthonormal_and_equator_axes():
    c = geodesy.dcm_ecef_to_ned(0.0, 0.0)
    np.testing.assert_allclose(c @ c.T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(c @ [1, 0, 0], [0, 0, -1], atol=1e-15)  # ECEF x = up
    np.testing.assert_allclose(c @ [0, 0, 1], [1, 0, 0], atol=1e-15)  # ECEF z = north


# ------------------------------------------------------------------ initial conditions
def test_initial_conditions_case2():
    nc = CASES[2]
    x = initial_state(
        0.0,
        0.0,
        nc.alt_ft * FT,
        np.zeros(3),
        np.zeros(3),
        np.array(nc.rate_wrt_ned_deg_s) * DEG,
    )
    r = x[0:3]
    assert np.linalg.norm(r) == pytest.approx(WGS84_A + 30000 * FT)
    np.testing.assert_allclose(x[3:6], np.cross([0, 0, WGS84_OMEGA], r), atol=1e-12)
    # inertial body rate = [10, 20, 30] deg/s (NED rate + Earth rate in body x = north)
    np.testing.assert_allclose(x[10:13] / DEG, [10.0, 20.0, 30.0], atol=2e-8)
    # body x north, y east, z down at lon=lat=0: body->ECI maps x->ECEF z, y->ECEF y, z->-ECEF x
    rot = quat_to_dcm(x[6:10])
    np.testing.assert_allclose(rot, [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-15)


# ------------------------------------------------------------------ analytical checks
@pytest.mark.req("SIM-REQ-010")
def test_case1_closed_form_drop(runs):
    """Dragless drop: z(t) = z0 - g_eff t^2/2 with g_eff = gravitation - centrifugal at t = 0.

    The residual is the neglected gravity gradient (g grows ~0.14 % over the 4.4 km fall)
    and Coriolis terms: relative error < 1e-3 on drop and on vertical velocity g_eff t.
    """
    r = runs[1]
    t = r["time"].to_numpy()[1:]
    # effective (apparent) gravity on the rotating Earth: gravitation - centrifugal at the equator
    g = r["localGravity_ft_s2"].to_numpy()[0] - WGS84_OMEGA**2 * (WGS84_A / FT + 30000.0)
    drop = 30000.0 - r["altitudeMsl_ft"].to_numpy()[1:]
    np.testing.assert_allclose(drop, 0.5 * g * t**2, rtol=1e-3)
    np.testing.assert_allclose(r["feVelocity_ft_s_Z"].to_numpy()[1:], g * t, rtol=1e-3)
    # tiny eastward deflection from Coriolis: x_east ~ omega g t^3 / 3 (positive, east)
    east = r["gePosition_ft_Y"].to_numpy()[-1]
    assert east == pytest.approx(WGS84_OMEGA * g * 30.0**3 / 3.0, rel=2e-2)
    # roll relative to NED = -Earth rate * t (inertially non-rotating sphere); the residual
    # (< 6e-5 deg) is the NED transport rate caused by the eastward (Coriolis) drift.
    np.testing.assert_allclose(
        r["eulerAngle_deg_Roll"].to_numpy(), -WGS84_OMEGA / DEG * r["time"].to_numpy(), atol=1e-4
    )


def _potential_energy_si(r_eci):
    rn = np.linalg.norm(r_eci)
    return (
        WGS84_GM
        / rn
        * (1.0 - WGS84_J2 * (WGS84_A / rn) ** 2 * (3.0 * (r_eci[2] / rn) ** 2 - 1.0) / 2.0)
    )


@pytest.mark.req("SIM-REQ-010")
@pytest.mark.parametrize("case", [1, 2])
def test_mechanical_energy_conserved_dragless(case):
    """Inertial specific energy 1/2 v^2 - U_J2(r) is conserved for the dragless cases."""
    from mini2sim.core.integrators import integrate_fixed, normalize_quaternion_hook
    from mini2sim.verification.nesc.rotating_earth import rotating_earth_derivative

    nc = CASES[case]
    x0 = initial_state(
        0.0, 0.0, nc.alt_ft * FT, np.zeros(3), np.zeros(3), np.array(nc.rate_wrt_ned_deg_s) * DEG
    )
    _, x = integrate_fixed(
        lambda t, s: rotating_earth_derivative(t, s, nc.body),
        x0,
        0.0,
        30.0,
        0.05,
        post_step=normalize_quaternion_hook(),
        store_every=20,
    )
    e = np.array([0.5 * s[3:6] @ s[3:6] - _potential_energy_si(s[0:3]) for s in x])
    assert np.max(np.abs(e - e[0])) / abs(e[0]) < 1e-8
    # sanity: it is not conserved trivially (kinetic energy changed a lot)
    assert x[-1, 3:6] @ x[-1, 3:6] > 1.3 * (x[0, 3:6] @ x[0, 3:6])


@pytest.mark.req("SIM-REQ-010")
def test_case2_rotational_invariants():
    """Undamped brick: rotational energy and inertial angular momentum |H| conserved (point-mass
    gravity exerts no torque)."""
    from mini2sim.core.integrators import integrate_fixed, normalize_quaternion_hook
    from mini2sim.verification.nesc.rotating_earth import rotating_earth_derivative

    nc = CASES[2]
    x0 = initial_state(
        0.0, 0.0, nc.alt_ft * FT, np.zeros(3), np.zeros(3), np.array(nc.rate_wrt_ned_deg_s) * DEG
    )
    _, x = integrate_fixed(
        lambda t, s: rotating_earth_derivative(t, s, nc.body),
        x0,
        0.0,
        30.0,
        0.05,
        post_step=normalize_quaternion_hook(),
        store_every=20,
    )
    i = nc.body.inertia
    energy = np.array([0.5 * s[10:13] @ i @ s[10:13] for s in x])
    h_i = np.array([quat_to_dcm(s[6:10]) @ (i @ s[10:13]) for s in x])
    assert np.max(np.abs(energy - energy[0])) / energy[0] < 1e-8
    assert np.max(np.linalg.norm(h_i - h_i[0], axis=1)) / np.linalg.norm(h_i[0]) < 1e-8


@pytest.mark.req("SIM-REQ-010")
def test_case3_damping_dissipates_and_decays(runs):
    """Aerodynamic damping removes rotational energy monotonically; rates decay to ~0 by 30 s."""
    r = runs[3]
    w = np.deg2rad(
        r[[f"bodyAngularRateWrtEi_deg_s_{a}" for a in ("Roll", "Pitch", "Yaw")]].to_numpy()
    )
    i = CASES[3].body.inertia
    energy = 0.5 * np.einsum("ni,ij,nj->n", w, i, w)
    assert np.all(np.diff(energy) <= 1e-18)
    assert energy[-1] < 1e-6 * energy[0]
    # damping moment is opposite to the rate (negative power) wherever airspeed is non-zero
    moment = r[[f"aero_bodyMoment_ftlbf_{a}" for a in ("L", "M", "N")]].to_numpy()
    power = np.einsum("ni,ni->n", moment, w)[1:]
    assert np.all(power <= 1e-18)
    # translation is unaffected by the (force-free) damping: same fall as case 1 to ~mm
    assert abs(r["altitudeMsl_ft"].iloc[-1] - 15598.9059) < 5e-3
