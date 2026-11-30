"""Vehicle model: hover trim (VEH-REQ-001), force/moment consistency, momentum theory."""

import numpy as np
import pytest

from mini2sim.core.quaternion import euler_to_quat
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import G0, RHO0

VEH = Mini2Vehicle()


@pytest.mark.req("VEH-REQ-001")
def test_hover_trim_exists_with_30_percent_margin():
    w_h, margin = VEH.hover_trim(RHO0)
    assert margin >= 0.30
    x = np.zeros(13)
    x[6] = 1.0
    f, m = VEH.forces_moments(x, w_h, RHO0)
    # thrust balances weight, no net horizontal force or moment
    assert f[2] + VEH.mass * G0 == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(f[:2], 0, atol=1e-12)
    assert np.allclose(m, 0, atol=1e-12)
    assert VEH.params.motor.omega_min < w_h[0] < VEH.params.motor.omega_max


@pytest.mark.req("VEH-REQ-001")
def test_hover_trim_lower_density_needs_more_speed_and_less_margin():
    w0, m0 = VEH.hover_trim(RHO0)
    w1, m1 = VEH.hover_trim(0.9)  # ~ 1500 m / hot day
    assert w1[0] > w0[0] and m1 < m0
    assert m1 > 0.30


def test_wind_changes_only_relative_velocity():
    """Vehicle at rest in a 5 m/s north wind sees drag in the wind direction (body = NED here)."""
    w_h, _ = VEH.hover_trim()
    x = np.zeros(13)
    x[6] = 1.0
    f, _ = VEH.forces_moments(x, w_h, RHO0, wind_ned=np.array([5.0, 0.0, 0.0]))
    assert f[0] > 0 and abs(f[1]) < 1e-12
    # same result as vehicle moving at -5 m/s in still air
    x2 = x.copy()
    x2[3] = -5.0
    f2, _ = VEH.forces_moments(x2, w_h, RHO0)
    assert np.allclose(f, f2)


def test_wind_rotated_into_body_axes():
    w_h, _ = VEH.hover_trim()
    x = np.zeros(13)
    x[6:10] = euler_to_quat(0, 0, np.pi / 2)  # nose East
    f, _ = VEH.forces_moments(x, w_h, RHO0, wind_ned=np.array([5.0, 0.0, 0.0]))
    # North wind hits the left side of an East-facing vehicle: pushes body -y
    assert f[1] < 0 and abs(f[0]) < 1e-9


def test_momentum_theory_sanity():
    """Hover induced velocity, ideal power, figure of merit, implied endurance."""
    s = VEH.hover_summary(RHO0)
    p = VEH.params
    # v_i = sqrt(T / (2 rho A)) with T = m g and total disc area
    area = 4 * p.rotor.disk_area
    assert s["v_induced"] == pytest.approx(np.sqrt(VEH.mass * G0 / (2 * RHO0 * area)))
    assert 4.0 < s["v_induced"] < 5.5  # ~4.7 m/s for 0.24 kg on 4 x 4.7 in discs
    assert s["p_ideal"] == pytest.approx(VEH.mass * G0 * s["v_induced"])
    assert 9.0 < s["p_ideal"] < 14.0
    # small rotors: realistic figure of merit 0.3 - 0.65
    assert 0.35 < s["figure_of_merit"] < 0.65
    # rpm in a plausible range for 4.7 in props
    assert 6000 < s["rpm_hover"] < 12000
    # 31 min spec at 17 kph: average power implied by the battery energy
    assert s["spec_avg_power"] == pytest.approx(33.5, abs=0.5)
    # hover is the worst-case power: hover endurance below spec flight time but same order
    assert (
        0.7 * p.battery.max_flight_time_min
        < s["hover_endurance_min"]
        < p.battery.max_flight_time_min
    )
    # upper bound on figure of merit implied by the spec (all battery energy, eta 0.75, avionics):
    shaft_spec = (s["spec_avg_power"] - p.battery.avionics_power) * p.battery.drive_efficiency
    fm_implied = s["p_ideal"] / shaft_spec
    assert 0.4 < fm_implied < 0.65
