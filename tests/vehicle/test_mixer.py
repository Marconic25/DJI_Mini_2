"""Mixer tests (VEH-REQ-003) and saturation priorities."""

import numpy as np
import pytest

from mini2sim.vehicle.mixer import Mixer
from mini2sim.vehicle.params import load_params

P = load_params()
MIX = Mixer(P.rotor, P.motor.omega_min, P.motor.omega_max)


@pytest.mark.req("VEH-REQ-003")
def test_round_trip_unsaturated_random_speeds():
    rng = np.random.default_rng(0)
    for _ in range(500):
        w = rng.uniform(P.motor.omega_min + 10, P.motor.omega_max - 10, 4)
        thrusts = P.rotor.kt * w**2
        wrench = MIX.forward(thrusts)
        res = MIX.allocate(wrench)
        assert not res.saturated
        wrench_back = MIX.forward(P.rotor.kt * res.omega_cmd**2)
        assert np.max(np.abs(wrench_back - wrench) / np.abs(wrench).max()) < 1e-12
        assert np.max(np.abs(res.omega_cmd - w) / w) < 1e-12


@pytest.mark.req("VEH-REQ-003")
def test_round_trip_wrench_first():
    t_h = 0.242 * 9.81
    wrench = np.array([t_h, 1e-3, -2e-3, 5e-5])
    res = MIX.allocate(wrench)
    back = MIX.forward(P.rotor.kt * res.omega_cmd**2)
    assert np.max(np.abs(back - wrench) / np.abs(wrench)) < 1e-12
    assert np.allclose(MIX.matrix @ MIX.inverse, np.eye(4), atol=1e-14)


def test_density_scaling_in_allocation():
    wrench = np.array([2.0, 0, 0, 0])
    w1 = MIX.allocate(wrench, sigma=1.0).omega_cmd
    w2 = MIX.allocate(wrench, sigma=0.8).omega_cmd
    assert np.allclose(w2, w1 / np.sqrt(0.8))


def test_yaw_sacrificed_first():
    tmin, tmax = MIX.thrust_limits()
    # hover thrust with a huge yaw demand: roll/pitch/thrust must be exactly preserved
    wrench = np.array([2.4, 2e-3, -1e-3, 5e-2])
    res = MIX.allocate(wrench)
    assert res.saturated and res.yaw_scale < 1.0
    got = MIX.forward(res.thrusts)
    assert got[0] == pytest.approx(wrench[0], rel=1e-9)
    assert got[1] == pytest.approx(wrench[1], rel=1e-9)
    assert got[2] == pytest.approx(wrench[2], rel=1e-9)
    assert 0.0 <= got[3] < wrench[3]
    assert np.all(res.thrusts >= tmin - 1e-12) and np.all(res.thrusts <= tmax + 1e-12)
    assert np.all(res.omega_cmd <= P.motor.omega_max + 1e-9)


def test_roll_pitch_preserved_over_yaw_and_collective_shifts_near_max():
    tmin, tmax = MIX.thrust_limits()
    wrench = np.array([4 * tmax * 0.98, 4e-3, 0.0, 1e-2])
    res = MIX.allocate(wrench)
    got = MIX.forward(res.thrusts)
    assert res.saturated
    assert got[1] == pytest.approx(wrench[1], rel=1e-9)  # roll kept
    assert got[0] < wrench[0]  # collective shed to keep roll authority
    assert np.all(res.thrusts <= tmax + 1e-12)


def test_always_within_limits_random():
    rng = np.random.default_rng(3)
    tmin, tmax = MIX.thrust_limits()
    for _ in range(300):
        wrench = np.array(
            [
                rng.uniform(0, 6),
                rng.normal(scale=0.05),
                rng.normal(scale=0.05),
                rng.normal(scale=0.01),
            ]
        )
        res = MIX.allocate(wrench)
        assert np.all(res.thrusts >= tmin - 1e-12) and np.all(res.thrusts <= tmax + 1e-12)
        assert np.all(np.isfinite(res.omega_cmd))
