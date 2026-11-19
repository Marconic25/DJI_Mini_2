"""Airframe aerodynamics unit tests."""

import numpy as np
import pytest

from mini2sim.vehicle.aero import airframe_force_moment
from mini2sim.vehicle.params import RHO0, load_params

P = load_params()
W = np.full(4, 950.0)


def test_drag_opposes_relative_velocity_random():
    rng = np.random.default_rng(1)
    for _ in range(200):
        v = rng.normal(scale=8.0, size=3)
        f, _ = airframe_force_moment(v, RHO0, W, P.aero, P.rotor)
        assert float(f @ v) < 0.0
        # componentwise opposition
        assert np.all(f * v <= 0.0)


def test_zero_relative_velocity_zero_force():
    f, m = airframe_force_moment(np.zeros(3), RHO0, W, P.aero, P.rotor)
    assert np.allclose(f, 0) and np.allclose(m, 0)


def test_quadratic_parasitic_scaling_and_density():
    cda = P.aero.cda
    f, _ = airframe_force_moment(np.array([0.0, 0.0, 10.0]), RHO0, np.zeros(4), P.aero, P.rotor)
    assert f[2] == pytest.approx(-0.5 * RHO0 * cda[2] * 100.0)
    f2, _ = airframe_force_moment(np.array([0.0, 0.0, 20.0]), RHO0, np.zeros(4), P.aero, P.rotor)
    assert f2[2] == pytest.approx(4 * f[2])
    f3, _ = airframe_force_moment(
        np.array([0.0, 0.0, 10.0]), 0.5 * RHO0, np.zeros(4), P.aero, P.rotor
    )
    assert f3[2] == pytest.approx(0.5 * f[2])


def test_rotor_drag_linear_in_speed_and_rotor_speed():
    from dataclasses import replace

    aero = replace(P.aero, cda=(0.0, 0.0, 0.0))
    f1, _ = airframe_force_moment(np.array([4.0, 0, 0]), RHO0, W, aero, P.rotor)
    f2, _ = airframe_force_moment(np.array([8.0, 0, 0]), RHO0, W, aero, P.rotor)
    f3, _ = airframe_force_moment(np.array([4.0, 0, 0]), RHO0, 2 * W, aero, P.rotor)
    assert f2[0] == pytest.approx(2 * f1[0])
    assert f3[0] == pytest.approx(2 * f1[0])
    assert f1[0] == pytest.approx(-aero.rotor_drag_k * W.sum() * 4.0)


def test_forward_flight_pitch_up_moment_from_rotor_plane_drag():
    _, m = airframe_force_moment(np.array([10.0, 0, 0]), RHO0, W, P.aero, P.rotor)
    assert m[1] > 0  # nose-up
