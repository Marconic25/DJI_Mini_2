"""Rotor/motor unit tests."""

import numpy as np
import pytest

from mini2sim.vehicle.params import RHO0, load_params
from mini2sim.vehicle.rotor import (
    clip_command,
    motor_derivative,
    rotor_force_moment,
    thrust_torque,
)

P = load_params()


def test_thrust_quadratic_and_density_scaling():
    w = np.array([500.0, 1000.0, 500.0, 1000.0])
    t, q = thrust_torque(w, RHO0, P.rotor)
    assert t[1] == pytest.approx(4 * t[0])
    assert q[1] == pytest.approx(4 * q[0])
    t2, _ = thrust_torque(w, 0.8 * RHO0, P.rotor)
    assert np.allclose(t2, 0.8 * t)


def test_motor_lag_step_response():
    """Analytic first-order step: w(t) = w0 + (cmd - w0)(1 - exp(-t/tau))."""
    tau, dt = P.motor.tau, 1e-4
    w0, cmd = 600.0, 900.0
    w = np.array([w0])
    for _ in range(int(round(3 * tau / dt))):
        w = w + dt * motor_derivative(w, np.array([cmd]), P.motor)  # Euler, fine at dt << tau
    expected = w0 + (cmd - w0) * (1 - np.exp(-3.0))
    assert w[0] == pytest.approx(expected, rel=2e-3)
    # time constant: 63.2 % at t = tau
    w = np.array([w0])
    for _ in range(int(round(tau / dt))):
        w = w + dt * motor_derivative(w, np.array([cmd]), P.motor)
    assert (w[0] - w0) / (cmd - w0) == pytest.approx(1 - np.exp(-1), abs=3e-3)


def test_command_saturation():
    c = clip_command(np.array([-5.0, 1e5, 800.0, 0.0]), P.motor)
    assert c[0] == P.motor.omega_min and c[1] == P.motor.omega_max and c[2] == 800.0
    assert c[3] == P.motor.omega_min
    d = motor_derivative(np.full(4, 500.0), np.full(4, 1e6), P.motor)
    assert np.allclose(d, (P.motor.omega_max - 500.0) / P.motor.tau)


def test_yaw_moment_sign_vs_spin():
    """CCW rotors (1, 2) spinning faster -> reaction yaws the body clockwise (+z, nose right)."""
    base = np.full(4, 900.0)
    w = base.copy()
    w[[0, 1]] += 50.0  # CCW rotors faster
    _, m = rotor_force_moment(w, RHO0, P.rotor)
    assert m[2] > 0
    w = base.copy()
    w[[2, 3]] += 50.0  # CW rotors faster
    _, m = rotor_force_moment(w, RHO0, P.rotor)
    assert m[2] < 0
    _, m0 = rotor_force_moment(base, RHO0, P.rotor)
    assert abs(m0[2]) < 1e-15  # equal speeds -> yaw cancels


def test_roll_pitch_moment_signs():
    base = np.full(4, 900.0)
    # more thrust on the front rotors (1 FR, 3 FL) -> nose up -> +My
    w = base.copy()
    w[[0, 2]] += 50
    _, m = rotor_force_moment(w, RHO0, P.rotor)
    assert m[1] > 0 and abs(m[0]) < 1e-12
    # more thrust on the left rotors (2 RL, 3 FL) -> right wing down -> +Mx
    w = base.copy()
    w[[1, 2]] += 50
    _, m = rotor_force_moment(w, RHO0, P.rotor)
    assert m[0] > 0 and abs(m[1]) < 1e-12


def test_thrust_points_up():
    f, _ = rotor_force_moment(np.full(4, 900.0), RHO0, P.rotor)
    assert f[2] < 0 and f[0] == 0 and f[1] == 0


def test_optional_inflow_correction_disabled_by_default_and_reduces_thrust_in_climb():
    import dataclasses

    assert P.rotor.inflow_gain == 0.0
    w = np.full(4, 900.0)
    t0, _ = thrust_torque(w, RHO0, P.rotor, v_climb=5.0)
    r = dataclasses.replace(P.rotor, inflow_gain=1.0)
    t1, _ = thrust_torque(w, RHO0, r, v_climb=5.0)
    assert np.all(t1 < t0)
