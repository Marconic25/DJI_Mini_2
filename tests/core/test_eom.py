"""Tests for the flat-Earth rigid-body EOM (free fall, Coriolis, invariants)."""

import numpy as np
import pytest

from mini2sim.core import quaternion as Q
from mini2sim.core.eom import (
    G0,
    GRAVITY_NED,
    angular_momentum_ned,
    rigid_body_derivative,
    rotational_kinetic_energy,
)
from mini2sim.core.integrators import integrate_fixed, normalize_quaternion_hook
from mini2sim.core.state import RigidBodyState

MASS = 0.249
INERTIA = np.diag([2.0e-3, 2.5e-3, 4.0e-3])
ZERO3 = np.zeros(3)


def deriv_fn(force=ZERO3, moment=ZERO3, mass=MASS, inertia=INERTIA, gravity=GRAVITY_NED):
    return lambda t, x: rigid_body_derivative(x, force, moment, mass, inertia, gravity)


def test_free_fall_matches_closed_form():
    x0 = RigidBodyState(pos_ned=[0, 0, -100.0]).to_vector()
    t, x = integrate_fixed(deriv_fn(), x0, 0.0, 3.0, 0.01)
    np.testing.assert_allclose(x[-1, 2], -100.0 + 0.5 * G0 * 9.0, rtol=1e-13)
    np.testing.assert_allclose(x[-1, 5], G0 * 3.0, rtol=1e-13)
    np.testing.assert_allclose(x[-1, 0:2], 0.0, atol=1e-13)


def test_free_fall_tilted_attitude_still_falls_down_in_ned():
    q = Q.euler_to_quat(0.4, -0.3, 1.0)
    x0 = RigidBodyState(quat=q).to_vector()
    _, x = integrate_fixed(deriv_fn(), x0, 0.0, 2.0, 0.01)
    pos = x[-1, 0:3]
    np.testing.assert_allclose(pos, [0, 0, 0.5 * G0 * 4.0], atol=1e-10)
    v_ned = Q.rotate_vector(x[-1, 6:10], x[-1, 3:6])
    np.testing.assert_allclose(v_ned, [0, 0, 2 * G0], atol=1e-10)


def test_hover_equilibrium_has_zero_derivative():
    x0 = RigidBodyState().to_vector()
    f = np.array([0.0, 0.0, -MASS * G0])  # thrust up (-z body)
    xdot = rigid_body_derivative(x0, f, ZERO3, MASS, INERTIA)
    np.testing.assert_allclose(xdot, 0.0, atol=1e-15)


def test_hover_equilibrium_tilted():
    q = Q.euler_to_quat(0.2, 0.1, 0.5)
    f = np.array([0.0, 0.0, -MASS * G0 / (np.cos(0.2) * np.cos(0.1))])
    # thrust along -z_body does not balance weight at a tilt: the horizontal residual
    # equals m g sin(tilt) -> check the exact residual instead.
    x0 = RigidBodyState(quat=q).to_vector()
    xdot = rigid_body_derivative(x0, f, ZERO3, MASS, INERTIA)
    r = Q.quat_to_dcm(q)
    expected_acc_ned = r @ (f / MASS) + GRAVITY_NED
    np.testing.assert_allclose(r @ xdot[3:6], expected_acc_ned, atol=1e-12)


def test_coriolis_term_constant_body_velocity():
    """Spinning body: holding v_body constant needs F = m (omega x v) (centripetal force)."""
    v = np.array([3.0, -1.0, 0.5])
    w = np.array([0.2, 0.1, 1.5])
    x0 = np.concatenate([ZERO3, v, Q.IDENTITY, w])
    # With I w x w = 0 for isotropic inertia the angular rate is constant too.
    inertia = np.eye(3) * 3e-3
    zero_g = np.zeros(3)
    xdot = rigid_body_derivative(x0, MASS * np.cross(w, v), ZERO3, MASS, inertia, zero_g)
    np.testing.assert_allclose(xdot[3:6], 0.0, atol=1e-15)
    # Without the force, v_dot = -omega x v exactly.
    xdot = rigid_body_derivative(x0, ZERO3, ZERO3, MASS, inertia, zero_g)
    np.testing.assert_allclose(xdot[3:6], -np.cross(w, v), atol=1e-15)


def test_coriolis_integration_ned_velocity_constant():
    """Zero force/gravity: NED velocity is constant while body components rotate."""
    v_ned = np.array([2.0, -1.0, 0.5])
    q0 = Q.euler_to_quat(0.1, -0.2, 0.3)
    w = np.array([0.5, -0.3, 1.2])
    v_body0 = Q.rotate_vector_inverse(q0, v_ned)
    x0 = np.concatenate([ZERO3, v_body0, q0, w])
    f = deriv_fn(gravity=np.zeros(3), inertia=np.eye(3) * 2e-3)
    t, x = integrate_fixed(f, x0, 0.0, 5.0, 0.001, post_step=normalize_quaternion_hook())
    v_end = Q.rotate_vector(x[-1, 6:10], x[-1, 3:6])
    np.testing.assert_allclose(v_end, v_ned, atol=1e-11)
    np.testing.assert_allclose(x[-1, 0:3], v_ned * 5.0, atol=1e-10)
    # the body-axis components did change (non-trivial test)
    assert np.linalg.norm(x[-1, 3:6] - v_body0) > 0.1


def test_full_inertia_tensor_matches_diagonal_after_principal_rotation():
    """Torque-free rates computed with a full tensor equal those of the rotated principal form."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((3, 3))
    rot = np.linalg.qr(a)[0]
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1
    i_p = np.diag([2e-3, 3e-3, 5e-3])
    i_full = rot @ i_p @ rot.T
    w_full = np.array([0.3, 1.0, -0.4])
    w_p = rot.T @ w_full
    x_full = np.concatenate([ZERO3, ZERO3, Q.IDENTITY, w_full])
    x_p = np.concatenate([ZERO3, ZERO3, Q.IDENTITY, w_p])
    d_full = rigid_body_derivative(x_full, ZERO3, ZERO3, MASS, i_full)
    d_p = rigid_body_derivative(x_p, ZERO3, ZERO3, MASS, i_p)
    np.testing.assert_allclose(rot.T @ d_full[10:13], d_p[10:13], atol=1e-12)


def test_euler_equation_known_value():
    """I = diag(1,2,3), w = (1,1,1): -w x (I w) = -(1,1,1) x (1,2,3) = (1, -2, 1)."""
    x = np.concatenate([ZERO3, ZERO3, Q.IDENTITY, np.ones(3)])
    xdot = rigid_body_derivative(x, ZERO3, ZERO3, 1.0, [1.0, 2.0, 3.0], np.zeros(3))
    # w x (I w) = (1,1,1) x (1,2,3) = (1, -2, 1); omega_dot = I^-1 (-w x I w)
    np.testing.assert_allclose(xdot[10:13], [-1.0, 1.0, -1.0 / 3.0], atol=1e-15)


def test_torque_applies_directly():
    x = np.concatenate([ZERO3, ZERO3, Q.IDENTITY, ZERO3])
    m = np.array([0.01, -0.02, 0.03])
    xdot = rigid_body_derivative(x, ZERO3, m, MASS, INERTIA)
    np.testing.assert_allclose(xdot[10:13], m / np.diag(INERTIA), atol=1e-15)


@pytest.mark.parametrize("bad", [np.ones(2), np.ones((2, 2))])
def test_bad_inertia_shape_rejected(bad):
    with pytest.raises(ValueError):
        rigid_body_derivative(np.zeros(13), ZERO3, ZERO3, 1.0, bad)


def test_diagnostics_helpers():
    q = Q.euler_to_quat(0.2, 0.3, 0.4)
    w = np.array([1.0, 2.0, 3.0])
    assert rotational_kinetic_energy(w, INERTIA) == pytest.approx(
        0.5 * (2e-3 * 1 + 2.5e-3 * 4 + 4e-3 * 9)
    )
    h = angular_momentum_ned(q, w, INERTIA)
    assert np.linalg.norm(h) == pytest.approx(np.linalg.norm(INERTIA @ w))
