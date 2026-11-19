"""Unit tests for mini2sim.core.quaternion (identities, conversions, kinematics)."""

import numpy as np
import pytest

from mini2sim.core import quaternion as Q

RNG = np.random.default_rng(12345)


def random_unit_quats(n):
    return Q.quat_normalize(RNG.standard_normal((n, 4)))


def test_multiply_identity_and_inverse():
    q = random_unit_quats(50)
    ident = np.broadcast_to(Q.IDENTITY, q.shape)
    np.testing.assert_allclose(Q.quat_multiply(q, ident), q, atol=1e-15)
    np.testing.assert_allclose(Q.quat_multiply(ident, q), q, atol=1e-15)
    np.testing.assert_allclose(Q.quat_multiply(q, Q.quat_conjugate(q)), ident, atol=1e-15)


def test_multiply_associative_and_norm_multiplicative():
    p, q, r = random_unit_quats(20), random_unit_quats(20), random_unit_quats(20)
    np.testing.assert_allclose(
        Q.quat_multiply(Q.quat_multiply(p, q), r),
        Q.quat_multiply(p, Q.quat_multiply(q, r)),
        atol=1e-14,
    )
    a, b = RNG.standard_normal((2, 4))
    assert np.linalg.norm(Q.quat_multiply(a, b)) == pytest.approx(
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def test_hamilton_ijk():
    i = np.array([0, 1, 0, 0.0])
    j = np.array([0, 0, 1, 0.0])
    k = np.array([0, 0, 0, 1.0])
    np.testing.assert_allclose(Q.quat_multiply(i, j), k, atol=1e-15)
    np.testing.assert_allclose(Q.quat_multiply(j, k), i, atol=1e-15)
    np.testing.assert_allclose(Q.quat_multiply(i, i), [-1, 0, 0, 0], atol=1e-15)


def test_dcm_is_rotation_matrix():
    r = Q.quat_to_dcm(random_unit_quats(40))
    eye = np.broadcast_to(np.eye(3), r.shape)
    np.testing.assert_allclose(r @ np.swapaxes(r, -1, -2), eye, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-14)


def test_dcm_composition_matches_quaternion_product():
    p, q = random_unit_quats(20), random_unit_quats(20)
    np.testing.assert_allclose(
        Q.quat_to_dcm(Q.quat_multiply(p, q)), Q.quat_to_dcm(p) @ Q.quat_to_dcm(q), atol=1e-14
    )


def test_dcm_quat_roundtrip_all_branches():
    # include 180-degree rotations about each axis (Shepperd branches)
    special = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0.0]])
    q = np.vstack([random_unit_quats(200), special])
    q = Q.quat_canonical(q)
    q2 = Q.dcm_to_quat(Q.quat_to_dcm(q))
    np.testing.assert_allclose(q2, q, atol=1e-13)


def test_rotate_vector_matches_dcm_and_inverse():
    q = random_unit_quats(30)
    v = RNG.standard_normal((30, 3))
    expected = np.einsum("nij,nj->ni", Q.quat_to_dcm(q), v)
    np.testing.assert_allclose(Q.rotate_vector(q, v), expected, atol=1e-14)
    np.testing.assert_allclose(Q.rotate_vector_inverse(q, Q.rotate_vector(q, v)), v, atol=1e-14)


def test_yaw_90_maps_forward_to_east():
    """Body x (forward) at yaw=+90 deg points East (+y NED)."""
    q = Q.euler_to_quat(0.0, 0.0, np.pi / 2)
    np.testing.assert_allclose(Q.rotate_vector(q, [1, 0, 0]), [0, 1, 0], atol=1e-15)
    # pitch up 90 deg: body x -> up (-z NED)
    q = Q.euler_to_quat(0.0, np.pi / 2, 0.0)
    np.testing.assert_allclose(Q.rotate_vector(q, [1, 0, 0]), [0, 0, -1], atol=1e-15)
    # roll right 90 deg: body y (right wing) -> down (+z NED)
    q = Q.euler_to_quat(np.pi / 2, 0.0, 0.0)
    np.testing.assert_allclose(Q.rotate_vector(q, [0, 1, 0]), [0, 0, 1], atol=1e-15)


def test_euler_dcm_is_rz_ry_rx():
    phi, theta, psi = 0.3, -0.5, 2.0
    rx = np.array([[1, 0, 0], [0, np.cos(phi), -np.sin(phi)], [0, np.sin(phi), np.cos(phi)]])
    ry = np.array(
        [[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]]
    )
    rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    np.testing.assert_allclose(Q.euler_to_dcm(phi, theta, psi), rz @ ry @ rx, atol=1e-15)


def test_euler_roundtrip_generic():
    phi = RNG.uniform(-np.pi, np.pi, 500)
    theta = RNG.uniform(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, 500)
    psi = RNG.uniform(-np.pi + 1e-6, np.pi - 1e-6, 500)
    q = Q.euler_to_quat(phi, theta, psi)
    e = Q.quat_to_euler(q)
    np.testing.assert_allclose(e[:, 0], phi, atol=1e-10)
    np.testing.assert_allclose(e[:, 1], theta, atol=1e-10)
    np.testing.assert_allclose(e[:, 2], psi, atol=1e-10)
    e2 = Q.dcm_to_euler(Q.quat_to_dcm(q))
    np.testing.assert_allclose(e2, e, atol=1e-10)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("delta", [0.0, 1e-12, 1e-8, 1e-5, 1e-3])
def test_euler_roundtrip_near_gimbal_lock(sign, delta):
    """Near |pitch| = 90 deg the *rotation* must be reproduced even if roll/yaw trade off."""
    theta = sign * (np.pi / 2 - delta)
    phi, psi = 0.7, -1.1
    r0 = Q.euler_to_dcm(phi, theta, psi)
    e = Q.dcm_to_euler(r0)
    r1 = Q.euler_to_dcm(*e)
    np.testing.assert_allclose(r1, r0, atol=1e-7 if delta < 1e-7 else 1e-9)
    e_q = Q.quat_to_euler(Q.euler_to_quat(phi, theta, psi))
    np.testing.assert_allclose(Q.euler_to_dcm(*e_q), r0, atol=1e-7 if delta < 1e-7 else 1e-9)
    assert abs(e[1] - theta) < 1e-7


def test_wrap_angle_range():
    a = np.linspace(-10, 10, 101)
    w = Q.wrap_angle(a)
    assert np.all(w <= np.pi) and np.all(w > -np.pi)
    np.testing.assert_allclose(np.cos(w), np.cos(a), atol=1e-12)
    assert Q.wrap_angle(-np.pi) == pytest.approx(np.pi)


def test_omega_matrix_equals_quaternion_product():
    q = random_unit_quats(10)
    w = RNG.standard_normal((10, 3))
    via_matrix = 0.5 * np.einsum("nij,nj->ni", Q.omega_matrix(w), q)
    np.testing.assert_allclose(via_matrix, Q.quat_derivative(q, w), atol=1e-14)


def test_omega_matrix_skew_symmetric():
    om = Q.omega_matrix(np.array([0.3, -1.2, 2.0]))
    np.testing.assert_allclose(om, -om.T, atol=0)


def test_kinematics_constant_rate_matches_exact_exponential():
    """For constant body rate q(t) = q0 (x) exp(omega t); compare with a finite-difference check."""
    q0 = random_unit_quats(1)[0]
    w = np.array([0.4, -0.2, 0.9])
    eps = 1e-6
    qp = Q.quat_step_exact(q0, w, eps)
    qm = Q.quat_step_exact(q0, w, -eps)
    np.testing.assert_allclose((qp - qm) / (2 * eps), Q.quat_derivative(q0, w), atol=1e-9)


def test_rotvec_roundtrip_and_small_angle():
    rv = RNG.standard_normal((100, 3))
    rv *= (RNG.uniform(0.0, np.pi - 1e-3, 100) / np.linalg.norm(rv, axis=1))[:, None]
    np.testing.assert_allclose(Q.quat_to_rotvec(Q.quat_from_rotvec(rv)), rv, atol=1e-12)
    tiny = np.array([1e-10, -2e-10, 3e-10])
    np.testing.assert_allclose(Q.quat_from_rotvec(tiny), [1, 5e-11, -1e-10, 1.5e-10], atol=1e-20)
    np.testing.assert_allclose(Q.quat_to_rotvec(Q.IDENTITY), 0.0, atol=0)
    sm = np.array([1e-4, 2e-4, -1e-4])
    np.testing.assert_allclose(Q.small_angle_quat(sm), Q.quat_from_rotvec(sm), atol=1e-8)


def test_quat_error_rotvec():
    q_ref = random_unit_quats(1)[0]
    dtheta = np.array([0.01, -0.02, 0.005])
    q_est = Q.quat_multiply(q_ref, Q.quat_from_rotvec(dtheta))
    np.testing.assert_allclose(Q.quat_error_rotvec(q_est, q_ref), dtheta, atol=1e-14)


def test_vectorised_shapes():
    q = random_unit_quats(12).reshape(3, 4, 4)
    assert Q.quat_to_dcm(q).shape == (3, 4, 3, 3)
    assert Q.quat_to_euler(q).shape == (3, 4, 3)
    assert Q.dcm_to_quat(Q.quat_to_dcm(q)).shape == (3, 4, 4)
    assert Q.rotate_vector(q, np.ones(3)).shape == (3, 4, 3)
