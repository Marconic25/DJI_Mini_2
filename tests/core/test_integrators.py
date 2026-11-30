"""Integrator verification: SIM-REQ-001 (norm drift), -002 (order), -003 (conservation)."""

import time

import numpy as np
import pytest

from mini2sim.core import quaternion as Q
from mini2sim.core.eom import (
    angular_momentum_ned,
    rigid_body_derivative,
    rotational_kinetic_energy,
)
from mini2sim.core.integrators import (
    integrate_adaptive,
    integrate_fixed,
    normalize_quaternion_hook,
    rk4_step,
)

ZERO3 = np.zeros(3)
MASS = 0.249
# Asymmetric body so that the torque-free motion is a genuine tumbling (Dzhanibekov-type) case.
INERTIA = np.diag([1.0e-3, 2.5e-3, 4.0e-3])


def torque_free(inertia=INERTIA):
    return lambda t, x: rigid_body_derivative(x, ZERO3, ZERO3, MASS, inertia, ZERO3)


def x0_tumbling(w=(0.3, 6.0, 0.2)):
    q = Q.euler_to_quat(0.3, -0.4, 1.0)
    return np.concatenate([ZERO3, [1.0, -0.5, 0.2], q, w])


def test_rk4_step_exact_for_cubic_polynomial():
    """RK4 integrates x' = t^3 exactly (a degree <= 3 polynomial RHS)."""
    x = rk4_step(lambda t, x: np.array([t**3]), 0.0, np.array([0.0]), 2.0)
    assert x[0] == pytest.approx(4.0)


def test_integrate_fixed_hits_end_time_and_store_every():
    t, x = integrate_fixed(lambda t, x: -x, np.array([1.0]), 0.0, 1.0, 0.1, store_every=5)
    assert t[0] == 0.0 and t[-1] == pytest.approx(1.0)
    assert len(t) == 3
    assert x[-1, 0] == pytest.approx(np.exp(-1.0), rel=1e-5)
    with pytest.raises(ValueError):
        integrate_fixed(lambda t, x: -x, np.array([1.0]), 0.0, 1.0, 0.3)


def test_adaptive_wrapper_matches_exponential():
    t, x = integrate_adaptive(
        lambda t, x: -x, np.array([1.0]), (0.0, 2.0), t_eval=np.linspace(0, 2, 5)
    )
    np.testing.assert_allclose(x[:, 0], np.exp(-t), rtol=1e-8)


@pytest.mark.req("SIM-REQ-001")
def test_quaternion_norm_drift_60s_dt_1ms():
    """|q| - 1 < 1e-9 after 60 s at dt = 1 ms, body rates up to 10 rad/s.

    Pure attitude kinematics with an arbitrary (time-varying, 10 rad/s peak) body rate;
    the integrator hook renormalises every step, the raw (un-normalised) drift is also
    reported and bounded.
    """

    def omega(t):
        # |omega| <= 10 rad/s, all three axes active
        return 10.0 * np.array(
            [np.sin(1.3 * t) * 0.6, np.cos(0.7 * t) * 0.64, np.sin(0.4 * t + 1) * 0.48]
        )

    def f(t, q):
        return Q.quat_derivative(q, omega(t))

    q0 = Q.quat_normalize(np.array([0.9, 0.1, -0.3, 0.2]))
    # (a) raw RK4, no renormalisation: drift must already be tiny
    _, q_raw = integrate_fixed(f, q0, 0.0, 60.0, 0.001, store_every=1000)
    raw_drift = np.max(np.abs(Q.quat_norm_error(q_raw)))
    # (b) with the renormalisation hook
    _, q_hook = integrate_fixed(
        f, q0, 0.0, 60.0, 0.001, post_step=normalize_quaternion_hook(slice(0, 4)), store_every=1000
    )
    hook_drift = np.max(np.abs(Q.quat_norm_error(q_hook)))
    assert hook_drift < 1e-9
    assert hook_drift < 1e-14
    assert raw_drift < 1e-9


@pytest.mark.req("SIM-REQ-001")
def test_quaternion_norm_drift_full_eom_with_hook():
    """Same requirement through the full 13-state EOM (tumbling rigid body, 60 s, 1 ms)."""
    x0 = x0_tumbling(w=(2.0, 10.0, 1.0))
    f = torque_free()
    _, x = integrate_fixed(
        f, x0, 0.0, 60.0, 0.001, post_step=normalize_quaternion_hook(), store_every=2000
    )
    assert np.max(np.abs(Q.quat_norm_error(x[:, 6:10]))) < 1e-9


@pytest.mark.req("SIM-REQ-002")
def test_rk4_observed_order_on_torque_free_rotation():
    """Observed global order 3.8-4.2 against a very fine DOP853 reference.

    Error norm is the max-abs error of the full (omega, quaternion) state at T = 4 s for
    steps h, h/2, h/4, h/8 (order p_k = log2(e_k / e_{k+1})). The reference uses
    rtol = 1e-13, far below the smallest RK4 error (~1e-9).
    """
    x0 = x0_tumbling(w=(0.5, 4.0, 0.3))
    f = torque_free()
    t_end = 4.0
    _, xr = integrate_adaptive(f, x0, (0.0, t_end), t_eval=[t_end], rtol=1e-13, atol=1e-15)
    ref = xr[-1]
    steps = [0.1, 0.05, 0.025, 0.0125]
    errs = []
    for h in steps:
        _, x = integrate_fixed(f, x0, 0.0, t_end, h)
        errs.append(np.max(np.abs(x[-1, 6:13] - ref[6:13])))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
    assert errs[-1] > 1e-12  # well above reference/round-off floor
    for p in orders:
        assert 3.8 <= p <= 4.2, (orders, errs)


@pytest.mark.req("SIM-REQ-003")
def test_torque_free_energy_and_angular_momentum_60s():
    """Relative error of T and |H|, and of H components in NED, < 1e-8 over 60 s at dt = 1 ms."""
    x0 = x0_tumbling(w=(1.0, 3.0, 0.8))
    f = torque_free()
    t0 = time.perf_counter()
    _, x = integrate_fixed(
        f, x0, 0.0, 60.0, 0.001, post_step=normalize_quaternion_hook(), store_every=500
    )
    assert time.perf_counter() - t0 < 120
    e0 = rotational_kinetic_energy(x0[10:13], INERTIA)
    h0 = angular_momentum_ned(x0[6:10], x0[10:13], INERTIA)
    e = np.array([rotational_kinetic_energy(r[10:13], INERTIA) for r in x])
    h = np.array([angular_momentum_ned(r[6:10], r[10:13], INERTIA) for r in x])
    assert np.max(np.abs(e - e0)) / e0 < 1e-8
    assert np.max(np.linalg.norm(h - h0, axis=1)) / np.linalg.norm(h0) < 1e-8
    # translational motion with no force is uniform: NED velocity constant
    v_ned = np.array([Q.rotate_vector(r[6:10], r[3:6]) for r in x])
    v_ned0 = Q.rotate_vector(x0[6:10], x0[3:6])
    assert np.max(np.linalg.norm(v_ned - v_ned0, axis=1)) < 1e-8


@pytest.mark.req("SIM-REQ-003")
def test_conservation_with_full_inertia_tensor():
    """Same invariants with non-zero products of inertia (shorter run)."""
    i_full = np.array(
        [[2.0e-3, 2.0e-4, -1.0e-4], [2.0e-4, 3.0e-3, 3.0e-4], [-1.0e-4, 3.0e-4, 4.5e-3]]
    )
    x0 = x0_tumbling(w=(1.5, -2.0, 2.5))
    f = torque_free(i_full)
    _, x = integrate_fixed(
        f, x0, 0.0, 20.0, 0.002, post_step=normalize_quaternion_hook(), store_every=100
    )
    e0 = rotational_kinetic_energy(x0[10:13], i_full)
    h0 = angular_momentum_ned(x0[6:10], x0[10:13], i_full)
    e = np.array([rotational_kinetic_energy(r[10:13], i_full) for r in x])
    h = np.array([angular_momentum_ned(r[6:10], r[10:13], i_full) for r in x])
    assert np.max(np.abs(e - e0)) / e0 < 1e-8
    assert np.max(np.linalg.norm(h - h0, axis=1)) / np.linalg.norm(h0) < 1e-8
