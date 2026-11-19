"""SIM-REQ-039: scalar autopilot/mixer hot paths equal the NumPy reference to 1e-12."""

import numpy as np
import pytest

from mini2sim.core.quaternion import euler_to_quat
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.autopilot import EquivalentAutopilot

from ._reference_impl import RefAutopilot, RefMixer

TOL = 1e-12


@pytest.fixture(scope="module")
def veh():
    return Mini2Vehicle()


def _close(a, b, tol=TOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.max(np.abs(a - b) / (1.0 + np.abs(b))) <= tol if a.size else True


@pytest.mark.req("SIM-REQ-039")
def test_mixer_matches_numpy_reference_including_saturation(veh):
    new, old = veh.mixer, RefMixer(veh.params.rotor, 150.0, 1350.0)
    rng = np.random.default_rng(1)
    n_sat = 0
    for i in range(3000):
        scale = (0.5, 2.0, 6.0)[i % 3]  # increasingly saturating wrenches
        w = np.array([2.37 * rng.uniform(0.0, 2.2), *rng.normal(0, 0.01 * scale, 2), 0.0])
        w[3] = rng.normal(0, 0.003 * scale)
        sigma = rng.uniform(0.8, 1.1)
        a, b = new.allocate(w, sigma), old.allocate(w, sigma)
        assert _close(a.omega_cmd, b.omega_cmd) and _close(a.thrusts, b.thrusts)
        assert a.saturated == b.saturated
        assert abs(a.yaw_scale - b.yaw_scale) < TOL and abs(a.rp_scale - b.rp_scale) < TOL
        n_sat += a.saturated
    assert n_sat > 300  # the saturation branches are really exercised


def _random_state(rng):
    x = np.zeros(13)
    x[0:3] = rng.normal(0, 5, 3)
    x[3:6] = rng.normal(0, 4, 3)
    x[6:10] = euler_to_quat(
        rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-np.pi, np.pi)
    )
    x[10:13] = rng.normal(0, 0.5, 3)
    return x


@pytest.mark.req("SIM-REQ-039")
@pytest.mark.parametrize("mode", ["C", "N", "S"])
def test_autopilot_step_matches_numpy_reference_on_random_inputs(veh, mode):
    rng = np.random.default_rng(10 + "CNS".index(mode))
    new = EquivalentAutopilot(veh.params, veh.mixer)
    old = RefAutopilot(veh.params, RefMixer(veh.params.rotor, 150.0, 1350.0))
    for episode in range(12):
        x0 = _random_state(rng)
        new.reset(x0 if episode % 2 else None)
        old.reset(x0 if episode % 2 else None)
        for k in range(120):
            # sticks: zero (hold logic), single axis, saturated vector, tiny (dead-band)
            kind = rng.integers(0, 4)
            if kind == 0:
                st = (0.0, 0.0, 0.0, 0.0)
            elif kind == 1:
                st = (rng.uniform(-1, 1), 0.0, rng.uniform(-1, 1), 0.0)
            elif kind == 2:
                st = tuple(rng.uniform(-1.2, 1.2, 4))
            else:
                st = tuple(rng.uniform(-0.04, 0.04, 4))
            x = _random_state(rng) if k % 7 == 0 else x0 + rng.normal(0, 0.05, 13)
            if k % 7 != 0:
                x[6:10] /= np.linalg.norm(x[6:10])
            rho = rng.uniform(1.0, 1.25)
            ua = new.step(0.008, x, st, mode, rho)
            ub = old.step(0.008, x, st, mode, rho)
            assert _close(ua, ub), (episode, k)
            da, db = new.diagnostics, old.diagnostics
            for key in db:
                assert _close(da[key], db[key]), key
            assert new._hold_d == old._hold_d or abs(new._hold_d - old._hold_d) < TOL
            assert (new._hold_h is None) == (old._hold_h is None)
            assert _close(new._int_v_h, old._int_v_h) and _close(new._int_rate, old._int_rate)
            assert abs(new._psi_d - old._psi_d) < TOL
            assert abs(new._int_v_d - old._int_v_d) < TOL
