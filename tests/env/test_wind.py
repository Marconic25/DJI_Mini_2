"""Wind model tests, incl. SIM-REQ-021 (Dryden RMS within 10 % over 600 s)."""

import numpy as np
import pytest

from mini2sim.env.wind import (
    CompositeWind,
    ConstantWind,
    DrydenTurbulence,
    PowerLawShear,
    dryden_low_altitude_params,
)


def test_constant_wind_and_direction_convention():
    w = ConstantWind([1.0, -2.0, 0.0])
    np.testing.assert_array_equal(w.velocity_ned(0.0, [0, 0, -10]), [1, -2, 0])
    # wind FROM the north (0 deg) blows towards the south
    n = ConstantWind.from_speed_direction(5.0, 0.0)
    np.testing.assert_allclose(n.velocity_ned(), [-5.0, 0.0, 0.0], atol=1e-12)
    e = ConstantWind.from_speed_direction(3.0, 90.0)  # from the east -> towards west
    np.testing.assert_allclose(e.velocity_ned(), [0.0, -3.0, 0.0], atol=1e-12)


def test_power_law_shear():
    s = PowerLawShear([4.0, 0.0, 0.0], h_ref=10.0, alpha=1 / 7, h_min=1.0)
    np.testing.assert_allclose(s.velocity_ned(0, [0, 0, -10.0]), [4.0, 0, 0])
    np.testing.assert_allclose(s.velocity_ned(0, [0, 0, -80.0])[0], 4.0 * 8 ** (1 / 7))
    # frozen below h_min
    assert s.velocity_ned(0, [0, 0, 0.0])[0] == pytest.approx(4.0 * 0.1 ** (1 / 7))


def test_composite_sums():
    c = CompositeWind(ConstantWind([1, 0, 0]), ConstantWind([0, 2, 0]))
    np.testing.assert_array_equal(c.velocity_ned(0.0), [1, 2, 0])


def test_low_altitude_parameters_match_milf8785c():
    # h = 100 ft = 30.48 m: L_w = 100 ft, L_u = 100/(0.177+0.0823)^1.2 ft, sigma_w = 0.1 W20
    p = dryden_low_altitude_params(30.48, 10.0)
    f = 0.177 + 0.000823 * 100.0
    assert p["L_w"] == pytest.approx(100.0 * 0.3048)
    assert p["L_u"] == pytest.approx(100.0 / f**1.2 * 0.3048)
    assert p["sigma_w"] == pytest.approx(1.0)
    assert p["sigma_u"] == pytest.approx(1.0 / f**0.4)
    assert p["sigma_u"] > p["sigma_w"]


def _rms(x):
    return np.sqrt(np.mean(x**2, axis=0))


def test_seed_reproducibility():
    a = DrydenTurbulence.low_altitude(30.0, 8.0, 10.0, 0.02, seed=7).generate(500)
    b = DrydenTurbulence.low_altitude(30.0, 8.0, 10.0, 0.02, seed=7).generate(500)
    c = DrydenTurbulence.low_altitude(30.0, 8.0, 10.0, 0.02, seed=8).generate(500)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    d = DrydenTurbulence.low_altitude(30.0, 8.0, 10.0, 0.02, seed=7)
    d.generate(100)
    d.reset()
    np.testing.assert_array_equal(d.generate(500), a)


@pytest.mark.req("SIM-REQ-021")
def test_dryden_rms_within_10_percent_600s():
    """600 s realisation (fixed seed) matches target sigma within 10 % on all axes."""
    dt, t_end = 0.02, 600.0
    # short correlation times (h = 5 m, V = 15 m/s: L_u/V ~ 2.4 s) -> ~125 independent
    # samples in 600 s, i.e. a ~6 % one-sigma scatter of the sample RMS (see ensemble test).
    turb = DrydenTurbulence.low_altitude(5.0, 10.0, 15.0, dt, seed=2024)
    x = turb.generate(int(t_end / dt))
    target = np.array(turb.sigma)
    err = np.abs(_rms(x) - target) / target
    assert np.all(err < 0.10), (_rms(x), target)


@pytest.mark.req("SIM-REQ-021")
def test_dryden_rms_ensemble_and_exact_stationary_variance():
    """Across seeds the mean RMS error is small (unbiased) and the Lyapunov variance is exact."""
    dt = 0.05
    errs = []
    for seed in range(20):
        turb = DrydenTurbulence.low_altitude(5.0, 10.0, 15.0, dt, seed=seed)
        x = turb.generate(int(600.0 / dt))
        errs.append(_rms(x) / np.array(turb.sigma) - 1.0)
    errs = np.array(errs)
    assert np.all(np.abs(errs.mean(axis=0)) < 0.05)
    assert np.all(np.abs(errs) < 0.25)
    assert np.mean(np.all(np.abs(errs) < 0.10, axis=1)) > 0.8
    # analytic stationary variance of outputs equals sigma^2 exactly
    p, c = turb.state_covariance, turb._c
    np.testing.assert_allclose(np.sqrt(np.diag(c @ p @ c.T)), turb.sigma, rtol=1e-9)


def test_dryden_autocorrelation_u_exponential():
    """Dryden u has autocorrelation exp(-V tau / L_u) (long realisation)."""
    dt = 0.05
    turb = DrydenTurbulence((1.0, 1.0, 1.0), (50.0, 20.0, 10.0), 10.0, dt, seed=5)
    u = turb.generate(400_000)[:, 0]
    lag = int(round(2.0 / dt))
    rho = np.mean(u[:-lag] * u[lag:]) / np.mean(u * u)
    assert rho == pytest.approx(np.exp(-10.0 * 2.0 / 50.0), abs=0.02)


def test_dryden_w_spectrum_shape():
    """Autocorrelation of v/w: sigma^2 (1 - tau V/(2L)) exp(-tau V/L) (MIL-HDBK-1797)."""
    dt = 0.05
    L, V = 10.0, 10.0
    turb = DrydenTurbulence((1.0, 1.0, 1.0), (50.0, 20.0, L), V, dt, seed=6)
    w = turb.generate(400_000)[:, 2]
    lag = int(round(0.5 / dt))
    tau = lag * dt
    expected = (1 - tau * V / (2 * L)) * np.exp(-tau * V / L)
    assert np.mean(w[:-lag] * w[lag:]) / np.mean(w * w) == pytest.approx(expected, abs=0.02)


def test_dryden_rates_optional_and_variance():
    turb = DrydenTurbulence.low_altitude(30.0, 10.0, 10.0, 0.05, seed=1, span=0.3)
    x = turb.generate(100)
    assert x.shape == (100, 6)
    p, c = turb.state_covariance, turb._c
    sig = np.sqrt(np.diag(c @ p @ c.T))
    # MIL-HDBK-1797: sigma_p = sigma_w sqrt(0.8/V) (pi/4b)^(1/6) / L_w^(1/3) * sqrt(1/(2 tp))...
    assert np.all(sig[3:] > 0)
    assert DrydenTurbulence.low_altitude(30.0, 10.0, 10.0, 0.05, seed=1).generate(3).shape == (3, 3)


def test_velocity_ned_interface_zero_order_hold():
    turb = DrydenTurbulence.low_altitude(30.0, 10.0, 10.0, 0.1, seed=3, heading_rad=np.pi / 2)
    v0 = turb.velocity_ned(0.0, [0, 0, -30.0])
    np.testing.assert_array_equal(turb.velocity_ned(0.05), v0)  # same sample
    v1 = turb.velocity_ned(0.1)
    assert not np.allclose(v0, v1)
    np.testing.assert_array_equal(turb.velocity_ned(0.1), v1)  # RK4 sub-stage re-query
    with pytest.raises(ValueError):
        turb.velocity_ned(0.0)
    # heading pi/2: turbulence x-axis points East
    t2 = DrydenTurbulence.low_altitude(30.0, 10.0, 10.0, 0.1, seed=3, heading_rad=np.pi / 2)
    raw = t2.current
    ned = t2.velocity_ned(0.0)
    np.testing.assert_allclose(ned, [-raw[1], raw[0], raw[2]], atol=1e-14)
