"""Tests for the virtual flight-test design study (``mini2sim.perf.test_design``)."""

import math

import numpy as np
import pytest

from mini2sim.perf import test_design as td
from mini2sim.perf.trim import TrimModel, trim_residual
from mini2sim.vehicle import Mini2Vehicle


@pytest.fixture(scope="module")
def vehicle():
    return Mini2Vehicle()


def test_stick_for_speed_inverts_the_autopilot_map(vehicle):
    p = vehicle.params
    ap = p.autopilot
    for mode, v in (("S", 7.0), ("N", 5.0), ("C", 0.3)):
        s = td.stick_for_speed(p, mode, v)
        x = (s - ap.stick_deadband) / (1 - ap.stick_deadband)
        e = ap.stick_expo_h
        assert ((1 - e) * x + e * x**3) * ap.modes[mode].max_speed_h == pytest.approx(v, abs=1e-9)
    assert td.stick_for_speed(p, "N", 0.0) == 0.0


def test_hover_linearisation_matches_closed_form(vehicle):
    """At hover the finite differences reproduce the analytic rotor-drag and mixer derivatives."""
    d, x0, w0 = td.linearise_pitch(vehicle, 0.0)
    p = vehicle.params
    sw = float(np.sum(w0))
    iyy = vehicle.inertia[1, 1]
    assert d.theta0 == pytest.approx(0.0, abs=1e-12)
    # rel 1e-4: the central difference of the quadratic drag |u| u at u = 0 leaves O(h)
    assert d.X_u == pytest.approx(-p.aero.rotor_drag_k * sw / vehicle.mass, rel=1e-4)
    m_u = p.rotor.rotor_height * p.aero.rotor_drag_k * sw / iyy
    assert d.M_u == pytest.approx(m_u, rel=1e-6)
    x = p.rotor.positions[:, 0]
    m_d = float(np.sum(np.abs(x) * 2 * p.rotor.kt * w0)) / iyy
    assert d.M_d == pytest.approx(m_d, rel=1e-6)
    assert d.M_q == pytest.approx(0.0, abs=1e-9)  # the model has no aerodynamic pitch damping


def test_forward_flight_linearisation_is_at_a_trim(vehicle):
    d, _, _ = td.linearise_pitch(vehicle, 5.0)
    tm = TrimModel(vehicle)
    trim = tm.solve(5.0)
    assert np.max(np.abs(trim_residual(tm, trim))) < 1e-9
    assert d.theta0 == pytest.approx(trim.pitch)
    assert d.u0 == pytest.approx(5.0 * math.cos(trim.pitch))
    assert d.X_u < -0.1  # parasitic drag adds to rotor drag in forward flight


def test_sem_of_ar1_series_accounts_for_correlation():
    rng = np.random.default_rng(1)
    phi, n = 0.8, 20000
    x = np.zeros(n)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + rng.standard_normal()
    tau = td.integrated_autocorr_time(x)
    assert tau == pytest.approx((1 + phi) / (1 - phi), rel=0.15)
    _, sem = td.mean_and_sem(x)
    assert sem == pytest.approx(math.sqrt(tau / n) * x.std(ddof=1), rel=1e-9)


def test_power_fit_recovers_cubic_minimum():
    v = np.arange(2.0, 15.0, 2.0)
    p = 35.0 - 0.15 * v**2 + 0.012 * v**3
    coef, _ = td.fit_power_curve(v, p, np.full_like(v, 0.2))
    np.testing.assert_allclose(coef, [35.0, -0.15, 0.012], rtol=1e-8)
    assert td.vbe_from_fit(coef, 2.0, 14.0) == pytest.approx(2 * 0.15 / (3 * 0.012))


def test_multisine_rms_and_orthogonality():
    a = td.Multisine(tuple(range(3, 40, 2)), 10.0, 2.0)
    b = td.Multisine((2, 4, 6), 10.0, 1.0)
    t = np.arange(0, 10.0, 0.001)
    xa, xb = np.array([a(x) for x in t]), np.array([b(x) for x in t])
    assert np.sqrt(np.mean(xa**2)) == pytest.approx(2.0, rel=1e-3)
    assert abs(np.mean(xa * xb)) < 1e-6


@pytest.fixture(scope="module")
def short_flight(vehicle):
    cfg = td.ExcitationConfig(
        period=10.0,
        n_periods=2,
        lead_in=6.0,
        motor_harmonics=tuple(range(3, 81, 2)),
        stick_harmonics=(2, 4, 6),
    )
    res, cmds = td.fly_excitation(cfg, seed=3)
    return cfg, res, cmds


def test_excitation_is_injected_ahead_of_the_limiter(vehicle, short_flight):
    _, res, cmds = short_flight
    p = vehicle.params.motor
    assert cmds.shape == (len(res.truth), 4)
    assert cmds.min() >= p.omega_min and cmds.max() <= p.omega_max
    d = cmds @ td.pitch_pattern(vehicle.params) / 4
    assert np.std(d) > 5.0  # the pitch differential is clearly excited


def test_1khz_identification_recovers_true_derivatives(vehicle, short_flight):
    """Within 2 sigma, or within 2 % where the model-structure bias exceeds the tiny sigma."""
    cfg, res, cmds = short_flight
    truth, _, _ = td.linearise_pitch(vehicle, cfg.airspeed)
    meas = td.make_measurements(res, cmds, vehicle.params, "1kHz_imu_motor", seed=5)
    est = td.identify_pitch(
        meas,
        truth,
        cfg.lead_in,
        cfg.n_periods * cfg.period,
        10.0,
        motor_tau=vehicle.params.motor.tau,
        input_lead=td.CMD_HOLD / 2,
    )
    for name in td.DERIVATIVES:
        e, s, tv = est[name]["est"], est[name]["std"], getattr(truth, name)
        scale = truth.omega_ref if name == "M_q" else abs(tv)
        assert abs(e - tv) < max(2.0 * s, 0.02 * scale), (name, e, s, tv)


def test_sticks_only_log_cannot_identify_motor_derivative(vehicle, short_flight):
    cfg, res, cmds = short_flight
    truth, _, _ = td.linearise_pitch(vehicle, cfg.airspeed)
    samples = []
    for c in ("10Hz_dji_sticks",):
        meas = td.make_measurements(res, cmds, vehicle.params, c, seed=1)
        samples.append({c: td.identify_pitch(meas, truth, cfg.lead_in, 20.0, 3.0)})
    rows = td.summarise_sysid(samples, truth, ("10Hz_dji_sticks",))
    verdict = {r["derivative"]: r["identifiable"] for r in rows}
    assert not verdict["M_d"] and not verdict["M_u"] and not verdict["M_q"]


def test_true_vbe_is_the_trim_minimum():
    ref = td.true_vbe(None, td.SweepConfig())
    tm = TrimModel(Mini2Vehicle())
    p = [tm.solve(v).p_electrical for v in (ref["exact"] - 0.3, ref["exact"], ref["exact"] + 0.3)]
    assert p[1] < p[0] and p[1] < p[2]
    assert 3.0 < ref["exact"] < 10.0


@pytest.mark.slow
def test_vbe_study_runs_and_reports_rows():
    cfg = td.SweepConfig(speeds=(2.0, 6.0, 10.0, 14.0), leg_durations=(8.0, 15.0), settle=8.0)
    out = td.run_vbe_study(cfg, n_seeds=2, workers=1)
    assert len(out["rows"]) == 4
    for r in out["rows"]:
        assert np.isfinite(r["v_be_mean"]) and r["u95_2sigma"] >= 0.0
        assert 2.0 <= r["v_be_mean"] <= 14.0 + 3.0


@pytest.mark.slow
def test_research_logger_beats_dji_log_in_level_flight(vehicle):
    cfg = td.default_forward_config()
    out = td.run_sysid_study([cfg], n_seeds=2, workers=1)
    rel = {(r["instrumentation"], r["derivative"]): r for r in out["rows"]}
    for name in ("X_u", "M_u", "M_d"):
        assert rel[("1kHz_imu_motor", name)]["identifiable"]
        assert rel[("1kHz_imu_motor", name)]["rel_u95"] < rel[("10Hz_dji_sticks", name)]["rel_u95"]
