"""Closed-loop response identification (ID-REQ-001, -003, -005)."""

import numpy as np
import pytest

from mini2sim.logs.segment import segment_flight
from mini2sim.sysid.response import (
    CHANNELS,
    MODEL_FLOOR_REL,
    _Batch,
    extract_windows,
    fit_model,
    fit_response,
    simulate_batch,
)

from ._gen import C_VEL, response_log, step_schedule


def _windows(channel, truth, seed=0, noise=True, mode="N", amps=(0.25, 0.5, 1.0), reps=1):
    events = step_schedule(channels=(channel,), modes=(mode,), amps=amps, reps=reps)
    df, _ = response_log(events, truth={channel: truth}, seed=seed, noise=noise)
    return extract_windows(df, segment_flight(df))


def _vals(res):
    return {k: e for k, e in res.params.items()}


# ----------------------------------------------------------------------------- simulation
def test_nonlinear_integrator_agrees_with_exact_linear_discretisation():
    t = np.arange(0, 12, 0.1)
    u = np.where((t > 1) & (t < 5), 0.6, 0.0)[None, :]
    big = dict(a_pos=1e3, a_neg=1e3)
    for lin, lim, p in (
        ("fo", "fo_lim", dict(K=7.0, tau=0.8)),
        ("so", "so_lim", dict(K=7.0, wn=1.7, zeta=0.9)),
    ):
        y1 = simulate_batch(lin, p, u, 0.1)
        y2 = simulate_batch(lim, {**p, **big}, u, 0.1, n_sub=8)
        assert np.max(np.abs(y1 - y2)) < 2e-4
    # integrated channel (yaw): angle = integral of the first-order rate
    p = dict(K=1.0, tau=0.3)
    y = simulate_batch("fo", p, u, 0.1, integrate=True)[0]
    rate = simulate_batch("fo", p, u, 0.1)[0]
    assert y[-1] == pytest.approx(np.trapezoid(rate, dx=0.1), rel=2e-3)


def test_accel_limit_clips_the_rise():
    t = np.arange(0, 8, 0.1)
    u = np.where(t > 1, 1.0, 0.0)[None, :]
    y = simulate_batch("fo_lim", dict(K=10.0, tau=0.3, a_pos=2.0, a_neg=2.0), u, 0.1)[0]
    mid = (t > 1.5) & (t < 4)
    assert np.allclose(np.diff(y)[mid[1:]] / 0.1, 2.0, atol=0.05)


def test_windows_extraction():
    events = step_schedule(channels=("pitch",), amps=(0.1, 0.5))
    df, _ = response_log(events, seed=1)
    w = extract_windows(df, segment_flight(df), min_amplitude=0.15)
    assert len(w) == 2  # the +-0.1 steps are below the amplitude threshold
    for x in w:
        assert x.channel == "pitch" and x.n > 80
        assert abs(np.mean(x.y[: x.i_on])) < 0.1  # reference removed in the pre-roll
        assert np.sign(x.y[x.i_off - 1]) == np.sign(x.amplitude)


# ------------------------------------------------------------------------------- recovery
@pytest.mark.req("ID-REQ-001")
def test_first_order_on_wp2_kinematic_generator():
    """WP2's generator has exactly first-order channels: K = mode limit, tau as in synth_log."""
    import synth_log as sl

    df, _ = sl.plan_flight(seed=0, noise=False)
    segs = segment_flight(df)
    w = extract_windows(df, segs)
    exp = {
        ("pitch", "N"): dict(K=sl.VH["N"], tau=sl.TAU_H),
        ("pitch", "S"): dict(K=sl.VH["S"], tau=sl.TAU_H),
        ("roll", "N"): dict(K=sl.VH["N"], tau=sl.TAU_H),
        ("throttle", "N"): dict(K_up=sl.V_CLIMB, K_dn=sl.V_DESC, tau=sl.TAU_V),
        ("yaw", "N"): dict(K=sl.R_MAX, tau=sl.TAU_R),
    }
    for (ch, mode), truth in exp.items():
        sel = [x for x in w if x.channel == ch and x.mode == mode]
        assert len(sel) >= 4, (ch, mode)
        # the generator holds the stick constant between samples -> zero-order-hold input model
        res = fit_response(
            sel, ch, mode, models=("fo", "so") if ch == "pitch" else ("fo",), stick_interp="hold"
        )
        assert res.model == "fo", (ch, mode, res.candidates)
        for k, v in truth.items():
            assert res.params[k].value == pytest.approx(v, rel=0.05), (ch, mode, k)


@pytest.mark.req("ID-REQ-001")
def test_second_order_rate_limited_noise_free_and_noisy():
    truth = dict(model="so_lim", K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    ref = dict(K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    res = fit_response(_windows("pitch", truth, noise=False), "pitch", models=("so_lim",))
    for k, v in ref.items():
        assert res.params[k].value == pytest.approx(v, rel=0.05), k
    res = fit_response(_windows("pitch", truth, seed=3), "pitch", models=("so_lim",))
    for k, v in ref.items():
        assert res.params[k].contains(v, 3.0), (k, res.params[k], v)  # one seed: 3 sigma
        assert res.params[k].value == pytest.approx(v, rel=0.05)
    assert res.rms_residual < 0.08  # near the 0.065 m/s noise floor of the generator
    assert res.n_windows == 6 and not res.warnings


@pytest.mark.req("ID-REQ-001", "ID-REQ-005")
def test_model_selection_picks_the_true_structure():
    # first order, no limit on yaw (rate 3.5 rad/s^2 << limit): BIC must reject so / limits
    truth = dict(model="fo", K=1.047, tau=0.3)
    res = fit_response(_windows("yaw", truth, seed=1), "yaw")
    assert res.model == "fo", res.candidates
    assert res.params["tau"].contains(0.3, 3.0) and res.params["K"].contains(1.047, 3.0)
    assert len(res.candidates) == 4 and sum(c["selected"] for c in res.candidates) == 1
    # rate-limited first order: the limit must be detected and identified
    truth = dict(model="fo_lim", K=10.0, tau=0.9, a_pos=2.5)
    res = fit_response(_windows("roll", truth, seed=2), "roll")
    assert res.model in ("fo_lim", "so_lim"), res.candidates
    d = res.param_dict()
    assert d["a_pos"] == pytest.approx(2.5, rel=0.1) and d["K"] == pytest.approx(10.0, rel=0.03)
    plain = [c for c in res.candidates if c["model"] == "fo"][0]
    sel = [c for c in res.candidates if c["selected"]][0]
    assert sel["bic"] < plain["bic"] - 50


@pytest.mark.req("ID-REQ-001")
def test_throttle_asymmetric_limits_and_delay():
    truth = dict(model="so", K_up=3.0, K_dn=2.0, wn=3.0, zeta=0.95)
    amps = (0.25, 0.5, 1.0)
    res = fit_response(_windows("throttle", truth, seed=4, amps=amps), "throttle", models=("so",))
    assert res.params["K_up"].contains(3.0, 3.0) and res.params["K_dn"].contains(2.0, 3.0)
    assert res.params["K_up"].value != pytest.approx(res.params["K_dn"].value, rel=0.2)
    # pure delay
    truth = dict(model="fo", K=10.0, tau=0.7, delay=0.25)
    res = fit_response(_windows("roll", truth, seed=5), "roll", models=("fo",), delay=True)
    assert res.delay_fitted
    assert res.params["delay"].contains(0.25, 3.0)
    assert res.params["tau"].value == pytest.approx(0.7, rel=0.1)
    # without the delay term the lag is absorbed in tau and the fit is worse (BIC)
    no_delay = fit_response(_windows("roll", truth, seed=5), "roll", models=("fo",), delay=False)
    assert no_delay.rms_residual > 1.3 * res.rms_residual


@pytest.mark.req("ID-REQ-001")
def test_attitude_to_velocity_relation():
    truth = dict(model="so_lim", K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    res = fit_response(_windows("pitch", truth, seed=6), "pitch", models=("so_lim",))
    # generator: tilt = (accel + C_VEL * v) / g  ->  c_acc = 1, c_vel = C_VEL, trim = 0
    assert res.tilt["c_acc"].value == pytest.approx(1.0, abs=0.05)
    assert res.tilt["c_vel"].value == pytest.approx(C_VEL, abs=0.01)
    assert abs(res.tilt["c0"].value) < 0.05
    # peak tilt: 4 m/s^2 -> 22 deg
    assert res.peak_tilt_deg == pytest.approx(np.degrees(np.arctan(4.0 / 9.80665)), abs=3.0)


@pytest.mark.req("ID-REQ-003")
def test_response_uncertainty_calibration_over_seeds():
    z = []
    truth = dict(model="fo", K=1.047, tau=0.3)
    for seed in range(14):
        res = fit_response(_windows("yaw", truth, seed=300 + seed), "yaw", models=("fo",))
        z += [
            (res.params["K"].value - 1.047) / res.params["K"].std,
            (res.params["tau"].value - 0.3) / res.params["tau"].std,
        ]
    truth = dict(model="so_lim", K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    ref = dict(K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    for seed in range(4):
        res = fit_response(_windows("pitch", truth, seed=400 + seed), "pitch", models=("so_lim",))
        z += [(res.params[k].value - v) / res.params[k].std for k, v in ref.items()]
    z = np.array(z)
    assert np.mean(np.abs(z) < 2) >= 0.9
    assert np.sqrt(np.mean(z**2)) < 1.5


@pytest.mark.slow
@pytest.mark.req("ID-REQ-003")
def test_bootstrap_ci_coverage_and_agreement_with_jacobian():
    truth = dict(model="so_lim", K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    ref = dict(K=10.0, wn=1.6, zeta=0.95, a_pos=4.0)
    inside = []
    for seed in range(5):
        w = _windows("pitch", truth, seed=500 + seed, reps=2)
        res = fit_response(
            w, "pitch", models=("so_lim",), n_boot=25, rng=np.random.default_rng(seed)
        )
        for k, v in ref.items():
            e = res.params[k]
            lo, hi = e.boot_ci95
            inside.append(lo <= v <= hi)
            stat_std = np.sqrt(e.std**2 - (MODEL_FLOOR_REL * e.value) ** 2)  # without the floor
            assert (
                0.3 < (hi - lo - 2 * 1.96 * MODEL_FLOOR_REL * e.value) / (2 * 1.96 * stat_std) < 3.0
            )
    assert np.mean(inside) >= 0.8


@pytest.mark.slow
@pytest.mark.req("ID-REQ-003")
def test_response_calibration_many_seeds_all_models():
    z = []
    cases = {
        "pitch": (dict(model="so_lim", K=10.0, wn=1.6, zeta=0.95, a_pos=4.0), "so_lim"),
        "roll": (dict(model="fo_lim", K=10.0, tau=0.9, a_pos=2.5), "fo_lim"),
        "throttle": (dict(model="so", K_up=3.0, K_dn=2.0, wn=3.0, zeta=0.95), "so"),
    }
    for ch, (truth, model) in cases.items():
        ref = {k: v for k, v in truth.items() if k != "model"}
        for seed in range(15):
            res = fit_response(_windows(ch, truth, seed=700 + seed), ch, models=(model,))
            z += [(res.params[k].value - v) / res.params[k].std for k, v in ref.items()]
    z = np.array(z)
    assert np.mean(np.abs(z) < 2) >= 0.9
    assert np.sqrt(np.mean(z**2)) < 1.5


def test_channel_table_is_consistent():
    assert set(CHANNELS) == {"pitch", "roll", "throttle", "yaw"}
    assert CHANNELS["throttle"].asym and CHANNELS["yaw"].integrate
    b = _Batch.from_windows(_windows("pitch", dict(model="fo", K=10.0, tau=0.8), amps=(0.5,)))
    f = fit_model(b, "pitch", "fo")
    assert f.names == ["K", "tau"] and f.success
