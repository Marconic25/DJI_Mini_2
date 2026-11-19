"""End-to-end truth recovery on the full 6-DoF simulator (ID-REQ-001, ID-REQ-006).

The truth vehicle is the nominal one perturbed by ``synthetic_study.TRUTH_OVERRIDES`` (drag area
+20 %, rotor drag -30 %, mass +5 %, velocity-loop bandwidth +20 %, capacity -5 %).  The test plan is
flown in a constant 2 m/s wind, logged noise-free and with the DJI-like sensor model at 10 Hz, and
identified.  Fast tests use a reduced plan (pitch steps and cruise legs, mode N); the full plan
(all cards, modes N and S) is a slow test.

``direct`` quantities are model parameters (or sums of them); ``derived`` quantities are functions
of model parameters evaluated on the truth model.  The step-fit gain K of the horizontal channels
is checked with a looser bound than the cruise steady-state gain, see docs/validation.md.
"""

import numpy as np
import pytest

from mini2sim.validation.synthetic_study import (
    closed_loop_comparison,
    measured_tau_eq,
    run_study,
    truth_table,
)

FAST_VAL_S = 48.0  # keep equal to tests/validation/conftest.py


@pytest.fixture(scope="module")
def study():
    return run_study("reduced", val_duration=FAST_VAL_S)


def _check(table, noisy: bool):
    """Direct/derived quantities: 5 % noise-free; noisy: within 2 sigma (>= 85 %) and 3 sigma."""
    step_k = table["name"].str.contains(r"\(steps\)")
    strict = table[~step_k]
    assert len(strict) >= 9
    if not noisy:
        bad = strict[strict["err_pct"].abs() > 5.0]
        assert bad.empty, bad[["name", "truth", "value", "err_pct"]]
    else:
        z = strict["z"].abs()
        assert (z <= 3.0).all(), strict.loc[z > 3.0, ["name", "truth", "value", "std", "z"]]
        assert (z <= 2.0).mean() >= 0.85, strict[["name", "z"]]
        assert (strict["err_pct"].abs() <= 10.0).all(), strict[["name", "err_pct"]]
    # step-fit K of the horizontal channels: extrapolated from 4 s transients, looser bound
    assert (table.loc[step_k, "err_pct"].abs() <= 10.0).all(), table[step_k]


@pytest.mark.req("ID-REQ-001")
def test_noise_free_recovers_truth_on_simulator(study):
    t = truth_table(study, "clean")
    _check(t, noisy=False)
    names = set(t["name"])
    assert {"CdA_x", "wind north", "wind east", "battery capacity", "R_int"} <= names
    # mass is an input; the identified drag law reproduces the truth law over the flown range
    res = study.ident["clean"]
    tr = study.truth
    for v in (3.0, 6.0, 10.0):
        f_true = 0.5 * 1.225 * tr.aero.cda[0] * v**2 + tr.aero.rotor_drag_k * 4 * 1000.6 * v
        assert res.drag.drag_force(v) == pytest.approx(f_true, rel=0.03)


@pytest.mark.req("ID-REQ-001")
def test_noisy_log_recovers_truth_within_uncertainty(study):
    t = truth_table(study, "noisy")
    _check(t, noisy=True)
    # the cruise steady-state speed gain is far better than the step extrapolation
    k = t[t["name"] == "N max speed K (cruise)"].iloc[0]
    assert abs(k["err_pct"]) < 1.0


@pytest.mark.req("ID-REQ-006")
@pytest.mark.parametrize("variant", ["noisy", pytest.param("clean", marks=pytest.mark.slow)])
def test_effective_parameters_reproduce_closed_loop_response(study, variant):
    """Effective parameters (loop bandwidth, acceleration limit) have no model-parameter truth:
    the criterion is the closed-loop response of the identified vehicle against the truth's."""
    cl = closed_loop_comparison(study.params[variant], cases=["pitch 0.5"])
    assert (cl["err_peak_pct"] < 10.0).all(), cl
    assert (cl["err_rms_pct"] < 4.0).all(), cl
    # and the equivalent time constant measured on the truth simulator is within its uncertainty
    est = study.ident[variant].parameters["response.N/pitch.tau_eq"]
    truth_tau = measured_tau_eq(study.truth, "pitch")
    assert abs(est.value - truth_tau) <= max(2.5 * est.std, 0.1 * truth_tau)


@pytest.mark.slow
@pytest.mark.req("ID-REQ-001", "ID-REQ-006")
def test_full_test_plan_both_modes_truth_recovery():
    st = run_study("full", None)
    for variant in ("clean", "noisy"):
        t = truth_table(st, variant)
        names = set(t["name"])
        assert {"S max speed K (cruise)", "N K_up", "S K_dn", "N yaw K", "S yaw K"} <= names
        _check(t, noisy=variant == "noisy")
        cl = closed_loop_comparison(st.params[variant])
        assert (cl["err_peak_pct"] < 10.0).all(), cl
        assert (cl["err_rms_pct"] < 4.0).all(), cl
        for ch in ("pitch", "throttle"):
            est = st.ident[variant].parameters[f"response.N/{ch}.tau_eq"]
            truth_tau = measured_tau_eq(st.truth, ch)
            assert abs(est.value - truth_tau) <= max(2.5 * est.std, 0.1 * truth_tau), (ch, variant)
    assert np.isfinite(st.ident["noisy"].drag.chi2_red)


# ---------------------------------------------------------------------------------------------
# Unit tests of the identification changes made for the end-to-end work (docs/validation.md):
# body-axis drag, stick dead-band input, cruise steady-state speed gain, IV estimate of R_int.
# ---------------------------------------------------------------------------------------------
@pytest.mark.req("ID-REQ-001")
def test_body_axis_drag_model_reduces_geometry_bias(study):
    """On the simulator, the heading-frame drag model is biased by the tilt geometry."""
    from mini2sim.logs.segment import segment_flight
    from mini2sim.sysid.drag import extract_legs, fit_drag

    log = study.id_logs["clean"]
    segs = segment_flight(log)
    truth = study.truth.aero.cda[0]
    err = {}
    for body in (False, True):
        legs = extract_legs(log, segs, body_axes=body)
        fit = fit_drag(legs, study.mass_kg, rho=study.ident["clean"].config.rho)
        err[body] = abs(fit.cda_x.value - truth) / truth
    assert err[True] < 0.02 and err[True] < err[False]


def test_drag_model_geometry_factors():
    from mini2sim.sysid.drag import drag_accel_body

    v = np.array([8.0, 1.0])
    base = drag_accel_body(v, 0.008, 0.01, 0.014, 1.225, 0.25)
    cf, cr = 0.9, 0.99
    got = drag_accel_body(v, 0.008, 0.01, 0.014, 1.225, 0.25, cf, cr)
    kfac = 1.0 / np.sqrt(cf * cr)
    expect_f = (0.5 * 1.225 * 0.008 * cf * 8.0**2 + 0.014 * kfac * 8.0) / 0.25
    expect_r = (0.5 * 1.225 * 0.01 * cr * 1.0 + 0.014 * kfac * 1.0) / 0.25
    assert got == pytest.approx([expect_f, expect_r])
    assert base[0] > got[0] * 0.99 or base[0] != got[0]


def test_stick_deadband_input_and_cruise_speed_gain():
    from mini2sim.sysid.drag import CruiseLeg, cruise_speed_gain
    from mini2sim.sysid.response import _apply_deadband

    u = np.array([-1.0, -0.03, 0.0, 0.03, 0.2, 0.5, 1.0])
    assert _apply_deadband(u, 0.0) is not u and np.array_equal(_apply_deadband(u, 0.0), u)
    d = _apply_deadband(u, 0.03)
    assert d[[1, 2, 3]].tolist() == [0.0, 0.0, 0.0] and d[0] == -1.0 and d[-1] == 1.0
    assert d[4] == pytest.approx(0.17 / 0.97)

    def leg(amp, v_fwd, yaw, mode="N"):
        v_g = np.array([v_fwd * np.cos(yaw), v_fwd * np.sin(yaw)])
        return CruiseLeg(0, 0.0, 10.0, mode, amp, v_g, yaw, np.zeros(2), 0.01, np.zeros(2), 50)

    k_true, db = 10.0, 0.03
    legs = [leg(a, k_true * np.sign(a) * (abs(a) - db) / (1 - db), y) for a, y in
            ((0.25, 0.3), (0.5, 0.3 + np.pi), (1.0, 1.0), (-0.5, 2.0))]  # fmt: skip
    legs.append(leg(0.1, 0.9, 0.0))  # below min_amplitude: ignored
    legs.append(leg(0.5, 4.0, 0.0, mode="S"))
    gain = cruise_speed_gain(legs, db)
    assert gain["N"].value == pytest.approx(k_true, rel=1e-9) and gain["N"].std >= 0.005 * k_true
    assert gain["S"].value == pytest.approx(4.0 / ((0.5 - db) / (1 - db)))
    assert gain["S"].std == pytest.approx(0.02 * gain["S"].value)  # single leg


@pytest.mark.req("ID-REQ-003")
def test_current_noise_does_not_bias_internal_resistance():
    """Errors-in-variables: OLS attenuates R_int by var(noise)/var(I); the lagged instrument not."""
    import pandas as pd

    from mini2sim.sysid.battery import _hold_length, _lagged, fit_voltage_model

    rng = np.random.default_rng(3)
    n, hold, r_true = 3000, 5, 0.12
    blocks = n // hold
    i_true = (
        5.0 + 1.5 * np.sin(np.arange(blocks) * hold / 200.0) + 0.4 * rng.normal(size=blocks)
    ).repeat(hold)
    soc = np.linspace(0.9, 0.4, n)
    ocv = 7.0 + 1.6 * soc
    i_meas = i_true + 0.35 * rng.normal(size=n // hold).repeat(hold)  # held, noisy
    v_meas = ocv - r_true * i_true + 0.005 * rng.normal(size=n)
    df = pd.DataFrame({"batt_voltage": v_meas, "batt_soc": soc, "batt_current": i_meas,
                       "is_flying": True})  # fmt: skip
    assert _hold_length(i_meas) == hold and _hold_length(np.arange(10.0)) == 1
    assert _lagged(np.arange(10.0), 3)[3:].tolist() == list(np.arange(7.0))
    est = fit_voltage_model([df], degree=2).r_int
    assert est.method.startswith("iv")
    assert abs(est.value - r_true) < 2.5 * est.std and abs(est.value / r_true - 1) < 0.06
    # plain OLS for comparison is biased low by roughly var(noise)/var(I)
    x = np.column_stack([(soc - 0.5) ** k for k in range(3)] + [-i_meas])
    ols = np.linalg.lstsq(x, v_meas, rcond=None)[0][-1]
    assert ols < 0.95 * r_true
