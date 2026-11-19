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
