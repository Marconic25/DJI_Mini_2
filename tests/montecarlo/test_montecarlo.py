"""Monte Carlo harness: sampling, reproducibility, statistics, convergence; PERF-REQ-001/003."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from mini2sim.montecarlo import (
    ASSUMED,
    Dispersion,
    HoverStationKeeping,
    bootstrap_percentile_ci,
    converged,
    convergence,
    dispersions_from_dict,
    dispersions_from_estimates,
    draw_samples,
    get_param,
    identified_dispersions,
    run_monte_carlo,
    set_param,
    summarize,
)
from mini2sim.perf import PerfAnalysis, PerfConfig, analyze_performance
from mini2sim.sysid._common import Estimate
from mini2sim.vehicle import Mini2Vehicle

PARAMS = Mini2Vehicle().params


def _toy(params, sample, seed):
    """Cheap analysis: depends on a parameter and the per-run seed."""
    rng = np.random.default_rng(seed)
    return {
        "mass": params.mass,
        "cda": params.aero.cda[0],
        "cda_y": params.aero.cda[1],
        "noise": float(rng.normal()),
    }


# ----------------------------------------------------------------------- paths, dispersions
def test_get_set_param_paths_are_immutable_updates():
    p2 = set_param(PARAMS, "aero.cda.2", 0.03)
    assert get_param(p2, "aero.cda.2") == 0.03 and PARAMS.aero.cda[2] == 0.02
    p3 = set_param(PARAMS, "autopilot.modes.N.max_tilt_deg", 20.0)
    assert p3.autopilot.modes["N"].max_tilt_deg == 20.0
    assert PARAMS.autopilot.modes["N"].max_tilt_deg == 25.0
    assert get_param(PARAMS, "rotor.kt") == PARAMS.rotor.kt


@pytest.mark.req("PERF-REQ-003")
def test_truncated_gaussian_respects_physical_range_and_moments():
    wide = Dispersion("x", 10.0, 1.0, 0.0, 20.0)
    u = np.linspace(0.0005, 0.9995, 4000)
    x = wide.ppf(u)
    assert x.mean() == pytest.approx(10.0, abs=5e-3) and x.std() == pytest.approx(1.0, abs=0.01)
    tight = Dispersion("x", 10.0, 1.0, 9.5, 11.0)
    y = tight.ppf(u)
    assert y.min() >= 9.5 and y.max() <= 11.0
    assert Dispersion("x", 3.0, 0.0).ppf(np.array([0.2, 0.9])).tolist() == [3.0, 3.0]


@pytest.mark.req("PERF-REQ-003")
def test_latin_hypercube_stratifies_every_dimension():
    disp = [Dispersion("a", 0.0, 1.0), Dispersion("b", 5.0, 2.0)]
    n = 200
    x = draw_samples(disp, n, seed=4, method="lhs")
    for j, d in enumerate(disp):
        u = norm.cdf((x[:, j] - d.mean) / d.std)
        bins = np.floor(u * n).astype(int)
        assert sorted(bins) == list(range(n))  # exactly one sample per stratum
    r = draw_samples(disp, n, seed=4, method="random")
    assert not np.allclose(r, x)
    with pytest.raises(ValueError):
        draw_samples(disp, n, seed=4, method="sobol")


def test_dispersions_from_dict_accepts_all_spec_forms():
    est = Estimate(value=0.0070, std=0.0004)
    d = dispersions_from_dict(
        {
            "rotor.kt": "assumed",
            "aero.cda.0": est,
            "mass_properties.mass": 0.003,
            "battery.drive_efficiency": (0.03, 0.5, 0.9),
            "perf.kappa": {"std": 0.02, "low": 1.05, "high": 1.3},
        },
        PARAMS,
    )
    by = {x.path: x for x in d}
    assert by["rotor.kt"].std == pytest.approx(0.08 * PARAMS.rotor.kt)
    assert by["aero.cda.0"].mean == 0.0070 and by["aero.cda.0"].source == "identified"
    assert (
        by["mass_properties.mass"].mean == PARAMS.mass and by["mass_properties.mass"].std == 0.003
    )
    assert (by["battery.drive_efficiency"].low, by["battery.drive_efficiency"].high) == (0.5, 0.9)
    assert by["perf.kappa"].mean == PerfConfig().kappa and by["perf.kappa"].high == 1.3
    with pytest.raises(ValueError):
        dispersions_from_dict({"rotor.kt": "bogus"}, PARAMS)


def test_dispersions_from_identification_use_estimate_std_and_assumed_rest():
    est = {
        "drag.cda_x": Estimate(0.0070, 0.0005),
        "drag.k_lin": Estimate(0.02, 0.004),
        "battery.capacity_ah": Estimate(2.2, 0.05),
        "hover.power": Estimate(34.0, 1.0),
        "hover.soc_rate": Estimate(1.0, 5.0),  # ignored: not a mapped quantity
    }
    d = {x.path: x for x in dispersions_from_estimates(est, PARAMS)}
    assert d["aero.cda.0"].std == 0.0005 and d["aero.cda.0"].source == "identified"
    w_h = np.sqrt(PARAMS.mass * 9.80665 / (4 * PARAMS.rotor.kt))
    assert d["aero.rotor_drag_k"].std == pytest.approx(0.004 / (4 * w_h), rel=1e-3)
    assert d["battery.capacity_mah"].std == pytest.approx(50.0)
    eta, p_av = PARAMS.battery.drive_efficiency, PARAMS.battery.avionics_power
    assert d["battery.drive_efficiency"].std == pytest.approx(eta * 1.0 / (34.0 - p_av))
    assert d["rotor.kt"].source == "assumed" and "mass_properties.mass" not in d
    # a poorly determined estimate falls back to the assumed uncertainty
    bad = dispersions_from_estimates({"drag.cda_x": Estimate(0.007, 0.01)}, PARAMS)
    assert {x.path: x for x in bad}["aero.cda.0"].source == "assumed"
    assert set(ASSUMED) - {"mass_properties.mass"} <= {
        x.path for x in dispersions_from_estimates({}, PARAMS)
    }


def test_identified_dispersions_from_a_result_object():
    res = SimpleNamespace(
        mass_kg=PARAMS.mass,
        drag=None,
        response={},
        speed_gain={},
        battery=None,
        hover=None,
        parameters={"drag.cda_x": Estimate(0.0068, 0.0004)},
        config=SimpleNamespace(rho=1.225),
    )
    p, d = identified_dispersions(res, PARAMS)
    assert p.mass == PARAMS.mass
    assert {x.path: x for x in d}["aero.cda.0"].std == 0.0004


# ----------------------------------------------------------------------- the runner
@pytest.mark.req("PERF-REQ-003")
def test_run_is_reproducible_and_independent_of_workers():
    disp = dispersions_from_dict({"mass_properties.mass": 0.004, "aero.cda.0": 0.001}, PARAMS)
    a = run_monte_carlo(PARAMS, disp, _toy, 40, seed=11, workers=1)
    b = run_monte_carlo(PARAMS, disp, _toy, 40, seed=11, workers=2)
    c = run_monte_carlo(PARAMS, disp, _toy, 40, seed=12, workers=1)
    pd.testing.assert_frame_equal(a.samples, b.samples, check_exact=True)
    assert not a.samples["mass"].equals(c.samples["mass"])
    assert a.n == 40 and a.n_failed == 0
    # the per-run seeds drive stochastic analyses and are recorded
    assert a.samples["seed"].nunique() == 40
    assert np.allclose(
        a.samples["noise"], [np.random.default_rng(s).normal() for s in a.samples["seed"]]
    )
    # tied lateral drag area follows the longitudinal one
    ratio = a.samples["cda_y"] / a.samples["cda"]
    assert np.allclose(ratio, PARAMS.aero.cda[1] / PARAMS.aero.cda[0])
    # nested samples: the first 20 rows of an n=40 run are the n=20 run
    h = run_monte_carlo(PARAMS, disp, _toy, 20, seed=11)
    pd.testing.assert_frame_equal(a.samples.iloc[:20].reset_index(drop=True), h.samples)


@pytest.mark.req("PERF-REQ-003")
def test_failures_are_recorded_and_excluded_from_the_summary():
    def flaky(params, sample, seed):
        if sample["mass_properties.mass"] > PARAMS.mass:
            raise RuntimeError("boom")
        return {"y": sample["mass_properties.mass"]}

    disp = dispersions_from_dict({"mass_properties.mass": 0.004}, PARAMS)
    r = run_monte_carlo(PARAMS, disp, flaky, 30, seed=1)
    assert 0 < r.n_failed < 30
    assert r.samples.loc[r.samples["error"] != "", "y"].isna().all()
    s = r.summary(n_boot=50)
    assert s.loc["y", "n"] == 30 - r.n_failed
    with pytest.raises(ValueError):
        run_monte_carlo(PARAMS, disp + disp, flaky, 3)


@pytest.mark.req("PERF-REQ-003")
def test_summary_statistics_and_bootstrap_ci_on_a_known_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 2.0, 3000)
    s = summarize(pd.DataFrame({"x": x}), n_boot=400, seed=1).loc["x"]
    assert s["mean"] == pytest.approx(5.0, abs=0.1) and s["std"] == pytest.approx(2.0, abs=0.1)
    for q, z in (("p2.5", -1.96), ("p97.5", 1.96)):
        assert s[q] == pytest.approx(5.0 + 2.0 * z, abs=0.2)
        assert s[q + "_lo"] < s[q] < s[q + "_hi"]
        assert s[q + "_lo"] <= 5.0 + 2.0 * z <= s[q + "_hi"]  # truth inside the bootstrap CI
    lo, hi = bootstrap_percentile_ci(x, 50.0, n_boot=300, seed=2)
    assert lo < np.median(x) < hi
    # same seed -> same interval
    assert bootstrap_percentile_ci(x, 50.0, 100, seed=3) == bootstrap_percentile_ci(
        x, 50.0, 100, seed=3
    )


@pytest.mark.req("PERF-REQ-003")
def test_convergence_check_accepts_large_and_rejects_small_samples():
    rng = np.random.default_rng(5)
    big = rng.normal(0.0, 1.0, 4000)
    small = big[:40]
    assert converged(big)["converged"]
    assert not converged(small)["converged"]
    c = convergence(big, n_points=8)
    assert c["n"].iloc[-1] == 4000 and len(c) == 8
    # running estimates settle: the last two differ by far less than the interval width
    width = c["p97.5"].iloc[-1] - c["p2.5"].iloc[-1]
    assert abs(c["p97.5"].iloc[-1] - c["p97.5"].iloc[-2]) < 0.1 * width
    assert converged(np.ones(100))["converged"]  # degenerate (zero width)


@pytest.mark.req("PERF-REQ-003")
def test_sensitivity_ranks_the_driving_parameter_first():
    disp = dispersions_from_dict({"mass_properties.mass": 0.004, "aero.cda.0": 0.001}, PARAMS)
    r = run_monte_carlo(
        PARAMS, disp, lambda p, s, k: {"y": 100 * p.mass + 0.01 * p.aero.cda[2]}, 60, seed=2
    )
    sens = r.sensitivity("y")
    assert sens.index[0] == "mass_properties.mass" and sens.iloc[0] > 0.99


# ----------------------------------------------------------------------- PERF-REQ-001
@pytest.fixture(scope="module")
def perf_mc():
    disp = dispersions_from_dict({k: "assumed" for k in ASSUMED}, PARAMS)
    return run_monte_carlo(PARAMS, disp, PerfAnalysis(), 240, seed=7, workers=2)


@pytest.mark.req("PERF-REQ-001")
def test_best_endurance_and_range_speeds_have_95_percent_intervals(perf_mc):
    nominal = analyze_performance(PARAMS)
    s = perf_mc.summary(n_boot=300)
    assert perf_mc.n_failed == 0
    for k in ("v_best_endurance", "v_best_range"):
        row = s.loc[k]
        assert row["p2.5_lo"] <= row["p2.5"] < row["mean"] < row["p97.5"] <= row["p97.5_hi"]
        assert row["p2.5"] <= nominal[k] <= row["p97.5"]
        assert row["std"] > 0.05  # the uncertainty is not degenerate
    be, br = s.loc["v_best_endurance"], s.loc["v_best_range"]
    assert be["p97.5"] < br["p2.5"]  # best-range speed is clearly above best-endurance speed
    assert 3.0 < be["mean"] < 10.0 and 9.0 < br["mean"] < 16.0
    # physical drivers of the endurance speed: drag area and rotor-drag raise power at speed
    sens = perf_mc.sensitivity("v_best_endurance")
    assert sens["aero.cda.0"] < -0.2 and sens["perf.profile_mu_coeff"] < -0.1


@pytest.mark.req("PERF-REQ-001", "PERF-REQ-003")
def test_summary_of_the_performance_run_is_reproducible(perf_mc):
    disp = dispersions_from_dict({k: "assumed" for k in ASSUMED}, PARAMS)
    again = run_monte_carlo(PARAMS, disp, PerfAnalysis(), 24, seed=7, workers=1)
    pd.testing.assert_frame_equal(
        perf_mc.samples.iloc[:24].reset_index(drop=True), again.samples, check_exact=True
    )
    a = perf_mc.summary(n_boot=100, seed=3)
    b = perf_mc.summary(n_boot=100, seed=3)
    pd.testing.assert_frame_equal(a, b)


# ----------------------------------------------------------------------- time-domain MC
@pytest.mark.req("PERF-REQ-003")
def test_time_domain_monte_carlo_over_parameters_and_turbulence():
    disp = dispersions_from_dict({"mass_properties.mass": 0.004, "rotor.kt": "assumed"}, PARAMS)
    fn = HoverStationKeeping(duration=14.0, settle=4.0, w20=4.0)
    a = run_monte_carlo(PARAMS, disp, fn, 4, seed=5, workers=2)
    b = run_monte_carlo(PARAMS, disp, fn, 4, seed=5, workers=1)
    pd.testing.assert_frame_equal(a.samples, b.samples, check_exact=True)
    assert a.n_failed == 0
    s = a.samples
    assert (s["rms_horizontal_error_m"] > 0).all() and (s["max_horizontal_error_m"] < 2.0).all()
    assert (s["max_tilt_deg"] < 10).all()
    assert s["rms_horizontal_error_m"].nunique() == 4  # turbulence and parameters differ per run
    # hover power follows the dispersed mass and kT in the right direction
    assert (s["mean_power_w"] > 20).all() and (s["mean_power_w"] < 60).all()
