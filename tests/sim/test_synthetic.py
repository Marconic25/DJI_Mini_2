"""Synthetic logs: schema, resolution/quantisation, noise statistics, latency, determinism."""

import numpy as np
import pandas as pd
import pytest

from mini2sim.logs.schema import (
    ALL_COLUMNS,
    REQUIRED_COLUMNS,
    empty_flight_log,
    validate_flight_log,
)
from mini2sim.logs.segment import segment_flight
from mini2sim.sim.synthetic import SensorNoise, _gauss_markov, make_synthetic_log


@pytest.fixture(scope="module")
def noisy(compact_result):
    return make_synthetic_log(compact_result, 10.0, SensorNoise(), seed=3)


def _is_multiple(x, lsb, tol=1e-6):
    r = np.asarray(x) / lsb
    return np.all(np.abs(r - np.round(r)) < tol)


@pytest.mark.req("LOG-REQ-003", "SIM-REQ-030")
def test_synthetic_log_passes_schema_and_matches_real_format(noisy):
    validate_flight_log(noisy)
    assert noisy.attrs["source"] == "synthetic"
    assert noisy.attrs["sample_rate"] == 10.0
    tp = noisy.attrs["truth_params"]
    assert {"vehicle", "sim", "noise", "noise_seed"} <= set(tp)
    assert tp["noise_seed"] == 3 and tp["noise"]["vel_lsb"] == 0.1
    assert set(noisy.columns) <= set(ALL_COLUMNS) and set(REQUIRED_COLUMNS) <= set(noisy.columns)
    ref = empty_flight_log(2)
    for c in REQUIRED_COLUMNS:  # same dtypes as the canonical frame (and as the DJI adapter)
        assert noisy[c].dtype == ref[c].dtype, c
    assert np.allclose(np.diff(noisy["t"]), 0.1)
    assert np.all(np.abs(noisy["yaw"]) <= np.pi)
    assert noisy[list(REQUIRED_COLUMNS[1:-2])].select_dtypes("number").notna().all().all()


@pytest.mark.req("SIM-REQ-036")
def test_dji_resolutions(noisy):
    assert _is_multiple(noisy[["vel_n", "vel_e", "vel_d"]].to_numpy(), 0.1)
    assert _is_multiple(noisy["pos_d"], 0.1)
    for c in ("roll", "pitch", "yaw"):
        assert _is_multiple(np.degrees(noisy[c]), 0.1, 1e-5), c
    for c in ("rc_roll", "rc_pitch", "rc_throttle", "rc_yaw"):
        raw = noisy[c].to_numpy() * 660.0 + 1024.0
        assert np.all(np.abs(raw - np.round(raw)) < 1e-6) and raw.min() >= 364 and raw.max() <= 1684
    assert _is_multiple(noisy["batt_soc"], 0.01)
    assert _is_multiple(noisy["batt_voltage"], 0.001, 1e-5)
    assert _is_multiple(noisy["batt_current"], 0.001, 1e-5)
    assert (noisy["batt_current"] >= 0).all()
    # the position is NOT quantised (derived from lat/lon in the real log)
    assert not _is_multiple(noisy["pos_n"], 0.1, 1e-3)


@pytest.mark.req("SIM-REQ-036")
def test_battery_fields_hold_between_updates(noisy):
    # 2 Hz updates in a 10 Hz log: blocks of 5 identical samples
    v = noisy["batt_voltage"].to_numpy()[:50].reshape(10, 5)
    assert np.all(v == v[:, :1])
    assert len(np.unique(v[:, 0])) > 1  # but it does change between updates
    assert (noisy["batt_temp"] - 298.15).abs().max() < 0.06
    assert noisy["batt_soc"].iloc[0] > noisy["batt_soc"].iloc[-1]
    assert (noisy["gps_sats"] == 14).all()


@pytest.mark.req("SIM-REQ-036")
def test_noise_levels_match_settings(hover_result):
    nz = SensorNoise(vel_lsb=0.0, height_lsb=0.0, att_lsb=0.0, pos_bias_sigma_h=0.0)
    log = make_synthetic_log(hover_result, 10.0, nz, seed=1)  # truth is exactly still
    n = len(log)
    assert n == 601
    assert log["vel_n"].std() == pytest.approx(nz.vel_sigma, rel=0.12)
    assert log["pos_n"].std() == pytest.approx(nz.pos_sigma_h, rel=0.12)
    assert log["pos_d"].std() == pytest.approx(nz.pos_sigma_v, rel=0.12)
    assert log["roll"].std() == pytest.approx(nz.att_sigma_rp, rel=0.12)
    assert log["yaw"].std() == pytest.approx(nz.att_sigma_yaw, rel=0.12)
    assert abs(log["vel_n"].mean()) < 4 * nz.vel_sigma / np.sqrt(n)
    # white: lag-1 autocorrelation near zero
    v = log["vel_e"].to_numpy() - log["vel_e"].mean()
    assert abs(np.dot(v[1:], v[:-1]) / np.dot(v, v)) < 0.15


@pytest.mark.req("SIM-REQ-036")
def test_gauss_markov_bias_statistics():
    rng = np.random.default_rng(0)
    b = _gauss_markov(rng, 200000, 0.1, 0.4, 5.0)
    assert b.std() == pytest.approx(0.4, rel=0.05)
    r1 = np.dot(b[1:], b[:-1]) / np.dot(b, b)
    assert r1 == pytest.approx(np.exp(-0.1 / 5.0), abs=0.005)
    assert np.all(_gauss_markov(rng, 10, 0.1, 0.0, 5.0) == 0.0)


@pytest.mark.req("SIM-REQ-036")
def test_latency_delays_state_not_sticks(compact_result):
    ref = make_synthetic_log(compact_result, 10.0, SensorNoise.none(), seed=0)
    lat = make_synthetic_log(
        compact_result, 10.0, SensorNoise.none().replace(latency_s=0.5), seed=0
    )
    k = 5
    for c in ("vel_n", "pos_n", "pitch", "yaw", "vel_d"):
        np.testing.assert_allclose(lat[c].to_numpy()[k:], ref[c].to_numpy()[:-k], atol=1e-9)
    np.testing.assert_allclose(lat["rc_pitch"], ref["rc_pitch"], atol=1e-12)
    slat = make_synthetic_log(
        compact_result, 10.0, SensorNoise.none().replace(stick_latency_s=0.3), seed=0
    )
    np.testing.assert_allclose(
        slat["rc_pitch"].to_numpy()[3:], ref["rc_pitch"].to_numpy()[:-3], atol=1e-9
    )
    np.testing.assert_allclose(slat["vel_n"], ref["vel_n"], atol=1e-12)


@pytest.mark.req("SIM-REQ-033")
def test_seed_determinism(compact_result):
    a = make_synthetic_log(compact_result, 10.0, seed=7)
    b = make_synthetic_log(compact_result, 10.0, seed=7)
    c = make_synthetic_log(compact_result, 10.0, seed=8)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert not a["vel_n"].equals(c["vel_n"]) and not a["pos_n"].equals(c["pos_n"])
    assert a.attrs["truth_params"] == b.attrs["truth_params"]


@pytest.mark.req("SIM-REQ-036")
def test_noise_free_log_equals_clean_resample(hover_result):
    clean = make_synthetic_log(hover_result, 10.0, SensorNoise.none(), seed=0)
    ref = hover_result.to_flight_log(10.0)
    for c in ("pos_n", "pos_d", "vel_n", "roll", "yaw", "rc_pitch"):
        np.testing.assert_allclose(clean[c], ref[c], atol=1e-9)


@pytest.mark.req("LOG-REQ-003")
def test_other_output_rates_and_optional_wind(compact_result):
    for rate in (5.0, 20.0):
        validate_flight_log(make_synthetic_log(compact_result, rate, seed=1))
    w = make_synthetic_log(compact_result, 10.0, SensorNoise(include_wind=True), seed=1)
    assert {"wind_n", "wind_e"} <= set(w.columns)
    validate_flight_log(w)


# ---------------------------------------------------------------------- LOG-REQ-002
def _check_segmentation(sim_result, log, tol=0.5):
    truth = sim_result.meta["schedule"].segments()
    found = [s for s in segment_flight(log) if s.kind != "hover"]
    assert [s.kind for s in found] == [s.kind for s in truth]
    for tr, fo in zip(truth, found, strict=True):
        assert abs(fo.t_start - tr.t_start) <= tol, (tr, fo)
        assert abs(fo.t_end - tr.t_end) <= tol, (tr, fo)
        assert fo.axis == tr.axis
        if tr.kind == "step":
            assert fo.metadata["amplitude"] == pytest.approx(tr.metadata["amplitude"], abs=0.03)
        assert fo.metadata["mode"] == tr.metadata["mode"]
    return found


@pytest.mark.req("LOG-REQ-002")
def test_segmentation_detects_every_manoeuvre_of_compact_plan(compact_result, noisy):
    _check_segmentation(compact_result, noisy)
    _check_segmentation(compact_result, compact_result.to_flight_log(10.0))
    hovers = [s for s in segment_flight(noisy) if s.kind == "hover"]
    assert len(hovers) == 2  # the initial and the final hover, not the 6-8 s rests
    assert hovers[0].t_start < 1.0 and hovers[-1].t_end > compact_result.duration - 1.0


@pytest.mark.req("LOG-REQ-002")
def test_cruise_legs_have_expected_speed_and_opposite_courses(compact_result, noisy):
    found = _check_segmentation(compact_result, noisy)
    legs = [s for s in found if s.kind == "cruise"]
    assert len(legs) == 2
    dpsi = np.angle(np.exp(1j * (legs[1].metadata["course"] - legs[0].metadata["course"])))
    assert abs(abs(dpsi) - np.pi) < np.deg2rad(15.0)
    for leg in legs:  # 0.5 stick in N mode: 5 m/s
        assert leg.metadata["ground_speed"] == pytest.approx(5.0, abs=0.3)
    assert [s.kind for s in found].count("climb") == 1 and [s.kind for s in found].count(
        "descent"
    ) == 1
