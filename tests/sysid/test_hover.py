"""Hover analysis (ID-REQ-001, -003)."""

import numpy as np
import pytest

from mini2sim.logs.segment import segment_flight
from mini2sim.sysid.drag import extract_legs, fit_drag
from mini2sim.sysid.hover import analyze_hover, identify_hover, soc_rate

from ._gen import BatteryTruth, DragTruth, cruise_log, standard_legs

M = 0.242


def _drag_result(tr, wind=(1.0, 0.5), seed=1):
    df, _ = cruise_log(standard_legs(modes=("N", "S")), wind=wind, truth=tr, seed=seed)
    return fit_drag(extract_legs(df, segment_flight(df)), M)


def _hover(wind, dur=60.0, **kw):
    df, tr = cruise_log([], wind=wind, lead_in=dur, **kw)
    return df, segment_flight(df)


@pytest.mark.req("ID-REQ-001")
def test_wind_from_hover_tilt_noise_free_and_noisy():
    tr = DragTruth()
    drag = _drag_result(tr)
    wind = (2.0, -1.5)
    for noise, tol in ((False, 0.1), (True, None)):
        df, segs = _hover(wind, noise=noise, seed=4)
        res = identify_hover([df], [segs], M, drag=drag, seed=2)
        wn, we = res.wind[0]
        if noise:
            assert wn.contains(wind[0], 2.0) and we.contains(wind[1], 2.0)
            assert 0.05 < wn.std < 1.5  # dominated by the 0.3 deg trim prior, not zero
        else:
            assert abs(wn.value - wind[0]) < tol and abs(we.value - wind[1]) < tol


@pytest.mark.req("ID-REQ-001")
def test_trim_prior_dominates_uncertainty_and_covers_a_trim_offset():
    tr = DragTruth()
    drag = _drag_result(tr)
    wind = (0.0, 0.0)
    df, _ = cruise_log([], wind=wind, lead_in=60.0, trim=(0.0, np.deg2rad(0.3)), seed=5)
    res = identify_hover([df], [segment_flight(df)], M, drag=drag, seed=2)
    wn, we = res.wind[0]
    # a 0.3 deg trim looks like a ~1 m/s wind; the reported 1-sigma is of that order
    assert abs(wn.value) < 2.5 * wn.std
    assert res.trim_tilt_deg[1].value == pytest.approx(-0.3, abs=0.03) or res.trim_tilt_deg[
        1
    ].value == pytest.approx(0.3, abs=0.03)


@pytest.mark.req("ID-REQ-001")
def test_hover_power_and_hold_metrics():
    bt = BatteryTruth()
    df, _ = cruise_log([], lead_in=60.0, battery=bt, seed=7)
    segs = segment_flight(df)
    res = identify_hover([df], [segs], M, energy_wh=17.32)
    assert res.power.contains(bt.power(0.0), 2.0)
    assert res.power.value == pytest.approx(bt.power(0.0), rel=0.02)
    assert res.power_per_kg.value == pytest.approx(res.power.value / M)
    # position noise of the generator is 0.3 m per axis -> rms horizontal deviation 0.3*sqrt(2)
    assert res.hold["pos_rms_h"] == pytest.approx(0.3 * np.sqrt(2), rel=0.15)
    assert res.hold["vel_rms_h"] < 0.15
    assert res.endurance_from_power_min.value == pytest.approx(
        17.32 * 0.9 / res.power.value * 60, rel=1e-6
    )


def _clean_rate(bt, dur, lead):
    df, _ = cruise_log([], lead_in=dur, battery=bt, noise=False)
    t, s = df["t"].to_numpy(), df["batt_soc"].to_numpy()
    return -np.polyfit(t, s, 1)[0]


@pytest.mark.req("ID-REQ-001")
def test_soc_rate_and_endurance_long_hover():
    bt = BatteryTruth(with_current=False)
    dur = 400.0
    rate_true = _clean_rate(bt, dur, dur)
    df, _ = cruise_log([], lead_in=dur, battery=bt, seed=9)
    segs = segment_flight(df)
    res = identify_hover([df], [segs], M, energy_wh=17.32, soc_reserve=0.2)
    assert res.soc_rate.contains(rate_true, 2.0)
    assert res.soc_rate.value == pytest.approx(rate_true, rel=0.03)
    t_true = (1.0 - 0.2) / rate_true / 60.0
    assert res.endurance_min.contains(t_true, 2.0)
    assert res.endurance_min.value == pytest.approx(t_true, rel=0.05)
    assert res.power_from_soc.value == pytest.approx(bt.power(0.0), rel=0.2)


@pytest.mark.req("ID-REQ-003")
def test_soc_rate_uncertainty_calibration_with_quantised_soc():
    """Random phase of the 1 % SOC quantisation grid, hovers from 60 s to 400 s."""
    bt = BatteryTruth(with_current=False)
    rng = np.random.default_rng(0)
    z = []
    for dur in (60.0, 100.0, 150.0, 400.0):
        clean, _ = cruise_log([], lead_in=dur, battery=bt, noise=False)
        rate_true = -np.polyfit(clean["t"], clean["batt_soc"], 1)[0]
        base, _ = cruise_log([], lead_in=dur, battery=bt, seed=1)
        hov = [s for s in segment_flight(base) if s.kind == "hover"]
        for _ in range(15):
            df = base.copy()
            df["batt_soc"] = np.round((clean["batt_soc"] + rng.uniform(0, 0.01)) * 100) / 100
            est, _ = soc_rate([df], [analyze_hover(df, s) for s in hov])
            z.append((est.value - rate_true) / est.std)
    z = np.array(z)
    assert np.mean(np.abs(z) < 2) >= 0.9
    assert np.sqrt(np.mean(z**2)) < 1.5
