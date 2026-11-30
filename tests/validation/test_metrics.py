"""Metrics, window statistics, endurance helpers (unit tests on hand-made data)."""

import numpy as np
import pandas as pd
import pytest

from mini2sim.validation import metrics
from mini2sim.validation.replay import SIGNALS, ReplayResult
from mini2sim.vehicle.params import load_params


def make_result(err_n, horizon, window, window_s=10.0):
    """ReplayResult whose only non-zero error is a north position error ``err_n``."""
    n = len(err_n)
    ref = pd.DataFrame({c: np.zeros(n) for c in SIGNALS})
    sim = ref.copy()
    sim["pos_n"] = err_n
    t = np.arange(n) * 0.1
    ref.insert(0, "t", t)
    sim.insert(0, "t", t)
    return ReplayResult(
        t=t,
        sim=sim,
        ref=ref,
        horizon=np.asarray(horizon, float),
        window=np.asarray(window),
        window_s=window_s,
        window_starts=np.array([0.0, 10.0]),
        meta={"n_windows": int(max(window)) + 1},
    )


def test_error_stats_known_values():
    x = np.array([3.0, -4.0, 0.0, np.nan])
    st = metrics.error_stats(x)
    assert st["rmse"] == pytest.approx(np.sqrt(25 / 3))
    assert st["max"] == 4.0 and st["n"] == 3 and st["mean"] == pytest.approx(-1 / 3)
    assert metrics.error_stats([])["n"] == 0


def test_window_peaks_and_statistic():
    # two windows of 3 samples: peaks 2 and 5
    r = make_result([0.0, 1.0, 2.0, 0.0, -5.0, 1.0], [0, 1, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1])
    assert metrics.window_peaks(r).tolist() == [2.0, 5.0]
    assert metrics.window_peak_statistic(r, q=100.0) == 5.0
    assert metrics.window_peak_statistic(r, q=50.0) == pytest.approx(3.5)
    # restricted horizon: samples with horizon <= 1 only
    assert metrics.window_peaks(r, upto=1.0).tolist() == [1.0, 5.0]


def test_error_vs_horizon_bins_and_table():
    r = make_result([0.0, 1.0, 2.0, 0.0, 3.0, 4.0], [0, 1, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1])
    ev = metrics.error_vs_horizon(r, ("pos_h",), bin_s=1.0)
    assert list(ev["n"]) == [2, 2, 2]
    assert ev["pos_h_rmse"].tolist() == pytest.approx([0.0, np.sqrt(5.0), np.sqrt(10.0)])
    tab = metrics.horizon_table({10.0: r, None: r})
    assert list(tab.index) == ["10 s", "full (open loop)"]
    assert tab.loc["10 s", "peak_max"] == 4.0


def test_summarize_units():
    n = 4
    r = make_result(np.zeros(n), np.arange(n), np.zeros(n, int))
    r.sim["roll"] = np.radians(2.0)
    r.sim["batt_soc"] = 0.03
    s = metrics.summarize(r)
    assert s.loc["roll", "rmse"] == pytest.approx(2.0)
    assert s.loc["batt_soc", "rmse"] == pytest.approx(3.0) and s.loc["batt_soc", "unit"] == "%"


def test_hover_power_and_endurance_of_nominal_vehicle():
    p = load_params()
    pw = metrics.hover_power(p)
    assert 30.0 < pw < 42.0  # docs/vehicle_model.md: 35 W
    e = metrics.predict_hover_endurance(p, 1.0, 0.2)
    # 17.3 Wh * 0.8 / ~35 W -> about 24 min (less: internal resistance loss)
    assert 20 * 60 < e["endurance_s"] < 28 * 60
    assert e["soc_rate"] == pytest.approx(0.8 / e["endurance_s"])
    # hovering over the ground in a 4 m/s wind flies at 4 m/s airspeed: translational lift of the
    # shared rotor power model lowers the power (by less than 12 %, and never raises it)
    pw_wind = metrics.hover_power(p, wind=(4.0, 0.0))
    assert 0.88 * pw < pw_wind < pw


def test_measured_hover_endurance_recovers_slope():
    t = np.arange(0, 120, 0.1)
    soc = np.round(0.9 - 0.0004 * t, 2)  # 1 % quantised, slope 0.0004 / s
    log = pd.DataFrame({"t": t, "batt_soc": soc, "is_flying": True})
    m = metrics.measured_hover_endurance(log, 1.0, 0.2)
    assert m["soc_rate"] == pytest.approx(0.0004, rel=0.03)
    assert m["endurance_s"] == pytest.approx(0.8 / 0.0004, rel=0.03)
