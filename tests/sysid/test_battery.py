"""Battery and power-curve identification (ID-REQ-001, -003)."""

import numpy as np
import pytest

from mini2sim.logs.segment import segment_flight
from mini2sim.sysid.battery import (
    fit_capacity,
    fit_power_curve,
    fit_voltage_model,
    identify_battery,
    power_points,
)

from ._gen import BatteryTruth, cruise_log, standard_legs


def _flight(bt, seed=1, noise=True, wind=(1.0, 0.5), pairs=2):
    df, _ = cruise_log(
        standard_legs(modes=("N", "S"), pairs=pairs), wind=wind, battery=bt, seed=seed, noise=noise
    )
    return df, segment_flight(df)


@pytest.mark.req("ID-REQ-001")
def test_voltage_model_noise_free():
    bt = BatteryTruth()
    df, segs = _flight(bt, noise=False)
    m = fit_voltage_model([df])
    assert m.r_int.value == pytest.approx(bt.r_int, rel=0.02)
    for soc in (0.7, 0.8, 0.95):
        assert float(m.ocv(soc)) == pytest.approx(float(bt.ocv_at(soc)), rel=0.005)
    assert fit_capacity([df]).value == pytest.approx(bt.capacity_ah, rel=0.02)


@pytest.mark.req("ID-REQ-001")
def test_voltage_capacity_and_power_curve_noisy_within_2_sigma():
    bt = BatteryTruth()
    df, segs = _flight(bt, seed=3)
    res = identify_battery([df], [segs], wind_by_log={0: (1.0, 0.5)})
    assert res.has_current
    assert res.voltage.r_int.contains(bt.r_int, 2.0)
    assert res.capacity_ah.contains(bt.capacity_ah, 2.0)
    pc = res.power_curve
    for v in (0.0, 3.0, 6.0, 10.0, 14.0):
        mean, sd = pc.predict(v)
        assert abs(mean[0] - bt.power(v)) < 2 * sd[0]
    assert pc.predict(10.0)[0][0] == pytest.approx(bt.power(10.0), rel=0.05)
    # OCV uncertainty is reported and finite
    assert np.all(res.voltage.ocv_std([0.7, 0.9]) > 0)


@pytest.mark.req("ID-REQ-001")
def test_power_points_use_air_speed():
    bt = BatteryTruth()
    df, segs = _flight(bt, noise=False, wind=(1.5, 0.0), pairs=1)
    pts = power_points([df], [segs], wind_by_log={0: (1.5, 0.0)})
    cruise = [p for p in pts if p.kind == "cruise"]
    assert len(cruise) == 12
    for p in cruise:
        assert p.power == pytest.approx(bt.power(p.v_air), rel=0.03)
    # ground-speed abscissa would be wrong for the downwind / upwind legs
    pts_g = power_points([df], [segs])
    err = max(abs(p.power - bt.power(p.v_air)) for p in pts_g if p.kind == "cruise")
    assert err > 1.0
    assert fit_power_curve(pts) is not None


@pytest.mark.req("ID-REQ-001")
def test_without_current_power_from_soc_is_flagged_low_accuracy():
    bt = BatteryTruth(with_current=False)
    df, segs = _flight(bt, seed=4)
    res = identify_battery([df], [segs], capacity_ah=2.25)
    assert not res.has_current
    assert res.voltage.r_int is None and res.capacity_ah is None
    assert any("no battery current" in w for w in res.warnings)
    pc = res.power_curve
    assert pc.method == "soc-regression"
    for v in (0.0, 5.0, 10.0):
        mean, sd = pc.predict(v)
        assert abs(mean[0] - bt.power(v)) < 2 * sd[0]
        assert sd[0] / bt.power(v) > 0.05  # honest: at least the 10 % rated-capacity uncertainty


@pytest.mark.req("ID-REQ-003")
def test_battery_uncertainty_calibration_over_seeds():
    bt = BatteryTruth()
    z = []
    for seed in range(12):
        df, segs = _flight(bt, seed=50 + seed, pairs=1)
        res = identify_battery([df], [segs], wind_by_log={0: (1.0, 0.5)})
        z.append((res.voltage.r_int.value - bt.r_int) / res.voltage.r_int.std)
        z.append((res.capacity_ah.value - bt.capacity_ah) / res.capacity_ah.std)
        for v in (2.0, 8.0, 14.0):
            m, s = res.power_curve.predict(v)
            z.append((m[0] - bt.power(v)) / s[0])
    z = np.array(z)
    assert np.mean(np.abs(z) < 2) >= 0.9
    assert np.sqrt(np.mean(z**2)) < 1.5
