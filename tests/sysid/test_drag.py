"""Drag + wind identification (ID-REQ-001, -002, -003)."""

import numpy as np
import pytest

from mini2sim.logs.segment import segment_flight
from mini2sim.sysid.drag import extract_legs, fit_drag

from ._gen import DragTruth, cruise_log, standard_legs

M = 0.242


def _fit(df, **kw):
    legs = extract_legs(df, segment_flight(df))
    return fit_drag(legs, M, **kw)


@pytest.mark.req("ID-REQ-001", "ID-REQ-002")
def test_noise_free_recovers_truth_within_5_percent():
    tr = DragTruth()
    df, _ = cruise_log(standard_legs(modes=("N", "S")), wind=(2.0, -1.0), truth=tr, noise=False)
    r = _fit(df)
    assert abs(r.cda_x.value / tr.cda_x - 1) < 0.05
    assert abs(r.k_lin.value / tr.k_lin - 1) < 0.05
    wn, we = r.wind[0]
    assert abs(wn.value - 2.0) < 0.1 and abs(we.value + 1.0) < 0.1
    assert r.n_legs == 12 and r.n_pairs == 6


@pytest.mark.req("ID-REQ-001")
def test_noisy_10hz_quantised_within_2_sigma():
    tr = DragTruth()
    df, _ = cruise_log(standard_legs(modes=("N", "S")), wind=(2.0, -1.0), truth=tr, seed=11)
    r = _fit(df, n_boot=40, rng=np.random.default_rng(1))
    wn, we = r.wind[0]
    for est, truth in ((r.cda_x, tr.cda_x), (r.k_lin, tr.k_lin), (wn, 2.0), (we, -1.0)):
        assert est.contains(truth, 2.0), (est, truth)
        lo, hi = est.boot_ci95
        assert lo <= truth <= hi
    assert r.n_boot >= 30 and r.condition_number < 1e3


@pytest.mark.req("ID-REQ-003")
def test_uncertainty_calibration_over_seeds():
    """~95 % of the parameter errors fall inside 2 sigma; the Jacobian sigma is not optimistic."""
    tr = DragTruth()
    z = []
    for seed in range(24):
        df, _ = cruise_log(
            standard_legs(modes=("N", "S")), wind=(2.0, -1.0), truth=tr, seed=100 + seed
        )
        r = _fit(df)
        wn, we = r.wind[0]
        z.append(
            [
                (r.cda_x.value - tr.cda_x) / r.cda_x.std,
                (r.k_lin.value - tr.k_lin) / r.k_lin.std,
                (wn.value - 2.0) / wn.std,
                (we.value + 1.0) / we.std,
            ]
        )
    z = np.array(z)
    assert np.mean(np.abs(z) < 2.0) >= 0.9  # nominal 0.954
    assert np.all(np.sqrt(np.mean(z**2, axis=0)) < 1.5)  # no under-estimated sigma


@pytest.mark.req("ID-REQ-002")
def test_opposite_headings_make_wind_and_drag_identifiable():
    tr = DragTruth()
    amps = (0.5, 1.0)  # two speed levels, as in the minimal flight-test card
    both, _ = cruise_log(
        standard_legs(amps=amps, headings=(0.0, 180.0)), wind=(3.0, 0.0), truth=tr, seed=3
    )
    single, _ = cruise_log(
        standard_legs(amps=amps, headings=(0.0,), pairs=2), wind=(3.0, 0.0), truth=tr, seed=3
    )
    r2, r1 = _fit(both), _fit(single)
    assert not r2.warnings
    assert any("opposite" in w for w in r1.warnings)
    # single heading: along-track wind and drag are collinear (4 unknowns, 2 distinct speeds)
    assert r1.condition_number > 100 * r2.condition_number
    assert r1.cda_x.std > 20 * r2.cda_x.std
    assert abs(r1.corr[r1.param_names.index("cda_x"), r1.param_names.index("wind_n[0]")]) > 0.95
    # with the opposite-heading pair the wind and CdA are recovered
    assert abs(r2.wind[0][0].value - 3.0) < 2 * r2.wind[0][0].std + 0.05
    assert abs(r2.cda_x.value / tr.cda_x - 1) < 0.1


@pytest.mark.req("ID-REQ-002")
def test_crosswind_from_thrust_direction_and_two_flights_two_winds():
    tr = DragTruth()
    legs = standard_legs(modes=("N", "S"), headings=(30.0, 210.0))
    d1, _ = cruise_log(legs, wind=(0.5, 2.5), truth=tr, seed=5)
    d2, _ = cruise_log(legs, wind=(-1.5, 0.0), truth=tr, seed=6)
    out = []
    for i, df in enumerate((d1, d2)):
        out += extract_legs(df, segment_flight(df), log_index=i)
    from mini2sim.sysid.drag import assign_pairs

    r = fit_drag(assign_pairs(out), M)
    assert set(r.wind) == {0, 1}
    for g, (wn, we) in ((0, (0.5, 2.5)), (1, (-1.5, 0.0))):
        assert abs(r.wind[g][0].value - wn) < 0.15 and abs(r.wind[g][1].value - we) < 0.15
    assert abs(r.cda_x.value / tr.cda_x - 1) < 0.05


@pytest.mark.req("ID-REQ-001")
def test_trim_offset_is_estimated_when_requested():
    tr = DragTruth()
    trim = (0.0, np.deg2rad(0.8))  # (roll, pitch) sensor offset
    legs = standard_legs(modes=("N", "S"), headings=(0.0, 180.0, 90.0, 270.0))
    df, _ = cruise_log(legs, wind=(1.0, 1.0), truth=tr, trim=trim, seed=8)
    r = _fit(df, fit_bias=True)
    fwd = r.trim_fwd_right[0]
    # pitch offset +0.8 deg (nose-up) -> thrust tilt offset -0.8 deg forward
    assert abs(fwd.value + trim[1]) < 3 * max(fwd.std, 1e-3)
    assert abs(r.cda_x.value / tr.cda_x - 1) < 0.1
