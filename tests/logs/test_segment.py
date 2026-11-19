"""Manoeuvre segmentation tests (LOG-REQ-002).

Logs come from ``synth_log`` (kinematic stick -> first-order response generator,
10 Hz, noise, 0.1 m/s velocity quantisation) and contain every manoeuvre card of
``docs/flight_test_plan.md`` with known boundaries.
"""

import numpy as np
import pytest
from synth_log import Item, plan_flight, simulate

from mini2sim.logs.segment import Segment, SegmentParams, segment_flight

TOL = 0.5  # s, LOG-REQ-002


def _match(truth: list[Segment], found: list[Segment]):
    """One-to-one comparison; returns list of (truth, found) pairs after asserting sizes."""
    assert [s.kind for s in found] == [s.kind for s in truth], (
        f"kinds differ:\n truth={[(s.kind, round(s.t_start, 1)) for s in truth]}"
        f"\n found={[(s.kind, round(s.t_start, 1)) for s in found]}"
    )
    return list(zip(truth, found, strict=True))


@pytest.mark.req("LOG-REQ-002")
@pytest.mark.parametrize("seed,offset", [(0, 0.0), (1, 0.037), (2, 0.083)])
def test_all_plan_manoeuvres_detected_with_boundaries(seed, offset):
    df, truth = plan_flight(seed=seed, noise=True, offset=offset)
    found = segment_flight(df)
    for tr, fo in _match(truth, found):
        assert abs(fo.t_start - tr.t_start) <= TOL, (tr, fo)
        assert abs(fo.t_end - tr.t_end) <= TOL, (tr, fo)
        assert fo.axis == tr.axis


@pytest.mark.req("LOG-REQ-002")
def test_plan_flight_covers_every_card_and_axis():
    df, truth = plan_flight()
    found = segment_flight(df)
    kinds = {s.kind for s in found}
    assert kinds == {"hover", "step", "cruise", "climb", "descent"}
    for axis in ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw"):
        assert any(s.kind == "step" and s.axis == axis for s in found)
        assert any(
            s.kind == "step" and s.axis == axis and s.metadata["amplitude"] > 0 for s in found
        )
        assert any(
            s.kind == "step" and s.axis == axis and s.metadata["amplitude"] < 0 for s in found
        )
    assert {s.metadata["mode"] for s in found} == {"N", "S"}
    assert not any(s.kind == "cruise" and s.axis != "rc_pitch" for s in found)


@pytest.mark.req("LOG-REQ-002")
def test_step_amplitude_sign_and_cruise_metadata():
    df, truth = plan_flight(seed=3)
    found = segment_flight(df)
    for tr, fo in _match(truth, found):
        if tr.kind == "step":
            assert fo.metadata["amplitude"] == pytest.approx(tr.metadata["amplitude"], abs=0.02)
            assert fo.metadata["sign"] == np.sign(tr.metadata["amplitude"])
        if tr.kind == "cruise":
            vh = {"N": 10.0, "S": 16.0}[tr.metadata["mode"]]
            assert fo.metadata["ground_speed"] == pytest.approx(
                tr.metadata["amplitude"] * vh, rel=0.05, abs=0.25
            )
        if tr.kind in ("climb", "descent"):
            v = 4.0 if tr.kind == "climb" else 3.0
            assert fo.metadata["climb_rate"] == pytest.approx(tr.metadata["amplitude"] * v, abs=0.3)


@pytest.mark.req("LOG-REQ-002")
def test_cruise_heading_recovered_for_opposite_legs():
    df, truth = plan_flight(seed=4)
    legs = [s for s in segment_flight(df) if s.kind == "cruise"]
    # legs come in out-and-back pairs: courses differ by ~180 deg
    for a, b in zip(legs[0::2], legs[1::2], strict=True):
        dpsi = np.angle(np.exp(1j * (b.metadata["course"] - a.metadata["course"])))
        assert abs(abs(dpsi) - np.pi) < np.deg2rad(15.0)


@pytest.mark.req("LOG-REQ-002")
def test_noise_free_log_is_segmented_identically():
    df, truth = plan_flight(noise=False)
    for tr, fo in _match(truth, segment_flight(df)):
        assert abs(fo.t_start - tr.t_start) <= 0.15
        assert abs(fo.t_end - tr.t_end) <= 0.15


@pytest.mark.req("LOG-REQ-002")
def test_mixed_axis_input_is_not_reported():
    items = [
        Item("hover", None, 0.0, 15.0),
        Item("step", "rc_pitch", 0.5, 4.0),
    ]
    df, _, _ = simulate(items, noise=False)
    # add a simultaneous roll deflection for the whole step -> two axes active
    df.loc[df["rc_pitch"] != 0, "rc_roll"] = 0.5
    found = segment_flight(df)
    assert [s.kind for s in found] == ["hover"]


@pytest.mark.req("LOG-REQ-002")
def test_long_hold_that_is_not_steady_is_not_a_cruise():
    # a 14 s forward hold during which the stick is ramped 0.2 -> 1.0: speed keeps changing
    items = [Item("hover", None, 0.0, 12.0), Item("rest", None, 0.0, 20.0)]
    df, _, _ = simulate(items, noise=False)
    n0 = int(12.0 / 0.1)
    from synth_log import VH

    ramp = np.zeros(len(df))
    ramp[n0 : n0 + 140] = np.linspace(0.2, 1.0, 140)
    df["rc_pitch"] = ramp
    # speed follows the ramp with the tau_h lag (first-order); build it directly
    v = np.zeros(len(df))
    for i in range(1, len(df)):
        v[i] = v[i - 1] + (ramp[i] * VH["N"] - v[i - 1]) * (0.1 / 0.8)
    df["vel_n"] = v
    found = segment_flight(df)
    assert all(s.kind != "cruise" for s in found)


@pytest.mark.req("LOG-REQ-002")
def test_short_hover_and_ground_samples_not_reported():
    items = [Item("hover", None, 0.0, 8.0)]  # < 10 s
    df, _, _ = simulate(items, noise=False)
    assert segment_flight(df) == []
    items = [Item("hover", None, 0.0, 30.0)]
    df, _, _ = simulate(items, noise=False)
    df["is_flying"] = False
    assert segment_flight(df) == []
    df["is_flying"] = df["t"] > 10.0
    seg = segment_flight(df)
    assert len(seg) == 1 and seg[0].t_start == pytest.approx(10.1, abs=0.15)


@pytest.mark.req("LOG-REQ-002")
def test_thresholds_are_parameters():
    df, truth = plan_flight(noise=False)
    p = SegmentParams(hover_min_duration=40.0)
    found = segment_flight(df, p)
    # the initial 60 s hover survives, the final 30 s one does not
    assert sum(s.kind == "hover" for s in found) == 1
    p2 = SegmentParams(cruise_min_duration=100.0, step_max_duration=20.0)
    assert not any(s.kind == "cruise" for s in segment_flight(df, p2))
