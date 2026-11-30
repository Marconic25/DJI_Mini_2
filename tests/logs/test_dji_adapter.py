"""Tests of the dji-log-parser JSON adapter (LOG-REQ-001 mapping, LOG-REQ-003 schema).

The fixture ``tests/fixtures/dji_frames_synthetic.json`` is SYNTHETIC: it mimics
the structure of the dji-log-parser 0.5.7 ``frames`` output (camelCase serde
names, see docs/data_pipeline.md) with values chosen for hand-computed
expectations. Fixture frames (index -> kept row, 0.1 s apart after dropping
frame 1 (duplicate flyTime) and frame 8 (time going backwards)):

====  =====  ==========================================================
row   frame  content
====  =====  ==========================================================
0     0      on ground, RC raw 0 / battery zero (no record received yet)
1     2      motors on, still on ground
2     3      airborne, GPSAtti
3     4      reference frame: 47.001 N, 8.000 E, 12.3 m, sticks, battery
4     5      GPSBlake (transient), 8.001 E, yaw 190 deg, full sticks
5     6      Cinematic, sticks 33/660 = 0.05 off centre
6     7      unknown numeric mode 99
7     9      GPSAtti again
8     10     AutoLanding on ground
====  =====  ==========================================================
"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mini2sim.logs.dji import (
    DjiMapping,
    diagnose_conventions,
    frames_to_flight_log,
    load_dji_json,
    normalise_stick,
)
from mini2sim.logs.geodesy import WGS84_A, WGS84_E2
from mini2sim.logs.schema import ALL_COLUMNS, REQUIRED_COLUMNS, validate_flight_log

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "dji_frames_synthetic.json"

pytestmark = pytest.mark.filterwarnings("ignore:dropped")


@pytest.fixture(scope="module")
def raw():
    return json.loads(FIXTURE.read_text())


@pytest.fixture(scope="module")
def df():
    return load_dji_json(FIXTURE)


@pytest.mark.req("LOG-REQ-003")
def test_adapter_output_passes_schema(df):
    validate_flight_log(df)
    assert set(REQUIRED_COLUMNS) <= set(df.columns)
    assert set(df.columns) <= set(ALL_COLUMNS)
    assert df["is_flying"].dtype == bool
    for a in ("source", "aircraft", "home_lat", "home_lon", "home_alt", "sample_rate"):
        assert a in df.attrs
    assert df.attrs["source"] == "dji"
    assert df.attrs["aircraft"] == "DJI Mini 2"


@pytest.mark.req("LOG-REQ-003")
def test_accepts_bare_frame_list_and_roundtrips_json(raw):
    a = frames_to_flight_log(raw["frames"])
    b = frames_to_flight_log(raw)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.req("LOG-REQ-001")
def test_time_mapping_drops_duplicates_and_backwards_frames(df):
    # fly_time [s] in the fixture: 0,0,.1,.2,.3,.4,.5,.6,.45(!),.7,.8 -> 9 rows
    assert len(df) == 9
    np.testing.assert_allclose(df["t"], np.arange(9) * 0.1, atol=1e-9)
    assert df.attrs["dji_dropped_frames"] == 2
    assert df.attrs["sample_rate"] == pytest.approx(10.0)


@pytest.mark.req("LOG-REQ-001")
def test_position_ned_matches_hand_computation(df):
    """Row 3 is 0.001 deg north of home at 12.3 m height; row 4 also 0.001 deg east.

    Small-displacement closed form with the WGS-84 radii of curvature at the home
    latitude: n = (M + h) dphi, e = (N + h) cos(phi) dlam.
    """
    phi = np.deg2rad(47.0)
    s2 = np.sin(phi) ** 2
    m_rad = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s2) ** 1.5
    n_rad = WGS84_A / np.sqrt(1 - WGS84_E2 * s2)
    d = np.deg2rad(0.001)
    h = 12.3
    n_exp = (m_rad + h) * d
    e_exp = (n_rad + h) * np.cos(phi) * d
    assert n_exp == pytest.approx(111.17, abs=0.01)  # sanity: ~111 m per 0.001 deg
    assert df["pos_n"][3] == pytest.approx(n_exp, abs=0.01)
    assert df["pos_e"][3] == pytest.approx(0.0, abs=1e-6)
    assert df["pos_e"][4] == pytest.approx(e_exp, abs=0.01)
    # home point and first rows: origin
    assert df["pos_n"][0] == pytest.approx(0.0, abs=1e-9)
    # lat/lon in rad
    assert df["lat"][3] == pytest.approx(np.deg2rad(47.001))
    assert df["lon"][4] == pytest.approx(np.deg2rad(8.001))
    assert df.attrs["home_lat"] == pytest.approx(np.deg2rad(47.0))
    assert df.attrs["home_lon"] == pytest.approx(np.deg2rad(8.0))
    assert df.attrs["home_alt"] == pytest.approx(400.0)


@pytest.mark.req("LOG-REQ-001")
def test_height_to_pos_d_sign(df):
    # NED: down is negative above the home point; osd.height = +12.3 m
    assert df["pos_d"][3] == pytest.approx(-12.3)
    assert df["pos_d"][0] == pytest.approx(0.0)


@pytest.mark.req("LOG-REQ-001")
def test_velocity_mapping_default_convention(df):
    # xSpeed=3.2 -> north, ySpeed=-1.5 -> east, zSpeed=-2.0 -> down (as zSpeed positive down)
    assert df["vel_n"][3] == pytest.approx(3.2)
    assert df["vel_e"][3] == pytest.approx(-1.5)
    assert df["vel_d"][3] == pytest.approx(-2.0)


@pytest.mark.req("LOG-REQ-001")
def test_velocity_convention_is_configurable(raw):
    d = frames_to_flight_log(raw, DjiMapping(z_speed_to_down=-1.0, xy_order="en"))
    assert d["vel_d"][3] == pytest.approx(+2.0)
    assert d["vel_e"][3] == pytest.approx(3.2)
    assert d["vel_n"][3] == pytest.approx(-1.5)


@pytest.mark.req("LOG-REQ-001")
def test_attitude_degrees_to_radians_and_yaw_wrap(df):
    assert df["pitch"][3] == pytest.approx(np.deg2rad(-12.5))
    assert df["roll"][3] == pytest.approx(np.deg2rad(7.5))
    assert df["yaw"][3] == pytest.approx(np.deg2rad(170.0))
    # 190 deg -> -170 deg, always within (-pi, pi]
    assert df["yaw"][4] == pytest.approx(np.deg2rad(-170.0))
    assert np.all(df["yaw"] <= np.pi) and np.all(df["yaw"] > -np.pi)


@pytest.mark.req("LOG-REQ-001")
def test_sticks_normalised_mode2(df):
    # row 3: aileron 1684 -> roll +1, elevator 364 -> pitch -1, throttle 1354 -> +0.5,
    # rudder 859 -> yaw -0.25 (CONVENTIONS: +1 = right / forward / climb / yaw right)
    assert df["rc_roll"][3] == pytest.approx(1.0)
    assert df["rc_pitch"][3] == pytest.approx(-1.0)
    assert df["rc_throttle"][3] == pytest.approx(0.5)
    assert df["rc_yaw"][3] == pytest.approx(-0.25)
    # row 4: aileron 1684, elevator 364, throttle 1024, rudder 1684
    assert (df["rc_roll"][4], df["rc_pitch"][4], df["rc_throttle"][4], df["rc_yaw"][4]) == (
        pytest.approx(1.0),
        pytest.approx(-1.0),
        pytest.approx(0.0),
        pytest.approx(1.0),
    )
    # row 5: +-33/660 off centre
    assert df["rc_roll"][5] == pytest.approx(0.05)
    assert df["rc_yaw"][5] == pytest.approx(-0.05)
    # raw 0 (no RC record yet) is "centred", not -1.55
    assert df["rc_roll"][0] == 0.0 and df["rc_throttle"][0] == 0.0
    for c in ("rc_roll", "rc_pitch", "rc_throttle", "rc_yaw"):
        assert df[c].abs().max() <= 1.0


@pytest.mark.req("LOG-REQ-001")
def test_normalise_stick_clips_and_scales():
    raw = np.array([364, 1024, 1684, 2000, 100])
    np.testing.assert_allclose(normalise_stick(raw, 1024, 660), [-1, 0, 1, 1, -1])
    np.testing.assert_allclose(normalise_stick(np.array([0.5]), 0.0, 1.0), [0.5])


@pytest.mark.req("LOG-REQ-001")
def test_stick_range_warning_for_unexpected_raw_values(raw):
    bad = copy.deepcopy(raw)
    bad["frames"][4]["rc"]["aileron"] = 5000
    with pytest.warns(UserWarning, match="outside"):
        frames_to_flight_log(bad)


@pytest.mark.req("LOG-REQ-001")
def test_battery_mapping_units(df):
    # row 3: chargeLevel 87 %, 7.6 V, 4.5 A, 26.0 degC
    assert df["batt_soc"][3] == pytest.approx(0.87)
    assert df["batt_voltage"][3] == pytest.approx(7.6)
    assert df["batt_current"][3] == pytest.approx(4.5)
    assert df["batt_temp"][3] == pytest.approx(26.0 + 273.15)
    # not-yet-reported battery data (all zero in the parser) -> NaN, not 0 V / 0 K
    assert np.isnan(df["batt_voltage"][0]) and np.isnan(df["batt_temp"][0])
    assert 0.0 <= df["batt_soc"].min() and df["batt_soc"].max() <= 1.0


@pytest.mark.req("LOG-REQ-001")
def test_flight_mode_mapping(df):
    modes = list(df["flight_mode"])
    assert modes[2] == "N"  # GPSAtti
    assert modes[3] == "S"  # GPSSport
    assert modes[4] == "S"  # GPSBlake is transient: previous definite mode is held
    assert modes[5] == "C"  # Cinematic
    assert modes[6] == "OTHER"  # unknown numeric variant (serde untagged Unknown(u8))
    assert modes[7] == "N"
    assert modes[8] == "OTHER"  # AutoLanding
    assert modes[0] == "OTHER"  # EngineStart


@pytest.mark.req("LOG-REQ-020")
def test_tripod_is_cine(raw):
    import copy

    r = copy.deepcopy(raw)
    frames = r["frames"] if isinstance(r, dict) else r
    assert frames[3]["osd"]["flycState"] == "GPSAtti"  # becomes row 2 of the log
    frames[3]["osd"]["flycState"] = "Tripod"
    d = frames_to_flight_log(r, DjiMapping())
    assert d["flight_mode"][2] == "C"


@pytest.mark.req("LOG-REQ-001")
def test_mode_map_is_configurable(raw):
    m = DjiMapping(mode_map={"GPSAtti": "C", "GPSSport": "N"})
    d = frames_to_flight_log(raw, m)
    assert d["flight_mode"][2] == "C" and d["flight_mode"][3] == "N"


@pytest.mark.req("LOG-REQ-001")
def test_is_flying_and_gps(df):
    assert list(df["is_flying"]) == [False, False, True, True, True, True, True, True, False]
    assert df["gps_sats"][3] == 14


@pytest.mark.req("LOG-REQ-001")
def test_no_fix_positions_are_nan_not_gulf_of_guinea(raw):
    bad = copy.deepcopy(raw)
    bad["frames"][4]["osd"]["latitude"] = 0.0
    bad["frames"][4]["osd"]["longitude"] = 0.0
    d = frames_to_flight_log(bad)
    assert np.isnan(d["pos_n"][3]) and np.isnan(d["lat"][3])
    assert np.isfinite(d["pos_n"][4])


@pytest.mark.req("LOG-REQ-001")
def test_home_from_first_fix_when_no_home_record(raw):
    bad = copy.deepcopy(raw)
    for f in bad["frames"]:
        f["home"]["isHomeRecord"] = False
    with pytest.warns(UserWarning, match="home point"):
        d = frames_to_flight_log(bad)
    assert d.attrs["home_lat"] == pytest.approx(np.deg2rad(47.0))


@pytest.mark.req("LOG-REQ-001")
def test_time_source_options(raw):
    d = frames_to_flight_log(raw, DjiMapping(time_source="index", index_dt=0.1))
    assert len(d) == len(raw["frames"])
    np.testing.assert_allclose(np.diff(d["t"]), 0.1)
    with pytest.raises(ValueError):
        frames_to_flight_log(raw, DjiMapping(time_source="nope"))


@pytest.mark.req("LOG-REQ-003")
def test_degenerate_inputs_raise(raw):
    with pytest.raises(ValueError):
        frames_to_flight_log({"frames": raw["frames"][:1]})
    nofix = copy.deepcopy(raw)
    for f in nofix["frames"]:
        f["osd"]["latitude"] = f["osd"]["longitude"] = 0.0
        f["home"]["latitude"] = f["home"]["longitude"] = 0.0
    with pytest.raises(ValueError, match="GPS fix"):
        frames_to_flight_log(nofix)


@pytest.mark.req("LOG-REQ-001")
def test_diagnose_conventions_detects_flipped_signs():
    from synth_log import Item, simulate

    items = [
        Item("step", "rc_yaw", 0.5, 1.5),  # heading change so that east velocity is non-zero
        Item("step", "rc_pitch", 0.8, 6.0),
        Item("rest", None, 0.0, 6.0),
        Item("step", "rc_throttle", 0.8, 6.0),
        Item("rest", None, 0.0, 6.0),
    ]
    log, _, _ = simulate(items, noise=False)
    ok = diagnose_conventions(log)
    assert ok["corr_vn_dpos_n"] > 0.99 and ok["corr_ve_dpos_e"] > 0.99
    assert ok["corr_vd_dpos_d"] > 0.99
    assert ok["corr_pitch_forward_acc"] > 0.9
    assert ok["corr_yaw_course"] > 0.9
    flipped = log.copy()
    flipped["vel_d"] = -flipped["vel_d"]
    flipped["pitch"] = -flipped["pitch"]
    bad = diagnose_conventions(flipped)
    assert bad["corr_vd_dpos_d"] < -0.99
    assert bad["corr_pitch_forward_acc"] < -0.9
