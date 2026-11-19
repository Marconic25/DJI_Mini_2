"""Pre-processing tests (LOG-REQ-011)."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from mini2sim.logs.preprocess import (
    clean_time,
    lowpass,
    preprocess,
    resample,
    trim_airborne,
    unwrap_yaw,
    wrap_pi,
)
from mini2sim.logs.schema import empty_flight_log, validate_flight_log


def _log(t, **cols):
    df = empty_flight_log(len(t))
    df["t"] = t
    for c in df.columns:
        if c not in ("t", "flight_mode", "is_flying"):
            df[c] = 0.0
    df["is_flying"] = True
    df["flight_mode"] = "N"
    for k, v in cols.items():
        df[k] = v
    df.attrs.update(source="synthetic", aircraft="test", sample_rate=10.0)
    return df


@pytest.mark.req("LOG-REQ-011")
def test_clean_time_drops_duplicates_and_backwards_steps():
    t = [0.0, 0.1, 0.1, 0.2, 0.15, 0.3, np.nan, 0.4]
    df = _log(t, pos_n=np.arange(8.0))
    out = clean_time(df)
    np.testing.assert_allclose(out["t"], [0.0, 0.1, 0.2, 0.3, 0.4])
    # first of the duplicates survives
    np.testing.assert_allclose(out["pos_n"], [0, 1, 3, 5, 7])
    assert np.all(np.diff(out["t"]) > 0)


@pytest.mark.req("LOG-REQ-011")
def test_resample_linear_hold_and_grid():
    t = np.array([0.0, 0.13, 0.31, 0.58, 1.0])
    df = _log(t, pos_n=2.0 * t + 1.0, vel_e=-3.0 * t)
    df["flight_mode"] = ["N", "N", "S", "S", "C"]
    out = resample(df, 10.0)
    np.testing.assert_allclose(out["t"], np.arange(11) * 0.1, atol=1e-12)
    np.testing.assert_allclose(out["pos_n"], 2.0 * out["t"] + 1.0, atol=1e-12)  # linear exact
    np.testing.assert_allclose(out["vel_e"], -3.0 * out["t"], atol=1e-12)
    # zero-order hold of the mode: value at the last sample at or before the grid time
    assert list(out["flight_mode"]) == ["N", "N", "N", "N", "S", "S", "S", "S", "S", "S", "C"]
    assert out.attrs["sample_rate"] == 10.0
    assert out["is_flying"].dtype == bool
    validate_flight_log(out)


@pytest.mark.req("LOG-REQ-011")
def test_resample_slerp_attitude_across_yaw_wrap():
    """Yaw 170 deg -> -170 deg is a 20 deg rotation through 180, not -340 deg."""
    t = np.array([0.0, 1.0])
    df = _log(t, yaw=np.deg2rad([170.0, -170.0]), roll=[0.1, 0.1], pitch=[0.05, 0.05])
    out = resample(df, 10.0)
    mid = out.iloc[5]  # t = 0.5
    assert abs(abs(mid["yaw"]) - np.pi) < 1e-9  # 180 deg
    assert mid["roll"] == pytest.approx(0.1, abs=1e-3)
    assert mid["pitch"] == pytest.approx(0.05, abs=1e-3)
    assert np.all(np.abs(out["yaw"]) <= np.pi + 1e-12)
    # uniform angular rate: successive differences (wrapped) are constant 2 deg
    dy = wrap_pi(np.diff(out["yaw"]))
    np.testing.assert_allclose(dy, np.deg2rad(2.0), atol=1e-9)


@pytest.mark.req("LOG-REQ-011")
def test_resample_slerp_matches_rotation_algebra():
    """SLERP mid-attitude equals the rotation by half the relative rotation."""
    e0 = np.array([0.2, -0.1, 0.5])  # roll, pitch, yaw
    e1 = np.array([-0.3, 0.2, 1.4])
    df = _log(
        [0.0, 1.0],
        roll=[e0[0], e1[0]],
        pitch=[e0[1], e1[1]],
        yaw=[e0[2], e1[2]],
    )
    out = resample(df, 2.0)
    r0 = Rotation.from_euler("ZYX", [e0[2], e0[1], e0[0]])
    r1 = Rotation.from_euler("ZYX", [e1[2], e1[1], e1[0]])
    rel = (r0.inv() * r1).as_rotvec()
    rm = r0 * Rotation.from_rotvec(0.5 * rel)
    yaw, pitch, roll = rm.as_euler("ZYX")
    assert out["roll"][1] == pytest.approx(roll, abs=1e-12)
    assert out["pitch"][1] == pytest.approx(pitch, abs=1e-12)
    assert out["yaw"][1] == pytest.approx(yaw, abs=1e-12)
    # the rotation matrix is the convention of CONVENTIONS.md: R = Rz(psi) Ry(theta) Rx(phi)
    psi, th, ph = e0[2], e0[1], e0[0]
    rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    rx = np.array([[1, 0, 0], [0, np.cos(ph), -np.sin(ph)], [0, np.sin(ph), np.cos(ph)]])
    np.testing.assert_allclose(r0.as_matrix(), rz @ ry @ rx, atol=1e-14)


@pytest.mark.req("LOG-REQ-011")
def test_trim_airborne_and_rebase():
    t = np.arange(20) * 0.1
    df = _log(t, pos_n=t.copy())
    df["is_flying"] = (np.arange(20) >= 5) & (np.arange(20) <= 12)
    out = trim_airborne(df)
    assert out["t"].iloc[0] == 0.0
    assert len(out) == 8  # samples 5..12
    np.testing.assert_allclose(out["pos_n"].iloc[[0, -1]], [0.5, 1.2])
    out2 = trim_airborne(df, margin=0.2, rebase_time=False)
    assert out2["t"].iloc[0] == pytest.approx(0.3) and out2["t"].iloc[-1] == pytest.approx(1.4)
    df["is_flying"] = False
    with pytest.raises(ValueError):
        trim_airborne(df)


@pytest.mark.req("LOG-REQ-011")
def test_lowpass_zero_phase_and_attenuation():
    t = np.arange(0, 60, 0.1)
    slow = np.sin(2 * np.pi * 0.1 * t)  # 0.1 Hz kept
    fast = 0.5 * np.sin(2 * np.pi * 4.0 * t)  # 4 Hz removed
    df = _log(t, vel_n=slow + fast)
    out = lowpass(df, cutoff_hz=1.0)
    mid = slice(100, -100)  # ignore edge transients
    err = out["vel_n"].to_numpy()[mid] - slow[mid]
    assert np.max(np.abs(err)) < 0.02
    # zero phase: cross-correlation peak of filtered vs slow at lag 0
    lags = np.arange(-5, 6)
    cc = [np.dot(np.roll(out["vel_n"].to_numpy(), k)[mid], slow[mid]) for k in lags]
    assert lags[int(np.argmax(cc))] == 0
    with pytest.raises(ValueError):
        lowpass(df, cutoff_hz=6.0)  # above Nyquist (5 Hz)


@pytest.mark.req("LOG-REQ-011")
def test_lowpass_handles_yaw_wrap():
    t = np.arange(0, 20, 0.1)
    yaw = wrap_pi(0.3 * t)  # crosses +-pi several times
    df = _log(t, yaw=yaw)
    out = lowpass(df, cutoff_hz=1.0)
    err = wrap_pi(out["yaw"].to_numpy() - yaw)
    assert np.max(np.abs(err[20:-20])) < 1e-2
    np.testing.assert_allclose(unwrap_yaw(yaw), 0.3 * t, atol=1e-9)


@pytest.mark.req("LOG-REQ-011")
def test_preprocess_pipeline_end_to_end():
    t = np.sort(np.r_[np.arange(0, 10, 0.1), 3.05])  # irregular extra sample, 100 + 1 rows
    t = np.r_[t, 5.0]  # a backwards step at the end
    df = _log(t, pos_n=np.sin(t))
    df["is_flying"] = (t > 1.0) & (t < 9.0)
    out = preprocess(df, rate_hz=10.0, trim=True, cutoff_hz=2.0)
    validate_flight_log(out)
    assert out["t"].iloc[0] == 0.0
    assert out["t"].iloc[-1] == pytest.approx(7.9, abs=0.11)
    np.testing.assert_allclose(np.diff(out["t"]), 0.1, atol=1e-9)
    assert isinstance(out, pd.DataFrame) and out.attrs["sample_rate"] == 10.0
