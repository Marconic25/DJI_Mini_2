"""Pre-processing of canonical flight logs.

Pipeline (each step is also usable on its own)::

    clean_time -> resample (uniform grid) -> trim_airborne -> lowpass (optional)

Interpolation rules
-------------------
* vectors (positions, velocities, sticks, battery, ...): linear, NaN-aware
  (NaN samples are ignored; the grid is NaN outside the span of valid samples);
* attitude (``roll``, ``pitch``, ``yaw``): converted to quaternions
  (aerospace 3-2-1, ``R = Rz(yaw) Ry(pitch) Rx(roll)``), interpolated with
  SLERP and converted back, so the yaw wrap at +-pi is handled exactly;
* categorical / boolean (``flight_mode``, ``is_flying``, ``gps_sats``):
  zero-order hold (last sample at or before the grid time).

Zero-phase low-pass filtering uses a Butterworth filter applied forward and
backward (``scipy.signal.sosfiltfilt``); yaw is unwrapped before filtering and
re-wrapped afterwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from mini2sim.logs.schema import validate_flight_log

_ATTITUDE = ("roll", "pitch", "yaw")
_HOLD = ("flight_mode", "is_flying", "gps_sats")
_STICKS = ("rc_roll", "rc_pitch", "rc_throttle", "rc_yaw")
#: columns low-passed by default (kinematics and battery; never sticks or flags)
DEFAULT_FILTER_COLUMNS = (
    "pos_n",
    "pos_e",
    "pos_d",
    "vel_n",
    "vel_e",
    "vel_d",
    "roll",
    "pitch",
    "yaw",
    "batt_voltage",
    "batt_current",
)


def unwrap_yaw(yaw) -> np.ndarray:
    """Remove +-pi jumps from a yaw series [rad] (continuous output)."""
    return np.unwrap(np.asarray(yaw, dtype=float))


def wrap_pi(x):
    """Wrap angle(s) in rad to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(x, dtype=float), 2.0 * np.pi)


def clean_time(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with non-finite, duplicate or non-increasing time stamps.

    A row is kept iff its ``t`` is strictly greater than the running maximum of
    the previously kept rows (so a backwards time jump discards the rows until
    time catches up; the *first* of a group of duplicates survives).
    """
    t = df["t"].to_numpy(dtype=float)
    keep = np.zeros(len(t), dtype=bool)
    run = -np.inf
    for i, ti in enumerate(t):
        if np.isfinite(ti) and ti > run:
            keep[i] = True
            run = ti
    out = df.loc[keep].reset_index(drop=True)
    out.attrs = dict(df.attrs)
    return out


def _euler_to_rotation(roll, pitch, yaw) -> Rotation:
    # scipy 'ZYX' (intrinsic) takes angles [yaw, pitch, roll] and gives R = Rz Ry Rx
    return Rotation.from_euler("ZYX", np.column_stack([yaw, pitch, roll]))


def resample(df: pd.DataFrame, rate_hz: float = 10.0) -> pd.DataFrame:
    """Resample to a uniform grid ``t = t0 + k / rate_hz`` (see module docstring).

    The grid spans ``[t[0], t[-1]]``. The input is cleaned with
    :func:`clean_time` first. ``attrs['sample_rate']`` is set to ``rate_hz``.
    """
    df = clean_time(df)
    t = df["t"].to_numpy(dtype=float)
    n = int(np.floor((t[-1] - t[0]) * rate_hz + 1e-9)) + 1
    tg = t[0] + np.arange(n) / rate_hz
    out: dict[str, np.ndarray] = {"t": tg}

    # attitude: SLERP over the samples where all three angles are finite
    att = df[list(_ATTITUDE)].to_numpy(dtype=float)
    ok = np.all(np.isfinite(att), axis=1)
    if ok.sum() >= 2:
        rot = _euler_to_rotation(att[ok, 0], att[ok, 1], att[ok, 2])
        tk = t[ok]
        inside = (tg >= tk[0]) & (tg <= tk[-1])
        eul = np.full((n, 3), np.nan)
        if inside.any():
            r = Slerp(tk, rot)(tg[inside])
            yaw_, pitch_, roll_ = r.as_euler("ZYX").T
            eul[inside] = np.column_stack([roll_, pitch_, yaw_])
        for i, name in enumerate(_ATTITUDE):
            out[name] = eul[:, i]
    else:
        for name in _ATTITUDE:
            out[name] = np.full(n, np.nan)

    for name in df.columns:
        if name == "t" or name in _ATTITUDE:
            continue
        s = df[name]
        if name in _HOLD:
            idx = np.searchsorted(t, tg, side="right") - 1
            idx = np.clip(idx, 0, len(t) - 1)
            out[name] = s.to_numpy()[idx]
        else:
            v = s.to_numpy(dtype=float)
            m = np.isfinite(v)
            if m.sum() == 0:
                out[name] = np.full(n, np.nan)
            else:
                out[name] = np.interp(tg, t[m], v[m], left=np.nan, right=np.nan)
    res = pd.DataFrame({k: out[k] for k in df.columns})
    if "is_flying" in res:
        res["is_flying"] = res["is_flying"].astype(bool)
    if "flight_mode" in res:
        res["flight_mode"] = res["flight_mode"].astype(object)
    res.attrs = dict(df.attrs)
    res.attrs["sample_rate"] = float(rate_hz)
    return res


def trim_airborne(df: pd.DataFrame, margin: float = 0.0, rebase_time: bool = True) -> pd.DataFrame:
    """Keep the airborne portion: first to last sample with ``is_flying`` plus ``margin`` s.

    Parameters
    ----------
    margin
        extra time kept before take-off and after landing [s].
    rebase_time
        shift ``t`` so that the trimmed log starts at 0.

    Raises
    ------
    ValueError
        if the log is never airborne.
    """
    fl = df["is_flying"].to_numpy(dtype=bool)
    if not fl.any():
        raise ValueError("log is never airborne (is_flying is False everywhere)")
    t = df["t"].to_numpy(dtype=float)
    idx = np.flatnonzero(fl)
    t0, t1 = t[idx[0]] - margin, t[idx[-1]] + margin
    out = df.loc[(t >= t0) & (t <= t1)].reset_index(drop=True)
    if rebase_time:
        out["t"] = out["t"] - out["t"].iloc[0]
    out.attrs = dict(df.attrs)
    return out


def lowpass(
    df: pd.DataFrame,
    cutoff_hz: float,
    columns: tuple[str, ...] = DEFAULT_FILTER_COLUMNS,
    order: int = 4,
) -> pd.DataFrame:
    """Zero-phase Butterworth low-pass of ``columns`` (requires a uniform grid).

    Effective order is ``2 * order`` (forward-backward). Yaw is unwrapped before
    filtering and wrapped back to (-pi, pi]. Columns that are entirely NaN are
    skipped; partially-NaN columns raise ``ValueError`` (interpolate first).
    """
    t = df["t"].to_numpy(dtype=float)
    dt = np.diff(t)
    fs = 1.0 / float(np.median(dt))
    if np.ptp(dt) > 1e-6:
        raise ValueError("lowpass requires a uniform time grid; call resample() first")
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError(f"cutoff must be in (0, {fs / 2}) Hz")
    sos = butter(order, cutoff_hz, btype="low", fs=fs, output="sos")
    out = df.copy()
    out.attrs = dict(df.attrs)
    for name in columns:
        if name not in df.columns:
            continue
        v = df[name].to_numpy(dtype=float)
        if not np.isfinite(v).any():
            continue
        if not np.isfinite(v).all():
            raise ValueError(f"column {name!r} contains NaN; interpolate before filtering")
        if name == "yaw":
            out[name] = wrap_pi(sosfiltfilt(sos, unwrap_yaw(v)))
        else:
            out[name] = sosfiltfilt(sos, v)
    return out


def preprocess(
    df: pd.DataFrame,
    rate_hz: float = 10.0,
    trim: bool = True,
    margin: float = 0.0,
    cutoff_hz: float | None = None,
) -> pd.DataFrame:
    """Standard pipeline: clean -> resample -> (trim) -> (low-pass); validates the result."""
    out = resample(df, rate_hz)
    if trim:
        out = trim_airborne(out, margin=margin)
    if cutoff_hz is not None:
        # fill NaNs at the edges/gaps so the filter can run
        num = [c for c in DEFAULT_FILTER_COLUMNS if c in out.columns and c != "yaw"]
        out[num] = out[num].interpolate(limit_direction="both")
        out = lowpass(out, cutoff_hz)
    return validate_flight_log(out)
