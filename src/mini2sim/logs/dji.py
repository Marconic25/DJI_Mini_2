"""Adapter from ``dji-log-parser`` JSON ("frames" output) to the canonical FlightLog.

The JSON structure and units were verified against the ``dji-log-parser`` 0.5.7
source (crate ``dji-log-parser``, CLI ``dji-log-cli``); every mapping with its
source reference and its verification status is tabulated in
``docs/data_pipeline.md``. Anything that could **not** be verified from the
source (stick raw range, sign of ``zSpeed``, Cine/Normal/Sport encoding, ...)
is a field of :class:`DjiMapping` and is documented there as UNVERIFIED, so it
can be corrected without touching the code once a real log is at hand
(:func:`diagnose_conventions` provides data-driven sanity checks).

Conversions performed (``dji-log-parser`` -> canonical, see CONVENTIONS.md)
--------------------------------------------------------------------------
* time: ``osd.flyTime`` [s] (0.1 s resolution), rebased to the first kept frame
* ``osd.latitude/longitude`` [deg] -> rad, exact WGS-84 -> NED about the home
  point (:mod:`mini2sim.logs.geodesy`); ``pos_d = -osd.height``
* ``osd.xSpeed/ySpeed/zSpeed`` [m/s] -> ``vel_n/vel_e/vel_d``
* ``osd.pitch/roll/yaw`` [deg] -> rad, yaw wrapped to (-pi, pi]
* ``rc.aileron/elevator/throttle/rudder`` raw -> ``(raw - centre) / half_range``
  clipped to [-1, 1] (Mode 2: right stick = roll/pitch, left stick = throttle/yaw)
* ``battery.*``: V, A (magnitude), percent -> fraction, deg C -> K
* ``osd.flycState`` -> 'C'/'N'/'S'/'OTHER' via :attr:`DjiMapping.mode_map`
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mini2sim.logs.geodesy import geodetic_to_ned
from mini2sim.logs.preprocess import wrap_pi
from mini2sim.logs.schema import ALL_COLUMNS, validate_flight_log

# Default flight-mode mapping. Names are the serde (variant) names of
# ``dji_log_parser::record::osd::FlightMode``. The *meaning* of each variant for
# the Mini 2 (which one is Cine, Normal, Sport) is UNVERIFIED, see
# docs/data_pipeline.md.
DEFAULT_MODE_MAP: dict[str, str] = {
    "GPSAtti": "N",  # 'P-GPS' in the DJI app; Normal mode (UNVERIFIED for Mini 2)
    "GPSSport": "S",  # 'Sport' in the DJI app (documented in the crate source)
    "Cinematic": "C",  # (UNVERIFIED for Mini 2)
    "GPSGentle": "C",  # (UNVERIFIED for Mini 2)
    # Mini 2 real logs (2026-11-30): Cine mode is reported as 'Tripod'; the steady
    # cruise speed in these segments (6.0 m/s) matches the Cine limit, not Normal/Sport.
    "Tripod": "C",
}
# States that are transient and carry no mode information: the last definite
# C/N/S value is held through them.
DEFAULT_TRANSIENT_MODES: tuple[str, ...] = ("Hover", "GPSBlake")


@dataclass(frozen=True)
class DjiMapping:
    """Configurable conventions of the dji-log-parser -> FlightLog mapping.

    Defaults are the best current knowledge; those marked UNVERIFIED in
    ``docs/data_pipeline.md`` must be confirmed against a real log with
    :func:`diagnose_conventions`.
    """

    #: stick raw value at neutral (UNVERIFIED; DJI RC protocol 364..1024..1684)
    rc_center: float = 1024.0
    #: stick raw half range (UNVERIFIED)
    rc_half_range: float = 660.0
    #: raw values further than this outside [centre +- half_range] raise a warning
    rc_range_tolerance: float = 30.0
    #: ``vel_d = z_speed_to_down * osd.zSpeed`` (+1: zSpeed is positive down, NED
    #: as in the DJI SDK; -1: zSpeed is positive up). UNVERIFIED.
    z_speed_to_down: float = 1.0
    #: 'ne': xSpeed=north, ySpeed=east (DJI SDK NED). 'en': swapped. UNVERIFIED.
    xy_order: str = "ne"
    pitch_sign: float = 1.0  # +1: positive nose-up (aerospace). UNVERIFIED.
    roll_sign: float = 1.0  # +1: positive right-wing-down. UNVERIFIED.
    yaw_sign: float = 1.0  # +1: positive clockwise from north. UNVERIFIED.
    mode_map: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODE_MAP))
    transient_modes: tuple[str, ...] = DEFAULT_TRANSIENT_MODES
    #: 'fly_time' (osd.flyTime), 'date_time' (custom.dateTime) or 'index'
    time_source: str = "fly_time"
    #: nominal frame period used when ``time_source == 'index'`` [s]
    index_dt: float = 0.1
    #: 'home_record' (frame.home lat/lon) or 'first_fix' (first valid OSD fix)
    home_source: str = "home_record"
    #: treat battery temperature / current / voltage exactly 0.0 as "not reported"
    zero_is_missing: bool = True


def _g(d: dict | None, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _column(frames: list[dict], section: str, key: str, default=np.nan) -> np.ndarray:
    out = [_g(f, section, key, default=default) for f in frames]
    return np.array([default if v is None else v for v in out])


def normalise_stick(raw, center: float, half_range: float) -> np.ndarray:
    """Map raw stick values to [-1, 1]: ``clip((raw - center) / half_range)``."""
    return np.clip((np.asarray(raw, dtype=float) - center) / half_range, -1.0, 1.0)


def _map_modes(states: list, mapping: DjiMapping) -> np.ndarray:
    out: list[str | None] = []
    for s in states:
        name = None if s is None else str(s)
        if name in mapping.mode_map:
            out.append(mapping.mode_map[name])
        elif name in mapping.transient_modes:
            out.append(None)  # hold previous
        else:
            out.append("OTHER")
    # hold the last definite value through transient states; leading ones -> OTHER
    last = "OTHER"
    res = []
    for m in out:
        if m is None:
            res.append(last)
        else:
            res.append(m)
            last = m
    return np.array(res, dtype=object)


def _time(frames: list[dict], mapping: DjiMapping) -> np.ndarray:
    if mapping.time_source == "fly_time":
        return _column(frames, "osd", "flyTime").astype(float)
    if mapping.time_source == "index":
        return np.arange(len(frames), dtype=float) * mapping.index_dt
    if mapping.time_source == "date_time":
        ts = pd.to_datetime(_column(frames, "custom", "dateTime", default=None), utc=True)
        return (ts - ts[0]).total_seconds().to_numpy(dtype=float)
    raise ValueError(f"unknown time_source {mapping.time_source!r}")


def frames_to_flight_log(data: dict | list, mapping: DjiMapping | None = None) -> pd.DataFrame:
    """Convert parsed dji-log-parser JSON (dict with ``frames``, or a bare list) to a FlightLog.

    Parameters
    ----------
    data
        ``json.load`` of the ``dji-log`` CLI output (``{"version", "details",
        "frames": [...]}``) or just the list of frames.
    mapping
        Conventions, see :class:`DjiMapping`.

    Returns
    -------
    pandas.DataFrame
        Canonical, schema-validated flight log. Frames whose time stamp does not
        strictly increase (e.g. the many ``flyTime == 0`` frames before motor
        start, or repeated 0.1 s ticks) are dropped; the count is stored in
        ``attrs['dji_dropped_frames']``.
    """
    mapping = mapping or DjiMapping()
    if isinstance(data, dict):
        frames = data.get("frames", [])
        details = data.get("details", {}) or {}
        log_version = data.get("version")
    else:
        frames, details, log_version = data, {}, None
    if len(frames) < 2:
        raise ValueError("DJI log contains fewer than two frames")
    warns: list[str] = []

    # ---- time, strictly increasing ---------------------------------------
    t_raw = _time(frames, mapping)
    keep = np.zeros(len(t_raw), dtype=bool)
    run_max = -np.inf
    for i, ti in enumerate(t_raw):
        if np.isfinite(ti) and ti > run_max:
            keep[i] = True
            run_max = ti
    n_drop = int((~keep).sum())
    if n_drop:
        warns.append(f"dropped {n_drop} frames with non-increasing {mapping.time_source}")
    frames = [f for f, k in zip(frames, keep, strict=True) if k]
    t = t_raw[keep]
    t = t - t[0]
    n = len(frames)
    if n < 2:
        raise ValueError("fewer than two frames with increasing time stamps")

    # ---- position ----------------------------------------------------------
    lat_deg = _column(frames, "osd", "latitude").astype(float)
    lon_deg = _column(frames, "osd", "longitude").astype(float)
    height = _column(frames, "osd", "height").astype(float)
    no_fix = (lat_deg == 0.0) & (lon_deg == 0.0)  # parser default before first fix
    lat = np.deg2rad(np.where(no_fix, np.nan, lat_deg))
    lon = np.deg2rad(np.where(no_fix, np.nan, lon_deg))

    home_lat = home_lon = np.nan
    if mapping.home_source == "home_record":
        for f in frames:
            hl, ho = _g(f, "home", "latitude", default=0.0), _g(f, "home", "longitude", default=0.0)
            if _g(f, "home", "isHomeRecord", default=False) and (hl != 0.0 or ho != 0.0):
                home_lat, home_lon = np.deg2rad(hl), np.deg2rad(ho)
                break
    if not np.isfinite(home_lat):
        ok = np.flatnonzero(~no_fix)
        if len(ok) == 0:
            raise ValueError("no valid GPS fix in the log; cannot define the NED origin")
        warns.append("home point from first valid OSD fix (no home record)")
        home_lat, home_lon = lat[ok[0]], lon[ok[0]]
    home_alt = float(np.nanmedian(_column(frames, "home", "altitude")))

    pos_n, pos_e, _ = geodetic_to_ned(lat, lon, height, home_lat, home_lon, 0.0)
    pos_d = -height

    # ---- velocity, attitude ------------------------------------------------
    xs = _column(frames, "osd", "xSpeed").astype(float)
    ys = _column(frames, "osd", "ySpeed").astype(float)
    vel_n, vel_e = (xs, ys) if mapping.xy_order == "ne" else (ys, xs)
    vel_d = mapping.z_speed_to_down * _column(frames, "osd", "zSpeed").astype(float)
    roll = np.deg2rad(mapping.roll_sign * _column(frames, "osd", "roll").astype(float))
    pitch = np.deg2rad(mapping.pitch_sign * _column(frames, "osd", "pitch").astype(float))
    yaw = wrap_pi(np.deg2rad(mapping.yaw_sign * _column(frames, "osd", "yaw").astype(float)))

    # ---- sticks ------------------------------------------------------------
    def stick(key: str) -> np.ndarray:
        raw = _column(frames, "rc", key, default=0.0).astype(float)
        missing = raw == 0.0  # parser default until the first RC record arrives
        lo = mapping.rc_center - mapping.rc_half_range - mapping.rc_range_tolerance
        hi = mapping.rc_center + mapping.rc_half_range + mapping.rc_range_tolerance
        if np.any((raw < lo) & ~missing) or np.any(raw > hi):
            warns.append(f"rc.{key} raw values outside [{lo:g}, {hi:g}]: check DjiMapping.rc_*")
        out = normalise_stick(raw, mapping.rc_center, mapping.rc_half_range)
        out[missing] = 0.0
        return out

    # ---- battery -----------------------------------------------------------
    def opt(section: str, key: str, scale: float = 1.0, offset: float = 0.0) -> np.ndarray:
        v = _column(frames, section, key).astype(float)
        if mapping.zero_is_missing:
            v = np.where(v == 0.0, np.nan, v)
        return v * scale + offset

    batt_voltage = opt("battery", "voltage")
    batt_current = opt("battery", "current")
    batt_soc = opt("battery", "chargeLevel", scale=0.01)
    batt_temp = opt("battery", "temperature", offset=273.15)

    # ---- status ------------------------------------------------------------
    on_ground = _column(frames, "osd", "isOnGround", default=True).astype(bool)
    motor_on = _column(frames, "osd", "isMotorOn", default=False).astype(bool)
    is_flying = (~on_ground) & motor_on
    modes = _map_modes([_g(f, "osd", "flycState") for f in frames], mapping)
    gps_sats = _column(frames, "osd", "gpsNum").astype(float)

    cols: dict[str, Any] = {
        "t": t,
        "lat": lat,
        "lon": lon,
        "pos_n": pos_n,
        "pos_e": pos_e,
        "pos_d": pos_d,
        "vel_n": vel_n,
        "vel_e": vel_e,
        "vel_d": vel_d,
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "rc_roll": stick("aileron"),
        "rc_pitch": stick("elevator"),
        "rc_throttle": stick("throttle"),
        "rc_yaw": stick("rudder"),
        "batt_voltage": batt_voltage,
        "batt_current": batt_current,
        "batt_soc": batt_soc,
        "batt_temp": batt_temp,
        "flight_mode": modes,
        "is_flying": is_flying,
        "gps_sats": gps_sats,
    }
    df = pd.DataFrame({k: cols[k] for k in ALL_COLUMNS if k in cols})

    drone = str(_g(frames[0], "osd", "droneType", default=""))
    aircraft = "DJI Mini 2" if drone == "Mini2" else (drone or str(details.get("aircraftName", "")))
    df.attrs.update(
        source="dji",
        aircraft=aircraft,
        home_lat=float(home_lat),
        home_lon=float(home_lon),
        home_alt=home_alt,
        sample_rate=float(1.0 / np.median(np.diff(t))),
        dji_log_version=log_version,
        dji_dropped_frames=n_drop,
        dji_warnings=warns,
    )
    for w in warns:
        warnings.warn(w, stacklevel=2)
    return validate_flight_log(df)


def load_dji_json(path: str | Path, mapping: DjiMapping | None = None) -> pd.DataFrame:
    """Load a ``dji-log`` JSON file (frames output) as a canonical FlightLog.

    ``dji-log --api-key $DJI_API_KEY --output out.json DJIFlightRecord_*.txt``
    produces the expected file (see ``scripts/decode_dji_log.sh``).
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return frames_to_flight_log(data, mapping)


def diagnose_conventions(df: pd.DataFrame, min_speed: float = 0.5) -> dict[str, float]:
    """Data-driven checks of the UNVERIFIED conventions in :class:`DjiMapping`.

    Returns correlation coefficients (airborne samples only) that should all be
    close to +1 for a correct mapping; a value near -1 means the corresponding
    sign convention is flipped, a near-0 value that the signal is mis-assigned.

    ``corr_vn_dpos_n`` / ``corr_ve_dpos_e``
        reported velocity vs. finite difference of the (geodetic) position.
    ``corr_vd_dpos_d``
        reported vertical speed vs. finite difference of ``-height``
        (checks the sign of ``zSpeed``).
    ``corr_pitch_forward_acc``
        ``-pitch`` vs. body-forward acceleration (accelerating forward needs
        nose-down, i.e. negative pitch in aerospace convention).
    ``corr_yaw_course``
        cosine of ``yaw - course-over-ground`` averaged over fast samples
        (1 for forward flight, -1 if yaw is offset by 180 deg).
    """
    air = df[df["is_flying"].to_numpy(dtype=bool)] if "is_flying" in df else df
    t = air["t"].to_numpy()

    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
            return float("nan")
        return float(np.corrcoef(a[m], b[m])[0, 1])

    out = {}
    for ax, col, pcol in (
        ("n", "vel_n", "pos_n"),
        ("e", "vel_e", "pos_e"),
        ("d", "vel_d", "pos_d"),
    ):
        out[f"corr_v{ax}_dpos_{ax}"] = corr(
            air[col].to_numpy(), np.gradient(air[pcol].to_numpy(), t)
        )

    vn, ve = air["vel_n"].to_numpy(), air["vel_e"].to_numpy()
    yaw = air["yaw"].to_numpy()
    acc_f = np.cos(yaw) * np.gradient(vn, t) + np.sin(yaw) * np.gradient(ve, t)
    out["corr_pitch_forward_acc"] = corr(-air["pitch"].to_numpy(), acc_f)
    speed = np.hypot(vn, ve)
    fast = speed > min_speed
    if fast.any():
        course = np.arctan2(ve, vn)
        out["corr_yaw_course"] = float(np.mean(np.cos(yaw[fast] - course[fast])))
    else:
        out["corr_yaw_course"] = float("nan")
    return out
