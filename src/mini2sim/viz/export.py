"""Export a log replay to the compact JSON read by the 3D viewer (``viewer/index.html``).

The file holds, on the uniform log time grid (10 Hz):

* ``real``: the logged trajectory (NED position relative to the home point, Euler angles,
  velocity), the pilot's sticks, flight mode and battery;
* ``sims``: one entry per replay (open loop, windowed with re-initialisation every ``H`` s),
  with the simulated position and attitude on the same grid and the window start times;
* ``events``: camera recording intervals (``isVideo`` of the raw DJI log) for syncing a video.

Privacy: geodetic coordinates, serial numbers and the take-off altitude are **not** exported
unless ``include_geo=True`` (only the local NED frame is needed for the viewer).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from mini2sim.validation.replay import ReplayResult

_MODE_CODE = {"C": 0, "N": 1, "S": 2}


def _r(a, nd: int) -> list:
    """Round an array to ``nd`` decimals, NaN -> None, as a JSON-friendly list."""
    a = np.asarray(a, dtype=float)
    out = np.round(a, nd).tolist()
    return [None if (isinstance(x, float) and math.isnan(x)) else x for x in out]


def raw_dji_extras(
    path: str | Path, t_log: np.ndarray | None = None, height_log: np.ndarray | None = None
) -> dict:
    """Camera recording intervals and gimbal pitch from a raw ``dji-log-parser`` JSON.

    Times are on the time axis of the canonical log: the raw frames (0.1 s apart) are aligned
    to the log by the shift that best matches ``osd.height`` with ``height_log`` (the log is
    rebased and trimmed, so its t = 0 is not the first raw frame).  Returns
    ``{"video": [[t0, t1], ...], "gimbal_pitch": [...], "shift_s": s}``; the gimbal series is
    resampled on ``t_log`` when given.
    """
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    frames = d.get("frames", [])
    if not frames:
        return {"video": [], "gimbal_pitch": None}
    # frame period of dji-log-parser output is 0.1 s
    t = np.arange(len(frames)) * 0.1
    rec = np.array([bool((f.get("camera") or {}).get("isVideo")) for f in frames])
    gp = np.array([float((f.get("gimbal") or {}).get("pitch") or 0.0) for f in frames])
    shift = 0.0
    if t_log is not None and height_log is not None:
        h_raw = np.array([float((f.get("osd") or {}).get("height") or 0.0) for f in frames])
        h_log = np.asarray(height_log, dtype=float)
        best = None
        for k in range(0, max(len(frames) - len(h_log), 0) + 1):
            seg = h_raw[k : k + len(h_log)]
            m = min(len(seg), len(h_log))
            if m < 10:
                break
            c = float(np.nanmean((seg[:m] - h_log[:m]) ** 2))
            if best is None or c < best[0]:
                best = (c, k)
        if best is not None:
            shift = best[1] * 0.1
    t = t - shift
    video = []
    i = 0
    while i < len(rec):
        if rec[i]:
            j = i
            while j + 1 < len(rec) and rec[j + 1]:
                j += 1
            video.append([round(float(t[i]), 2), round(float(t[j]), 2)])
            i = j + 1
        else:
            i += 1
    if t_log is not None:
        gp = np.interp(t_log, t, gp)
    return {"video": video, "gimbal_pitch": _r(gp, 1), "shift_s": round(shift, 2)}


def _sim_block(label: str, rep: ReplayResult, t_grid: np.ndarray) -> dict:
    idx = np.searchsorted(t_grid, rep.t - 1e-6)
    idx = np.clip(idx, 0, len(t_grid) - 1)
    n = len(t_grid)
    cols = {}
    for c, nd in (("pos_n", 2), ("pos_e", 2), ("pos_d", 2), ("roll", 4), ("pitch", 4), ("yaw", 4)):
        a = np.full(n, np.nan)
        a[idx] = rep.sim[c].to_numpy(dtype=float)
        cols[c] = _r(a, nd)
    e = rep.error
    err = np.full(n, np.nan)
    err[idx] = e["pos_h"].to_numpy()
    return {
        "label": label,
        "window_s": rep.window_s,
        "window_starts": _r(rep.window_starts, 2),
        **cols,
        "err_h": _r(err, 2),
    }


def export_replay(
    log: pd.DataFrame,
    replays: Mapping[str, ReplayResult],
    path: str | Path,
    title: str = "",
    raw_json: str | Path | None = None,
    params_summary: Mapping | None = None,
    metrics: Mapping | None = None,
    include_geo: bool = False,
    notes: Sequence[str] = (),
) -> Path:
    """Write the viewer JSON for ``log`` and its ``replays`` (label -> result)."""
    t = log["t"].to_numpy(dtype=float)
    log = log.copy()
    for c in (
        "batt_voltage",
        "batt_current",
        "batt_soc",
        "rc_pitch",
        "rc_roll",
        "rc_throttle",
        "rc_yaw",
    ):
        if c not in log:
            log[c] = np.nan
    modes = [_MODE_CODE.get(str(m), -1) for m in log["flight_mode"]]
    power = log["batt_voltage"].to_numpy(dtype=float) * log["batt_current"].to_numpy(dtype=float)
    real = {
        "pos_n": _r(log["pos_n"], 2),
        "pos_e": _r(log["pos_e"], 2),
        "pos_d": _r(log["pos_d"], 2),
        "vel_n": _r(log["vel_n"], 2),
        "vel_e": _r(log["vel_e"], 2),
        "vel_d": _r(log["vel_d"], 2),
        "roll": _r(log["roll"], 4),
        "pitch": _r(log["pitch"], 4),
        "yaw": _r(log["yaw"], 4),
        "rc_pitch": _r(log["rc_pitch"], 2),
        "rc_roll": _r(log["rc_roll"], 2),
        "rc_throttle": _r(log["rc_throttle"], 2),
        "rc_yaw": _r(log["rc_yaw"], 2),
        "mode": modes,
        "soc": _r(log["batt_soc"], 3),
        "voltage": _r(log["batt_voltage"], 2),
        "power": _r(power, 1),
        "flying": [int(bool(x)) for x in log["is_flying"]],
    }
    out = {
        "format": "mini2sim-replay/1",
        "title": title,
        "dt": float(np.median(np.diff(t))),
        "t0": float(t[0]),
        "n": len(t),
        "real": real,
        "sims": [_sim_block(k, r, t) for k, r in replays.items()],
        "params": dict(params_summary or {}),
        "metrics": dict(metrics or {}),
        "notes": list(notes),
        "events": {},
    }
    if raw_json is not None and str(raw_json).endswith(".json"):
        out["events"] = raw_dji_extras(raw_json, t, -log["pos_d"].to_numpy(dtype=float))
    if include_geo and "lat" in log and "lon" in log:
        out["geo"] = {"lat0_deg": float(np.degrees(log["lat"].iloc[0])),
                      "lon0_deg": float(np.degrees(log["lon"].iloc[0]))}  # fmt: skip
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return p
