"""Align on-board camera footage with a DJI flight log from the image motion alone.

The file name and metadata of an exported clip do not reliably say when it was recorded, so the
clip is located by its content: the horizontal image shift between consecutive frames (phase
correlation of downscaled grey frames) is, to first order, proportional to the camera yaw rate,
``yaw_rate ~ -dx * hfov / width``.  The camera heading of the log (gimbal yaw, falling back to
the aircraft yaw) is differentiated on the same 10 Hz grid and the two rate series are
cross-correlated over every possible lag of every candidate log.  The best normalised
correlation gives the flight and the clip start in log time.

Requires OpenCV (``pip install opencv-python-headless``); imported lazily.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: horizontal field of view of the DJI Mini 2 camera in 16:9 video [deg] (approximate)
MINI2_VIDEO_HFOV_DEG = 71.0


@dataclass
class SyncResult:
    log: str
    offset_s: float  # log time (s from the first raw frame) of the clip's first frame
    correlation: float
    rate_hz: float
    clip_duration_s: float
    scale: float  # fitted deg/s of log yaw rate per deg/s of image rate (should be ~1)


def image_yaw_rate(
    path: str | Path,
    rate_hz: float = 10.0,
    width: int = 320,
    hfov_deg: float = MINI2_VIDEO_HFOV_DEG,
    crop: tuple | None = None,
):
    """Yaw-rate proxy [deg/s] of a video, sampled at ``rate_hz``; returns ``(t, rate, fps, n)``.

    ``crop = (x0, y0, x1, y1)`` in fractions of the frame selects the camera image inside a
    screen recording.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(fps / rate_hz)), 1)
    prev, out, k = None, [], 0
    win = None
    while True:
        ok = cap.grab()
        if not ok:
            break
        if k % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            if crop is not None:
                h, w = fr.shape[:2]
                fr = fr[int(crop[1] * h) : int(crop[3] * h), int(crop[0] * w) : int(crop[2] * w)]
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (width, int(round(width * g.shape[0] / g.shape[1]))))
            g = np.float32(g)
            if win is None:
                win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            if prev is not None:
                (dx, _dy), _resp = cv2.phaseCorrelate(prev, g, win)
                out.append(-dx * hfov_deg / width * (fps / step))
            prev = g
        k += 1
    cap.release()
    r = np.asarray(out, dtype=float)
    t = (np.arange(len(r)) + 1) * step / fps
    return t, r, fps, n


def log_yaw_rate(raw_json: str | Path, rate_hz: float = 10.0):
    """Camera heading rate [deg/s] of a raw ``dji-log-parser`` JSON on the 0.1 s frame grid."""
    with open(raw_json, encoding="utf-8") as fh:
        frames = json.load(fh)["frames"]
    yaw = []
    for f in frames:
        g = (f.get("gimbal") or {}).get("yaw")
        if g is None:
            g = (f.get("osd") or {}).get("yaw") or 0.0
        yaw.append(float(g))
    y = np.unwrap(np.radians(yaw))
    r = np.degrees(np.gradient(y, 0.1))
    if rate_hz != 10.0:
        t = np.arange(len(r)) * 0.1
        tt = np.arange(0, t[-1], 1.0 / rate_hz)
        r = np.interp(tt, t, r)
    return r


def _ncc_all_lags(sig: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of ``sig`` against every placement inside ``ref``."""
    m = len(sig)
    s = (sig - sig.mean()) / (sig.std() + 1e-9)
    c = np.correlate(ref, s, mode="valid") / m
    # local std of ref over each window
    cs = np.cumsum(np.r_[0.0, ref])
    cs2 = np.cumsum(np.r_[0.0, ref**2])
    mu = (cs[m:] - cs[:-m]) / m
    var = (cs2[m:] - cs2[:-m]) / m - mu**2
    return c / (np.sqrt(np.clip(var, 1e-9, None)))


def locate_clip(
    video: str | Path, logs: list[str | Path], rate_hz: float = 10.0, **kw
) -> list[SyncResult]:
    """Best placement of ``video`` in each of ``logs``, sorted by correlation (best first)."""
    t, r, fps, n = image_yaw_rate(video, rate_hz, **kw)
    r = np.clip(r, -150, 150)
    out = []
    for lp in logs:
        ref = log_yaw_rate(lp, rate_hz)
        if len(ref) <= len(r):
            continue
        c = _ncc_all_lags(r, ref)
        k = int(np.argmax(c))
        seg = ref[k : k + len(r)]
        scale = float(np.dot(seg, r) / max(np.dot(r, r), 1e-9))
        # r[j] is the shift between the frames at t[j] - dt and t[j]: centred at t[j] - dt / 2;
        # ref[k] is the central-difference rate at log time k / rate_hz
        dt = 1.0 / rate_hz
        offset = k * dt - (t[0] - dt / 2)
        out.append(SyncResult(str(lp), offset, float(c[k]), rate_hz, n / fps, scale))
    return sorted(out, key=lambda s: -s.correlation)
