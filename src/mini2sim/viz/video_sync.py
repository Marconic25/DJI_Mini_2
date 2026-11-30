"""Align on-board camera footage with a DJI flight log from the image motion alone.

The file name and metadata of an exported clip are not always reliable, so the clip is located
by its content.  Dense optical flow (Farneback) between downscaled frames 0.1 s apart gives two
cues that the log also records:

* ``yaw``: mean horizontal flow of the band just below the horizon (distant scene, so
  translation hardly moves it), ``yaw_rate ~ -dx * hfov / width``; compared with the derivative
  of the gimbal yaw;
* ``climb``: mean vertical flow of the lower part of the frame (near ground), which a level
  camera sees moving down when the aircraft climbs; compared with the climb rate from
  ``osd.height``.

Each cue is cross-correlated (normalised) with its log signal over every lag of every candidate
log; a cue counts only where the log signal varies in that window.  The score is the mean of the
usable cue correlations; the best score gives the flight and the clip start in log time
(seconds from the first raw frame).  On the 30 November footage (a climb with almost no yaw)
the climb cue found the 12:46 flight at 183.4 s, the time also given by the clip's file name.

Requires OpenCV (``pip install opencv-python-headless``); imported lazily.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

#: horizontal field of view of the DJI Mini 2 camera in 16:9 video [deg] (approximate)
MINI2_VIDEO_HFOV_DEG = 71.0
CUES = ("yaw", "climb")
#: minimum standard deviation of the log signal in a window for a cue to count there
MIN_LOG_STD = {"yaw": 2.0, "climb": 0.2}


@dataclass
class SyncResult:
    log: str
    offset_s: float  # log time (s from the first raw frame) of the clip's first frame
    score: float  # mean normalised correlation of the usable cues
    cues: dict[str, float] = field(default_factory=dict)  # correlation per cue at the optimum
    clip_duration_s: float = 0.0


def image_motion(
    path: str | Path,
    rate_hz: float = 10.0,
    width: int = 320,
    hfov_deg: float = MINI2_VIDEO_HFOV_DEG,
    crop: tuple | None = None,
) -> dict:
    """Image-motion cues of a video sampled at ``rate_hz``.

    Returns ``{"t", "yaw" [deg/s], "climb" [px per sample, + = scene moving down], "fps", "n"}``;
    ``t[j]`` is the time of the later frame of pair ``j``.  ``crop = (x0, y0, x1, y1)`` in
    fractions of the frame selects the camera image inside a screen recording.  The horizon is
    assumed near mid-frame (gimbal level).
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(fps / rate_hz)), 1)
    prev, yaw, climb, k = None, [], [], 0
    while cap.grab():
        if k % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            if crop is not None:
                h, w = fr.shape[:2]
                fr = fr[int(crop[1] * h) : int(crop[3] * h), int(crop[0] * w) : int(crop[2] * w)]
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            hh = int(round(width * g.shape[0] / g.shape[1]))
            g = cv2.resize(g, (width, hh))
            if prev is not None:
                fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                far = fl[int(0.40 * hh) : int(0.55 * hh)]
                near = fl[int(0.55 * hh) :]
                yaw.append(-float(far[..., 0].mean()) * hfov_deg / width * (fps / step))
                climb.append(float(near[..., 1].mean()))
            prev = g
        k += 1
    cap.release()
    t = (np.arange(len(yaw)) + 1) * step / fps
    return {"t": t, "yaw": np.asarray(yaw), "climb": np.asarray(climb), "fps": fps, "n": n}


def log_motion(raw_json: str | Path) -> dict:
    """Camera yaw rate [deg/s] and climb rate [m/s] of a raw ``dji-log-parser`` JSON (0.1 s)."""
    with open(raw_json, encoding="utf-8") as fh:
        frames = json.load(fh)["frames"]
    yaw, h = [], []
    for f in frames:
        g = (f.get("gimbal") or {}).get("yaw")
        if g is None:
            g = (f.get("osd") or {}).get("yaw") or 0.0
        yaw.append(float(g))
        h.append(float((f.get("osd") or {}).get("height") or 0.0))
    yr = np.degrees(np.gradient(np.unwrap(np.radians(yaw)), 0.1))
    vz = uniform_filter1d(np.gradient(np.asarray(h), 0.1), 5)
    return {"yaw": yr, "climb": vz}


def _ncc_all_lags(sig: np.ndarray, ref: np.ndarray, min_std: float = 0.0) -> np.ndarray:
    """Normalised cross-correlation of ``sig`` with every window of ``ref``; NaN where the
    window of ``ref`` is flat (standard deviation below ``min_std``)."""
    m = len(sig)
    s = (sig - sig.mean()) / (sig.std() + 1e-12)
    c = np.correlate(ref, s, mode="valid") / m
    cs = np.cumsum(np.r_[0.0, ref])
    cs2 = np.cumsum(np.r_[0.0, ref**2])
    mu = (cs[m:] - cs[:-m]) / m
    sd = np.sqrt(np.clip((cs2[m:] - cs2[:-m]) / m - mu**2, 0.0, None))
    out = c / np.maximum(sd, 1e-12)
    out[sd < max(min_std, 1e-9)] = np.nan
    return out


def score_lags(im: dict, lm: dict, cues: tuple[str, ...] = CUES) -> tuple[np.ndarray, dict]:
    """Combined score per lag (``-inf`` where no cue is usable) and the per-cue correlations."""
    cc = {}
    for c in cues:
        sig = np.clip(im[c], -150, 150) if c == "yaw" else np.asarray(im[c], dtype=float)
        if len(lm[c]) <= len(sig) or np.std(sig) < 1e-6:
            continue
        cc[c] = _ncc_all_lags(sig, lm[c], MIN_LOG_STD[c])
    if not cc:
        return np.array([]), cc
    stack = np.vstack(list(cc.values()))
    usable = ~np.all(np.isnan(stack), axis=0)
    score = np.full(stack.shape[1], -np.inf)
    score[usable] = np.nanmean(stack[:, usable], axis=0)
    return score, cc


def locate_clip(
    video: str | Path,
    logs: list[str | Path],
    rate_hz: float = 10.0,
    cues: tuple[str, ...] = CUES,
    **kw,
) -> list[SyncResult]:
    """Best placement of ``video`` in each of ``logs``, sorted by score (best first)."""
    if rate_hz != 10.0:
        raise ValueError("raw logs are on a 0.1 s grid; use rate_hz=10")
    im = image_motion(video, rate_hz, **kw)
    dt = 1.0 / rate_hz
    out = []
    for lp in logs:
        score, cc = score_lags(im, log_motion(lp), cues)
        if score.size == 0 or not np.isfinite(score).any():
            continue
        k = int(np.argmax(score))
        # pair j spans the frames at t[j] - dt and t[j] (centre t[j] - dt / 2); the log rate at
        # sample k is a central difference at k * dt
        offset = k * dt - (im["t"][0] - dt / 2)
        per_cue = {c: float(v[k]) for c, v in cc.items() if np.isfinite(v[k])}
        dur = im["n"] / im["fps"]
        out.append(SyncResult(str(lp), float(offset), float(score[k]), per_cue, dur))
    return sorted(out, key=lambda s: -s.score)
