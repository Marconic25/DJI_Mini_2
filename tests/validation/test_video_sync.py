"""Locating camera footage in a log from the image motion (mini2sim.viz.video_sync)."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mini2sim.viz.video_sync import locate_clip  # noqa: E402


def _raw_log(path, yaw_deg):
    frames = [{"gimbal": {"yaw": float(y)}, "osd": {"yaw": float(y)}} for y in yaw_deg]
    path.write_text(json.dumps({"frames": frames}))


def test_clip_is_found_at_the_right_time(tmp_path):
    rng = np.random.default_rng(3)
    n = 1200  # 120 s at 10 Hz
    rate = np.convolve(rng.normal(0, 40, n), np.ones(15) / 15, mode="same")  # deg/s
    yaw = np.cumsum(rate) * 0.1
    _raw_log(tmp_path / "a.json", yaw)
    _raw_log(tmp_path / "b.json", np.cumsum(np.roll(rate, 300)) * 0.1)
    pano = cv2.GaussianBlur((rng.random((240, 6000)) * 255).astype(np.uint8), (0, 0), 3)
    w, fps, t0, dur, hfov = 320, 30, 47.0, 30.0, 71.0
    vw = cv2.VideoWriter(str(tmp_path / "c.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, 240))
    x = 2500.0
    for i in range(int(dur * fps)):
        x += np.interp(t0 + i / fps, np.arange(n) * 0.1, rate) * w / hfov / fps
        xi = int(x) % (6000 - w)
        vw.write(cv2.cvtColor(pano[:, xi : xi + w], cv2.COLOR_GRAY2BGR))
    vw.release()
    res = locate_clip(tmp_path / "c.mp4", [tmp_path / "b.json", tmp_path / "a.json"], hfov_deg=hfov)
    assert res[0].log.endswith("a.json")
    assert res[0].offset_s == pytest.approx(t0, abs=0.2)
