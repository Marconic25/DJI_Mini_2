"""Locating camera footage in a log from the image motion (mini2sim.viz.video_sync)."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mini2sim.viz.video_sync import locate_clip  # noqa: E402

N = 1200  # 120 s of log at 10 Hz
W, H, FPS, HFOV = 320, 240, 30, 71.0


def _raw_log(path, yaw_deg, height_m):
    frames = [
        {"gimbal": {"yaw": float(y)}, "osd": {"yaw": float(y), "height": float(h)}}
        for y, h in zip(yaw_deg, height_m, strict=True)
    ]
    path.write_text(json.dumps({"frames": frames}))


def _smooth_noise(rng, sigma):
    return np.convolve(rng.normal(0, sigma, N), np.ones(15) / 15, mode="same")


def _write_clip(path, pano, t0, dur, dx_rate, dy_rate):
    """Window of ``pano`` panned by ``dx_rate``/``dy_rate`` [px/s, functions of log time]."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    x, y = (pano.shape[1] - W) / 2, (pano.shape[0] - H) / 2
    for i in range(int(dur * FPS)):
        t = t0 + i / FPS
        x += dx_rate(t) / FPS
        y += dy_rate(t) / FPS
        xi, yi = int(x) % (pano.shape[1] - W), int(y) % (pano.shape[0] - H)
        vw.write(cv2.cvtColor(pano[yi : yi + H, xi : xi + W], cv2.COLOR_GRAY2BGR))
    vw.release()


def _pano(rng, h, w):
    return cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 3)


@pytest.mark.req("VIZ-REQ-002")
def test_clip_is_found_from_the_yaw_cue(tmp_path):
    rng = np.random.default_rng(3)
    rate = _smooth_noise(rng, 40)  # deg/s
    flat = np.zeros(N)
    _raw_log(tmp_path / "a.json", np.cumsum(rate) * 0.1, flat)
    _raw_log(tmp_path / "b.json", np.cumsum(np.roll(rate, 300)) * 0.1, flat)
    t0, tl = 47.0, np.arange(N) * 0.1

    def dx(t):
        return np.interp(t, tl, rate) * W / HFOV

    pano = _pano(rng, H + 2, 9000)
    _write_clip(tmp_path / "c.mp4", pano, t0, 30.0, dx, lambda t: 0.0)
    res = locate_clip(tmp_path / "c.mp4", [tmp_path / "b.json", tmp_path / "a.json"], hfov_deg=HFOV)
    assert res[0].log.endswith("a.json")
    assert res[0].offset_s == pytest.approx(t0, abs=0.2)


@pytest.mark.req("VIZ-REQ-002")
def test_clip_without_yaw_is_found_from_the_climb_cue(tmp_path):
    rng = np.random.default_rng(5)
    vz = _smooth_noise(rng, 4.0)  # m/s
    yaw = np.full(N, 30.0)
    _raw_log(tmp_path / "a.json", yaw, np.cumsum(vz) * 0.1)
    _raw_log(tmp_path / "b.json", yaw, np.cumsum(np.roll(vz, 400)) * 0.1)
    t0, tl = 61.0, np.arange(N) * 0.1

    def dy(t):  # climbing: the ground moves down in the image, i.e. the window moves up
        return -np.interp(t, tl, vz) * 12.0

    pano = _pano(rng, 9000, W + 2)
    _write_clip(tmp_path / "c.mp4", pano, t0, 30.0, lambda t: 0.0, dy)
    res = locate_clip(tmp_path / "c.mp4", [tmp_path / "b.json", tmp_path / "a.json"])
    assert res[0].log.endswith("a.json")
    assert set(res[0].cues) == {"climb"}  # the yaw is constant: that cue is not used
    assert res[0].offset_s == pytest.approx(t0, abs=0.2)
