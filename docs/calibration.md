# Calibration on real flights and the 3D replay (WP9)

Package `mini2sim.sysid.stick_curve`, `mini2sim.viz`; scripts `build_calibrated_model.py`,
`export_replay.py`, `figures_calibration.py`; viewer `viewer/`; requirements
`requirements/wp9.yaml` (LOG-REQ-020, VEH-REQ-020, ID-REQ-010, VIZ-REQ-001, VIZ-REQ-002).

## 1. Data

| Flight | Duration | Content |
|---|---|---|
| 2026-11-28 16:03 | 309 s | steps, short legs |
| 2026-11-28 16:09 | 1040 s | test-plan cards, Sport legs |
| 2026-11-30 12:31 | 866 s | N/S/C cruise legs at 30 m, turns, camera recording |
| 2026-11-30 12:46 | 282 s | climbs and descents |

The logs are not in the repository (CLAUDE.md); they are decoded with `dji-log-parser` and read
as JSON.

## 2. Two findings from the first replays

**Cine mode is `Tripod`.** With the switch in Cine the Mini 2 reports the flight state `Tripod`
(1916 samples on 30 November), which the adapter mapped to `OTHER`. The replay then kept the
previous mode (Sport) and flew at 15 m/s where the aircraft flew at 6 m/s. `Tripod -> C` is now
part of `DEFAULT_MODE_MAP` (LOG-REQ-020); the steady full-stick speed in those segments, 6.0 m/s,
is the Cine limit.

**The sticks are shaped.** Binning quasi-steady samples by stick deflection shows that the yaw
rate at half stick is about 0.28 of the full-stick rate in every mode, and similar but weaker
curvature on the throttle and on pitch/roll. The equivalent autopilot was linear, so every
partial-stick turn of a replay accumulated a heading error (p95 yaw error over 20 s windows:
73 deg).

## 3. Stick-curve identification

Model (after the dead band `d = 0.03`): command `= K_mode · f(s)`, `f(s) = (1 - e) s + e s³`,
`f(±1) = ±1`, so `K_mode` stays the mode limit (`max_yaw_rate_deg_s`, `max_speed_h`,
`max_climb`/`max_descent`). One `e` per channel is shared by the modes (VEH-REQ-020).

Samples: stick held within 0.03 for 1.5 s (yaw), 1.2 s (throttle) or 4 s (pitch/roll), other
horizontal sticks centred, airborne in C/N/S. Responses: derivative of the unwrapped yaw, climb
rate, air-relative body-axis speed (wind of the identification removed). Fit: bounded nonlinear
least squares with a soft-L1 loss; standard deviations from the Jacobian. On synthetic data the
estimator recovers `e` within 0.02 and `K` within 2 % (ID-REQ-010).

| Channel | e | Full-stick values (C / N / S) | Samples |
|---|---|---|---|
| yaw | 0.506 ± 0.004 | 24.3 / 48.4 / 104.6 deg/s | 1368 |
| throttle | 0.339 ± 0.015 | climb 1.9 / 3.0 / 4.9, descent 1.3 / 2.9 / 3.4 m/s | 4552 |
| pitch/roll | 0.15 ± 0.03 | 5.7 / 7.6 / 15.7 m/s (speed limits kept from the cruise legs) | 2227 |

The yaw and throttle fits use all four flights; pitch/roll uses only the 30 November flight,
the only one with a wind estimate. The full-stick Sport yaw rate (105 deg/s) is higher than the
step-response estimate (84 deg/s): the step fit sees the rate-limited transient of a 1-2 s input.

## 4. Calibrated model and replay

```bash
D=path/to/logs
python scripts/build_calibrated_model.py identified_standard.yaml \
    $D/1603.json $D/1609.json $D/1231.json $D/1246.json \
    --drag-from identified_relaxed.yaml --out build/calibrated.yaml
python scripts/run_validation.py build/calibrated.yaml $D/1231.json --windows 10 20
```

The base identification provides step responses, battery and hover; `--drag-from` takes drag,
rotor drag and wind from a run with relaxed cruise-leg thresholds (more legs found); the stick
curves are added on top. The log order must match the identification (wind per log index).

Horizontal position error on the 30 November flight (8655 samples):

| Model | 10 s windows, p95 | 20 s windows, p95 | 20 s window peak, p95 | Open loop, max |
|---|---|---|---|---|
| identification as delivered | – | 104 m | 185 m | 932 m |
| + `Tripod` = Cine | 10.5 m | 43.9 m | 87.8 m | 840 m |
| + stick curves | 8.1 m | 17.9 m | 31.2 m | 314 m |

This flight was used for identification, so the table measures self-consistency, not
prediction on unseen data. Remaining error sources: constant wind (gusts unknown), the
equivalent rather than the real attitude loops, and the pitch/roll curve resting on one flight.

## 5. 3D replay viewer and video

`scripts/export_replay.py` runs the open-loop and the windowed replays and writes a compact JSON
(`mini2sim-replay/1`, about 1.7 MB for 14 minutes at 10 Hz): logged and simulated position and
attitude on the log grid (null where the simulation does not run), window starts, horizontal
error, sticks, mode, battery, and the camera-recording intervals of the raw log, aligned to the
log time by matching the height signal (VIZ-REQ-001). Geodetic coordinates, serial numbers and
the take-off altitude are not exported unless `--geo`.

`viewer/index.html` is a single static page (three.js r147 vendored in `viewer/vendor/`, MIT
licence). The aircraft model is a generic quadcopter drawn at 7x scale so that it is visible
at flight distances (`?scale=` to change). NED maps to three.js as `x = east, y = up,
z = south`; attitude is applied as intrinsic yaw-pitch-roll.

`viewer/tools/render_video.js` serves the page, opens it headless with `?render=1` (no
animation loop) and, for every output frame, sets the time, advances the scene by exactly
`1/fps` and pipes a screenshot to ffmpeg. The shots, captions and title cards are in
`viewer/tools/storyboard.json`. With software WebGL a 1080p frame takes about 0.3 s.

## 6. On-board footage next to the replay

`mini2sim.viz.video_sync.locate_clip` finds which flight a camera clip belongs to, and where,
from the image motion alone (VIZ-REQ-002). Farneback optical flow between frames 0.1 s apart
gives a yaw cue (horizontal flow near the horizon versus the gimbal yaw rate) and a climb cue
(vertical flow of the ground versus the climb rate from `osd.height`); each is normalised and
cross-correlated with every lag of every log, using only windows where the log signal moves.

The 40 s clip `2026-11-30-12-49-37` (almost no yaw) is placed in the 12:46 flight at 183.4 s
(climb-cue correlation 0.83), i.e. 11:49:37 UTC, which is also the time in its file name. The
next candidate (16:09 on 28 November, 0.79) is close: with a short single-cue clip the score
alone is not conclusive, and the file time or a second cue should confirm it.

```bash
python -c "from mini2sim.viz.video_sync import locate_clip; print(locate_clip('CLIP.mp4', ['A.json', 'B.json'])[0])"
node viewer/tools/render_video.js viewer/tools/storyboard_1246.json --data viewer/data/flight_1246.json --out build/video/replay_1246.mp4
viewer/tools/compose_pip.sh build/video/replay_1246.mp4 CLIP.mp4 3 build/video/replay_1246_pip.mp4
```

The storyboard starts its first shot at the clip start converted to the export's time axis
(raw time minus the height-matched shift, 4.5 s for this flight), after a 3 s title card,
which is the `DELAY_S` of `compose_pip.sh`.
