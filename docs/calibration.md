# Calibration on real flights and the 3D replay

Package `mini2sim.sysid.stick_curve`, `mini2sim.viz`; scripts `build_calibrated_model.py`,
`export_replay.py`, `figures_calibration.py`; viewer `viewer/`; requirements
`requirements/real-flights.yaml` (LOG-REQ-020, VEH-REQ-020, VEH-REQ-021, ID-REQ-010, VIZ-REQ-001, VIZ-REQ-002, VAL-REQ-010).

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
| + braking, net accel limit, ground speed limits, yaw refit (section 7) | – | 10.6 m | 21.8 m | 167 m |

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

## 7. Open-loop drift study

Without re-initialisation the replay of the 12:31 flight drifted up to 314 m. Integrating the
simulated ground velocity with one error source removed at a time splits the drift:

| Removed from the simulated velocity | Max horizontal error |
|---|---|
| nothing (baseline) | 314 m |
| heading error | 143 m |
| speed-magnitude error | 315 m |
| both | 67 m |
| (logged velocity integrated, check of time base and frames) | 10 m |

Nothing drifts while hovering (0.15 m over 200 s with centred sticks), so position hold and wind
are not the problem; the error grows on every cruise leg as heading error times leg length plus
a speed error. Causes, by size:

1. **Heading.** The yaw error is a zero-mean random walk (7.8 deg rms per 20 s window). The
   flight turns more than 1150 deg in total, so a few per cent of error in the stick-to-rate
   curve adds up to 40-70 deg. A purely kinematic integration of the sticks shows the same, so
   it is the curve, not the yaw dynamics.
2. **Braking about twice too slow.** The aircraft stops from 7 m/s in 1.6-1.9 s (N, peak
   4.5 m/s²) and from 14 m/s in 2.1 s (S, 6.9 m/s²); the model, braking with its acceleration
   limits (2.65 / 5.8 m/s²), took 3.7-4.4 s and stopped 7 m too far on average, about 30 times
   per flight.
3. **Speed deficit.** `max_accel_h` capped the total thrust acceleration, so drag at 15 m/s
   used up the budget and Sport legs saturated at 13.3 m/s instead of 15; with a heading error
   the leg became a headwind and the deficit grew.
4. **Speed limits identified air-relative** (wind removed) while both the aircraft and the
   model hold ground velocity: ground-frame legs give 5.9 / 7.8 / 15.4 m/s.
5. Velocity loop about 25 % too stiff in acceleration from rest (t50/t90).

Not significant: wind estimate (zero wind changes the 20 s p95 by 0.2 m), stick delay, time
base, mode mapping.

Changes (VEH-REQ-021; opt-in, defaults keep the previous behaviour):

* `AutopilotParams.brake_gain_h` and `ModeLimits.max_decel_h`: with the horizontal sticks
  centred and before the hold latches, the acceleration command is `-brake_gain_h · v`, limited
  to `max_decel_h`; the integrators track it so the hand-over to the hold is bumpless.
* `AutopilotParams.accel_limit_net`: `max_accel_h` limits the acceleration beyond the
  drag-compensating part, so the full-stick speed is the mode limit whatever the wind.

Calibrated values (`calibrated_2026-11-30_v2.yaml`): `brake_gain_h = 2.0`, `max_decel_h`
3.5 / 4.5 / 7.0 m/s² (C has no stops in the data, 3.5 is a guess), `max_speed_h`
5.9 / 7.8 / 15.4 m/s (ground frame), `vel_h_wn = 1.0`, `accel_limit_net = true`, yaw expo 0.546
and full-stick yaw rates 24.3 / 48.2 / 104.7 deg/s refitted on the heading integrated over
30 s windows of the 16:09, 12:31 and 12:46 flights.

| 12:31 flight | Open loop max / p95 / final | 20 s windows p95 / peak p95 |
|---|---|---|
| before | 314 / 268 / 151 m | 17.9 / 31.2 m |
| after | 167 / 157 / 65 m | 10.6 / 21.8 m |

On 16:09 (flying part) the 20 s p95 goes from 18.3 to 13.4 m. The yaw refit uses the 12:31
flight, so its open-loop heading improvement is partly in-sample (leave-one-out on the heading
alone: 57-95 deg on 12:31 instead of 39 deg). What remains is realistic for dead reckoning from
sticks: even a perfect static yaw map leaves about 5 deg rms per 30 s, i.e. 20-30 deg after
15 minutes, which on 150-250 m legs gives 100-150 m. Going lower needs a heading or position
correction, which is what the re-initialisation windows do.

Open items: refit the drag including Sport legs (the logs want a larger drag area); a ground
contact guard in the replay (on 16:09 the open-loop model sinks 1-2 m too far, touches the
ground at 240 s and never lifts off); a turning C-mode flight and a stop in C for `max_decel_h`.

## 8. Fidelity metrics in the form of the literature

`mini2sim.validation.fidelity` and `scripts/fidelity_report.py` (VAL-REQ-010) report the model
the way comparable work does, so the numbers can be put next to published ones:

```bash
python scripts/fidelity_report.py build/calibrated.yaml FLIGHT.json [...] --out build/fidelity [--held-out]
```

**Error versus prediction horizon.** Learned and physics-based multirotor models are compared by
their open-loop multi-step prediction error as a function of the horizon (e.g. the nano-drone
benchmark of Busetto et al. 2025: position MAE at 0.5 s). The windowed replay gives exactly
that: every sample's error is binned by the time since its re-initialisation. On the 12:31 and
16:09 flights (pooled, 20 s windows; both used for calibration):

| Horizon | Horizontal MAE | Horizontal p95 | Vertical p95 | Speed p95 | Heading p95 |
|---|---|---|---|---|---|
| 0.5 s | 0.04 m | 0.11 m | 0.18 m | 0.28 m/s | 3.3 deg |
| 2 s | 0.32 m | 1.4 m | 0.8 m | 1.4 m/s | 6.8 deg |
| 5 s | 0.94 m | 4.1 m | 1.6 m | 1.4 m/s | 12 deg |
| 10 s | 2.1 m | 8.0 m | 1.9 m | 1.2 m/s | 12 deg |
| 20 s | 4.2 m | 21 m | 2.7 m | 2.3 m/s | 14 deg |

For reference, the benchmark reports a position MAE at 0.5 s of 0.13 m for a physics model,
0.11 m with a learned residual and 0.26 m for an LSTM, on a 45 g quadrotor indoors with motion
capture at 100 Hz. A PX4/Gazebo digital twin of a 6 kg quadrotor reports a trajectory RMSE of
3.4-4.4 m over whole autonomous missions, where the autopilot tracking the waypoints keeps the
position anchored (not comparable with a replay from sticks). The comparison is indicative
only: different vehicles, sensors and manoeuvres.

![Error versus horizon](img/fidelity_horizon.png)

**Stick steps against tolerance bands.** Simulator qualification (FAA 14 CFR Part 60, rotorcraft
fidelity criteria) checks specific manoeuvres against tolerances such as ±10 % of the response
or an absolute value, whichever is less restrictive. Every clean stick step of a log (stick
centred, then moved and held; or released after a hold; other sticks centred, one mode) is
replayed on its own from the logged state, 1.5 s before the step, and three criteria are
checked: steady response ±10 % or 0.3 m/s (speed), 0.2 m/s (climb), 3 deg/s (yaw); response
time (63 % for an onset, 90 % settled for a release) ±20 % or 0.3 s; overshoot ±10 % of the
step.

| Channel | Onsets passed | Releases passed |
|---|---|---|
| pitch (forward speed) | 7 / 7 | 4 / 4 |
| roll (lateral speed) | 2 / 6 | 2 / 3 |
| throttle (climb rate) | 8 / 9 | 4 / 4 |
| yaw (yaw rate) | 5 / 7 | 0 / 1 |

![Stick steps](img/fidelity_steps.png)

The failures are informative:

* **Lateral speed in Normal mode.** The aircraft reaches 8.4-8.8 m/s sideways at full roll
  stick, against 7.8 m/s forwards; the model uses one horizontal speed limit for both axes.
  A separate lateral limit (or a non-circular limit) is the next model change.
* **Yaw at partial stick.** The model overshoots by about 30 % when the yaw rate is below the
  mode limit (the aircraft: 3-7 %); at full stick the rate saturates and both agree. The yaw
  rate loop of the equivalent autopilot is underdamped and should be identified from these
  steps.
* One throttle onset: the aircraft overshoots a full descent by 14 %; the model does not.

These numbers come from flights that were also used for calibration. The held-out flight is the
real test: run the same command on it with `--held-out`.
