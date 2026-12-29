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

The logs are not in the repository; they are decoded with `dji-log-parser` and read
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

![Stick steps of the first model](img/fidelity_steps_first_model.png)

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

## 9. Validation on the flight of 2026-12-22, and what it taught

A 20 min flight (steps, reciprocal legs at 2-14 m/s in C/N/S, turns), three weeks after the
calibration flights. The November model was rebuilt from the numbers printed in section 7 (its
file is lost; drag and the loop damping are nominal) and has never seen this flight. Error =
largest horizontal position error in a 20 s window, over 60 windows (median / 95th percentile):

| Model | Evidence | Peak error, 20 s |
|---|---|---|
| November model, replay as it was | independent flight | 3.6 / 28 m |
| November model, replay start corrected | independent flight | 3.4 / 17 m |
| December model | cross-validated on this flight | 2.6 / 7.5 m |
| logged velocity integrated against logged position | limit of the log | 1.9 / 3.8 m |

What changed, by effect:

1. **Replay start in a turn** (VAL-REQ-011). A window starting in mid-turn stopped turning and
   swung back, 20-30 deg of heading error. A fault of the test bench, not of the model.
2. **The stick acts on each axis separately**, through a curve that differs between the modes
   (VEH-REQ-022). The model shaped the length of the stick vector: a small roll correction on a
   fast leg then pushed the aircraft sideways far too much.
3. **Normal mode answers differently at the start and at the end of the flight.** Six seconds
   after full stick: 7.2 m/s at the start (two runs), 8.8 m/s at the end (one run). The fit gives
   full-stick speeds of 8.0 and 10.0 m/s. The first is extrapolated: the early holds lasted 5-6 s
   and were still accelerating. In between the camera went from 0 to -9.7 deg, Sport was used, and
   at the end the battery was low. They cannot be separated here; the
   flight of section 10 shows that it is the camera.
4. **The heading coasts** after the yaw stick is released (lag 0.24 s) and is held where it stops.
5. Conversion of the fitted loop to the simulator: drag adds damping, which the fit already
   contains, and the attitude loop is faster than assumed.
6. The sticks are replayed 0.05 s late (half a sample of the 10 Hz log, whose linear interpolation
   anticipates every stick edge).

Method: the horizontal law is fitted with a fast batch copy of the autopilot on 20 s windows.
Cross-validation: five folds of interleaved 40 s blocks, training windows that overlap a test
block removed. Three alternatives (lateral gain, separate braking limit, bandwidth per mode) gave
no appreciable gain in cross-validation and were dropped.

**Limits of the claim.** Cross-validation covers the fitted horizontal law, not the choice of
the structure, the 540 s split, the yaw lag and the stick delay, which were made by looking at
this flight. The December model therefore still needs a
flight it has never seen. Wind and air density (1.228 kg/m^3) do not change the result. Tilt is
still wrong by 4 deg rms in pitch: the drag needs its own refit.

## 10. Confirmation flight of 2026-12-23

A 15 min flight the models had never seen, with models, rules and pass criteria frozen before
take-off (median <= 3.5 m, 95th percentile <= 10 m, both better than November). 44 windows of 20 s:

| Model | Median | 95th percentile |
|---|---|---|
| November model | 7.5 m | 28.7 m |
| December model | 4.3 m | 15.4 m |

**Verdict: not confirmed.** The December model halves the error of the November one but misses both
thresholds. The frozen scorer had a fault of its own: the camera clock was 9.1 s off the log clock,
so some windows got the wrong Normal-mode limit. As frozen it gave 4.1 / 25.4 m; the table has the
clock corrected and nothing else. The verdict is the same.

Post hoc, by kind of window (median / worst): straight runs, climbs and hovers 3.1 / 24 m, windows
in which the camera moved 4.2 / 16 m, free manoeuvring 6.6 / 17 m.

**The camera sets the speed limit of Normal mode.** Nine full-stick legs of 18-20 s: camera at
0 deg, 7.9-8.0 m/s (six of six); at -20 deg, 9.95-9.97 m/s (three of three). The order of the legs
and their spread from 96 to 31 % charge exclude Sport mode and the battery as causes. In Sport the
fastest leg reached 15.9 m/s with the camera down; the camera effect there is not isolated.

**Weather.** 6 degC, QNH 1022 hPa: density 1.236 kg/m^3 at flight height. Wind from the tilt of the
legs: 2.0 m/s from 222 deg; the airport reports 4 kt (2.1 m/s) from 210-250 deg. Wind and density
in the replay do not reduce its error (median 4.6-4.8 m, 95th percentile 15.7-16.2 m).

**The performance map repeats.** With the density of each day, power at 6-11.5 m/s agrees with the
flight of 2026-12-22 within 1.1 W and the drag area within 4 %. Pure vertical flight, S mode:
+4.9 m/s at 51 W, -3.5 m/s at 27 W; N mode: +2.9 m/s at 42 W, -2.9 m/s at 30 W.

## 11. Model from the two December flights

Same frame as sections 9 and 10: largest horizontal error in a 20 s replay window, 59 + 43 windows,
full simulator. The model is fitted on the two December flights only; the November flights are the
blind test below.

| Evidence | Flight of 22 Dec | Flight of 23 Dec | Together |
|---|---|---|---|
| model of section 10, never saw 23 Dec | - | 4.3 / 15.4 m | - |
| new structure, fitted on the other flight | 2.7 / 11.4 m | 2.0 / 11.1 m | 2.5 / 11.4 m |
| new structure, cross-validated on 40 s blocks | 1.8 / 5.7 m | 2.8 / 7.4 m | **2.1 / 7.1 m** |
| limit of the log (position against integrated velocity) | 2.0 / 3.9 m | 1.7 / 3.4 m | - |

The thresholds of section 10 (3.5 / 10 m) are met in cross-validation, for each flight and
together. 95 % interval of the pooled result: median 1.6-2.7 m, 95th percentile 5.7-9.0 m.
Fitted on one flight only, the 95th percentile is just above 10 m: each flight leaves out stick
positions that the other one uses.

The law, with the values found **separately** on each flight (22 / 23 December):

- full-stick speed C 5.9 / 5.7, N 10.0 / 10.0, S 16.0 / 15.9 m/s; with the camera level C and N are
  slower by one factor, 0.81 / 0.80 (modes `C0`, `N0`); S is not affected;
- yaw rate 24, 48 and 104 deg/s, one stick curve for the three modes;
- S mode against the wind is limited by tilt (about 36 deg; 100-115 W), so wind matters there;
- the brake acts on the net deceleration and balances the wind (`brake_net_tau`).

Bench: camera state from the log, sticks held between samples (`hold_sticks`), heading held before
the window as the reference. The logged velocity is 1.45 % short of the logged displacement in both
flights; the fit corrects it, so the speeds in this section are 1.45 % above the logged ones in
section 10.

Tried and dropped: yaw rate growing with tilt (measured: it does not), one speed curve for N and S,
faster vertical loops.

**Limits.** The structure was chosen looking at both December flights, so the table above is not a
blind test. The wind of each flight is estimated from its own steady legs. Pitch in hard manoeuvres
is off by 3 deg rms on the second flight.

### Blind test on the November flights

Rules written before computing any error: model frozen, wind zero, 20 s windows above 5 m, pass if
the median is <= 3.5 m and the 95th percentile <= 10 m on all windows together. Four flights, 117
windows; the log of 28 November 09:23 has no GPS fix and is left out.

| 28 and 30 November, median / 95th percentile | Windows | December model | November model |
|---|---|---|---|
| **all windows** | 117 | **0.7 / 11.7 m** | 0.7 / 15.4 m |
| moving faster than 3 m/s, C and N mode only | 31 | 2.3 / 5.8 m | 4.7 / 12.5 m |
| moving faster than 3 m/s, with S mode | 19 | 7.4 / 29 m | 11.1 / 36 m |

**Not passed**: the 95th percentile is above 10 m (95 % interval 6-27 m). The median of all windows
is low because many are near hover; the last two rows are the ones to read. The November model was
fitted on these same flights and still does worse. The fitted values are new, but climb and descent
rates and some fixed settings come from the November model. With the airport wind: 0.7 / 11.9 m.

All seven windows above 10 m are in S mode. The logs show why:

- at full stick the aircraft leans about 24 deg, not 36, in a full climb, and 22-27 deg even in
  level flight with less than about 13 % battery (S mode at that charge was never flown in December);
- short taps on the yaw stick, one or two log samples long, leave up to 15 deg of heading error.

Tried after the test and dropped: a lower tilt limit in climb (better in November, worse in
December), a low-battery limit taken from one November day (worse on the other), and a velocity
integrator that turns with the command at the tilt limit (no net gain).
S mode is not validated; for C and N mode see the held-out flights below.

### Held-out free flights in N, S and C (23 December)

The log of 23 December holds three free flights flown for validation: N 247-366 s, S 366-448 s,
C 448-544 s. They were part of the fit above. Here everything from 240 to 590 s is **removed from
the fit** (speed, yaw and wind) and the model is fitted again with the same structure and settings.
Its parameters hardly move (full-stick speed C 5.9, N 10.2, S 16.3 m/s). Rules written before the new fit; same thresholds (3.5 / 10 m), for each flight.

| Held-out flight | 20 s windows | Median / 95th percentile / worst | November model, median / 95th | Verdict |
|---|---|---|---|---|
| C | 5 | 1.4 / 3.5 / 3.9 m | 8.9 / 19.2 m | passed |
| N | 6 | 4.0 / 7.3 / 7.3 m | 9.5 / 17.9 m | median above 3.5 m |
| S | 4 | 14.3 / 20.2 / 21.3 m | 18.5 / 25.1 m | not passed |
| together | 15 | 3.9 / 16.4 / 21.3 m | 13.2 / 23.3 m | not passed |

Whole flight without any restart, largest error: C 9 m over 224 m flown, N 14 m over 602 m, S 86 m
over 697 m. With zero wind the verdicts are the same. With so few windows the 95th percentile is
close to the worst window. The structure of the model was chosen while these flights were still in
the fit; the fitted values are clean.

The same model on the November flights (117 windows): 0.7 / 13.0 m; moving in C and N mode
2.6 / 5.8 m; moving with S mode 9.1 / 30 m.

The cross-validated 2.1 / 7.1 m above mixes in many easy windows
(hover, straight legs) and is too kind to the model in free flight, above all in S mode.

### S mode: push limit in climb and at low battery

The December fit had almost no S-mode climbs, descents or turns (3 s, against 46 s in the held-out S
flight). The four November flights are therefore added to the fit; they are no longer a blind test.
The three held-out flights stay out. New law (VEH-REQ-024): the tilt that pushes the aircraft along
the commanded velocity is limited to 28 deg in a full climb and below 15 % battery, against 36 deg
otherwise; braking and turning keep the full tilt. The variant was chosen by fitting on one
November day and testing on the other (S-mode windows in motion, full simulator): 11.3 / 29.6 m
without the limit, 8.8 / 19.3 m with it. Fitted values agree between days within 4 deg.

One run on the held-out flights, median / 95th percentile of the 20 s window peak:

| Held-out flight | Before | With the new law | Verdict (3.5 / 10 m) |
|---|---|---|---|
| C | 1.4 / 3.5 m | 1.7 / 4.1 m | passed |
| N | 4.0 / 7.3 m | 3.4 / 5.9 m | passed, by 0.1 m on the median |
| S | 14.2 / 20.2 m | 12.7 / 18.0 m | **not passed** |
| together | 3.9 / 16.4 m | 3.8 / 15.7 m | not passed |

On shorter horizons the S flight gives 5.0 / 10.4 m at 10 s and 3.7 / 5.7 m at 5 s. These flights had
already been scored once, so they are held out from the fit but no longer unseen. Four windows are
too few to call the S-mode gain significant.

What is left in S mode: heading (10-21 deg off in every window) and height (up to 13 m). Refitting
the yaw law with the November data gives the same parameters and no gain on the other day. Climb at
high charge, descent and turns in S mode still need a dedicated identification flight, and a second
free flight for validation.

### S mode: identification and validation flights of 24 December

Two S-mode flights of six and five minutes. The first is for the fit. The second was scored once,
after the model, the wind and the scoring script had been frozen; until then its log was not decoded.
Wind from the first flight only: 2.7 m/s at 30 m to 6.7 m/s at 100 m, above the 4 m/s of the flight
card.

What the first flight showed, and what changed in the model:

- **Tilt in a climb.** With a charged battery the aircraft leans up to 37 deg also in a full climb.
  The 28 deg limit of the previous section was a wrong reading of the November data; it stays only
  below 15 % battery.
- **Turns.** The course follows the nose faster than the old speed loop allowed. A share of the
  speed command now acts directly (VEH-REQ-025). On five held-out blocks of the flight: 9.2 / 21.4 m
  with it, 12.7 / 24.1 m without (fast horizontal model with the logged heading).
- **Yaw stick.** The old curve turned too fast between 20 and 50 % stick (real rate 0.66 of the
  curve at 20-35 %). Refitted.
- **Height.** Vertical speed ramps at 4.5 m/s2 (was 4 up, 3 down), and the climb slows down towards
  the 120 m limit (VEH-REQ-026; same law in three flights).
- **Replay start.** Windows that begin during a speed change now start with the measured
  acceleration (VAL-REQ-013). This corrects the comparison, not the aircraft model.

Result on the second flight, 14 windows of 20 s, none left out:

| Model | Median / 95th percentile | 10 s | 5 s | Height, 95th |
|---|---|---|---|---|
| Previous | 12.6 / 25.2 m | 8.0 / 15.2 m | 3.3 / 7.7 m | 16.4 m |
| New | 12.2 / 21.8 m | 7.8 / 13.9 m | 3.2 / 7.1 m | 6.8 m |
| New, no wind | 14.5 / 51.3 m | 7.6 / 30.3 m | 3.0 / 12.2 m | 7.0 m |
| Limit | 3.5 / 10 m | | | |

**Not passed.** Height is much better; the horizontal error is almost unchanged. The model misses the
first flight, which it was fitted on, by a similar amount (6.3 / 26.3 m). The flight is also harder than the earlier ones: two full turns and about 150 m of path per window, yaw
stick in use 46 % of the time. The error is about 8 % of the distance flown. The S-mode model is
usable for a few seconds ahead, not for 20 s of free manoeuvring. The C and N results stand.

**Where the error comes from** (diagnosis after the score, with both flights known; not a new
validation). One cause removed at a time, 20 s windows, median / 95th percentile:

| | Flight 1 (fitted) | Flight 2 (blind) |
|---|---|---|
| Model as scored | 6.3 / 26.3 m | 12.2 / 21.8 m |
| Simulated velocity turned to the logged heading | 5.6 / 14.1 m | 8.3 / 14.4 m |
| Constant velocity error of each window removed | 3.4 / 6.3 m | 5.6 / 11.3 m |
| Both | 2.2 / 5.1 m | 5.5 / 8.2 m |

Heading (about 12 deg peak per window) and a slow drift near 0.5 m/s make most of the error. The
drift is what a wrong wind would give, and the wind was strong and changed with height, but part of
it can be the model: these data do not separate them. Removing it uses two free numbers per window,
so these rows are optimistic. Next: a Sport flight in less than 2 m/s of wind, then steady turns in
both directions for the heading law.

### S mode: the stick commands a tilt (26 December)

Three flights. The first (S mode, 30 m, hovers at four headings and steady turns) is for the fit; the
other two (one in S, one in N) stayed encoded until the model, the wind and the scoring script were
frozen. Wind from the first flight: 3.1 m/s at 30 m, steady, above the 2 m/s of the card.

**What the turns showed.** With the stick pushed the aircraft does not hold a speed. It holds a tilt
fixed to the nose, about 6 m/s2 of push at full S stick at every heading and yaw rate, and adds what
is needed to cancel the wind. The speed settles where the drag balances the push. In a turn nothing
corrects the slip, so the aircraft drifts wide with almost no roll. The simulator now offers this law
(VEH-REQ-027, off by default). Two more corrections:

- **Drag.** The force balance is now written in the rotor plane, with the lift of the tilted drag:
  linear term 0.055 N s/m, CdA 0.0050 m2 (0.063 and 0.0038 from the speed legs, same total drag
  within the uncertainty). The drag along the rotor axis cannot be seen from the tilt.
- **Maximum motor speed.** 1350 rad/s was an assumption. With it the model saturates and loses the
  heading in climbing turns where the aircraft does not; 1500 rad/s is enough. This is a lower
  bound, not a measurement.

20 s windows, median / 95th percentile:

| Flight | Model of 24 Dec | New model | Limit |
|---|---|---|---|
| 26 Dec, first flight, S, stick law fitted without it | 12.2 / 19.9 m | 6.4 / 11.8 m | 3.5 / 10 m |
| 26 Dec, second flight, S, **blind** (6 windows) | 14.4 / 18.8 m | **13.8 / 27.8 m** | 3.5 / 10 m |
| 26 Dec, third flight, N, **blind** (4 windows) | 4.2 / 6.5 m | **4.7 / 7.4 m** | 3.5 / 10 m |

In the first row drag, wind and yaw law come from all flights, that one included, so it is not a
blind result; both models use the same wind.

**Not passed, in S and in N.** N misses the median limit by 1.2 m. In S the median hardly moves and
the 95th percentile is worse than before. The better law did not become a better 20 s prediction.

**Why** (diagnosis after the score):

- **Heading.** The blind S flight has 55 reversals of the yaw stick in two minutes; the simulated
  heading ends up to 13-18 deg off. At 12 m/s an error of 3 deg is already 12 m after 20 s. With the
  logged heading as input the same law gives 5.7 / 10.2 m on the five full windows (2.4 / 4.9 m on
  the first flight). An acceleration limit or a longer lag of the yaw law does not help. The
  10 Hz log blurs the instant of each stick reversal by about 0.1 s, up to 10 deg at full rate.
- **Wind.** Using the wind of the blind flights themselves does not reduce the error.
- **Tilt limits.** Full-stick data of all flights show round values: 20 deg in N with the camera
  level, 25 deg in N with the camera down, 40 deg in S. The model has 28 and 38 deg. Put in after the
  score they give 4.1 / 6.0 m on the N flight, but 10.4 m instead of 7.1 m at the 95th percentile on
  the C and N windows held out on 23 December, so they are not adopted.

The S-mode model explains the turns but stays usable for a few seconds only (5 s: 4.4 / 8.6 m on the
blind flight). A 20 s open-loop test in S mode mostly measures the integrated heading. The next test
should score position with the logged heading as input and heading separately, with limits fixed
before the flight.
