# DJI Mini 2: a 6-DoF simulator identified from real flight logs

A six-degree-of-freedom flight simulator of a DJI Mini 2 quadcopter whose parameters are
**identified from the aircraft's own flight logs**, and whose credibility is established the way
aerospace simulations are: **requirements, verification against NASA check-cases, identification
on synthetic truth first, validation against real flights, and a traceability matrix generated
in CI.**

![Replay of a real flight in Sport mode: the logged aircraft (dark) and the simulator flown with the same pilot sticks (cyan)](docs/img/replay.gif)

*3D replay viewer: the aircraft as logged (dark model, orange trail) and the identified model
(cyan) driven only by the pilot's recorded sticks and flight modes. Every 20 s the model is
re-initialised from the log; in between it predicts on its own. The white line is the position
error. Open `viewer/index.html` (see [Replay viewer](#replay-viewer-and-video)) or render the
video with `node viewer/tools/render_video.js`.*

## What is in the box

| Area | What is implemented | Where |
|---|---|---|
| Rigid-body dynamics | Quaternion 6-DoF EOM (flat-Earth NED; WGS-84 rotating Earth with J2 for verification), fixed-step RK4 with renormalisation, invariant and convergence tests | `core/`, `verification/nesc/` |
| Environment | ISA / US-1976 atmosphere, power-law shear, Dryden turbulence (MIL-HDBK-1797) | `env/` |
| Propulsion & aero | Rotor thrust/torque with motor lag and saturation, single rotor-power model (Glauert inflow, climb work, profile-power growth with advance ratio, vortex-ring blend), quadratic body drag + rotor H-force, battery (OCV, internal resistance, coulomb counting) | `vehicle/` |
| Flight control | Equivalent DJI autopilot per mode (Cine / Normal / Sport): stick shaping, velocity, attitude and rate loops, limits, position hold | `vehicle/autopilot.py` |
| Flight-log pipeline | `dji-log-parser` (Rust) JSON → canonical log, geodetic → NED, resampling, automatic manoeuvre segmentation | `logs/` |
| System identification | Hover power, drag and wind from opposite-heading legs, closed-loop step responses (model selection by BIC, bootstrap), battery, rotor power curve, stick shaping | `sysid/` |
| Validation | Replay of recorded sticks, windowed error-growth analysis, report generator | `validation/` |
| Performance | Trim solver, power/endurance/range, wind and climb limits, Monte Carlo over the identified covariance | `perf/`, `montecarlo/` |
| V&V tooling | Requirements in YAML, `@pytest.mark.req` plugin, traceability matrix built in CI | `vv/`, `requirements/` |
| Visualisation | Replay export, three.js 3D viewer, deterministic MP4 renderer | `viz/`, `viewer/` |

## Results on the real aircraft

Four flights (28 and 30 November 2026, about 41 minutes in total) were flown following the
[flight-test plan](docs/flight_test_plan.md) and decoded with `dji-log-parser`.

| Identified quantity | Value |
|---|---|
| Hover electrical power | 33.8 ± 0.2 W (136 W/kg) |
| Drag area, body x | 0.0051 ± 0.0023 m² |
| Full-stick speed C / N / S | 6.0 / 7.5 / 14.9 m/s |
| Full-stick yaw rate C / N / S | 24 / 48 / 105 deg/s |
| Stick shaping (expo, see below) | yaw 0.51, throttle 0.34, pitch/roll 0.15 |
| Usable battery capacity | 1.87 Ah |

**The DJI flight controller shapes the sticks.** Half yaw stick gives about a quarter of the
full yaw rate, not half. A step-response fit at one amplitude cannot see this, and an open-loop
replay then drifts in heading at every partial-stick turn. `sysid.stick_curve` fits
`K_mode · ((1 - e) s + e s³)` to quasi-steady flight:

![Identified stick curves](docs/img/stick_curves.png)

With the identified curves, the horizontal error 20 s after each re-initialisation on the
30 November flight drops from 90 m to 32 m at the 95th percentile; the median is 7 m. An
open-loop drift study then found a braking law twice as fast as the acceleration, a speed limit
that drag was eating into, and ground-frame speed limits; with those the open-loop replay (no
re-initialisation over 14 minutes) stays within 167 m instead of 314 m, and the 20 s-window p95
drops to 10.6 m ([details](docs/calibration.md#7-open-loop-drift-study)). The same flight also revealed that the Mini 2 reports Cine mode as the flight state
`Tripod`, which the adapter now maps.

![Replay error growth before and after the stick-curve identification](docs/img/replay_before_after.png)

**Compared with published work.** Binned by prediction horizon, the horizontal error is
0.04 m (mean) at 0.5 s, 0.9 m at 5 s and 4.2 m at 20 s. For comparison, a nano-drone
identification benchmark reports 0.13 m at 0.5 s for its physics model, indoors with motion
capture. Every clean stick step of the logs is also replayed alone and checked against
FAA-style tolerance bands (±10 % or an absolute value). Pitch and throttle steps pass. Lateral
speed in Normal mode and yaw at partial stick do not, and these are the next model changes
([details](docs/calibration.md#8-fidelity-metrics-in-the-form-of-the-literature)).

![Stick steps against tolerance bands](docs/img/fidelity_steps.png)

**Honest scope.** The 30 November flight was also used for identification, so these numbers show
how well the identified model reproduces the data it came from, not a held-out validation. A
dedicated validation flight is planned (see [validation](docs/validation.md)); the full held-out
methodology is already demonstrated on synthetic truth. The model has a constant wind estimate
and no knowledge of gusts, and inner attitude dynamics are not observable at the 10 Hz log rate.

## Verification

* **NASA NESC 6-DoF check-cases** (NASA/TM-2015-218675) atmospheric cases 1-3 run on the
  rotating-Earth EOM and are compared against the published participant data: altitude within
  5e-6 ft, attitude within the spread of the participating simulations.
  [Details](src/mini2sim/verification/nesc/README.md).
* **Numerical checks**: RK4 4th-order convergence, quaternion-norm drift < 1e-9 over 60 s,
  energy and inertial angular momentum conserved to 1e-8 for a torque-free body.
* **Identification on synthetic truth**: every estimator must recover known parameters from
  simulated logs with DJI-like noise, quantisation and 10 Hz sampling before it is used on real
  data.
* **Traceability**: every requirement in `requirements/*.yaml` is linked to the tests that verify
  it; CI regenerates the matrix on every push (`python -m mini2sim.vv.traceability`).

## Quick start

```bash
pip install -e ".[dev]"
pytest -m "not slow"                       # unit, verification and synthetic-truth tests
python -m mini2sim.vv.traceability         # requirements traceability matrix

# identification and validation on real logs (dji-log-parser JSON)
python scripts/run_identification.py LOG.json [...] --out build/identified.yaml
python scripts/build_calibrated_model.py build/identified.yaml LOG.json [...] --out build/calibrated.yaml
python scripts/run_validation.py build/calibrated.yaml HELD_OUT.json --out build/validation
```

## Replay viewer and video

```bash
python scripts/export_replay.py build/calibrated.yaml FLIGHT.json --out viewer/data/flight.json
python -m http.server -d viewer 8000        # open http://localhost:8000
node viewer/tools/render_video.js viewer/tools/storyboard.json --out build/video/replay.mp4
```

The viewer shows the logged aircraft and the simulator side by side with chase, orbit, top,
ground and map cameras, the pilot's sticks, mode, battery, the error since the last
re-initialisation and a timeline of height and error; switch between the windowed and the
open-loop replay. The renderer steps the same page frame by frame in headless Chromium and
encodes the result with ffmpeg, so the video is reproducible from the data. Geodetic
coordinates are not exported unless `--geo` is given.

## Documentation

[Plan and work packages](docs/PLAN.md) ·
[Conventions](docs/CONVENTIONS.md) ·
[Equations](docs/equations.md) ·
[Vehicle model](docs/vehicle_model.md) ·
[Simulator](docs/simulator.md) ·
[Flight-log pipeline](docs/data_pipeline.md) ·
[Flight-test plan](docs/flight_test_plan.md) ·
[System identification](docs/sysid.md) ·
[Real-flight calibration](docs/calibration.md) ·
[Validation](docs/validation.md) ·
[Performance](docs/performance.md)
