# DJI Mini 2 flight simulator

I wanted to know how well a physics-based simulator can reproduce a small consumer drone if
all you have is its own flight logs. This repository is my attempt: a six-degree-of-freedom
simulator of a DJI Mini 2, with its parameters fitted from about 41 minutes of real flights.

![The logged flight (dark) next to the simulator driven by the same stick inputs (cyan)](docs/img/replay.gif)

The dark drone is what the log says happened. The cyan one is the simulator, given only the
pilot's recorded stick inputs and flight modes. Every 20 seconds the model is reset to the
logged state, and in between it has to predict on its own.

## What it does

- Integrates the rigid-body equations with quaternions and RK4, on a flat Earth for the drone
  and on a rotating WGS-84 Earth for verification.
- Models rotor thrust and power, body drag, battery and a simple version of the DJI autopilot in
  its three modes (Cine, Normal, Sport).
- Reads DJI flight logs (decoded with `dji-log-parser`), cuts them into manoeuvres and fits the
  model parameters, with uncertainty.
- Replays a real flight in the simulator and measures the error.
- Estimates power, endurance and range, and runs Monte Carlo over the fitted parameters.

## Results

Four flights on 28 and 30 November 2026, flown to a [test plan](docs/flight_test_plan.md).

| Fitted quantity | Value |
|---|---|
| Hover electrical power | 33.8 ± 0.2 W |
| Full-stick speed, Cine / Normal / Sport | 6.0 / 7.5 / 14.9 m/s |
| Full-stick yaw rate, Cine / Normal / Sport | 24 / 48 / 105 deg/s |
| Usable battery capacity | 1.87 Ah |

Replay error grows with the prediction horizon: about 0.04 m at 0.5 s, 0.9 m at 5 s and 4.2 m
at 20 s (means). For scale, a published nano-drone benchmark reports 0.13 m at 0.5 s indoors
with motion capture. I replayed every clean stick step separately and checked it against
FAA-style tolerance bands. Pitch and throttle steps pass. Lateral speed in Normal mode and yaw
at partial stick do not, and those are the next things to fix.

![Stick steps against tolerance bands](docs/img/fidelity_steps.png)

Two findings that mattered:

- The DJI controller does not map stick to rate linearly. Half yaw stick gives about a quarter
  of the full yaw rate. Fitting `K · ((1 - e) s + e s³)` to steady flight fixed the heading drift
  and cut the 95th-percentile error 20 s after a reset from 90 m to 32 m.

  ![Fitted stick curves](docs/img/stick_curves.png)

- In the logs the Mini 2 reports Cine mode as `Tripod`. It took a replay that looked wrong to
  find this out.

A later drift study (a faster braking law, speed limits that account for drag) keeps the
open-loop replay within 167 m over 14 minutes, down from 314 m. Details are in
[calibration](docs/calibration.md).

## Limits

The 30 November flight was used both to fit and to check the model, so these numbers show how
well it reproduces its own training data. They are not a held-out validation. I plan to fly a
separate validation flight and run the same report on it. The model assumes a constant wind
and knows nothing about gusts, and the 10 Hz log rate hides the fast attitude dynamics.

## How I checked it

- **NASA check-cases.** Atmospheric cases 1 to 3 of the NESC 6-DoF check-cases
  (NASA/TM-2015-218675) run on the rotating-Earth equations and agree with the published
  participant data: altitude within 5e-6 ft, attitude within the spread of the participants.
  See [the write-up](src/mini2sim/verification/nesc/README.md).
- **Numerical checks.** RK4 converges at fourth order, the quaternion norm drifts by less than
  1e-9 over 60 s, and a torque-free body conserves energy and angular momentum to 1e-8.
- **Fit on known answers first.** Every estimator has to recover known parameters from simulated
  logs with DJI-like noise before I use it on real data.
- **Requirements.** Each requirement in `requirements/*.yaml` is linked to the tests that verify
  it, and CI rebuilds the traceability matrix on every push.

## Running it

```bash
pip install -e ".[dev]"
pytest -m "not slow"
python -m mini2sim.vv.traceability

python scripts/run_identification.py LOG.json --out build/identified.yaml
python scripts/build_calibrated_model.py build/identified.yaml LOG.json --out build/calibrated.yaml
python scripts/run_validation.py build/calibrated.yaml HELD_OUT.json --out build/validation
python scripts/fidelity_report.py build/calibrated.yaml FLIGHT.json
```

The 3D viewer is in `viewer/`. Export a replay with `scripts/export_replay.py`, serve the folder
with `python -m http.server -d viewer 8000`, and render a video with
`node viewer/tools/render_video.js`. Geodetic coordinates are not exported unless you pass
`--geo`.

## Code layout

`core/` dynamics, `env/` atmosphere and turbulence, `vehicle/` rotors, drag, battery and
autopilot, `sim/` simulator and synthetic logs, `logs/` log pipeline, `sysid/` identification,
`validation/` replay and metrics, `perf/` and `montecarlo/` performance, `vv/` requirements
tooling, `viz/` and `viewer/` replay and 3D viewer.

More detail: [equations](docs/equations.md), [vehicle model](docs/vehicle_model.md),
[simulator](docs/simulator.md), [log pipeline](docs/data_pipeline.md),
[system identification](docs/sysid.md), [calibration on real flights](docs/calibration.md),
[validation](docs/validation.md), [performance](docs/performance.md).

## About the development

I built this with Claude Code as a coding assistant. I chose the problem, flew the drone, and
decided what to check and how. The assistant wrote much of the code under the conventions in
[CLAUDE.md](CLAUDE.md) and [docs/CONVENTIONS.md](docs/CONVENTIONS.md), and every claim above is
backed by a test or a script you can rerun.
