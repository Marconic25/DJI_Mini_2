# DJI Mini 2 flight simulator

I wanted to know how well a physics-based simulator can reproduce a small consumer drone if
all you have is its own flight logs. This repository is my attempt: a six-degree-of-freedom
simulator of a DJI Mini 2, with its parameters fitted from 11 real flights (96 minutes of logs). The question behind it: how much of an
aircraft can its own logs reveal? This is close to the hardest case, a closed-loop drone with no
motor commands and a 10 Hz log.

![The logged flight (black) next to the simulator driven by the same stick inputs (blue)](docs/img/replay.webp)

The black drone is what the log says happened. The blue one is the simulator: it starts from the
logged state, then gets only the recorded sticks, flight mode, camera angle, battery charge and one
wind estimated beforehand. Every 20 seconds it restarts from the log. This is one minute of Normal
free flying of 23 December that was not used in the fit (other parts of the same flight were). It
was chosen because it is lively: the three windows peak at 4.4, 2.9 and 5.0 m. Sport mode does much
worse, see [below](#how-well-the-model-predicts).

## What it does

- Integrates the rigid-body equations with quaternions and RK4, on a flat Earth for the drone
  and on a rotating WGS-84 Earth for verification.
- Models rotor thrust and power, body drag, battery and a simple version of the DJI autopilot in
  its three modes (Cine, Normal, Sport).
- Reads DJI flight logs (decoded with `dji-log-parser`), cuts them into manoeuvres and fits the
  model parameters, with uncertainty.
- Measures a performance map from flight: power against airspeed, best-endurance and best-range
  speed, drag area and speed derivatives.
- Designs a test in simulation before it is flown: what is identifiable, and how long to fly.
- Replays a real flight in the simulator and measures the error.

## What the logs can and cannot tell

The autopilot closes the loop: the log holds the pilot's sticks and the aircraft state, and no
motor command. Steady flight and the translational dynamics are observable, because attitude and
velocity are both logged. Rotational derivatives are not: that needs motor commands and an IMU at
100 Hz or more. The [test design study](docs/test_design.md) shows this in simulation.

## Performance measured in flight

Speed sweep with reciprocal legs, so that wind and drag can be told apart. Uncertainties are
U95 (about 95 %).

| Quantity | Value |
|---|---|
| Hover electrical power | 34.4 W |
| Minimum electrical power | 32 ± 2 W |
| Best-endurance speed | 4.3 m/s (95 % interval: below 5.9) |
| Best-range speed | 10.5 m/s (95 % interval: above 10.0) |
| Parasitic drag area CdA | 0.0038 ± 0.0011 m² |
| Linear rotor drag | 0.063 ± 0.006 N/(m/s) |

![Electrical power against airspeed, measured points and fitted curve](docs/img/power_curve.png)

The points come straight from the flight, battery voltage times current against airspeed; the
simulator is not used.

Checks that failed, and are reported as failed:

- The best-endurance speed predicted before the flight was 6.4 m/s. At 10 m/s the aircraft needs
  18 % more power than the nominal model said. The measured drag closes about half of that gap.
- The speed derivative `X_u` was estimated in two ways, from the slope of the drag curve and from
  transients with the stick as instrumental variable. They agree from 10 m/s up and differ by
  18 to 24 % at 2, 6 and 8 m/s. The built-in check of the second method (it must return gravity)
  is within 4 % up to 4 m/s and fails above.

Method and limits: [performance map](docs/performance_map.md),
[translational derivatives](docs/translational_derivatives.md).

## How well the model predicts

The simulator gets the logged sticks, mode, camera angle and battery charge, restarts from the
logged state every 20 s, and the largest horizontal error of each window is scored. The limits
were written first: median 3.5 m and 95th percentile 10 m.

| Test, on flights kept out of the fit | Median / 95th percentile | Verdict |
|---|---|---|
| Cine, 23 December | 1.7 / 4.1 m | passed |
| Normal, 23 December | 3.4 / 5.9 m | passed, by 0.1 m |
| Sport, 23 December | 12.7 / 18.0 m | not passed |
| Sport, blind, 24 December | 12.2 / 21.8 m | not passed |
| Sport, blind, 26 December | 13.8 / 27.8 m | not passed |
| Normal, blind, 26 December | 4.7 / 7.4 m | not passed |

The 23 December flights never entered the fit of the parameters, but the model structure was
chosen while they did, and they were scored more than once. The blind flights were decoded after
model, wind and scoring script had been frozen, and scored once. In Sport the model holds for a
few seconds, not for 20. Most of the error is heading and a slow drift, probably wind.

![Stick steps against tolerance bands](docs/img/fidelity_steps.png)

Stick steps with the current model (fitted on 24 December) against FAA-style tolerance bands. These
are 16 steps from November flights, the same ones the first model was tested on, where four failed.
All 16 pass now, and 50 of 53 steps in those flights. **This is not a validation:** the November
flights are in the fit, and the wind of each flight was fitted too. On flights kept out of the fit
there are only 6 clean steps; all pass, which is too few to conclude much. The history of the
changes is in [calibration](docs/calibration.md).

## Limits

- No motor commands: rotational derivatives are not identifiable.
- The 10 Hz log loses part of short stick taps.
- Wind is estimated from the aircraft itself, and the current sensor accuracy is assumed.
- One airframe.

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

python scripts/check_flight_log.py LOG.json
python scripts/run_test_design.py
python scripts/run_performance_map.py LOG.json --mass 0.242
python scripts/run_translational.py LOG.json --mass 0.242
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
[validation](docs/validation.md), [performance](docs/performance.md),
[performance map](docs/performance_map.md), [test design](docs/test_design.md),
[translational derivatives](docs/translational_derivatives.md),
[flight-day runbook](docs/flight_day_runbook.md).
