# Phase 1 Plan — From real flights to a validated 6-DoF simulator

## Goal

Build a **6-DoF flight simulator of the DJI Mini 2**, whose parameters are
**identified from real flight logs**, and whose credibility is established by a
**requirements-driven verification & validation (V&V)** process:

1. *Verification* — the equations of motion are solved correctly
   (NASA NESC 6-DoF check-cases, analytical invariants, convergence tests).
2. *Identification* — physical and closed-loop parameters are estimated from
   dedicated flight-test manoeuvres, with uncertainty.
3. *Validation* — the identified model, driven by the **recorded stick inputs**,
   reproduces **held-out flights** within stated tolerances.
4. *Performance* — hover power, power-vs-speed, best-endurance / best-range
   speed, wind penetration, with Monte Carlo dispersions.

Every claim is a requirement with an ID, a test, and a row in an auto-generated
traceability matrix.

Out of scope for phase 1: SIL/HIL, C++ ports, virtual-stick control, custom
hardware.

## Key constraints and how we handle them

| Constraint | Consequence | Mitigation |
|---|---|---|
| DJI firmware is closed | No raw IMU, no motor commands, inner loops unknown | Model the flight controller as an **equivalent closed-loop autopilot** (stick → velocity/rate command → cascaded loops); identify its closed-loop dynamics, not its gains |
| Logs ≈ 10 Hz, GPS-based velocity | Fast attitude dynamics are poorly observable | Identify slow/medium dynamics (velocity, climb, yaw rate, drag, power); state the bandwidth limit explicitly in `model_limitations.md` |
| Logs v13+ are AES encrypted | Need DJI keychain | Use `dji-log-parser` (Rust CLI) with the user's DJI developer API key, offline; the repo only ingests its JSON/CSV output |
| No flights recorded yet | Can't develop sysid on real data | Develop everything on **synthetic logs** produced by the simulator with known "truth" parameters + realistic noise/quantisation/10 Hz sampling. A sysid method is accepted only if it recovers truth on synthetic data (this is itself a requirement) |

## Architecture

```
src/mini2sim/
  core/        quaternion & frame utils, RigidBodyState, 6-DoF EOM, integrators
  env/         ISA atmosphere, gravity, wind (constant, shear, Dryden turbulence)
  vehicle/     params (YAML), rotor+motor model, airframe drag, mixer,
               equivalent DJI autopilot (modes C/N/S)
  sim/         Simulator (fixed-step loop, input schedules, logging),
               scenarios (YAML), synthetic log generator
  logs/        canonical FlightLog schema, dji-log-parser adapter,
               preprocessing (geodetic->NED, resampling, segmentation)
  sysid/       hover/thrust, drag (tilt vs speed), closed-loop responses,
               battery/power model, end-to-end pipeline
  validation/  log replay (recorded sticks -> sim), error metrics, report
  perf/        performance analysis (power curve, endurance/range, wind)
  montecarlo/  parameter dispersions, envelopes
  vv/          requirements loader, pytest `req` marker plugin,
               traceability matrix generator
  verification/nesc/  NESC atmospheric check-cases harness (WGS-84, rotating Earth)
```

Conventions (frames, units, state layout, log schema) are fixed in
[`CONVENTIONS.md`](CONVENTIONS.md) and are binding for all modules.

## Work packages

The work is split so independent packages can be built in parallel.

### Wave 0 — Foundations (done before agents start)
- Repo skeleton, `pyproject.toml`, CI (ruff + pytest), `CLAUDE.md`.
- Binding contracts: `core/state.py`, `logs/schema.py`, `vehicle/params.py`,
  `vv` requirement marker + `requirements/requirements.yaml` seed.

### Wave 1 — parallel
**WP1 Core & environment** (`core/`, `env/`, `verification/nesc/`)
- Quaternion algebra, DCMs, Euler 3-2-1, normalisation.
- Flat-Earth NED rigid-body EOM with body-frame forces/moments.
- Integrators: fixed-step RK4 (+ quaternion renormalisation), adaptive via SciPy.
- ISA/US-1976 atmosphere (0–11 km), constant gravity; wind: constant, power-law
  shear, Dryden turbulence (MIL-HDBK-1797 low-altitude form).
- Separate WGS-84 rotating-Earth EOM used only for the NESC harness.
- NESC atmospheric cases 1, 2, 3 (and 4–8 if time permits). If reference CSVs
  cannot be fetched automatically, fall back to analytical solutions
  (dragless drop: closed form; tumbling brick: conservation of energy and of
  inertial angular momentum) and document it.
- Tests: invariants, RK4 4th-order convergence, NESC comparisons.

**WP2 Flight logs** (`logs/`, `docs/flight_test_plan.md`, `docs/data_pipeline.md`)
- Adapter from `dji-log-parser` JSON output to the canonical `FlightLog`.
  Field names must be verified against the crate source (docs.rs) and
  documented in a mapping table.
- Geodetic → local NED (WGS-84, origin = home point), unit conversion,
  stick normalisation to [-1, 1], resampling to a uniform grid,
  quaternion-safe attitude interpolation.
- Automatic segmentation into manoeuvres: hover, stick steps (per axis),
  constant-speed cruise legs, constant climb/descent.
- Flight-test plan document: manoeuvre cards, conditions, safety/regulatory
  notes (EU/CH open category A1, C0), what each manoeuvre identifies.
- Tests on hand-written JSON fixtures.

**WP3 Vehicle model** (`vehicle/`)
- Rotor: T = k_T ω², Q = k_Q ω², first-order motor lag, saturation.
- Airframe drag: quadratic parasitic drag + linear rotor (induced) drag.
- Mixer for X-quad, FRD body frame.
- Equivalent autopilot: mode-dependent limits (C/N/S), stick → horizontal
  velocity command (NED, yaw-relative), vertical speed, yaw rate; cascaded
  velocity → attitude → rate loops; tilt limit; position hold at zero stick.
- Nominal parameters `mini2_nominal.yaml` from public specs + geometric
  estimates (inertia from a point-mass breakdown), each with source/comment.
- Tests: hover trim exists and is consistent, mixer inverse, limits respected.

### Wave 2 — integration (depends on Wave 1)
**WP4 Simulator & synthetic data** (`sim/`)
- `Simulator` combining WP1+WP3: fixed-step, stick input schedules, outputs a
  `FlightLog` (same schema as real data) at a chosen rate.
- Scenario YAML (initial conditions, wind, input schedule, mode).
- Synthetic log generator: downsample to 10 Hz, GPS-like noise, quantisation,
  latency — so synthetic logs are indistinguishable in format from real ones.
- Example scenarios = the manoeuvres of the flight-test plan.

**WP5 System identification** (`sysid/`)
- Hover: hover power, thrust coefficient consistency with mass.
- Drag: steady cruise legs → tilt angle vs airspeed → C_D·A and rotor drag,
  wind estimated jointly from opposite-heading legs.
- Closed-loop responses: stick steps → velocity / climb rate / yaw rate,
  fit first/second-order models (τ, ω_n, ζ, rate limits) with confidence
  intervals (least squares + bootstrap).
- Power model: electrical power vs speed and climb rate.
- Pipeline: FlightLog(s) → identified parameter YAML with uncertainties.
- Acceptance: recovers synthetic truth within tolerance (requirement).

### Wave 3 — V&V, performance, reporting (depends on Wave 2)
**WP6 Validation & performance** (`validation/`, `perf/`, `montecarlo/`)
- Replay: drive the identified simulator with recorded sticks, compare
  position/velocity/attitude/battery against held-out logs; metrics (RMSE,
  max error, error growth vs horizon).
- Performance: power curve, best-endurance and best-range speeds, endurance
  vs payload/temperature/wind, wind-penetration limit per mode.
- Monte Carlo over the identified parameter covariance → envelopes.

**WP7 V&V tooling & docs** (`vv/`, `docs/`, README)
- Traceability matrix (requirement → tests → status) generated in CI as
  Markdown/HTML artifact.
- `docs/equations.md` (EOM derivation, frames), `docs/model_limitations.md`,
  auto-generated validation report with figures.
- Final README: problem, method, results figures, how to reproduce.

## Requirements (seed — see `requirements/requirements.yaml`)

| ID | Statement (short) |
|---|---|
| SIM-REQ-001 | Quaternion norm drift < 1e-9 over 60 s at dt = 1 ms |
| SIM-REQ-002 | RK4 shows 4th-order global convergence on a torque-free rotation |
| SIM-REQ-003 | Torque-free rigid body conserves energy and inertial angular momentum (rel. error < 1e-8 over 60 s) |
| SIM-REQ-010 | NESC atmospheric cases 1–3 matched within the tolerances in `verification/nesc` |
| SIM-REQ-020 | ISA atmosphere matches tabulated values (0–11 km) within 0.1 % |
| VEH-REQ-001 | A hover trim exists for nominal parameters with throttle margin ≥ 30 % |
| VEH-REQ-002 | Autopilot respects mode limits (horizontal speed, climb/descent rate, tilt) |
| LOG-REQ-001 | Parser maps every field in the mapping table with correct units and frames |
| LOG-REQ-002 | Segmentation detects all manoeuvres in synthetic test-plan logs |
| ID-REQ-001 | Sysid recovers synthetic truth parameters within 5 % (noise-free) / within 2σ (noisy) |
| VAL-REQ-001 | On held-out real flights, horizontal position error < TBD m over a 20 s replay horizon |
| VAL-REQ-002 | Predicted hover endurance within 10 % of measured |
| PERF-REQ-001 | Best-endurance and best-range speeds reported with 95 % intervals |

TBD values are fixed after the first real flight campaign and are themselves
recorded in the requirements file with rationale.

## What the user does in parallel

1. Request a DJI developer account and API key (for log decryption).
2. Measure mass on a scale; measure arm length and propeller diameter.
3. Optional ground test: bifilar pendulum for yaw inertia.
4. Fly the flight-test plan (WP2 document) on a calm day; export the
   `DJIFlightRecord_*.txt` files.

## Definition of done (phase 1)

- CI green: lint, tests, traceability matrix with every requirement covered.
- NESC check-cases passing.
- Sysid demonstrated on synthetic data, then applied to real flights.
- Validation report on held-out real flights, limitations stated honestly.
- README a reviewer understands in 2 minutes.
