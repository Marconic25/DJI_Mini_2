# Simulator and synthetic data (WP4)

Package `mini2sim.sim`. Requirements: SIM-REQ-030..038 (`requirements/wp4.yaml`), LOG-REQ-002/003.

## 1. Architecture

```
 scenario YAML ──► run_scenario ──► Schedule (sticks, mode)       Mini2Vehicle (params YAML)
                                         │                               │
   t_k = k T_ap                          ▼                               │
 ┌───────────────────────────────────────────────────────────────────────▼──────────────┐
 │ Simulator.run                                                                         │
 │                                                                                       │
 │  autopilot tick (ZOH, f_ap = 125 Hz)                  physics step (RK4, dt = 2 ms)   │
 │  ┌────────────────────────────┐   4 motor speed cmds  ┌──────────────────────────┐   │
 │  │ EquivalentAutopilot.step   │ ─────────────────────►│ FusedPlant.derivative    │   │
 │  │ (true state, sticks, mode, │                       │  rotors + airframe drag  │   │
 │  │  rho)                      │◄───── x[0:13] ─────── │  6-DoF EOM (flat Earth)  │   │
 │  └────────────────────────────┘                       │  motor lag               │   │
 │   wind(t, pos) and rho(h) sampled at the tick         │  battery: soc, E_el      │   │
 │                                                       └──────────────────────────┘   │
 │  ground model after every step; quaternion renormalisation after every step          │
 └───────────────────────────────────────────────────────────────────────────────────────┘
        │ truth DataFrame (record_rate_hz, default 100 Hz in scenarios)
        ▼
   SimResult ──► to_flight_log(rate)              noise-free canonical FlightLog
             └─► make_synthetic_log(rate, noise, seed)   noisy / quantised, DJI-like
```

State (19 elements): `x[0:13]` rigid body (`docs/CONVENTIONS.md`), `x[13:17]` motor speeds,
`x[17]` battery state of charge, `x[18]` cumulative electrical energy drawn `E_el` [J]. The
battery states are integrated by the same RK4 step, so energy accounting is exact to the
integrator order.

Modules: `simulator.py` (`Simulator`, `SimResult`), `plant.py` (fused derivative),
`battery.py`, `inputs.py` (schedules, manoeuvre builders, flight-test plan),
`scenario.py` + `scenarios/*.yaml`, `synthetic.py` (sensor model).

## 2. Loop timing

| Item | Value | Note |
|---|---|---|
| physics step `dt` | 2 ms | RK4, 4 derivative evaluations |
| autopilot rate | 125 Hz (8 ms = 4 steps) | zero-order hold of the motor commands; `1/(f_ap dt)` must be an integer (250 Hz also works, 200 Hz is rejected) |
| wind, density | sampled at the autopilot tick | held over the 4 sub-steps; density refreshed at 20 Hz |
| truth recording | physics rate by default, `record_rate_hz` (100 Hz in scenarios) | states at the start of the recorded steps |
| log rate | `to_flight_log(rate_hz)` / `make_synthetic_log(rate_hz)`, 10 Hz typical | samples at `t = k / rate`, SLERP for attitude |

The autopilot dominates the run time (about 75 %); 125 Hz instead of 250 Hz changes the
velocity of a 10 m/s step response by < 0.3 % of the speed (max position difference 0.05 m,
checked while developing; 500 Hz vs 250 Hz differs by 0.01 m/s), the dt-convergence test
(SIM-REQ-038) shows the physics step itself is converged (< 0.02 m between 2 ms and 1 ms).

## 3. Equations (as implemented)

Per rotor `T_i = kT (rho/rho0) w_i^2` (optional inflow term), `Q_i = kQ (rho/rho0) w_i^2` (thrust and torque do not depend on airspeed; the *power* does, see section 5);
airframe `F = -1/2 rho CdA |v_rel| v_rel - k_d (sum w_i) [u_rel, v_rel, 0]`, `v_rel = v_body -
R^T wind`; EOM from `core/eom.py`; motors `dw/dt = (clip(w_cmd) - w)/tau`. See `plant.py`
and `docs/vehicle_model.md`, `docs/equations.md`.

`FusedPlant.derivative` evaluates these with scalar arithmetic (about 12 us instead of
180 us per call). The reference path (`Simulator(fused=False)`: `Mini2Vehicle.forces_moments`
+ `core.eom.rigid_body_derivative`) is kept; SIM-REQ-035 checks equality to 1e-9 relative on
random states (including inflow, centre-of-pressure offset and product of inertia) and 1e-6 m
in a closed-loop run.

Air density: ISA (`env.atmosphere`) at `home_altitude - pos_d` with temperature offset
`atmosphere_dT`; the hover trim of the initial state uses the local density.

## 4. Ground model

Flat ground at `pos_d = 0` (take-off point). After every physics step, if `pos_d >= 0`:

* thrust `sum T_i <= m g` (cannot lift off): **parked** -- `pos_d = 0`, body velocity and rates
  zero, roll and pitch levelled, yaw kept. Infinite-friction landing-gear idealisation, no
  bounce, no attitude rocking. `is_flying = False`.
* thrust `> m g` (take-off, or touchdown with the motors spooled up): only the downward NED
  velocity is clamped to zero and `pos_d = 0`; the vehicle is free to lift off.

The autopilot is unaware of the ground (its integrators wind up while parked) and has no
automatic take-off or landing logic: take-off is a throttle-stick climb, landing a descent
(`takeoff_landing` scenario). There is no ground effect on thrust.

## 5. Battery model

Pack `OCV(soc) = n_cells * f(soc)` (piecewise linear generic 2S LiHV curve in
`vehicle/data/mini2_nominal.yaml`, 8.7 V full, 6.4 V empty, mean 7.70 V so that capacity x mean
voltage = 17.3 Wh as in the DJI spec), internal resistance `R = 0.12 ohm` (assumption):

```
V = OCV - I R,   P_el = V I   =>   I = (OCV - sqrt(OCV^2 - 4 R P_el)) / (2 R)
d soc / dt = -I / (3600 Q_Ah),    P_el = sum_i P_shaft,i(T_i, w_i, V_a, V_p) / eta + P_avionics
```

`P_el` comes from `Mini2Vehicle.electrical_power`, which evaluates the single rotor power model
`RotorPowerModel` (`vehicle/rotor_power.py`, VEH-REQ-010) per rotor at the air-relative velocity of the rigid-body state
(`v_body - R^T wind`; `V_a` along the thrust axis, `V_p` in the rotor plane). The performance trim (`perf/trim.py`) calls the same code.
Per rotor, with `v_h = sqrt(T/(2 rho A))`:

```
P_shaft = max(kappa T v_i + T V_a, 0) + (1 - phi) kQ (rho/rho0) w^3 (1 + k_mu mu^2),   v_i = nu v_h,  mu = V_p / (w R)
```

`nu` is the Glauert inflow `nu sqrt(y^2 + (x + nu)^2) = 1` (`x = V_a/v_h`, `y = V_p/v_h`), blended in descent into the
vortex-ring polynomial fit and below `x = -2` into the windmill-brake solution; `phi` calibrates the model so that hover shaft power is exactly
`4 kQ (rho/rho0) w_h^3`. There is no energy recovery (the induced plus axial part is clamped at 0). Full equations and
parameters (`kappa`, `k_mu`): `docs/performance.md` section 1.2. The old simulator power `sum kQ sigma w^3` is gone, so the
simulated power shows translational lift (minimum power at a positive airspeed, as in the trim) and climb work, and the simulated cruise power agrees with
the trim to within 2 % (PERF-REQ-006). Nominal hover power is unchanged by the calibration. If the demand exceeds `OCV^2/(4R)` the current is
limited (brown-out). No temperature, rate or hysteresis effects; temperature in the synthetic
log is a constant (298.15 K). Energy check (SIM-REQ-032): `E_chem(soc0) - E_chem(soc1) =
E_el + integral(I^2 R) dt` to better than 1 % (it closes to ~1e-8 in practice), where
`E_chem = 3600 Q n integral f(s) ds`. Nominal hover: 35 W, i.e. ~3.3 % soc per minute
(~30 min endurance, spec 31 min).

## 6. Input schedules (`sim/inputs.py`)

`Schedule` = piecewise-linear sticks + piecewise-constant modes, built from `Action`s laid end to
end. Transitions are slew-rate limited (full stick in 0.15 s, the "well under 0.5 s" of the
flight-test plan). Builders: `hold`, `step`, `doublet`, `three_two_one_one`, `ramp`, `cruise`,
`climb`, `turn` (yaw step of `angle/(amp r_max)` seconds), `multi` (free multi-axis) and
`test_plan_actions` (cards FT-01..FT-07 with the hold times of the plan and of WP2's
`tests/logs/synth_log.py`: steps 4 s, throttle/yaw steps 3 s, legs 14 s, climbs 8 s, rests 6-8 s).
`Schedule.segments()` returns truth `Segment`s for the manoeuvres the segmentation detects.
A callable `t -> Sticks` or a table (`Schedule.from_table`) can be used instead.

## 7. Scenarios

```python
from mini2sim.sim.scenario import run_scenario, list_scenarios
from mini2sim.sim.synthetic import make_synthetic_log, SensorNoise

res = run_scenario("cruise_legs_N")  # packaged name, YAML path or dict
truth = res.truth  # full-rate DataFrame
clean = res.to_flight_log(10.0)  # canonical, noise free
log = make_synthetic_log(res, 10.0, SensorNoise(), seed=1)  # DJI-like
log.attrs["truth_params"]  # vehicle parameters, sim and noise settings
```

The YAML schema is documented in the docstring of `sim/scenario.py` (initial condition, mode
schedule, input actions, wind `constant` / `shear` / `dryden` with seed, `vehicle.overrides` to
change truth parameters, rates). Packaged scenarios:

| name | content | length |
|---|---|---|
| `hover_60s` | FT-01, 60 s hover at 30 m, N | 60 s |
| `steps_pitch_N` | FT-02 pitch steps 0.25/0.5/1.0, both signs, N | 74 s |
| `steps_pitch_S` | FT-02 in Sport (0.5, 1.0) | 60 s |
| `cruise_legs_N` | FT-06, four speeds out and back, 2 m/s wind from the west | 258 s |
| `climb_descent` | FT-07, +-1.0 and +-0.5 throttle, 8 s | 70 s |
| `full_test_plan` | all cards FT-01..FT-07 in N and S (76 manoeuvres), input of the sysid | 969 s |
| `free_validation_flight` | FT-09 style: rectangle, figure of eight, climbing turns, spiral, Sport pass; 2 m/s wind + Dryden | 138 s |
| `takeoff_landing` | ground start, climb, hover, descent, landing | 33 s |

Command line: `python -c "from mini2sim.sim.scenario import run_scenario as r; print(r('hover_60s').truth.tail())"`.

## 8. Synthetic-log noise model (`sim/synthetic.py`)

`y = Q(x(t_k - latency) + b(t_k) + n_k)` with white noise `n`, exact-discretisation Gauss-Markov
bias `b` and quantiser `Q`. Defaults (`SensorNoise`):

| Channel | white sigma | bias | resolution (LSB) | justification |
|---|---|---|---|---|
| velocity NED | 0.05 m/s | - | 0.1 m/s | GNSS Doppler noise of a few cm/s; LSB of `osd.xSpeed` (i16/10), `docs/data_pipeline.md` |
| position N/E | 0.25 m | 0.3 m, tau 120 s | none (derived from lat/lon) | fused fix: decimetre scatter plus slow metre-level drift (no RTK) |
| height `-pos_d` | 0.10 m | off | 0.1 m | baro + downward vision; `osd.height` i16/10 |
| roll, pitch | 0.002 rad (0.11 deg) | - | 0.1 deg | IMU-fused attitude; `osd.pitch/roll` i16/10 deg |
| yaw | 0.006 rad (0.34 deg) | - | 0.1 deg | magnetometer-fused heading is noisier |
| sticks | 0 | - | integer counts of `1024 +- 660` (364..1684) | raw u16 range, `docs/data_pipeline.md` mapping |
| battery V / I | 10 mV / 0.1 A | - | 1 mV / 1 mA | ADC noise; mV/mA records |
| battery soc | - | - | 1 % | `chargeLevel` u8 |
| battery fields | sample-and-hold at 2 Hz | | | battery records arrive much slower than the 10 Hz OSD |
| latency | 0 s (state), 0 s (sticks) | | | options `latency_s`, `stick_latency_s`; the unknown OSD vs RC alignment can be injected here |

Also: `batt_temp` constant 298.15 K (0.1 K LSB), `gps_sats` 14, `lat`/`lon` absent (NaN home in
attrs), wind columns absent unless `include_wind=True` (DJI logs have none). The log passes
`validate_flight_log`, has the dtypes of the canonical frame, `attrs['source'] = 'synthetic'`
and `attrs['truth_params']` (vehicle parameter dict, sim and noise settings, seeds).
`SensorNoise.none()` disables everything. Identical `(SimResult, SensorNoise, seed)` give an
identical log (SIM-REQ-033); the simulation itself is deterministic (Dryden seeds, reset at
every run). These are generic values, to be re-tuned against the first real logs.

## 9. Performance

Measured on the 4-core development machine (single thread, Python 3.13, NumPy):

| run | wall |
|---|---|
| 60 s hover (`hover_60s`) | 3.9 s |
| `full_test_plan`, 969 s | 61 s (0.063 s per simulated second) |
| 600 s with Dryden turbulence and legs (SIM-REQ-037, slow test) | ~40 s |
| same at 250 Hz autopilot | ~1.5x slower |

Profile: autopilot step 75 %, fused derivative 20 %, rest of the loop 5 %. Tricks: scalar
arithmetic and hoisted constants in the plant derivative, state in one NumPy vector, the
inputs, modes, truth arrays preallocated, wind and density sampled per autopilot tick.
Further speed-up would have to come from the autopilot (`np.cross`, `np.clip`, `np.isclose`
overheads in `vehicle/autopilot.py` and `mixer.py`).

## 10. Limitations

* The autopilot receives the true state (no estimator); sensor effects exist only in the
  synthetic log, not in the closed loop.
* Wind is sampled once per autopilot tick; Dryden turbulence is frozen-field and takes the
  mean airspeed as a parameter.
* The ground is flat and rigid; no take-off / landing logic in the autopilot; no ground effect.
* The battery has no temperature, rate or ageing effects; the OCV curve and R are generic.
