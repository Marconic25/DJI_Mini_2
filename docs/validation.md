# End-to-end identification and replay validation (WP6a)

Package `mini2sim.validation`; scripts `scripts/run_identification.py`, `scripts/run_validation.py`;
requirements `ID-REQ-006`, `VAL-REQ-003..005` (`requirements/wp6a.yaml`) and the synthetic exercise of
`ID-REQ-001`, `VAL-REQ-001`, `VAL-REQ-002`.

This is the headline experiment of the project: parameters identified from flight logs are put back
into the simulator, which is then driven by the *recorded sticks* of a flight it was not identified
from, and compared with what the aircraft did. No real flights exist yet, so the complete workflow is
demonstrated on synthetic logs of a *perturbed truth vehicle*. **The synthetic numbers show that the
method works and where it is blind; they say nothing about how well the equivalent autopilot
resembles the DJI firmware.** The real thresholds must be re-baselined on real flights
(section 6).

## 1. Methodology

```
 nominal params ──► perturbation ──► TRUTH vehicle (unknown to the identification)
                                         │
              identification flight(s)   │   held-out validation flight
              full_test_plan, wind       ▼   free_validation_flight, wind + Dryden turbulence
                        10 Hz log (noise-free / DJI-like noisy)     10 Hz log (noise-free / noisy)
                              │                                           │
            sysid.identify ───┤                                           │
            to_vehicle_params │                                           │
                              ▼                                           ▼
                identified VehicleParams + wind ──► replay(sticks, modes of the log) ──► metrics, report
```

**Identification vs validation split.** The two flights share nothing but the vehicle: different
manoeuvres (the test plan has isolated steps and straight legs, the free flight has turns, figure of
eight, Sport pass, climbing spirals), different stick histories, turbulence the identification never
saw. The data used for identification is never used for the reported replay errors. (On real data:
fly the plan cards for identification and at least one *casual* flight for validation; do not tune
anything on the validation flights, or hold out a second one.)

**Quantities identified from the logs** (`docs/sysid.md`): drag area and rotor drag, wind, closed-loop
response of every stick channel and mode, battery capacity and resistance, hover power. **Fixed at
nominal** (not observable at 10 Hz): inertia, `kt`, `kq`, motor lag, attitude and rate loops, tilt
limits, OCV curve. In the synthetic study these are *also* unperturbed in the truth, which makes
the study easier than reality (section 7).

### Replay types (`validation.replay.replay`)

| type | call | meaning |
|---|---|---|
| open-loop, full horizon | `window_s=None` | one initialisation at the first airborne sample, then the whole flight |
| windowed | `window_s=H` | re-initialised from the log every `H` s (5, 10, 20 s); error versus time-since-reset is the *error-growth curve* |

Initial state from the log: position, velocity, Euler angles and (via the slope of a 5-sample local
linear fit centred on the window start) body rates, state of charge, motors at hover trim. The fit
averages the measurement noise of the log; `init_samples=1` takes the raw sample. The equivalent
autopilot is **warm-started**: its velocity-loop integrators are set to the steady values that hold
the logged velocity against the modelled drag (`WarmStartAutopilot`). Without this a mid-flight
re-initialisation starts with an artificial braking transient (the I-P loop's integrator is what
supplies the thrust that balances drag); the unit test `test_warm_start_...` checks the effect. The
simulator is fed a **constant wind estimate** (`wind=(north, east)`); turbulence and gusts are unknown
by construction. Sticks are played back piecewise-linearly, modes piecewise-constant; `stick_delay_s`
shifts the stick history to compensate log latency.

### Metrics (`validation.metrics`)

All errors are `simulation - log`: horizontal position `sqrt(dN^2 + dE^2)`, vertical position,
horizontal / vertical velocity, roll, pitch, yaw (wrapped), state of charge, voltage. For each channel:
RMSE, mean, max, median and 95th percentile of the absolute error (`summarize`), and these versus the
horizon in 1 s bins (`error_vs_horizon`).

The requirement statistic is the **window-peak statistic**: the maximum horizontal position error
inside every `H = 20 s` window, then the 95th percentile across the windows. "Error < X m over a 20 s
horizon" means: in 95 % of the windows the error never exceeded X m. Endurance:
`predict_hover_endurance` integrates `d soc/dt = -I(soc, P)/(3600 Q)` at the model's hover power with
its battery; `measured_hover_endurance` extrapolates the SOC slope of a hover log.

## 2. Synthetic study setup

Truth vehicle = nominal parameters with (`synthetic_study.TRUTH_OVERRIDES`):

| parameter | nominal | truth |
|---|---|---|
| CdA (x, y, z) | 0.0065, 0.0080, 0.0200 m^2 | x 1.2 |
| rotor drag `k_d` | 5.0e-6 | x 0.7 |
| mass | 0.242 kg | x 1.05 (0.2541 kg; the *measured* mass is given to the identification) |
| horizontal velocity-loop `wn` | 1.6 rad/s | x 1.2 (1.92) |
| battery capacity | 2250 mAh | x 0.95 |

Identification flight: `full_test_plan` (969 s, all cards FT-01..FT-07 in modes N and S) in a constant
2 m/s wind from 250 deg (towards N 0.684 / E 1.879 m/s). Logs at 10 Hz noise-free (`to_flight_log`) and with
the DJI-like sensor model (`make_synthetic_log`: 0.25 m + 0.3 m drifting position, 0.05 m/s
quantised velocity, 0.1 deg attitude, 2 Hz sample-and-hold battery fields, 1 % SOC). Validation
flight: `free_validation_flight` (138 s: rectangle, figure of eight, translation with climb,
start/stop, Sport pass with a 180 deg turn at 12 m/s, descending spiral) from the same truth,
2 m/s mean wind + Dryden turbulence (W20 = 1.5 m/s). Everything is deterministic (seeds in
`synthetic_study.py`).

Not told to the identification: the truth, the wind; told: the mass, the stick dead-band (0.03, a
documented input), the air density.

## 3. Truth recovery (ID-REQ-001) on the full simulator

Noise-free and noisy (identified from one flight; `std` = 1 sigma reported; z = error / std).
`direct` = the identified quantity is a model parameter, `derived` = a function of model parameters
evaluated on the truth model (`k_lin = k_d * sum(omega_hover)`; hover power from the truth model in the
scenario wind).

| quantity | kind | truth | noise-free: error [%] (z) | noisy: identified +- sigma | noisy: error [%] (z) |
|---|---|---|---|---|---|
| CdA_x [m^2] | direct | 0.00780 | -0.56 (-0.4) | 0.00776 +- 0.00011 | -0.46 (-0.3) |
| k_lin = k_d sum(omega_hover) [N/(m/s)] | derived | 0.01401 | +0.55 (0.1) | 0.01406 +- 0.00055 | +0.12 (0.0) |
| wind north [m/s] | direct | 0.684 | +0.03 (0.0) | 0.689 +- 0.011 | +0.72 (0.5) |
| wind east [m/s] | direct | 1.879 | +0.24 (0.1) | 1.874 +- 0.031 | -0.28 (-0.2) |
| battery capacity [Ah] | direct | 2.1375 | 0.00 (0.0) | 2.135 +- 0.011 | -0.12 (-0.2) |
| R_int [ohm] | direct | 0.1200 | -0.90 (-0.9) | 0.1181 +- 0.0017 | -1.55 (-1.1) |
| hover power [W] | derived | 37.79 | +0.19 (2.0) | 37.81 +- 0.09 | +0.06 (0.2) |
| N max speed K, cruise [m/s] | direct | 10.0 | -0.00 (0.0) | 9.996 +- 0.050 | -0.04 (-0.1) |
| N pitch K, steps [m/s] | direct | 10.0 | **-4.98** (-1.7) | 9.66 +- 0.25 | **-3.40** (-1.4) |
| N roll K, steps [m/s] | direct | 10.0 | **-5.12** (-2.1) | 9.43 +- 0.24 | **-5.75** (-2.4) |
| N climb K_up / K_dn [m/s] | direct | 3.0 / 3.0 | +0.60 / -0.24 | 3.023 +- 0.028 / 2.973 +- 0.028 | +0.77 / -0.92 (0.8 / -1.0) |
| N yaw K [rad/s] | direct | 1.0472 | +0.27 (0.5) | 1.050 +- 0.006 | +0.27 (0.5) |
| S max speed K, cruise [m/s] | direct | 16.0 | -0.30 (-0.6) | 15.94 +- 0.08 | -0.38 (-0.8) |
| S pitch K, steps [m/s] | direct | 16.0 | -4.06 (-1.5) | 15.61 +- 0.44 | -2.44 (-0.9) |
| S roll K, steps [m/s] | direct | 16.0 | **-8.25** (-2.1) | 14.58 +- 0.60 | **-8.85** (-2.4) |
| S climb K_up / K_dn [m/s] | direct | 5.0 / 3.5 | +1.17 / +2.21 | 4.961 +- 0.043 / 3.515 +- 0.034 | -0.79 / +0.44 (-0.9 / 0.5) |
| S yaw K [rad/s] | direct | 2.2689 | +0.11 (0.1) | 2.271 +- 0.017 | +0.11 (0.1) |

(The table is the full plan, 969 s. The reduced plan of the fast tests identifies the same quantities
with larger sigma, e.g. `k_lin` +- 4 %.)

Reading the table:

* All strict quantities are within 5 % (noise-free) and within 3 sigma, 85 % of them within 2 sigma
  (noisy) -- asserted by `tests/sysid/test_end_to_end.py`.
* **K from the step fits** (`(steps)` rows) is biased by -3 ... -9 % with an understated sigma
  (2 sigma errors): the 4 s steps end before the velocity has settled at full stick, so `K` is an
  extrapolation that trades against `wn` and the acceleration limit. The test only requires < 10 %.
  The **cruise steady-state gain** (`cruise` rows, 12-14 s legs) is exact to 0.05 % and is what
  `to_vehicle_params` uses. This matters: replaying with the step-fit `K` gave a 3x larger position
  error than with the cruise `K`.
* Yaw `tau` is at its bound (warnings in the result): the yaw-rate loop (8 rad/s) is too fast for 10 Hz.
  Its `K` (yaw-rate limit) is well determined.

**Effective parameters** (velocity-loop `wn`/`zeta`, horizontal acceleration limit) have no truth
value in the model; the closed-loop equivalent is compared instead (ID-REQ-006). Both vehicles fly the
same sticks in calm air; table = error of the identified vehicle's velocity relative to the truth's
response peak:

| case | peak of the truth response | identified vehicle: peak error / RMS error [% of peak] (noisy / noise-free log) | nominal vehicle |
|---|---|---|---|
| pitch step 0.5 (N) | 4.83 m/s | 5.0 / 1.9 and 6.2 / 2.0 | 7.4 / 3.2 |
| roll step 0.5 (N) | 4.83 m/s | 4.4 / 1.8 and 6.1 / 1.9 | 7.6 / 3.2 |
| throttle step 0.5 (N) | 1.45 m/s | 0.9 / 0.5 and 1.0 / 0.4 | 0.1 / 0.04 |
| yaw step 0.5 (N) | 0.74 rad/s | 0.3 / 0.1 | 0.0 |

(The vertical and yaw channels are insensitive to the perturbation: those loops were not perturbed.)

and the equivalent first-order time constant `tau_eq` (mean residence time) measured on a noise-free
small step of the *truth simulator* against the identified value:

| channel | truth (simulator, noise-free small step) | identified, noise-free log | identified, noisy log |
|---|---|---|---|
| pitch | 1.021 s | 1.03 +- 0.06 | 1.06 +- 0.07 |
| roll | 1.023 s | 1.07 +- 0.08 | 1.06 +- 0.07 |
| throttle | 0.639 s | 0.644 +- 0.012 | 0.643 +- 0.008 |

The identified `wn` of the horizontal loop (1.76 +- 0.05, truth parameter 1.92) is 8 % low: the true
loop has an additional attitude/rate-loop lag, the identified second-order model absorbs it into a
lower effective bandwidth -- which is exactly why it is called effective. The acceleration limit is
identified as the *achieved* limit (3.7 vs 4.0 commanded) for the same reason.

### Findings and fixes in `sysid/` (bugs / model-structure effects revealed by this test)

1. **Heading-frame drag model biased by tilt geometry** (CdA -6 %, `k_lin` +10 %): the vehicle's drag is
   along body axes; fixed by `drag_body_axes` (CdA then within 1 %).
2. **Stick dead-band** (0.03 in the autopilot) was ignored by the step model: K biased low for mixed
   amplitudes; new input `response_stick_deadband`.
3. **K from step fits unreliable** (above): new `cruise_speed_gain`, preferred in the mapping.
4. **`R_int` biased -4 ... -10 % on noisy logs (3-4 sigma, optimistic sigma)**: errors-in-variables on the
   noisy, sample-held current; fixed by an instrumental-variable estimate (lagged current).

Details in `docs/sysid.md` section 7. Existing sysid tests pass; one assertion was changed
(`test_mapping_to_vehicle_params`: the generator's cruise legs fly 10 m/s per unit stick while its
steps use K = 11; the cruise value is now preferred).

## 4. Replay results on the held-out flight

Held-out `free_validation_flight` (138 s, noisy 10 Hz log), replayed with the **identified**
parameters and the identified wind (0.69 / 1.87 m/s N/E). Horizontal position error [m]:

| window | windows | RMSE | median | p95 | window peak p50 | **window peak p95** | worst window |
|---|---|---|---|---|---|---|---|
| 5 s | 28 | 1.08 | 0.51 | 1.89 | 1.11 | 4.38 | 7.49 |
| 10 s | 14 | 0.67 | 0.53 | 1.20 | 1.25 | 1.77 | 1.84 |
| 20 s | 7 | 0.70 | 0.57 | 1.26 | 1.32 | **1.84** | 1.84 |
| full flight, open loop | 1 | 0.75 | 0.55 | 1.35 | 2.68 | 2.68 | 2.68 |

Other channels, 20 s windows (RMSE / p95): vertical position 0.12 / 0.24 m, horizontal velocity
0.22 / 0.44 m/s, vertical velocity 0.06 / 0.11 m/s, roll 0.9 / 2.2 deg, pitch 1.4 / 2.8 deg, yaw
0.6 / 1.2 deg, state of charge 0.4 / 0.8 percentage points, voltage 25 / 46 mV.

Where the error comes from (p95 of the window peak [m]; columns of the report table):

| window | nominal params, no wind | identified params + wind (above) | identified, noise-free reference log | truth params + true mean wind, noise-free (floor) |
|---|---|---|---|---|
| 5 s | 4.59 | 4.38 | 4.11 | 3.95 |
| 10 s | 2.20 | 1.77 | 1.10 | 0.78 |
| 20 s | 2.13 | 1.84 | 1.30 | 0.88 |
| full, open loop | 5.28 | 2.68 | 2.52 | 1.12 |

* The **floor** (last column) is the unmodelled turbulence alone; **identified minus floor** is
  parameter error plus the noise of the reference log (compare columns 3 and 4: noise of the log
  0.5 m at 20 s). Identified minus truth parameters on the noise-free log is only +0.4 m at 20 s, +1.4 m
  open loop.
* The identification pays off mainly in the **open-loop** replay (5.3 m -> 2.7 m) and in
  the velocity (wind, effective bandwidth, drag). For 10-20 s windows the nominal model already
  does reasonably because the vehicle regulates ground velocity: the perturbations of this truth (drag,
  mass, capacity, 20 % bandwidth) change the *response*, not the commanded speed, and the mode speed
  limits `K` are not perturbed.
* **Error growth is flat after the first seconds**: the velocity-commanded aircraft does not accumulate
  position error like a ballistic model; error follows the stick history (the largest values,
  1.8 m, occur in the Sport pass at 12 m/s, t ~ 88-110 s, in the 90 deg start/stop manoeuvres and the
  180 deg turn). The 5 s windows are the worst because of their *initial* error: the window that starts
  in the middle of the Sport 180 deg turn (12 m/s, 100 deg/s yaw rate) reaches 7.5 m after 5 s with
  truth parameters too (6.9 m), so it is an initialisation limit, not a parameter error.
* Figures: `build/validation/error_vs_horizon.png`, `trajectory_H20.png`, `window_peaks.png`,
  `parameters.png` (not committed; regenerate with `scripts/run_validation.py --synthetic-demo`).

## 5. Hover endurance (VAL-REQ-002 on synthetic data)

Synthetic hover of the truth vehicle (calm air, SOC 60 %, 1 % quantised) over 150 s; the time for
the SOC to drop by 8 percentage points is extrapolated from the SOC slope of that noisy log and
compared with the model prediction for the same interval:

| model | hover power | predicted time | measured | error |
|---|---|---|---|---|
| identified (capacity from coulomb counting, `drive_efficiency` from the hover power) | 37.74 W | 115.6 s | 115.2 s | **+0.3 %** |
| nominal | 35.29 W | 131.1 s | 115.2 s | +13.8 % |

VAL-REQ-002 (within 10 %) passes with the identified model and would fail with the nominal one. The
slow test repeats it for the full pack: hover simulated from 100 % to the 20 % reserve
(about 19.7 min with the truth parameters; the test asserts the identified model within 10 % of the simulated time, and capacity and hover power are identified to 0.2 %, so about 1 % is expected; the nominal model would predict 22.3 min, +13 %). Caveat: the truth shares the nominal OCV curve and internal resistance with the model, so only
capacity and hover power are tested.

## 6. Requirements, thresholds and what must be re-baselined

| ID | status | what is tested now | on real flights |
|---|---|---|---|
| ID-REQ-001 | baseline | section 3 (fast reduced plan, slow full plan) | repeat with the real campaign's logs: no truth, so only self-consistency (bootstrap, residuals) |
| ID-REQ-006 | baseline | closed-loop equivalence of effective parameters | the same comparison is impossible (no truth); replay error replaces it |
| **VAL-REQ-001** | **tbd** | machinery only: horizon curves, window statistic | threshold X to be set from the first real campaign |
| VAL-REQ-002 | tbd | hover SOC slope vs model on synthetic hover | needs a real hover to low SOC |
| VAL-REQ-003 | baseline (synthetic) | 20 s windows, p95 of window peak < 3.0 m | not applicable |
| VAL-REQ-004 | baseline | truth + exact mean wind on noise-free log: < 1.5 m / 0.6 m RMS | not applicable |
| VAL-REQ-005 | baseline | report + CLI | - |

**VAL-REQ-003's 3.0 m is provisional and synthetic.** It was set with ~60 % margin over the measured
synthetic result (1.84 m: 95th percentile of the 7 window peaks of the noisy-log replay; 1.3 m against the noise-free log, 0.88 m with the truth parameters); it is *not* a proposal for VAL-REQ-001, whose text ("TBD m") and `tbd` status are unchanged
and stay `NOT EVALUATED` in the report unless `--threshold` is passed. Reasons it must be re-baselined:
the synthetic truth shares the autopilot *structure* with the model (real: closed firmware with
estimator, expo, brake logic), turbulence is Dryden at one intensity, the sensor noise model is generic,
and the identification wind equals the validation wind. Expect the real error to be larger, and set X
from the distribution of window peaks observed on at least two held-out flights (e.g. the 95th
percentile with a margin and a statement of the flights it is based on).

## 7. Limitations (honest list)

* **Closed-loop equivalence.** Truth and model have the same equivalent-autopilot structure; the
  synthetic result cannot detect structural mismatch with the DJI firmware. Only the *closed-loop*
  response is identified, not the firmware gains.
* **10 Hz and GNSS-based velocity.** Attitude and rate loops (5-20 rad/s), motor lag, and yaw-rate lag
  are not observable (yaw `tau` at its bound); they stay nominal. A latency between sticks and state
  looks like a delay (`stick_delay_s` is provided, not estimated).
* **No estimator modelled.** The simulated autopilot uses the true state; real logs contain the
  aircraft's *estimated* state (with latency and noise), which is also what the replay is compared with.
* **Wind.** One constant mean wind per flight from the cruise legs; the validation flight is assumed
  to have the same mean wind (CLI: `--wind` overrides). Turbulence, shear and gusts are unknown to the
  replay and are the dominant error in the synthetic study.
* **Reference noise.** The position of the log has 0.25 m noise and 0.3 m drift; the initial condition
  of every window inherits it, so replay error against a noisy log has a floor of about 0.4-0.5 m
  (compare the noise-free column in section 4).
* **Short windows are initialisation-limited.** 5 s windows that start in the middle of an aggressive
  turn (12 m/s in Sport) show up to 7.5 m: initial rates and the autopilot's internal state are only
  approximately known. The p95 of 5 s windows is therefore dominated by a few start conditions.
* **Truth perturbation is limited** to the parameters listed in section 2; inertia, `kt`, OCV, motor
  lag, tilt limits are identical in truth and model, so errors in them are not tested.
* **Endurance** uses the model's battery (nominal OCV curve and resistance, which equal the truth's):
  an easier test than reality, where the OCV curve and capacity under load differ.
* The stick dead-band is an input (0.03 here); on real data it is unknown (`--deadband`).

## 8. Procedure for real flights

1. Weigh the aircraft ready to fly (`--mass`). Fly the plan of `docs/flight_test_plan.md` on a calm day
   (identification flight(s)), plus one endurance hover to ~25 % SOC and **at least two casual
   flights** with turbulence/gusts for validation. Decode with `scripts/decode_dji_log.sh`.
2. Check conventions with `mini2sim.logs.dji.diagnose_conventions` on a cruise leg (stick signs, units).
3. Identify:
   `python scripts/run_identification.py id_flight.json --mass 0.2xx --deadband 0.0 --boot 50 --out build/identified.yaml`
   and read the warnings (poorly determined parameters are not mapped). Inspect `drag.chi2_red`,
   the wind estimate and the `mapping` list in the YAML (direct / effective / skipped).
4. Validate on the held-out flights:
   `python scripts/run_validation.py build/identified.yaml casual1.json casual2.json --wind N E --out build/validation`
   Look at the error-growth curve first; if windows start badly, check `--stick-delay`.
5. First campaign: do **not** pass `--threshold`; record the distribution of the 20 s window peaks per
   flight and write the number and the flights it is based on into `requirements.yaml` (VAL-REQ-001
   `status: baseline`, with rationale). From then on pass `--threshold X`.
6. Endurance: `--endurance-log hover.json` for VAL-REQ-002 (10 %).
7. Never use a validation flight for identification afterwards without holding out another one.

## 9. Usage

```python
from mini2sim.sysid import identify, to_vehicle_params
from mini2sim.validation import replay, replay_horizons
from mini2sim.validation.metrics import summarize, window_peak_statistic, error_vs_horizon

res = identify([log_id], mass_kg=0.249, config=...)
params = to_vehicle_params(res, base)
wind = (res.drag.wind[0][0].value, res.drag.wind[0][1].value)
r = replay(log_val, params, wind, window_s=20.0)  # ReplayResult: .sim, .ref, .error, .horizon
window_peak_statistic(r, "pos_h", 95.0)  # the requirement statistic [m]
```

Command line (all paths relative to the repository root; `PYTHONPATH=src` if not installed):

```
python scripts/run_identification.py --make-demo-logs build/demo --plan reduced
python scripts/run_identification.py build/demo/identification_flight.csv --mass 0.2541 \
       --deadband 0.03 --out build/identified.yaml
python scripts/run_validation.py build/identified.yaml build/demo/validation_flight.csv \
       --windows 5 10 20 --out build/validation
python scripts/run_validation.py --synthetic-demo --out build/validation      # whole study, ~3 min
```

The synthetic demo writes `build/validation/report.md` and the figures `trajectory_H5/H10/H20/full.png`,
`error_vs_horizon.png`, `window_peaks.png`, `parameters.png` (git-ignored). Tests:
`pytest -m "not slow"` runs the reduced study (~1 min); `pytest -m slow tests/validation tests/sysid/test_end_to_end.py`
runs the full plan, the 138 s flight, the full endurance and the CLI round trip (~10 min).
