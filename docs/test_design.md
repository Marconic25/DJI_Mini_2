# Designing the flight test in simulation

Module `mini2sim.perf.test_design`, script `scripts/run_test_design.py`, tests
`tests/perf/test_test_design.py`.

```bash
PYTHONPATH=src python scripts/run_test_design.py --out build/test_design     # ~10 min on 4 cores
PYTHONPATH=src python scripts/run_test_design.py --seeds-a 8 --seeds-b 4     # quick look
```

Outputs go to `build/test_design/`: `results.json`, `vbe_vs_leg_duration.csv`,
`derivative_uncertainty.csv` and the two figures, which are copied below.

Before flying, the simulator stands in for the aircraft. I fly the planned manoeuvres in it many
times, with wind, turbulence and logger noise, and run the same analysis I will run on the real
log. The spread of the answers shows how good the real test can be, and the difference between
the mean answer and the model's true value shows the bias of the method. Both are known here
because the simulator's "truth" is known.

All numbers use the nominal parameter file. They describe the method and the instrumentation,
not the real aircraft.

## A. How long should each steady leg of the speed sweep be?

### Method

* **Flight.** Level legs at 2, 4, ..., 14 m/s ground speed, each flown north and then south
  (reciprocal pair), Sport mode, 30 m height. Each leg starts at the commanded speed. The first
  10 s are discarded while speed and power settle. Then up to 30 s of steady flight follow.
* **Environment.** Constant 3 m/s wind from a random direction (a new direction for every Monte
  Carlo run), plus light Dryden turbulence (MIL-F-8785C, W20 = 3 m/s, so sigma_u is about
  0.5 m/s).
* **Log.** DJI-like 10 Hz synthetic log (`sim/synthetic.py`). Battery voltage and current are
  refreshed at 2 Hz with noise and LSBs, and power is computed as `P = V I`.
* **Estimator** (self-contained, independent of `perf/flight_map.py`):
  1. Per leg, take the mean power and its standard error. The standard error is corrected for
     autocorrelation (integrated autocorrelation time with Sokal's window), so
     `n_eff = n / tau`.
  2. *Pair average* (the simple method): average the two legs of a pair and plot the result
     against ground speed. This cancels the along-track wind to first order.
  3. *Wind fit*: fit all 14 legs together, with `P(V_a)` where `V_a = |V_g t - W|` and the wind
     `W` estimated from the out/back power asymmetry. This is 5 unknowns, with the wind bounded
     to 8 m/s.
  4. Fit `P = p0 + p2 V^2 + p3 V^3` by weighted least squares and take `V_be = argmin P`.
* **Monte Carlo.** 40 sweeps. Shorter legs are the first `T` seconds of the same 30 s legs
  (common random numbers). U95 is twice the standard deviation of `V_be` over the seeds. The
  bias is measured against the exact minimum of the trim power curve, `V_be = 6.45 m/s`,
  `P_min = 32.19 W`. On the same 7 speeds, the cubic fitted to the noise-free trim curve gives
  6.58 m/s, so the polynomial form itself adds +0.13 m/s.

### Results (40 sweeps)

| Leg [s] | Pair avg: U95 V_be [m/s] | Pair avg: bias [m/s] | Wind fit: U95 V_be [m/s] | Wind fit: bias [m/s] | Wind fit: U95 P_min [W] |
|---:|---:|---:|---:|---:|---:|
| 8  | 1.78 | -1.38 | 1.77 | +0.04 | 0.78 |
| 10 | 1.56 | -1.34 | 1.92 | +0.02 | 0.76 |
| 15 | 1.61 | -1.33 | 2.36 | +0.09 | 0.70 |
| 20 | 1.44 | -1.29 | 2.02 | +0.05 | 0.63 |
| 30 | 1.35 | -1.27 | 1.92 | +0.03 | 0.53 |

The wind-fit U95 includes two runs of 40 that hit the wind bound and gave V_be = 10.2 m/s. The
95 % percentile half-widths are similar: 1.7 to 2.5 m/s.

![V_be U95 vs leg duration](img/test_design_vbe_u95.png)

### What this means

* **Leg duration is not what limits V_be.** Going from 8 s to 30 s legs reduces U95 only from
  1.8 to 1.4 m/s (pair average), and does not reduce it at all with the wind fit. The power curve
  is flat around its minimum: P changes by less than 1 W between 4 and 8 m/s. Long-period gusts
  also move the leg-mean power by about 1 W, and they do not average out within 30 s. The
  per-leg standard error barely falls with duration, from 0.25 to 0.29 W, because the
  autocorrelation correction finds this long-period content.
* **The simple pair average is biased by about -1.3 m/s.** With a 3 m/s wind, averaging the two
  legs averages `P(V - W)` and `P(V + W)`. On a convex curve this is not `P(V)`. Fitting the wind
  removes the bias, to within 0.1 m/s.
* **P_min is well determined even though V_be is not.** With the wind fit, the minimum power is
  known to ±0.5 to 0.8 W (about 2 %), and that is what sets endurance.
* **Recommendation for the flight.** Fly **15 to 20 s of steady flight per leg**, plus about 10 s
  to settle, as reciprocal pairs, in the calmest air available, and analyse with the wind fit.
  Longer legs buy almost nothing. With the remaining battery, **repeat pairs or add speeds near
  the minimum (4, 5, 6, 7, 8 m/s)**: that shrinks U95 more than doubling the leg length. Report
  V_be as a band (for example the speeds within +1 % of P_min) together with P_min.

## B. Which bare-airframe derivatives can each instrumentation set identify?

### Method

* **Model and truth.** A linear pitch-axis model about a trim, with states `u, q, theta` and input
  `d`. The input `d = (w_front - w_rear)/2` per rotor [rad/s] is the motor speed differential.

  ```
  u_dot = X_u u + X_d d - g cos(theta0) theta - w0 q
  q_dot = M_u u + M_q q + M_d d
  ```

  The truth is the central finite difference of `Mini2Vehicle.forces_moments` at the
  `TrimModel` trim, with the rotor speeds frozen. This is the bare airframe, without the
  autopilot. At hover the test checks it against the closed forms
  `X_u = -k_d sum(w)/m`, `M_u = h k_d sum(w)/I_yy` and `M_d = sum|x_i| 2 kT w_i / I_yy`.
  `M_q = 0` in this model because it has no aerodynamic pitch damping. `M_q` errors are
  therefore scaled by `omega_ref = (g |M_u|)^(1/3)`, which is 1.62 rad/s.

  | Trim | X_u [1/s] | M_u [rad/(m s)] | M_d [rad/s^2 per rad/s] |
  |---|---:|---:|---:|
  | hover | -0.0807 | 0.432 | 0.674 |
  | 5 m/s | -0.245 | 0.431 | 0.673 |

* **Virtual flight test.** The closed-loop autopilot flies the aircraft (hover in Cine mode, or
  5 m/s in Normal mode, calm air) for 10 s of lead-in plus 3 periods of 20 s. Two orthogonal
  multisines (Schroeder phases, disjoint harmonics of 0.05 Hz) are injected:
  1. a pitch differential of 15 rad/s rms, on odd harmonics from 0.15 to 8.05 Hz, **added to the
     motor speed commands, ahead of the motor limiter** (`ExcitedAutopilot`, a wrapper; the
     autopilot code is unchanged);
  2. a pitch-stick signal of 0.03 to 0.05 rms, on even harmonics from 0.1 to 0.6 Hz, to move
     `u` and `theta`.

  The physics step is 1 ms and the autopilot runs at 125 Hz.
* **Instrumentation sets, all from the same flight:**
  1. *1 kHz IMU + motor commands.* Gyro 0.005 rad/s, accelerometer 0.3 m/s^2 (vibration),
     INS `u` 0.02 m/s, `theta` 0.001 rad, white noise (`ImuNoise`).
  2. *100 Hz.* The same signals, block-averaged by 10 (on-board averaging).
  3. *10 Hz DJI-like log + motor commands* (hypothetical). This is `make_synthetic_log`:
     velocity with 0.1 m/s LSB and attitude with 0.1 deg LSB, no gyro and no accelerometer.
     Motor commands are point-sampled.
  4. *10 Hz DJI-like log, sticks only.* This is what a real DJI log contains. The pitch stick is
     the only input.
* **Estimator.** Frequency-domain equation error (Klein & Morelli 2006, ch. 7) on the DFT bins of
  the 60 s window, from 0.05 Hz up to 10 Hz for sets 1 and 2 and up to 3 Hz for the 10 Hz sets:
  * pitch: `jw Q = M_u U + M_q Q + M_d D`;
  * body x: with an accelerometer, `A_x = X_u U + X_d D` (no derivative is needed). Without
    one, `jw U + g cos(theta0) TH + w0 Q = X_u U + X_d D`;
  * without a gyro, `Q = jw TH`.

  The end-point term of a derivative of a non-periodic record, `x(T) - x(0)`, is a nuisance
  regressor. The motor lag (tau = 30 ms, assumed bench-measured) is `1/(1 + jw tau)`. A held
  command is shifted by half its hold time (0.5 ms).
* **Monte Carlo.** 12 flights per condition, each with new sensor noise and, where present, new
  turbulence. A derivative counts as **identifiable** when its relative U95,
  `2 sqrt(std^2 + bias^2)/|true|`, is below 50 %. Without the motor input, `M_u`, `M_q` and
  `M_d` count as *structurally* not identifiable, because the pitch equation then mixes the
  airframe with the controller.

### Results (relative U95; n.i. = not identifiable)

| Condition | Instrumentation | X_u | M_u | M_q (/omega_ref) | M_d |
|---|---|---:|---:|---:|---:|
| hover | 1 kHz IMU + motor | 37 % | 3.9 % | 0.3 % | 0.3 % |
| hover | 100 Hz IMU + motor | 29 % | 4.2 % | 0.4 % | 0.4 % |
| hover | 10 Hz DJI + motor | n.i. (198 %) | n.i. (333 %) | n.i. (62 %) | n.i. (bias -80 %) |
| hover | 10 Hz DJI, sticks | n.i. (197 %) | n.i. | n.i. | n.i. |
| 5 m/s | 1 kHz IMU + motor | 6.8 % | 3.7 % | 0.3 % | 0.2 % |
| 5 m/s | 100 Hz IMU + motor | 5.0 % | 4.0 % | 0.4 % | 0.3 % |
| 5 m/s | 10 Hz DJI + motor | 36 % | n.i. (334 %) | 41 % (bias -0.32 1/s) | n.i. (bias -80 %) |
| 5 m/s | 10 Hz DJI, sticks | 40 % | n.i. | n.i. | n.i. |

![Derivative uncertainty by instrumentation](img/test_design_derivatives.png)

Two sensitivity conditions are in `results.json` and `derivative_uncertainty.csv`:

* **Hover in light turbulence (W20 = 3 m/s), 1 kHz.** `X_u` becomes n.i. (U95 72 %, bias -25 %:
  the gusts are an unmeasured airspeed). `M_u` grows to 15 %. `M_d` is unchanged.
* **5 m/s with the motor excitation kept below 3 Hz.** With 10 Hz data plus motor commands,
  `M_d` is then identifiable (1.7 %), so the -80 % above is aliasing of the 3 to 8 Hz excitation
  in point-sampled 10 Hz data. `M_u` stays n.i. (bias -38 %) and `M_q` keeps a spurious
  +0.26 1/s.

### What this means

* **Motor commands (or ESC RPM) are the key measurement.** Without them, the bare-airframe pitch
  moment derivatives cannot be separated from the DJI controller, whatever the log rate. A DJI
  log can only give closed-loop (stick-to-response) models, plus `X_u` in forward flight to about
  ±40 %. `X_u` needs no input because its equation is pure kinematics plus drag.
* **About 100 Hz is enough.** 100 Hz with on-board averaging matches 1 kHz within the noise for
  every derivative. The analysis band is at most 10 Hz, set by the 18 rad/s rate loop and the
  30 ms motor lag. A rate of 10 Hz is not enough, because of aliasing, the 0.1 deg / 0.1 m/s
  quantisation, and no gyro.
* **Timing matters more than noise.** With the closed loop, the rate controller ties `d` to `q`.
  A 0.5 ms time-stamp error on the motor command produced a spurious `M_q` of +0.38 1/s before it
  was corrected. A real campaign needs a common time base for IMU and motor commands, and a
  bench-measured motor time constant.
* **Speed derivatives need calm air and low-frequency excitation.** At hover the closed loop holds
  `u` to about 0.1 m/s rms, so `X_u` has a U95 of about 30 to 40 %, and turbulence makes it n.i.
  Use the stick multisine below 0.6 Hz, fly at dawn or dusk, or test at 5 m/s, where `X_u` is
  better than 7 %.
* **Small structural biases remain.** At 1 kHz, M_u is about -2 % and M_d about -0.15 %. These
  are second-order couplings: collective times differential, Sigma-w changes and quadratic drag.
  They are below what matters, but they are reported, not tuned away.

**What a real campaign needs:** an open research autopilot (PX4/ArduPilot), or a flight
controller that logs motor commands or ESC RPM at 100 Hz or more on the IMU clock; a 100 Hz or
faster IMU log; a known motor time constant from a bench test; injection of the multisine at the
mixer; and flights in calm air. A DJI Mini 2 with its 10 Hz log cannot give bare-airframe
derivatives. It can give the performance curve (part A) and closed-loop models.

## Caveats

* The model has no aerodynamic pitch damping, so `M_q = 0`. Real quadrotors have a small
  damping from blade flapping. The `M_q` columns show how well a damping could be detected, not
  how big it is.
* The motor lag and the logger time stamps are assumed to be known exactly in configs 1 to 3.
  Errors there show up as `M_q` and `M_d` bias (see above).
* The excitation is injected into the command, but the autopilot sees the true state (no
  estimator). The sensor noise values are assumptions.
* For part A, the wind is constant plus Dryden gusts. Real thermals and wind shifts over a
  20 minute sweep would add spread. The crosswind on a north-south track is barely observable,
  so the fit pushes it to about 0. The battery starts full on every leg, so SOC drift is not
  modelled.
* The results come from 40 (A) and 12 (B) seeds, so the U95 values themselves carry roughly ±25 %
  (A) and ±40 % (B) sampling uncertainty.
