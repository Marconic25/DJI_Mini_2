# Translational stability derivatives (X_u, Y_v)

Module: `mini2sim.sysid.translational`. Tests: `tests/sysid/test_translational.py` (ID-REQ-011).

## What is identified

For each trim-speed bin (2 m/s wide, from hover to 14 m/s), linearised about the trim point:

    du/dt = X_u u + X_theta tan(theta) + c_sector         (forward, along the heading)
    dv/dt = Y_v v + Y_phi tan(phi)/cos(theta) + c_sector  (lateral)

* `X_u = -(1/m) dD/dV` [1/s]: the speed damping, the local slope of the drag curve. `Y_v` is the
  same on the lateral axis.
* `X_theta`, `Y_phi` [m/s^2]: the tilt gains. With the thrust balance `T cos(theta) cos(phi) = m g`
  they are `-g` and `+g`. They are estimated freely as a check of the whole chain (attitude sign,
  time alignment of attitude and velocity, units).
* `c_sector`: one intercept per 30 deg heading sector. It holds the trim drag and the wind
  component along the heading, which changes sign between out and back legs. These are nuisance
  terms.

Both an IV (instrumental-variable) and an OLS estimate are reported for every bin, together with a
pooled fit that has one `X_u` per bin and one common `X_theta`. `xu_line` fits `X_u(V) = a + b V`
through the bins, which gives the linear rotor drag `k_lin/m` and `CdA/m` independently of the
steady-leg drag fit. `steady_xu` / `steady_xu_legs` give the steady-state route: the slope of the
drag law from the cruise-leg fit of `sysid/drag.py`, with its uncertainty propagated by the delta
method.

## Why it works with closed-loop 10 Hz logs: the attitude split

The log has sticks, attitude (0.1 deg), NED ground velocity (0.1 m/s) and position. It has no motor
commands and no body rates. The autopilot sits between the sticks and the motors, and we cannot see
inside it. The translational dynamics, however, start *after* the attitude. The thrust direction is
the logged roll and pitch, and the response is the logged velocity. Cutting the vehicle at the
attitude therefore gives a subsystem with a measured input and a measured output, whatever the
controller does.

Which drag slope is measured. The vehicle applies drag along the body axes. If the collective holds
the height, the tilt model `a = -g tan(theta)` leaves the effective horizontal drag
`F_bx / cos(theta)`. The body-z drag cancels exactly. So

    X_u = -(rho CdA_x cos(theta0) V + k_d sum(omega0)) / m

This is the partial derivative at fixed attitude. The steady-leg curve `D(V)` contains `theta(V)`,
so its total slope is a few percent smaller at high speed. `steady_xu` therefore evaluates the
partial slope.

## Why the stick is a valid instrument

A gust changes the drag, and the autopilot tilts against it. The regressors (tilt, speed) are then
correlated with the equation error, and OLS is biased. The pilot's stick drives speed and tilt, so
it is a *relevant* instrument. It is not caused by the gusts, so it is also *exogenous*, **provided
the pilot flies the planned inputs and does not correct drift during a manoeuvre**. The instruments
are the stick passed through first-order lags of 0.3, 1 and 3 s, one set per flight mode, because
the stick-to-speed gain depends on the mode. The estimator is two-stage least squares.

Instrument strength is measured by the Sanderson-Windmeijer conditional first-stage F, divided by
the lag-1 autocorrelation inflation of the samples. A bin with F < 10 is flagged as weak and left
out of `xu_line`.

Bins are chosen by the *reference* speed, the speed predicted from the stick alone. Selecting on an
exogenous variable keeps the selection independent of the gusts.

When a wind is given, the bins are in air speed. A hover with the wind from behind therefore
sits at a negative air speed, so the bin edges run from -9 m/s. A bin whose instruments do not
vary has no stick input on that axis (fewer live instrument columns than unknowns, or F < 1). It
is reported as `identified = False`, with NaN values and a "NOT IDENTIFIABLE ... fly stick
doublets" warning, never as 0 +- 0. Such bins are left out of the pooled fit.

## Noisy derivative: why filter instead of differentiate

A finite difference of velocity quantised to 0.1 m/s at 10 Hz has about 0.3 m/s^2 of noise.
Velocity, its finite difference, thrust tilt and instruments all pass through the *same* zero-phase
Butterworth filter (2nd order, 1 Hz, run forward and backward). The model is linear in these
signals, so the equation still holds between the filtered signals (equation error on filtered data),
while the noise above the velocity-loop bandwidth (about 0.25 Hz) is removed. Filtering is done in
NED and projected on the heading afterwards. Turns (filtered yaw rate > 20 deg/s), climbs, and
yaw/throttle stick activity are excluded, plus 2 s on each side for the filter to settle. The tilt
is scaled by `g_eff/g = 1 - (dv_down/dt)/g`.

Uncertainty is the larger of two estimates: the 2SLS covariance with lag-1 inflation, and a
Newey-West covariance (3 s bandwidth, within contiguous runs). It is never deflated.

## What remains not identifiable, and why

* **M_q, M_u, L_p, N_r (rotational damping and speed stability).** They act on body rates and
  moments. The log has neither the rates nor the motor commands that produce the moments, and the
  attitude loop (5-20 rad/s) is faster than the 10 Hz log can resolve. The attitude we see is what
  the controller *chose*, not the free response of the airframe.
* **Control derivatives (moment or force per motor command).** There are no motor commands in the
  log. The stick is a *velocity* command to the autopilot, not an actuator input.
* **Z_w, heave damping.** Throttle steps give the closed-loop climb response, but thrust magnitude
  is not logged, so the vertical force balance has two unknowns.
* `Y_v` at 14 m/s (Sport mode): weak instruments in the simulator. The roll doublets at high speed
  are partly lost to the turn exclusion.

## Accuracy on synthetic data (one-battery flight, W20 = 4 m/s Dryden turbulence, DJI-like noise)

Flight: 4 x 15 s hover headings, N-mode steps, speed pairs 6N 12S 2C 10S 4C 14S 8S 6N with 20 s
legs, and the doublets below (875 s in total, 56 s of them doublets). Sample run (seed 3, truth =
drag law of the vehicle at the bin's samples):

| bin speed [m/s] | X_u true | X_u IV +- 1 sigma | X_u OLS | X_u steady legs | X_theta IV (bin) |
|---|---|---|---|---|---|
| 0 (hover) | -0.142 | -0.218 +- 0.045 | -0.199 | (n/a) | -9.98 +- 0.17 |
| 1.6 | -0.136 | -0.130 +- 0.035 | -0.119 | -0.127 +- 0.014 | -9.71 +- 0.09 |
| 3.8 | -0.212 | -0.247 +- 0.040 | -0.228 | -0.196 +- 0.012 | -9.74 +- 0.10 |
| 5.7 | -0.249 | -0.123 +- 0.059 | -0.176 | -0.258 +- 0.011 | -9.64 +- 0.10 |
| 7.5 | -0.307 | -0.298 +- 0.050 | -0.275 | -0.315 +- 0.012 | -9.81 +- 0.13 |
| 9.5 | -0.371 | -0.280 +- 0.088 | -0.233 | -0.378 +- 0.016 | -10.04 +- 0.27 |
| 11.6 | -0.436 | -0.617 +- 0.101 | -0.537 | -0.438 +- 0.019 | -10.33 +- 0.39 |
| 13.8 | -0.482 | -0.905 +- 0.182 | -0.733 | -0.493 +- 0.023 | -11.4 +- 1.3 |

Pooled `X_theta`: IV -9.80 +- 0.06, OLS -9.73. `Y_phi`: IV 9.69 +- 0.14, OLS 9.47.

Over 4 turbulence seeds:

* **IV `X_u`.** 94 % of bins within 2 sigma, rms normalised error 1.01.
* **IV `Y_v`.** 100 % within 2 sigma, rms z 0.81.
* **Expected precision with this budget.** `X_u` per 2 m/s bin is about +-0.04 1/s (1 sigma,
  15-30 %) up to 8 m/s, +-0.1 at 10-12 m/s and +-0.2 at 14 m/s. `Y_v` is about +-0.02-0.06 1/s.
* **Steady route.** The slope of the steady-leg drag fit is 3-10x more precise: +-0.01-0.02 1/s.
  The dynamic estimate is the independent check that needs no assumption about the shape of the
  drag law. The two agree within 3 combined sigma (test).
* **Feedback bias.** It shows in the tilt gains: OLS `X_theta` -9.69 vs IV -9.78, OLS `Y_phi` 9.45
  vs IV 9.75. In 4/4 seeds OLS is further from g on both axes, and OLS `Y_phi` is off by 2-4 of its
  own sigma. For `X_u` the feedback bias is below the scatter of one flight: mean error -0.014 OLS
  vs -0.036 IV. OLS even has the smaller rms error (0.08 vs 0.11 1/s), because IV trades bias for
  variance. With the turbulence level of the tests, OLS `X_u` is usable, but its uncertainty is not
  trustworthy in stronger or faster gusts.

**Odd results (reported, not tuned away):**

* **`X_theta` is not exactly -g in this model.** Noise-free it is -9.83 at hover and -9.7...-9.8
  at 2-8 m/s, because the collective does not follow `1/cos(tilt)` instantly in fast tilt changes.
  At 12-14 m/s it is -10.2...-10.7, because the body-axis drag `1/2 rho CdA cos(theta) V^2` falls
  as the vehicle tilts more, adding `-(cos^2 theta / m) dD/dtheta` to the tilt gain. That is why
  `X_theta` is free per bin. The check is "within 2.5 % of -g at low speed". A larger deviation on
  the real aircraft points to attitude/velocity latency or a sign error.
* **Hover-bin `X_u` is biased by about -0.02 1/s even noise-free** (5 sigma noise-free, under 1
  sigma with noise). Its data are dominated by the starts of the full-stick steps, where the
  thrust-magnitude model is worst.
* The simulated heading wobbles at about 15 deg/s during roll doublets at 12-14 m/s in Sport mode.
  This is why the turn threshold is 20 deg/s.

## Recommended manoeuvres for the identification flight (one battery, about 14.6 min)

The data reuse the flight that is flown anyway: hover at 4 headings, N-mode steps (pitch/roll
+-0.5 and +-1.0 held 4 s, throttle/yaw 3 s), and the 8 out-and-back speed pairs with 20 s legs.
These already provide accelerations and decelerations at every leg start and end, through every
lower speed bin. The only addition is **56 s of doublets**:

| When | Input | Why |
|---|---|---|
| End of the *outbound* leg of each speed pair except the repeated 6 m/s (7 pairs), before releasing the stick | **Pitch doublet** about the cruise stick: +0.10 stick for 2 s, then -0.10 for 2 s (about +-1 m/s in N/C, +-1.6 m/s in S) | Speed transients *at* the trim speed. Without them the 10-14 m/s bins only see the leg start. With them the std of `X_u` improves by 15-30 % at 6-10 m/s. |
| Directly after the pitch doublet, pitch stick still at cruise | **Roll doublet**: +0.20 roll for 2 s, then -0.20 for 2 s | Only source of `Y_v` at speed. Without it every lateral bin above hover is weak. |
| Afterwards | Release both sticks together (normal leg end) | The deceleration is used too. |

Rules for these inputs:

* Move the stick crisply (< 0.3 s) and **do not correct drift during the doublet**. A pilot reacting
  to the motion makes the stick endogenous and voids the instrument.
* Keep yaw and throttle centred.
* Fly in steady wind rather than gusty conditions, below about 3 m/s mean if possible.

Flight 2 (validation) is not used here.

## Usage

```python
from mini2sim.sysid.translational import identify_translational, xu_line, steady_xu_legs

res = identify_translational([log], wind_ne=[(w_n, w_e)])  # wind from the drag fit, optional
res["forward"].table()  # per bin: X_u, X_theta IV/OLS, first-stage F, weak flag
res["forward"].pooled_iv  # "X_u@<speed>m/s" per identifiable bin, common X_theta
xu_line(res["forward"], rho)  # k_lin/m and CdA/m from the dynamic route
```
