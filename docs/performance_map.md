# Flight-measured performance and trim map

Modules `mini2sim.perf.flight_map` (pipeline, flags, tables), `mini2sim.perf.leg_measure`
(cleaning, window statistics, attitude offset), `mini2sim.perf.power_fit` (power curve, optima,
bootstrap), `mini2sim.perf.sweep_synth` (simulated sweep); scripts
`scripts/run_performance_map.py` and `scripts/check_flight_log.py` (on-site check); tests
`tests/perf/test_flight_map.py`; requirement PERF-REQ-007 (`requirements/performance.yaml`).

```bash
PYTHONPATH=src python scripts/check_flight_log.py FLIGHT1.json --altitude <MSL m>   # on site
PYTHONPATH=src python scripts/run_performance_map.py FLIGHT1.json --mass 0.242 \
    --altitude <site + 30 m> --delta-t <T_air - T_ISA> [--identified ID.yaml] --out build/perf_map
PYTHONPATH=src python scripts/run_performance_map.py --synthetic-demo --out build/perf_map
```

Outputs: `data_check.csv`, `map.csv` (one row per leg pair, one for the hovers), `legs.csv`
(every leg), `summary.json` and four figures (`power_curve.png`, `tilt.png`, `cda.png`,
`power_profile.png`). `summary.json` holds the headline **P_min with its U95** (bootstrap part
and current-gain part), `V_be` and `V_br` with 95 % intervals (`null` interval when the optimum is
on an edge of the flown range, `null` bound when the interval is open on that side), the attitude
offset, the density used, the Birge ratios, the bootstrap method and kept fraction, the drift
check, and the drag fit with the wind as `wind_towards_ne` (the velocity of the air, i.e. the
direction it blows **towards**, north/east, value and std).

## Data (flight plan, `docs/flight_day_runbook.md`)

Hover at 30 m on **four headings, 15 s each, 90 deg yaw between** (attitude offset); then speed
pairs, each out and back on the same line, **interleaved: 6, 12, 2, 10, 4, 14, 8 and 6 m/s
again** (drift check). C mode up to 4 m/s, N at 6 m/s, S from 8 m/s; 20 s legs in C/N, 25 s in S.
Forward stick only (the segmenter accepts only `rc_pitch > 0` legs). Signals used: ground
velocity, roll/pitch/yaw, sticks, flight mode, battery voltage, current and temperature (10 Hz,
battery fields sample-and-held at about 2 Hz).

## Method

1. **Cleaning** (`prepare_log`). Kinematic gaps up to 1 s are interpolated (yaw unwrapped);
   longer gaps stay gaps (the segmenter splits the leg there; its partner is then reported
   unpaired). A negative median current is taken as the parser's sign convention (magnitude used,
   flag `current_sign_flipped`); a pack temperature with median below 100 is read as degC
   (`temp_celsius_assumed`). Only finite samples enter any mean.
2. **Steady legs** (`select_legs`). Cruise segments of `segment_flight`; the first 6 s are dropped
   (`--transient`; 4 s leaves the 12-14 m/s Sport legs still accelerating, see Results); the
   window ends 0.5 s before the pitch stick leaves its leg value by more than 0.03 (the
   end-of-leg doublets of the plan stay inside the segmenter's cruise because the stick never
   returns to centre). Kept if >= 8 s of finite samples remain, ground-speed std < 0.3 m/s,
   |climb| < 0.2 m/s. Every cruise segment gets a record (kept or reason, samples masked).
3. **Attitude offset** (`estimate_offset`). In a hover the wind tilt is fixed in north/east, a
   body-fixed offset of the logged roll/pitch turns with the nose: `a_k = c + R(psi_k) e`,
   `e = g (-d_pitch, d_roll)`, weighted least squares over the hovers (4 unknowns, 8 equations
   with four headings), uncertainty inflated by `sqrt(chi2_red)`. Four headings 90 deg apart also
   keep the twice-per-revolution pattern of an anisotropic airframe (side area > front area) out
   of `e`; it remains in the residuals, which is why `chi2_red` is large in wind (it is reported,
   not flagged). Without hovers on headings >= 90 deg apart: offset 0 with a 0.3 deg prior
   uncertainty, flag `attitude_offset_uncalibrated`; the drag areas below ~6 m/s are then
   offset-limited (0.3 deg is 0.4 % of g, comparable with the drag at 4 m/s).
4. **Wind** (`fit_wind`). `fit_drag` (body-axis model, as the identification scripts) on the
   steady legs with the offset removed (`bias_rad`): wind of the flight, `CdA_x`, `k_lin`.
5. **Per leg** (`measure_leg`, offset removed from the attitude). Mean air speed `|v_g - w|`,
   forward and crosswind parts; pitch, roll, equivalent tilt `atan(|a_h - dv/dt| / g)`; drag
   `D = m (a_h - dv/dt) . v_air_hat`; power `V I`; `CdA_total = 2 D / (rho V^2)` and
   `CdA_par = 2 (D - k_lin V/sqrt(cos theta cos phi)) / (rho V^2 cos theta)` (comparable with the
   vehicle `CdA_x`) - both NaN below 2.5 m/s air speed (the ratio diverges; `map.csv` says so);
   pack temperature.
6. **Birge ratios** (`birge_factors`). `chi2_red` of the legs about the fitted drag model (drag
   residual along the flow / leg `u`) and about the fitted power curve. When > 1 the legs scatter
   more than their window statistics allow (gusts, drifts), and `u_a` of tilt, drag, CdA and
   power is multiplied by `sqrt(chi2_red)`; never deflated. Both are in `summary.json`.
7. **Pairs** (`pair_table`). Legs of a pair averaged, all hovers one row. Wind check per pair:
   half the difference of the two legs' drag residuals over `dD/dV` is the wind error along the
   pair (`wind_err`, m/s); flag `wind_residual` when it exceeds 0.3 m/s and its U95.
8. **Power curve** (`power_fit`). Weighted cubic `P = p0 + p1 V + p2 V^2 + p3 V^3` on the legs
   (side-on hovers left out: sideways flow costs more power), inside the flown range only.
   `V_be = argmin P`, `V_br = argmin P/V`, `P_min = min P`. Optimum on an edge of the range:
   NaN plus `edge` label, no interval, flag `v_be_at_edge` / `v_br_at_upper_edge`
   (`no_power_minimum` only for an interior minimum above 10 m/s). Intervals: bootstrap over pairs
   (all hovers one unit, 2000 replicates, the fraction of usable resamples reported),
   bias-corrected percentile, then each half-width x `t_{0.975,G-1}/1.96 sqrt(G/(G-1))` (1.25 for
   9 units) and combined in quadrature with the model-form term (change of the optimum when a
   `V^4` term is added). Replicates with the optimum on an edge count as beyond the range; above
   2.5 % the interval is open on that side (`v_be_interval_open`). The common wind error is drawn
   in every replicate from the drag-fit covariance (it changes sign with the heading).
9. **Drift check** (`repeat_checks`). The two 6 m/s pairs (start and end): power residuals about
   the fitted curve compared against `2 sqrt(u1^2 + u2^2)` (leg-to-leg terms; the current gain
   cancels). Flag `repeat_drift`.
10. **Flags** (reported, never tuned away): the ones above plus cold pack (< 20 C), parasitic CdA
    varying > 30 % across speeds, crosswind (`|v_cross|/V > 0.2` above 2.5 m/s), power outside
    10-200 W, power SEM not estimable (floor 2 % of P used), unsettled legs, unpaired legs,
    missing battery current (tilt/drag map only).

`check_flight_log.py` runs steps 1-9 without bootstrap right after landing and prints, per
planned speed, the usable legs and complete pairs, the rejected legs with the reason and the
drift check; exit code 1 if a planned speed has no pair or the drift exceeds its U95.

## Uncertainty

`u_a` (type A), `u_b` (type B, per leg), `u_corr` (type B common to all legs); `U95 = 2 u_c`.

| Term | Value | Type |
|---|---|---|
| scatter of the samples | larger of AR(1) SEM (bias-corrected lag-1 rho, clip 0.98) and batch means (3 s blocks); battery fields decimated to their hold period | A |
| leg-to-leg scatter | Birge ratio `sqrt(chi2_red)` multiplies `u_a` when > 1 | A |
| battery current | +-3 % of reading, rectangular, `u = 0.03 P/sqrt(3)` | B, common |
| take-off mass | +-0.002 kg, rectangular | B, common |
| air density | +-1 % (altitude, temperature of the day), rectangular, in CdA | B, common |
| attitude offset | estimated `u` (or 0.3 deg prior) along the flow, `m g sec^2(tilt) u` in D | B, common |
| attitude resolution | 0.1 deg, `u = 0.1/sqrt(12)` | B |
| wind | drag-fit std along the flow (air speed); full covariance in the power bootstrap | B |
| `k_lin` | drag-fit std (parasitic CdA) | B, common |

The current gain scales the whole P(V) curve: it widens every power point and the absolute
`P_min` (`U95_gain` in `summary.json`) but cannot move `V_be` or `V_br`, so it is not in their
bootstrap. The density is printed by the script and is part of `summary.json`.

**What can move the optimum speeds** (sensitivity on the synthetic sweep): a current *offset*
(not a gain) moves `V_br`: +0.1 A gives +0.07 m/s; a drift of the power over the flight moves
`V_be`: +-3 % from start to end gives -+0.24 m/s, which is why the speeds are interleaved and the
6 m/s pair repeated; a pitch offset does not move `V_be` (power does not use the attitude) but
biases the drag areas, which is why it is estimated.

## Coverage study (choice of curve and bootstrap)

Monte Carlo on the trim-model curve sampled like the plan (8 pairs + 4 hover points), wind 0 or
3 m/s along the line, per-leg power noise 0.3 W (calm) or 1.0 W (gusty; in the turbulent
simulations below the leg-to-leg power scatter is 0.4-0.7 W up to 10 m/s and 1-2.5 W above),
150 repetitions each; coverage of the nominal 95 % interval:

| Estimator | wind, noise | V_be cover | V_br cover | P_min cover | V_be bias [m/s] |
|---|---|---|---|---|---|
| before: quartic, pairs, percentile | 0, 0.3 W | 0.85 | 0.93 | - | +0.077 |
| | 0, 1.0 W | 0.85 | 0.80 | - | +0.016 |
| | 3, 0.3 W | 0.97 | 0.85 | - | +0.054 |
| | 3, 1.0 W | 0.93 | 0.93 | - | +0.007 |
| after: cubic, pairs, BC percentile, small-sample + model-form | 0, 0.3 W | 0.99 | 0.76 | 0.83 | -0.019 |
| | 0, 1.0 W | 0.98 | 0.97 | 0.90 | -0.012 |
| | 3, 0.3 W | 0.96 | 0.59 | 0.61 | +0.048 |
| | 3, 1.0 W | 0.97 | 0.97 | 0.93 | +0.047 |

Other designs with the final estimator (V_be / V_br cover at 1.0 W, calm and 3 m/s): 7 speeds
2-14: 0.95/0.95 and 0.97/0.93; 6 speeds 2-12: 0.87/0.41 and 0.95/0.95; 5 speeds 2-14:
0.78/0.74 and 0.98/0.97. Fewer than 7 distinct speeds is not recommended.

Why this choice: the quartic is biased on `V_be` in calm air (+0.08 m/s, not "< 0.02" as
claimed before: that was in 3 m/s wind), and in calm air 38-61 % of its pair resamples have too
few distinct speeds and are skipped, which narrows the interval. The cubic keeps 85-99 % of the resamples and has
the smaller `V_be` bias; the wild bootstrap (kept for comparison, `boot_method="wild"`)
under-covers with ~9 clusters (V_be 0.77-0.94). The cubic's weakness is `V_br` when the noise is
low and the legs reach 17 m/s air speed (form error; 0.59-0.76 at 0.3 W); with realistic gusty
scatter it covers. `P_min` from the bootstrap alone under-covers at low noise (+0.2 W form bias);
the reported `P_min` U95 also contains the +-3 % current gain (+-1.1 W) and covers.

## Results (synthetic; the real sweep is still to be flown)

Full 6-DoF simulator flown like the plan (`synthetic_sweep`): truth vehicle with CdA_x 0.0078 m^2,
rotor drag -30 %, kappa 1.25, k_mu 5.5; 30 m; DJI-like noise, 2 Hz battery hold. Truth =
`TrimModel` of the truth vehicle (V_be 6.54, V_br 11.61 m/s, P_min 31.75 W). Default settings.

| Case | V_be [m/s] | V_br [m/s] | P_min [W] (U95 incl. gain) | CdA_x | offset roll / pitch [deg] |
|---|---|---|---|---|---|
| 3 m/s wind along the line | 6.63 [6.42, 6.88] | 11.46 [11.32, 11.62] | 31.87 [31.72, 32.13] (+-1.12) | 0.00801 +- 0.00010 | -0.01 / +0.01 (+-0.13 / 0.11) |
| same, +0.5 / -0.5 deg offset injected | 6.63 [6.42, 6.88] | 11.46 [11.32, 11.62] | 31.87 (+-1.12) | 0.00801 | +0.50 / -0.49 (+-0.13 / 0.11) |
| 6 m/s wind | 6.82 [6.61, 7.02] | 11.47 [11.40, 11.59] | 31.93 (+-1.13) | 0.00812 +- 0.00017 | -0.07 / +0.09 (+-0.47) |

In all three cases 100 % of the legs above 2.5 m/s have power, tilt and CdA_total within their
U95 of the truth. Flags: `crosswind` on one leg (the simulated heading drifts by ~20 deg over
the flight) and, at 6 m/s wind, `unsettled_legs`.

**Turbulence** (12 simulated sweeps, 3 m/s wind from a random direction, light Dryden turbulence
w20 = 3 m/s as in `test_design.py`; interval = median half-width; truth = still-air trim):

| Estimator | V_be mean, sd (1.96 sd) | half-width | cover | V_br mean, sd | half-width | cover | P_min mean, sd | half-width | cover |
|---|---|---|---|---|---|---|---|---|---|
| before (round 1) | 6.89, 0.23 (0.45) | 0.75 | 11/12 | 11.52, 0.30 | 0.65 | 11/12 | 31.72, 0.18 | - | - |
| after, default | 6.92, 0.30 (0.58) | 0.81 | 12/12 | 11.62, 0.33 | 1.01 | 12/12 | 31.77, 0.23 | 0.63 | 12/12 |
| after, `--tilt-airspeed` | 6.83, 0.26 (0.51) | 0.50 | 10/12 | 11.62, 0.19 | 0.63 | 11/12 | 31.74, 0.20 | 0.55 | 12/12 |

The intervals match the spread across seeds (V_be half-width 0.81 vs 1.96 sd 0.58). The test
design's own estimator found a V_be U95 of 1.8-2.4 m/s on its sweeps; this pipeline's is much
smaller because the wind comes from the drag fit of all legs, the hover and the repeated pair
add points near V_be, and the legs are 14-19 s after the transient.

Findings (not tuned away):

* **Turbulence moves V_be up by ~0.3-0.4 m/s** against the still-air trim: in turbulence the
  simulated aircraft draws 0.7-1.9 W *less* than the still-air trim at 10-17 m/s and ~0.2 W more
  at 2-4 m/s (pooled over 12 sweeps, per-leg truth air speed). Whether this is physics or a
  simulator artefact is open; the still-air truth is then not the truth of the flight.
* **Gusts change the air speed of each leg.** With turbulence wavelengths of ~200 m at 30 m
  height, the true mean air speed of a leg differs from `|v_g - w_flight|` by 0.44 m/s rms. The
  aircraft's tilt follows the air it flies in: `--tilt-airspeed` reads each leg's air speed from
  its drag residual and the fitted drag law (0.16 m/s rms), halves the spread of V_br and the
  Birge ratio of the power curve (2.0 -> 1.4), but inherits drag-law errors (CdA_x is 3 % high,
  below) and covered V_be in 10/12; it is therefore off by default.
* **V_br is biased low by ~0.13 m/s** in still air (both curve forms): the closed-loop simulator
  draws 0.2-0.5 % more power than the trim at 15-17 m/s (PERF-REQ-002 allows 2 %).
* **The drag fit's CdA_x is 2.7 % high** (0.00801 vs 0.00780, about 4 sigma of its own std):
  thrust-balance model mismatch at large tilt in `fit_drag` (vertical body-axis drag not
  modelled), not of this map.
* **The drag Birge ratio is 2.4 in still air** (2.8 at 6 m/s wind, 3.6 in turbulence): the leg
  drags scatter about the drag model more than the window statistics say (model form, unsettled
  windows); the inflation keeps the per-leg U95 honest.
* **The type-A SEM of a 16 s window cannot see slow correlation.** For an AR(1) load with
  rho = 0.9 between 32 battery updates the 2-SEM interval covers 84 % (bias-corrected
  estimator; 66 % with the plain `N_eff`); the Birge ratio is the second line of defence.
* **The SEM of a window is capped at its standard deviation.** The small-sample rescaling of the
  AR(1) estimator diverges when `N_eff` approaches 1; without the cap, short fast legs got bars
  several times larger than the scatter of their own samples.
* **6 m/s wind**: the 6 m/s ground-speed downwind leg flies at ~0 m/s air speed and the 2 m/s
  downwind leg backwards (tail first), and V_be comes out 0.28 m/s high (interval just misses
  the truth). Skip the 2 m/s pair above ~2 m/s wind, as the run-book says.
* **End-of-leg doublets**: the window is cut before them, but if the speed response to the
  +-0.10 pitch doublet is larger than ~0.5 m/s the segmenter's own steadiness test rejects the
  whole leg (it looks at the last half of the segment). Check the leg table on site.

## Limits

* One flight, one constant wind; gusts are scatter (Birge), slow wind changes show as
  `wind_residual`; turbulence shifts the curve itself (above).
* Steady level flight only (no climb power, no acceleration terms); `T cos(theta) cos(phi) =
  m g` (no vertical aero force).
* Air density from ISA at the given altitude and temperature offset (+-1 % assumed).
* The trim model has no sideslip; with crosswind its drag areas are not like-for-like (flagged).
* Pair rows average two air speeds `V - w`, `V + w`: at low speed in wind they are a summary;
  the fit uses the legs.
* Electrical power includes avionics and ESC/motor losses; it is not rotor shaft power.
* Coverage was checked on simulated data only, with 12 turbulent sweeps (one-in-twelve
  resolution).

## Method notes

**What this is.** A map of what the drone actually needs, measured in steady flight: for each
air speed, how far it tilts, how much drag that tilt is fighting, and how much battery power it
draws. From the power curve come the lowest power (the most robust number: the curve is flat
there, so its height is known much better than where it is) and the two speeds that matter for
a pilot: best endurance (least power) and best range (least energy per metre).

**Why legs on opposite headings.** The logs contain ground speed, not air speed. A leg into the
wind and the same leg back see `V - w` and `V + w`; drag does not care about the direction, the
wind changes sign, so fitting both separates them.

**Why hover on four headings.** A small error in how the aircraft reports its own level (a
fraction of a degree) looks exactly like drag. In a hover the wind pushes the aircraft the same
way whichever way the nose points; a level error turns with the nose. Four headings separate
the two.

**Why interleave the speeds and repeat 6 m/s.** Flown slow to fast, a slow drift (battery
warming, voltage falling, wind building) would bend the curve and move the best-endurance
speed (+-3 % of power over the flight moves it by 0.24 m/s). Mixed, it becomes scatter; the
repeated pair measures it.

**Why the uncertainty is inflated by the Birge ratio.** The scatter inside one 16 s leg cannot
show a slow wander of the power or the wind. The legs themselves can: if they scatter about
the fitted curve more than their error bars allow, the error bars were too small and are scaled
up by that ratio.

**Why the bootstrap over pairs, widened.** The two legs of a pair share the wind, so the pair is
the unit. With only 8-9 units the plain bootstrap is too narrow (it estimates the spread from 8
numbers); the t-factor corrects that, and the difference between a cubic and a quartic covers
what a polynomial cannot represent.

**Why a total and a parasitic drag area.** The total `2D/(rho V^2)` is what was measured; part of
the drag comes from the rotors and grows linearly with speed. Subtracting that part leaves the
body's own drag area, which should be flat with speed.

**What is not identifiable, and why.** Classical stability derivatives need the open-loop
aircraft. Here the DJI autopilot is always in the loop and cancels any deviation, the logs have
no motor commands (only the pilot's sticks, which are speed requests), and 10 Hz is too slow for
the attitude dynamics. What is measured is the closed-loop steady state (trim) and the
closed-loop response to stick inputs (`docs/sysid.md`), not bare-airframe derivatives.
