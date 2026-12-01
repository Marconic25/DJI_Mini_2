# Performance analysis and Monte Carlo

Packages `mini2sim.perf` and `mini2sim.montecarlo`; script `scripts/run_performance.py`.
Requirements: PERF-REQ-001 (`requirements/requirements.yaml`), PERF-REQ-002..005 and SIM-REQ-039
(`requirements/performance.yaml`).

**Status of the numbers.** Everything below uses the *nominal* parameter file (public specs and
engineering estimates, see `vehicle_model.md`). They are estimates until real flights exist; the
intervals express the *assumed* prior uncertainty of the nominal parameters, not a validated
accuracy. With identified parameters and their standard deviations (`--identification`) the same
code gives intervals that follow the data.

## 1. Method

### 1.1 Steady trim (`perf/trim.py`)

Steady flight in the vertical plane with air-relative velocity `(V, 0, -Vz)` (NED), pitch
`theta` (thrust-vector tilt `-theta`), body-axis relative velocity `u = V cos(theta) + Vz sin(theta)`,
`w = V sin(theta) - Vz cos(theta)`. With the force model of `vehicle/aero.py`:

```
F_par,x = -1/2 rho CdA_x |u| u        F_par,z = -1/2 rho CdA_z |w| w
F_rot,x = -k_d (sum w_i) u            (linear rotor drag)
z:  T = m g cos(theta) + F_par,z
x:  F_par,x + F_rot,x - m g sin(theta) = 0        -> theta  (Brent)
M_aero = r_cp x F_par + (0,0,-h) x F_rot, cancelled by the rotor wrench [T, -M_aero]
```

The wrench is allocated with the mixer inverse (`T_i`, `w_i = sqrt(T_i/(kT sigma))`); `sum w_i`
feeds back into the rotor drag (fixed point). `trim_residual` evaluates the full
`Mini2Vehicle.forces_moments` plus gravity at the solution: the residual is below 1e-9 N (PERF-REQ-002).
Note the model's body-axis drag has an upward component when the nose is down, so `T < sqrt((mg)^2 + D^2)`.

### 1.2 Power required (`vehicle/rotor_power.py`)

There is one rotor power model, `RotorPowerModel` (VEH-REQ-010). The trim calls it per rotor for the power-required curve, and the
simulator calls it for its battery energy (`docs/simulator.md` section 5, `docs/vehicle_model.md` section 1). The earlier
`PerfConfig.power_model` option (`"momentum"` vs `"simulator"`) and the separate simulator power `sum kQ sigma w^3` no longer exist, and neither do
`PerfConfig.kappa` / `PerfConfig.profile_mu_coeff`: `kappa` and `k_mu` are the vehicle parameters `params.rotor.kappa` and `params.rotor.k_mu`.
`PerfConfig` now holds only environment and battery-temperature options.

Per rotor, with `A` the disc area, `v_h = sqrt(T / (2 rho A))`, `V_a` the air-relative velocity along the thrust axis (positive for a climb)
and `V_p` the in-plane component:

```
P_induced = kappa T v_i,           v_i = nu v_h
P_axial   = T V_a                  (climb work / parasitic load)
P_profile = (1 - phi) kQ sigma w^3 (1 + k_mu mu^2),     mu = V_p / (w R)
P_shaft   = max(P_induced + P_axial, 0) + P_profile      (per rotor, summed over the four rotors)
P_electrical = P_shaft / eta + P_avionics
```

* Glauert inflow (climb and forward flight): `nu sqrt(y^2 + (x + nu)^2) = 1`, `x = V_a / v_h`, `y = V_p / v_h`.
* Descent: for `-2 <= x < 0`, `nu` is blended into the empirical vortex-ring fit
  `nu = 1 - 1.125 x - 1.372 x^2 - 1.718 x^3 - 0.655 x^4` (Johnson / Leishman). The weight fades with in-plane speed (`exp(-(y/0.8)^2)`)
  and towards `x = 0`. Below `x = -2` the blend goes to the windmill-brake solution `nu = -x/2 - sqrt(x^2/4 - 1)`.
* Hover calibration: `phi` is the induced share of the hover shaft power, `phi = kappa W v_h / (4 kQ w_h^3)` with `W` the weight and `v_h` the per-rotor hover induced velocity (0.518 nominal), so at hover
  `P_shaft = 4 kQ sigma w_h^3` exactly (VEH-REQ-011). The hover power (35.29 W, `hover_summary`) is therefore the same as in the simulator,
  and the identified hover power and efficiency are not changed by the forward-flight terms.
* There is no energy recovery: the induced plus axial part is clamped at 0 per rotor, so a descent never charges the battery.
* In steady flight `sum_i T_i V_a = P_parasitic + P_rotor_drag + P_climb` (force equilibrium), which is how the trim reports the decomposition
  `P_shaft = P_induced + P_profile + P_parasitic + P_rotor_drag + P_climb` with `P_parasitic = -F_par . v`, `P_rotor_drag = -F_rot . v`, `P_climb = m g Vz`.

`kappa` (nominal 1.15, non-uniform inflow of small rotors, 1.1-1.3) and `k_mu` (nominal 4.65, Leishman, *Principles of Helicopter Aerodynamics*, ch. 5)
are nominal assumptions in `vehicle/data/mini2_nominal.yaml`; they are identified from the measured power-versus-airspeed curve (ID-REQ-007, see `sysid.md`)
and are dispersed in the Monte Carlo as `rotor.kappa` and `rotor.k_mu`. There is no rotor-rotor interference.

Consequence for the simulator: since the simulator evaluates the same model, it now has translational lift. Its power-required curve is no longer
flat with a minimum at hover; like the trim, it has its minimum at a positive airspeed (section 2: 6.4 m/s nominal). The time-domain energy use in cruise and climb is
consistent with the performance curves.

### 1.3 Optimal speeds, endurance, range (`perf/power.py`, `perf/battery.py`)

* best endurance: `V_be = argmin P(V)`;
* best range: `V_br = argmin P(V)/(V - V_w)` (tangent from `(V_w, 0)`, `V_w` headwind, negative for tailwind);
  searched up to the Sport speed limit (16 m/s), `at_limit` flags a boundary optimum (a 10 m/s headwind pushes it there);
* endurance `t(P) = integral dsoc 3600 Q_Ah / I(soc, P)` from full to `1 - usable_fraction` with the simulator's battery
  (OCV curve + 0.12 ohm), so I^2R is included; range `(V - V_w) t`. `min P/V` and `max V t(P)` differ by < 0.5 % (I^2R only);
* battery temperature (assumption, no data): capacity -0.4 %/K and resistance +2.5 %/K below 25 C;
  density from ISA + dT and altitude; payload by mass.

### 1.4 Limits (`perf/limits.py`)

*Wind penetration*: the autopilot commands ground velocity, so a headwind `W` needs air speed
`V = V_g + W`. The maximum air speed of a mode is the smallest of: the tilt cap (`tilt(V) = max_tilt`),
the autopilot's horizontal acceleration cap (`T sin(tilt)/m <= max_accel_h`, because in steady flight
the horizontal specific-force command equals the horizontal thrust), and the rotor limit (most loaded rotor at
`T(w_max)`). Ground speed is `min(V_cmd, V_air,max - W)`. *Climb*: vertical trim `T(Vz) = mg + 1/2 rho CdA_z Vz^2` against
the rotor limit and the battery's maximum power `OCV^2/(4R)` at the reserve state of charge, compared with the mode climb limit.

### 1.5 Monte Carlo (`montecarlo/`)

`run_monte_carlo(base_params, dispersions, analysis_fn, n, seed, workers, method)`.
Dispersions are Gaussians truncated to physical ranges (inverse-CDF sampling; plain random or Latin hypercube),
addressed by dotted paths (`rotor.kt`, `aero.cda.0`, `rotor.kappa`...). They come from an
`IdentificationResult` (`identified_dispersions`, or `dispersions_from_estimates` for the saved YAML: standard deviation of
`cda_x`, `k_lin`, capacity and hover power propagated to the model parameters) or an explicit dict
(`dispersions_from_dict`); everything not identified gets an *assumed* uncertainty (table below). The lateral drag area follows `cda_x`.
All random numbers are drawn in the parent from `SeedSequence(seed)` (stream 0 samples, stream 1 per-run seeds for
stochastic analyses), so results are identical for any number of workers and nested in `n` (PERF-REQ-003).
`MonteCarloResult.summary()` gives mean, std, 2.5/97.5 % percentiles with 95 % bootstrap CIs of the percentiles (samples treated as
independent, conservative for LHS); `check_convergence` requires the CI half-width and the half-sample drift of each percentile
below 10 % of the 95 % interval width; `sensitivity()` gives Spearman rank correlations.
`HoverStationKeeping` is a time-domain analysis function (hover in Dryden turbulence with the per-run seed and dispersed parameters).

```python
from mini2sim.vehicle import load_params
from mini2sim.perf import PerfAnalysis, analyze_performance, TrimModel
from mini2sim.montecarlo import ASSUMED, dispersions_from_dict, run_monte_carlo

p = load_params()
mc = run_monte_carlo(
    p,
    dispersions_from_dict({k: "assumed" for k in ASSUMED}, p),
    PerfAnalysis(),
    n=1000,
    seed=0,
    workers=2,
)
print(mc.summary().loc[["v_best_endurance", "v_best_range"]])
```

Command line: `PYTHONPATH=src python scripts/run_performance.py [--params P.yaml] [--identification R.yaml] [--uncertainties U.yaml] --n 1000 --out build/performance`
(figures, `performance_summary.md`, CSVs; about 40 s for n = 1000 with 2 workers).

## 2. Results (nominal parameters, ISA sea level, n = 1000, seed 0)

Dispersions (all *assumed*; 1 sigma): mass 1.5 %, kT 8 %, kQ 12 %, CdA_x 20 %, CdA_z 25 %, k_d 30 %, drive efficiency 0.04,
avionics 0.5 W, kappa 0.05, k_mu 20 %.

| quantity | nominal | MC mean ± std | 2.5 % [95 % CI] | 97.5 % [95 % CI] |
|---|---|---|---|---|
| hover electrical power [W] | 35.3 | 35.6 ± 6.2 | 25.2 [24.0, 25.9] | 48.6 [47.4, 49.8] |
| hover endurance [min] | 24.8 | 25.3 ± 4.8 | 17.4 | 35.7 |
| **best-endurance speed [m/s]** | 6.45 | 6.48 ± 0.43 | **5.72** [5.62, 5.77] | **7.38** [7.25, 7.50] |
| minimum power [W] | 32.2 | 32.5 ± 6.4 | 21.2 | 45.9 |
| maximum endurance [min] | 27.4 | 28.3 ± 6.2 | 18.5 [18.0, 19.3] | 42.7 [40.8, 44.3] |
| **best-range speed [m/s]** | 12.17 | 12.25 ± 0.80 | **10.88** [10.81, 10.98] | **13.94** [13.83, 14.10] |
| maximum range, no wind [km] | 15.4 | 15.9 ± 3.5 | 10.4 [9.9, 10.7] | 24.0 [22.9, 24.9] |
| range at Normal-mode limit (10 m/s) [km] | 14.9 | 15.3 ± 3.4 | 10.1 | 23.0 |
| best-range speed, 5 m/s headwind / tailwind [m/s] | 14.3 / 10.8 | 14.4 / 10.8 | 12.9 / 9.7 | 16.0 (limit) / 12.3 |
| wind penetration Cine / Normal / Sport [m/s] | 9.1 / 13.8 / 18.1 | 9.1 / 13.9 / 18.3 | 7.6 / 12.0 / 15.9 | 11.5 / 16.9 / 21.7 |
| wind penetration Normal, tilt cap only [m/s] | 14.9 | 15.0 ± 1.5 | 12.7 | 18.7 |
| climb rate available [m/s] (limits: C 2, N 3, S 5) | 10.8 | 11.0 ± 1.5 | 8.4 | 14.2 |
| thrust margin at the Sport climb limit | 0.69 | 0.69 ± 0.15 | 0.41 | 0.98 |

Convergence (n = 1000): bootstrap CI half-width / interval width 0.075 (V_be) and 0.044 (V_br), half-sample drift 0.052 / 0.028: converged by the 10 % criterion.

Hover power split (nominal): induced 12.7 W, profile 11.9 W (rotor shaft 24.6 W), electrical 35.3 W. The power minimum
(32.2 W) is 9 % below hover at 6.4 m/s; at the best-range speed the power is 41 W. Time-domain Monte Carlo
(8 runs, 40 s, 20-ft wind 5 m/s): RMS horizontal position error 0.014 m (0.012-0.017), maximum tilt 1.3 deg, mean power 35.6 W (27-48 W
from the parameter dispersion). Sensitivities (one at a time, `sensitivity.csv`): +20 K ISA offset: hover power +3 %, endurance -3 %;
3000 m altitude: hover power +15 %, thrust margin 0.91 -> 0.42; +60 g payload: hover power +37 %, hover endurance -29 %,
V_be 6.4 -> 7.2 m/s; battery at 0 C: endurance -18 %; 5 m/s headwind: range 15.4 -> 9.4 km.
Rank correlations of V_be: CdA_x -0.56, k_d -0.42, k_mu -0.42, kQ -0.30.

### Interpretation

* Best endurance is a gentle flat optimum (power within 3 % between 5 and 8 m/s); the best-range speed (12 m/s) is above the
  Normal-mode limit (10 m/s), so in N mode the range-optimal cruise is the speed limit (14.9 km) and only Sport reaches the optimum.
* The interval of V_be (5.7-7.4 m/s) is driven by the drag parameters and the profile-power growth, the interval of
  the endurance (18-43 min) by kT, kQ and the efficiency (hover power prior, +-17 %): flying one hover and one cruise leg
  (FT-01/FT-06) collapses it, because hover power is directly identified.
* Wind penetration of the equivalent autopilot is limited by its horizontal acceleration cap (4 m/s^2 in N: 13.8 m/s), below the tilt-cap value
  (14.9 m/s); DJI quotes a wind resistance of about 10.7 m/s for the Mini 2 (unverified), within the Normal/Cine intervals.
  The acceleration cap is a model parameter fitted from stick steps; whether the real aircraft keeps full tilt for wind hold is unknown.
* The aircraft has ample climb reserve: even at the Sport limit of 5 m/s the thrust margin is 0.69 (nominal).

## 3. Verification

* PERF-REQ-002: trim residual < 1e-9 (independent `forces_moments`); steady closed-loop simulation (6 cases: levels 4-14 m/s, N and S,
  ISA+20 K, climb with forward speed, 4 m/s headwind) agrees with the trim in tilt, rotor speed and power to < 0.01 % (requirement: 2 %).
  The trim *is* the model, so this tests the solver and the closed-loop steady state, not the model physics.
* PERF-REQ-006: the closed-loop simulator's electrical power in steady level cruise and the trim's power at the same airspeed agree within 2 %
  (both evaluate `RotorPowerModel`), and the power-required minimum is at a positive airspeed. This replaces the earlier statement that the
  simulator and the performance curves differ in cruise.
* VEH-REQ-010..014: single implementation (equal to 1e-9), hover calibration, Glauert inflow, vortex-ring/windmill blending, climb work and no energy recovery (`requirements/wp8.yaml`).
* PERF-REQ-004: decomposition sums, Glauert relation, tangent conditions (also with wind), ideal-battery energy balance, signs of all sensitivities.
* PERF-REQ-005: time-domain ground speed in a steady headwind at limit -2 m/s and +2 m/s matches `V_air,max - W` within 0.3 m/s (negative beyond the limit).
* PERF-REQ-003 / PERF-REQ-001: bit-identical results for 1 and 2 workers, truncation, LHS stratification, bootstrap coverage of a known distribution,
  convergence criterion, intervals for V_be and V_br (fast n = 240; slow n = 1000 convergence test).
* SIM-REQ-039: see section 4.

## 4. Simulator speed-up (autopilot and mixer)

`EquivalentAutopilot.step` and `Mixer.allocate` now use scalar `float` arithmetic (same algorithm and API; `Mixer.allocate_scalar` is the core,
diagnostics are built lazily). The old NumPy implementation is kept in `tests/vehicle/_reference_impl.py` and
`test_scalar_equivalence.py` checks equality to 1e-12 on random states, sticks, modes, densities, saturation and hold branches.

| | before | after |
|---|---|---|
| autopilot step | 306 us | 24.5 us |
| mixer allocate | 27 us | 4.6 us |
| 60 s hover scenario | 3.8 s | 1.7 s |
| 600 s scenario (SIM-REQ-037) | 38.8 s | 17.1 s |

The 600 s trajectories differ by at most 2.4e-12 (all truth columns).

## 5. Limitations

* Results are only as good as the model: nominal parameters are estimates (mass, kT, kQ, CdA, k_d, efficiency); the sensitivity of the wind and range numbers to
  them is in the intervals. Hover power, CdA_x and k_lin are the first quantities the flight tests identify.
* The rotor power model (`kappa`, `k_mu`, `phi`) is shared by simulator and trim; `kappa` and `k_mu` are nominal assumptions until identified from flight power data
  (`sysid.md`). The simulator has no battery temperature effects; the temperature options live in the performance battery model only.
* Battery temperature coefficients are generic; the OCV curve and resistance are assumed; no aging, no rate effects, reserve = `1 - usable_fraction` of state of charge.
* Steady, unaccelerated, no turbulence, vertical plane, no sideslip, no ground effect; descent uses an empirical vortex-ring fit and a windmill-brake branch (VEH-REQ-013), which are approximations without a dynamic inflow model.
* The bootstrap treats Monte Carlo samples as independent; parameter dispersions are independent Gaussians (no identified correlations yet: hover power sets the correlation of kT, kQ and efficiency, which
  makes the hover-power prior wider than a flight measurement would).
* Wind penetration depends on the equivalent autopilot's acceleration cap (see above); real DJI wind-hold behaviour and gusts are not covered.
