# System identification

Package: `mini2sim.sysid`. Input: canonical flight logs (`mini2sim.logs`, 10 Hz, SI, NED) and the
manoeuvre segments of `mini2sim.logs.segment`. Output: parameters **with uncertainties** and a
provenance record. Everything is developed and tested on synthetic logs with known truth
(`tests/sysid/_gen.py`, `tests/logs/synth_log.py`); the full-simulator truth-recovery test is added
with the full simulator (`docs/validation.md`, section 3).

```python
from mini2sim.sysid import identify, to_vehicle_params, save_result, IdentificationConfig

res = identify(logs, mass_kg=0.242, config=IdentificationConfig(response_n_boot=50))
save_result(res, "build/identification.yaml")  # values, std, 95 % intervals, provenance
params = to_vehicle_params(res, base)  # new VehicleParams, base untouched
```

| Module | Estimates | Fed by (flight-test card) | Method |
|---|---|---|---|
| `hover` | trim tilt, wind from tilt, hover power, SOC decay, endurance, position-hold quality | FT-01 hover, FT-08 endurance | statistics, drag-model inversion, OLS |
| `drag` | `CdA_x`, `k_lin`, wind per flight (optional trim offset) | FT-06 legs in opposite headings | nonlinear LS + Jacobian covariance + pair bootstrap |
| `response` | `K`, `tau` or (`wn`, `zeta`), rate limit `a_max`, delay, per mode/channel; tilt-per-acceleration | FT-02..05 stick steps | continuous-time simulation on the log grid, NLS, BIC model selection, bootstrap |
| `battery` | OCV(soc), `R_int`, capacity, `P(v)` curve | FT-06, FT-07, FT-08 | linear LS, coulomb counting, WLS |
| `pipeline` | all of the above, mapping to `VehicleParams`, YAML | all | – |

## Common conventions

* **Uncertainty.** Every scalar is an `Estimate(value, std, unit, boot_ci95, method)`. `std` is the
  Gauss-Newton (Jacobian) 1-sigma, `boot_ci95` the bootstrap percentile interval when requested (response CIs are padded by the numerical floor).
  Covariances are `s^2 (J^T J)^-1` with `s^2 = RSS/(n-p)`, inflated where residuals are known to be
  correlated (lag-1 factor `(1+rho)/(1-rho)` for responses; Birge ratio `max(1, chi2/dof)` for
  drag) and never deflated. Documented floors (a sensor/model error that no amount of data
  removes): 0.5 % on every response parameter, 1 % on `R_int`, 0.5 % on capacity, a staircase term
  for the SOC slope.
* **Calibration is a requirement** (ID-REQ-003): over repeated noisy 10 Hz quantised realisations
  >= 90 % of errors lie within 2 sigma and the rms normalised error is < 1.5. Measured on the
  synthetic data: drag 100 % within 2 sigma, rms z 0.55-0.77 (conservative: the 0.01 m/s^2
  observation floor); response parameters rms z about 0.4-0.9; battery rms z 0.3-0.35.
* **Segments, not logs.** Estimators consume `Segment`s (and the logged signals inside them); the
  pipeline records which segments each estimator used (`provenance.segments_used`).
* **What the logs do not contain**: no wind, no motor commands, no raw IMU. Wind is therefore a
  *nuisance parameter* estimated jointly with drag (constant per flight); battery current may be
  absent or magnitude-only (`docs/data_pipeline.md`), which the battery estimator handles explicitly.

---------------------------------------------------------------------------------------------------

## 1. Drag and wind (`drag.py`)

**Manoeuvre.** FT-06: `rc_pitch` held >= 12 s at 0.25/0.5/0.75/1.0 (N) and 0.5/1.0 (S), then the same
amplitude flown back in the opposite heading. Each `cruise` segment is reduced to one observation
from its steady tail (last 50 %).

**Equations.** In steady level flight the horizontal thrust balances drag. The thrust specific force
in the heading frame (forward, right) follows from the logged Euler angles (thrust vector
`-T z_b`, `T cos(theta) cos(phi) = m g_eff`):

    a_t = ( -g_eff tan(theta),  g_eff tan(phi) / cos(theta) ),     g_eff = g - d(v_up)/dt

and the observation `y = R(psi) a_t - dv_g/dt` (NED, ground acceleration subtracted, so slow
residual transients do not bias the result) must equal `D(v_a)/m` with the vehicle's drag law
(`vehicle/aero.py`) in heading-frame components `(u, v) = R(psi)^T (v_g - w)`:

    D_f = 1/2 rho CdA_x |u| u + k_lin u          D_r = 1/2 rho CdA_y |v| v + k_lin v

Unknowns: `CdA_x`, `k_lin = k_d * sum(omega)` and the wind `w = (w_n, w_e)` of each flight (and
optionally a body-frame tilt offset `b`, entering as `+g b`). `CdA_y = ratio * CdA_x` with the
nominal ratio (not identifiable: the lateral air speed is only the small crosswind). Observations
are weighted by their standard error (SEM with autocorrelation correction + the slope error of the
velocity regression, floor 0.01 m/s^2).

**Assumptions.** Quasi-steady, level flight (vertical drag and the climb term of `g_eff` are
negligible), wind constant during the flight (`wind_scope='flight'`; `'global'` pools flights),
no gusts, constant air density, the aircraft regulates *ground* velocity (true for the DJI sticks:
the commanded quantity is ground speed), drag along heading axes only, linear + quadratic law.

**Identifiability, why opposite headings.** The aircraft holds ground speed `V` along its heading,
so the air-relative speed on one heading is `V - w_par`. On a single heading with `n` distinct
speeds the force is `c (V - w)^2 + k (V - w) = c V^2 + (k - 2 c w) V + (c w^2 - k w)`: three
polynomial coefficients for three unknowns (`c`, `k`, `w_par`) -- formally identifiable only with
**three or more distinct speeds** and then with a large variance (3x larger in our tests; wind and
`CdA` correlation > 0.95 with two speeds, where the condition number rises by a factor > 100 and the
fit breaks down, see `test_opposite_headings_make_wind_and_drag_identifiable`). A leg and its reverse
(`w_par -> -w_par`) have air speeds `V - w_par` and `V + w_par`, so their *even* part in `w_par`
fixes the drag and the *odd* part fixes the wind; the crosswind component rotates the thrust vector
away from the track and is observed directly from the direction of `a_t`. The estimator flags
wind groups without opposite-heading legs (`DragResult.warnings`) and reports the correlation matrix
and condition number.

**Accuracy at 10 Hz (synthetic, 12 legs, N+S).** `CdA_x`: 0.5-1 % (1 sigma), `k_lin`: 1-2 %, wind:
0.01-0.03 m/s; bootstrap intervals (resampling leg *pairs*) agree. `CdA` scales with `1/rho` (use
the density of the flight altitude) and with the mass.

**Failure modes.** Gusts/turbulence (inflates chi2 -> larger sigma, not bias); a constant trim
offset (pitch bias) is absorbed by the wind unless `fit_bias=True` and legs in at least two
non-parallel headings are flown; unsteady legs (speed std > 0.3 m/s are already rejected by the
segmenter); strong wind with sticks that saturate the tilt limit (then `y` is no longer the
unconstrained balance); leg too short (steady part < 8 samples is skipped).

## 2. Hover (`hover.py`)

**Manoeuvre.** FT-01 (60 s hovers, 10 and 30 m, modes N/S/C) and FT-08 (endurance hover).

* *Trim tilt:* mean roll/pitch over each hover. In a hover the ground velocity is held, so
  `m a_t = D(-w) + m g b`: the tilt is wind drag plus a trim offset `b`. **`b` and `w` are not
  separable in one hover.** `wind_from_hover` inverts the drag law for `w` given the fitted drag
  (2 equations, 2 unknowns) and propagates by Monte Carlo (i) the tilt SEM, (ii) a trim prior
  `b ~ N(0, 0.3 deg)` per axis (level-calibration accuracy; configurable) and (iii) the drag
  covariance. A 0.3 deg trim looks like a ~1 m/s wind: the reported wind sigma is ~0.5-1 m/s by
  design. Hovers in calm air or `fit_bias=True` in the drag fit pin `b` down.
* *Hover power* (needs current): duration-weighted mean of `V I` with autocorrelation-aware SEM;
  `P/m` reported. Without current: `P = -d(soc)/dt * E_rated` (`power_from_soc`) with the rated
  energy uncertainty (10 %) added.
* *SOC slope and endurance:* pooled OLS of `soc(t)` with one intercept per hover; `T = (soc_start
  - reserve)/rate`. The 1 % SOC resolution makes a 60 s hover (about 3 quanta) nearly useless:
  the slope variance gets a staircase term `0.15 q/T` (calibrated by simulation over random
  quantisation phases; rms error 0.07-0.12 q/T, max 0.2 q/T) and the endurance is only reported
  when the decrease is significant (> 2 sigma). Use the FT-08 hover (>= 5 min).
* *Hold quality:* rms/95th-percentile horizontal deviation from the hover mean, vertical rms,
  rms speed, yaw drift [deg/min] (GNSS noise included: these are as-logged metrics).

**Accuracy.** Hover power 0.1-0.3 %; SOC rate 2-10 % depending on duration (5 % at 150 s, 1 % at
400 s); endurance inherits it. **Failure modes:** hover not at rest (gusts), battery warm-up,
SOC rounding/plateau of the fuel gauge, aircraft-reported SOC that is energy- rather than
charge-based.

## 3. Closed-loop response (`response.py`)

**Manoeuvre.** FT-02/03 pitch/roll steps (4 s), FT-04 throttle steps (3 s), FT-05 yaw steps (3 s), at
25/50/100 % both signs, per mode. Each step gives a window: 1 s pre-roll, the hold, and up to 5 s
after release (stopping at the next stick activity).

**Model** (`vc = K(u) u`; `K` = mode limit): see the table in the module docstring:

    fo      v' = (vc - v)/tau
    fo_lim  v' = clip((vc - v)/tau, -a_neg, a_pos)
    so      v'' + 2 zeta wn v' + wn^2 v = wn^2 vc
    so_lim  a = clip(wn^2 I - 2 zeta wn v, -a_neg, a_pos),  v' = a,  I' = (vc - v) frozen while clipped

`so_lim` has exactly the structure of the equivalent autopilot's velocity loop (I-P form,
acceleration limit with anti-windup). Optional pure delay `delta` on the stick. Channels: pitch
(body-forward velocity), roll (body-right velocity), throttle (climb rate, asymmetric `K_up`/`K_dn`
and `a_pos`/`a_neg`), yaw (the rate model is observed through the yaw *angle*, i.e. through its
integral, so no differentiation of noisy data).

**Estimation.** The stick is the piecewise-linear interpolation of its 10 Hz samples (exact
first-order-hold discretisation for the linear models, RK4 with 4 sub-steps for the rate-limited
ones; `stick_interp='hold'` for logs whose stick is a held step signal). The model starts at rest
from the pre-step value; the per-window offset of the measured output is profiled out (variable
projection), so the noisy pre-roll mean does not enter. Bounded NLS (`scipy.optimize.least_squares`)
with a vectorised grid stage (the rate limit makes the cost non-convex) and a custom
batched Jacobian. The integrator freeze is smoothed over a 1 % band so that the cost is continuous in
the parameters. 10 Hz sampling therefore enters through the *simulation on the log grid*, not through
a derivative.

**Model selection.** All candidates (`fo`, `fo_lim`, `so`, `so_lim`, with/without delay via
`delay='auto'`) are fitted; the BIC (or AIC/AICc) picks one; a limit model is rejected if its limit
is at a bound or has std > value (not identified). Throttle/yaw with small steps never saturate:
the limit is then simply not identifiable and the simpler model wins (reported in `candidates`).
`ResponseResult.tau_eq` is the equivalent first-order time constant (`tau` or `2 zeta/wn`), the
mean residence time, comparable across models.

**Attitude-to-velocity relation.** `a_tilt = c0 + c_acc a_model + c_vel v_model` is regressed on the
fitted model's acceleration and velocity: `c_acc = 1` for a rigid vehicle, `c_vel` = linear drag per
mass, `c0` = trim; the peak tilt observed is returned (a lower bound of the tilt limit unless it
saturated).

**Accuracy at 10 Hz (synthetic, one set of 6 steps per channel).** `K`: 0.1-0.5 %, `tau`/`wn`/`zeta`:
0.3-2 %, `a_max`: 0.5-1 % (floor 0.5 % each); pure delay 0.01-0.02 s. **Identifiability limits:**
`a_max` only when steps are large enough to saturate; delay and `tau` are partially confounded
(an effective dead time of ~tau/10 is invisible at 10 Hz); `wn` and `zeta` are correlated for
overdamped responses; GNSS velocity latency looks like a delay.

**Failure modes.** Cross-talk > 8 % stick (the segmenter keeps only single-axis runs); steps
that start before the aircraft is at rest; wind gusts during the window; stick channel quantised to
steps (use `stick_interp='hold'`); first-order data forced into `so` (BIC prefers `fo`).

## 4. Battery and power (`battery.py`)

`V = OCV(soc) - R_int I` (OCV a cubic in `soc - 0.5`) is linear in the unknowns and solved by OLS
over airborne samples; `R_int` needs load variation at similar SOC (hover/climb/cruise).
Capacity by coulomb counting `Q(t) = int I dt / 3600 = a - C soc` (one intercept per flight).
Power points `P = V I` per cruise leg/hover/climb against the air speed (ground speed minus the
drag-fit wind), then `P(v) = p0 + p2 v^2 + p3 v^3` by WLS (Birge-scaled), with `predict(v)`
returning mean and std. `climb_slope` is `dP/dvz` (theory `m g / eta`).

**Without current** (the Mini 2 log may only have voltage/SOC, or the parser yields NaN): `R_int` and
capacity are unidentifiable (flagged). The power curve is then regressed from the SOC history,
`soc(t) = c - (1/C_rated) sum_j theta_j int v_air^{p_j} / V dt` (charge counting with the measured
voltage, which removes the load-dependent voltage sag; using energy instead biased `p3` by 2x in
tests), with the 10 % uncertainty of the rated capacity added; the basis functions are strongly
collinear, so expect 5-10 % at the best speeds and worse elsewhere. **Failure modes:** SOC
that is not charge-based, temperature effects (cold packs have larger `R_int`), voltage relaxation
after high loads (no RC dynamics), polynomial OCV outside the flown SOC range (`soc_range` is stored).

## 5. Mapping to vehicle parameters (`to_vehicle_params`)

*Direct* = the identified quantity is the vehicle parameter; *effective* = the closed-loop equivalent
of a parameter of the equivalent autopilot or conditional on assumed base values. A parameter is
mapped only when its relative std < 50 %; everything is recorded in `VehicleParams.extra['sysid_mapping']`.

| Identified | Vehicle parameter | Kind |
|---|---|---|
| mass (input) | `mass_properties.mass` | direct |
| `CdA_x`; `CdA_y = CdA_x * ratio` | `aero.cda[0]`, `aero.cda[1]` | direct; assumed ratio |
| `k_lin / sum(omega_hover)` | `aero.rotor_drag_k` | effective (hover speed from base `kt`) |
| pitch/roll `K` | `modes[m].max_speed_h` | direct |
| pitch/roll `a_pos` (limit model selected) | `modes[m].max_accel_h` | effective |
| throttle `K_up`/`K_dn` | `modes[m].max_climb`/`max_descent` | direct |
| yaw `K` | `modes[m].max_yaw_rate_deg_s` | direct |
| pitch/roll `(wn, zeta)` or `tau` (-> `wn = 2/tau`, `zeta = 1`, equal mean delay) | `autopilot.vel_h_wn`, `vel_h_zeta` | effective |
| throttle `(wn, zeta)`, `a_pos`/`a_neg` | `vel_v_wn`, `vel_v_zeta`, `accel_v_up`/`down` | effective |
| yaw `tau_eq` (-> `2/tau_eq`) | `autopilot.rate_yaw_wn` | effective |
| capacity (coulomb counting) | `battery.capacity_mah` | direct |
| power curve `P(v)` (level hover and cruise points) | `rotor.kappa`, `rotor.k_mu` | effective (see 5.1; only if both have std < 50 %) |
| hover power (at the hover air speed) | `battery.drive_efficiency` | effective (base `kt`, `kq`, avionics power; skipped if outside 0.3-1) |

Global (non per-mode) gains are taken from mode N if identified, else the first mode. Not mapped
(no defensible mapping): the tilt limit (peak tilt is only a lower bound), attitude/rate-loop
bandwidths (not observable at 10 Hz: the attitude dynamics are 5-20 rad/s), `kt`, `kq`, inertia.

### 5.1 Rotor power factors (`fit_rotor_power`, ID-REQ-007)

The simulator and the steady-flight trim share one rotor power model
(`vehicle/rotor_power.py`): induced power `kappa T v_i` (Glauert inflow) and profile power
`(1 - phi) kQ sigma w^3 (1 + k_mu mu^2)`, with `phi` fixed by the hover calibration. The shape of
the measured `P(v)` therefore constrains `kappa` (depth of the power bucket at moderate speed) and
`k_mu` (rise at high speed):

1. Level hover and cruise power points `(v_air, P, std)` of the battery analysis (`|vz| <= 0.5 m/s`)
   are the data; the std has a floor of 0.3 % of `P`. At least 4 points spanning >= 4 m/s of air
   speed are required, otherwise `kappa`, `k_mu` are not identified (warning, nominal kept).
2. The drive efficiency `eta` is the hover-power calibration: the trim shaft power at the hover air
   speed over `P_hover - P_avionics` (curve value at `v = 0` if there is no hover power). The fit
   does not change it, so hover power stays exactly calibrated (`eta` is re-derived once with the
   fitted `kappa`, which only matters in strong hover wind).
3. Bounded least squares (`kappa` in [1.0, 1.6], `k_mu` in [1, 10]) of
   `TrimModel(params, PerfConfig(rho)).solve(v).p_electrical` against the points. Uncertainties come
   from the Jacobian at the solution, `cov = (J^T W J)^-1 max(chi2_red, 1)`; they are reported as
   `rotor.kappa`, `rotor.k_mu` in `parameters` (and `rotor_power` with their correlation, which is
   typically > 0.9 because the two trade off against each other).
4. `to_vehicle_params` maps both onto `rotor.kappa`, `rotor.k_mu` (kind *effective*: they absorb
   every unmodelled power effect, and depend on the base `kt`, `kq`, mass, drag mapped before) only
   when both pass the relative-std test; otherwise the nominal values are kept and a warning (and a
   `skipped` mapping note) says so. `identify` uses the nominal base parameters; `to_vehicle_params`
   re-fits with the base it is given (after the drag mapping).

**Hover air speed.** Hover power is measured in the (small) mean wind, so the ground speed is zero
but the air speed is not. `_hover_air_speed` is the duration-weighted mean wind magnitude of the
hovers (hover-tilt wind per log, else the cruise-leg wind); the efficiency calibration evaluates
the trim shaft power at that air speed rather than at `v = 0`.

**Failure modes:** a power curve that covers only low speeds (no k_mu information; strong `kappa`-`k_mu`
correlation); wrong base `kt`/`kq`/mass (absorbed into `kappa`, `k_mu`); results at a bound are
flagged.

## 6. Provenance (`save_result`)

The YAML holds `parameters` (flat name -> value/std/intervals/unit/method), the per-estimator
diagnostics (`drag`: covariance, correlation, condition number, per-leg observations; `response`:
all candidate models with BIC/AIC; `hover`, `battery`), the `config`, and `provenance`: input log
names/durations, every detected segment, every segment used by each estimator, mass, seed, software
versions and the UTC creation time.

## 7. Changes made by the end-to-end work

Running the estimators on logs of the full 6-DoF simulator (`docs/validation.md`) revealed four
model-structure effects that the hand-made generators of `tests/sysid/_gen.py` do not have. All are
opt-in or additive; the defaults reproduce the previous behaviour.

| Change | Where | Why |
|---|---|---|
| `drag_body_axes` (default `False`; `True` in the end-to-end work and the scripts) | `drag.extract_legs(body_axes=)`, `IdentificationConfig` | The vehicle model applies airframe drag along the *body* axes. With tilt `theta` the thrust-balance observation is `1/2 rho CdA cos(theta) u^2 + k_lin u / sqrt(cos(theta) cos(phi))`, so the heading-frame model of section 1 is biased by 10 % of the drag at 27 deg tilt (CdA -6 %, `k_lin` +10 % on a Sport leg set). With the correction CdA is within 1 %. |
| `response_stick_deadband` (default 0) | `response.extract_windows(stick_deadband=)` | The controller maps the stick as `sign(u)(|u|-db)/(1-db)`; a pure `vc = K u` model biases `K` by several % for mixed amplitudes. The dead-band is an *input* (it trades against `K` unless several small amplitudes are flown). |
| `speed_gain` / `cruise.<mode>.K` | `drag.cruise_speed_gain`, `IdentificationResult.speed_gain` | `K` (the mode speed limit) from the 4 s step fits is extrapolated from transients that end before the velocity settles (-5 % ... -9 %, with an understated sigma). The steady tail of the cruise legs gives `K = v_fwd / u_eff` directly (0.05 % error, 0.5 % sigma) and `to_vehicle_params` prefers it for `max_speed_h`. Replaying with the step-fit `K` instead made the position error 3x larger. |
| IV estimate of `R_int` | `battery.fit_voltage_model` | The measured current has noise (0.1 A) and is sample-and-held; OLS of `V` on `I` is attenuated by `var(noise)/var(I)` (-4 ... -10 % on a hover-dominated log, 3-4 sigma). The current one hold period earlier (independent noise, nearly the same load) is used as instrument; falls back to OLS if the instrument is weak. |

## 8. Open items

* ~~End-to-end truth recovery on logs from the full 6-DoF simulator~~ -- done, see `docs/validation.md` section 3.
* First real logs: check the sign/units of `batt_current`, the stick-to-output latency (`delay='auto'`),
  and whether the DJI fuel gauge is charge- or energy-based.
