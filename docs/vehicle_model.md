# Vehicle model (WP3)

Package `mini2sim.vehicle`. Frames, signs and rotor numbering follow
[`CONVENTIONS.md`](CONVENTIONS.md): NED world, FRD body, scalar-first quaternion
body->NED, PX4 quad-X rotors (1 FR CCW, 2 RL CCW, 3 FL CW, 4 RR CW).
Gravity is **not** part of the model (added by the EOM).

DJI spec values were entered from public product information and are marked
"unverified" in `data/mini2_nominal.yaml` until checked against
<https://www.dji.com/mini-2/specs> (the page was not reachable from the build
environment).

## 1. Equations

**Rotor** (per rotor *i*, speed `w_i` [rad/s], `sigma = rho/rho0`, `rho0 = 1.225`):

```
T_i = kT sigma w_i^2                       (optional: - c_in kT sigma w_i v_c / R, c_in = 0 by default)
Q_i = kQ sigma w_i^2
dw_i/dt = (clip(w_cmd_i, w_min, w_max) - w_i) / tau_m
```

**Rotor shaft power** (battery energy) is *not* `sum kQ w^3` any more: it comes from the single model in `vehicle/rotor_power.py`
(Glauert induced power `kappa T v_i`, axial work `T V_a`, profile power `(1 - phi) kQ sigma w^3 (1 + k_mu mu^2)` with the hover calibration `phi`,
vortex-ring and windmill blending in descent, no energy recovery). It is used by the simulator and the performance trim; equations in `performance.md` section 1.2.
`kappa` (1.15) and `k_mu` (4.65) are rotor parameters, identified from the power curve (see `sysid.md`). At hover the model returns exactly `4 kQ sigma w_h^3`.

Rotor force/moment about the CoM (thrust along `-z_b`, hubs at `r_i`):

```
F_r = [0, 0, -sum T_i]
M_r = sum r_i x (-T_i z_b) + [0, 0, sum s_i Q_i]       s_i = +1 CCW (reaction yaws body clockwise, +z)
```

**Airframe aerodynamics** (Mahony/Kumar/Corke, IEEE RAM 2012; Bangura/Mahony, ACRA 2012),
with `v = v_body - R^T v_wind`:

```
F_par   = -1/2 rho (CdA_x |u| u, CdA_y |v| v, CdA_z |w| w)
F_rotor = -k_d (sum w_i) (u, v, 0)                      linear rotor (flapping) drag
M       = r_cp x F_par + (0, 0, -h_rotor) x F_rotor
```

**Mixer**: `[T, Mx, My, Mz]^T = A [T_1..T_4]^T` with rows `1`, `-y_i`, `x_i`, `s_i kQ/kT`;
allocation is the exact inverse. Saturation priority: yaw is scaled down first;
then the collective is shifted minimally (and if needed roll/pitch scaled) so
roll/pitch moments are kept; remaining violations are clipped. Round-trip error
unsaturated: ~1e-15 (VEH-REQ-003 asks < 1e-12).

**Equivalent autopilot** (see `autopilot.py` docstring): sticks -> velocity commands
in the yaw-aligned frame -> I-P velocity loops (`Kp = 2 zeta wn`, `Ki = wn^2`, accel
limit) -> thrust vector `F = m (a_cmd - g)` with tilt limit -> geometric attitude P
(`K_att`) -> body-rate I-P (`wn`, `zeta`) -> `M = I domega + omega x I omega` -> mixer.
Zero sticks: after braking below `hold_latch_speed` the position/altitude is latched
and held by a P loop; heading is held by the integrated yaw-rate command.
This is an *equivalent* closed-loop model, **not** DJI's firmware. In phase 1 it uses
the true state (no estimator).

## 2. Parameters

Status: **S** = DJI public spec (unverified until checked), **D** = derived,
**A** = assumption/estimate, **ID** = to be identified from flight logs,
**M** = to be measured by the user.

| Parameter | Value | Status | Basis |
|---|---|---|---|
| mass | 0.242 kg | S, M | DJI take-off weight (<249 g class) |
| arm length (half diagonal) | 0.1065 m | S | diagonal 213 mm |
| prop diameter | 0.119 m (4.7 in) | A, M | typical Mini-class prop |
| Ixx, Iyy, Izz | 3.65e-4, 5.43e-4, 8.23e-4 kg m^2 | D, ID | point-mass breakdown (sec. 3); Izz by bifilar pendulum |
| kT | 6.22e-7 N/(rad/s)^2 | A, ID | `C_T,n = 0.10` -> `kT = C_T,n rho0 D^4/(4 pi^2)` |
| kQ | 6.6e-9 N m/(rad/s)^2 | A, ID | hover figure of merit 0.45 |
| kappa | 1.15 | A, ID | induced-power factor of the rotor power model (small rotors 1.1-1.3) |
| k_mu | 4.65 | A, ID | profile-power growth `1 + k_mu mu^2` (Leishman ch. 5) |
| tau_m | 0.030 s | A, ID | small-quad motor/ESC/prop lag |
| w_min, w_max | 150, 1350 rad/s | A | thrust-to-weight ~1.9 at w_max |
| CdA (x, y, z) | 0.0065, 0.0080, 0.0200 m^2 | A, ID | CD ~ 1 times frontal/side/top area |
| k_d (rotor drag) | 5e-6 N/((rad/s)(m/s)) | A, ID | flapping drag, ~0.3 N at 16 m/s |
| battery | 2S 2250 mAh, 7.7 V, 17.32 Wh | S | DJI spec |
| drive efficiency / avionics | 0.75 / 2.5 W | A, ID | ESC x motor; camera+FC |
| C / N / S speed | 6 / 10 / 16 m/s | S | DJI spec |
| C / N / S climb | 2 / 3 / 5 m/s | S | DJI spec |
| C / N / S descent | 1.5 / 3 / 3.5 m/s | S | DJI spec |
| C / N / S tilt limit | 25 / 25 / 40 deg | A | recalled DJI figures, unverified |
| C / N / S accel limit | 2 / 4 / 7 m/s^2 | A, ID | |
| C / N / S yaw rate | 30 / 60 / 130 deg/s | A | |
| velocity loop (h / v) | wn 1.6 / 3.0 rad/s, zeta 0.95 | A, ID | closed-loop step responses |
| attitude / rate loops | 5 rad/s; wn 18 (yaw 8), zeta 1 | A | well below motor lag 1/tau = 33 rad/s |

What is identified later (WP5): kT (hover), CdA and k_d (cruise legs, tilt vs airspeed),
tau_m/loop bandwidths and mode accel limits (stick-step responses), drive efficiency and
avionics power (power logs), kappa and k_mu (power versus airspeed). Fixed: geometry, spin pattern, spec limits, battery energy.

## 3. Inertia from a point-mass breakdown

Uniform boxes `I_xx = m/12 (b^2 + c^2)` etc. about the CoM, plus four point masses at
`(+-a, +-a, -0.012)`, `a = 0.1065/sqrt(2) = 0.0753 m`.

| Part | mass [kg] | geometry | Ixx | Iyy | Izz [kg m^2] |
|---|---|---|---|---|---|
| body (fuselage, gimbal, electronics) | 0.122 | box 145x90x55 mm | 1.13e-4 | 2.45e-4 | 2.96e-4 |
| battery | 0.080 | box 95x45x30 mm | 1.95e-5 | 6.6e-5 | 7.4e-5 |
| 4 motors+props | 4 x 0.010 | at (+-75.3, +-75.3, -12) mm | 2.33e-4 | 2.33e-4 | 4.54e-4 |
| **total** | 0.242 | | **3.65e-4** | **5.43e-4** | **8.23e-4** |

Tested against the YAML in `tests/vehicle/test_params.py`.

## 4. Momentum-theory sanity check (nominal parameters, ISA sea level)

Hover thrust per rotor 0.593 N; total disc area `A = 4 pi D^2/4 = 0.0445 m^2`.

* hover speed 977 rad/s (9330 rpm); thrust margin at `w_max`: 91 % (req. >= 30 %)
* induced velocity `v_i = sqrt(T/(2 rho A)) = 4.67 m/s`, ideal power `T v_i = 11.1 W`
* shaft power at hover `sum kQ w^3 = 24.6 W` (the rotor power model is calibrated to return this at hover) -> **figure of merit 0.45** (typical 0.4-0.6 for small rotors)
* electrical hover power `24.6/0.75 + 2.5 = 35.3 W` -> hover endurance 26.5 min at 90 % usable energy
* The 31 min spec at ~17 kph implies an average power `17.32 Wh / 0.517 h = 33.5 W`;
  with the same efficiencies, shaft power 23.3 W, implied **FM <= 0.48** (forward flight needs
  less induced power than hover, so the hover FM is lower than this bound). The spec is plausible.

## 5. Known limitations

* No ground effect, no rotor inflow dynamics (the vortex-ring state only enters the power model as an empirical fit): the rotor is quasi-static
  apart from the first-order motor lag; the optional axial-inflow correction of thrust is off by default (thrust does not depend on airspeed; only the power does).
* No rotor gyroscopic/reaction inertia terms, no blade-flapping moment beyond the linear rotor drag.
* Parasitic drag is axis-decoupled quadratic; no lift/pitching moment of the fuselage.
* Single time constant for all motors; no battery voltage sag (motor speed limit constant).
* The autopilot is an equivalent model, not DJI's: gains, accel and tilt limits are assumptions
  to be identified; it uses the true state without estimator delay/noise; no wind estimation,
  no obstacle avoidance, no GNSS/barometer dynamics; sticks are mapped linearly (no expo).
* Mass, CoM, inertia and propeller diameter must be measured before real-flight conclusions.
