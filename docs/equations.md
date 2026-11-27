# Equations as implemented

Notation: `q = [qw, qx, qy, qz]` scalar-first Hamilton quaternion, body -> NED;
`R(q)` the corresponding DCM (`v_ned = R v_body`); `omega = (p, q, r)` body rate
w.r.t. NED in body axes; `v = (u, v, w)` CoM velocity in body axes; `x` the
13-vector `[pos_ned, vel_body, quat, omega_body]`
(see [CONVENTIONS.md](CONVENTIONS.md)). Code: `src/mini2sim/core`, `env`,
`verification/nesc`.

## 1. Frames and attitude (`core/quaternion.py`)

* World frame NED (x North, y East, z Down), body frame FRD (x forward, y right,
  z down), origin at the CoM. The flat-Earth NED frame is treated as inertial.
* Euler 3-2-1: `R = Rz(psi) Ry(theta) Rx(phi)`.
  Quaternion from Euler:
  `qw = cr cp cy + sr sp sy`, `qx = sr cp cy - cr sp sy`,
  `qy = cr sp cy + sr cp sy`, `qz = cr cp sy - sr sp cy`
  (`c`/`s` of the half angles). Back: `phi = atan2(2(wx+yz), 1-2(x^2+y^2))`,
  `theta = asin(2(wy - zx))`, `psi = atan2(2(wz+xy), 1-2(y^2+z^2))`.
  At `|theta| = 90 deg` the roll is set to 0 and the yaw takes the combined
  rotation (the DCM is reproduced, the individual angles are not unique).
* DCM of a unit quaternion:
  `R = [[1-2(y^2+z^2), 2(xy-wz), 2(xz+wy)], [2(xy+wz), 1-2(x^2+z^2), 2(yz-wx)], [2(xz-wy), 2(yz+wx), 1-2(x^2+y^2)]]`.
* Kinematics: `q_dot = 1/2 q (x) [0, omega] = 1/2 Omega(omega) q` with
  `Omega = [[0,-p,-q,-r],[p,0,r,-q],[q,-r,0,p],[r,q,-p,0]]` (skew-symmetric, so
  the continuous flow preserves `|q|`).
* Exponential map (small-angle safe) `q = [cos(a/2), sin(a/2) n]`,
  `a = |rotvec|`; used for exact constant-rate steps and attitude errors.

## 2. Rigid-body EOM (`core/eom.py`)

For mass `m`, inertia tensor `I` about the CoM (full tensor allowed),
non-gravitational force `F` and moment `M` in body axes and gravity `g_ned`:

```
pos_dot   = R(q) v
v_dot     = F/m + R(q)^T g_ned - omega x v
q_dot     = 1/2 q (x) [0, omega]
omega_dot = I^-1 ( M - omega x (I omega) )
```

Derivation: Newton in the inertial (NED) frame is `d(m v_ned)/dt = R F + m g`.
With `v_ned = R v`, `d(R v)/dt = R (v_dot + omega x v)`, so
`m (v_dot + omega x v) = F + m R^T g`. Euler's equation `dH/dt = M` with
`H = I omega` in the rotating body frame gives `I omega_dot + omega x I omega = M`.
Gravity enters only here; force models return body-axis forces without weight.
Torque-free invariants used as tests: rotational energy `T = 1/2 omega^T I omega`
and inertial angular momentum `R I omega` (SIM-REQ-003).

## 3. Integrators (`core/integrators.py`)

Classical RK4 (`k1..k4`, `x+ = x + h/6 (k1 + 2k2 + 2k3 + k4)`); the global
error is `O(h^4)` and is verified by a step-halving study against a DOP853
reference at `rtol = 1e-13` (observed order 3.8-4.2, SIM-REQ-002). Because no
explicit scheme preserves `|q|`, the driver supports a post-step hook that
renormalises `x[6:10]`. `integrate_adaptive` wraps `scipy.integrate.solve_ivp`.

## 4. Atmosphere (`env/atmosphere.py`)

Troposphere of the US-1976 standard atmosphere (geopotential `-5 .. 11 km`):

```
H = r0 h / (r0 + h),  r0 = 6 356 766 m           (geometric h -> geopotential H)
T = T0 + dT - L H,    L = 6.5 K/km, T0 = 288.15 K
p = p0 ((T0 + dT - L H)/(T0 + dT))^(g0/(R L)),   p0 = 101 325 Pa, R = 287.05287
rho = p/(R T),  a = sqrt(1.4 R T),  mu = 1.458e-6 T^1.5/(T + 110.4)
```

`dT` shifts the temperature profile at constant sea-level pressure (ISA + dT).

## 5. Gravity (`env/gravity.py`)

* Constant: `g = [0, 0, 9.80665]` in NED.
* WGS-84 normal gravity (Somigliana + free-air height term):
  `gamma = gamma_e (1 + k sin^2 phi)/sqrt(1 - e^2 sin^2 phi)`,
  `gamma(h) = gamma [1 - 2/a (1 + f + m - 2 f sin^2 phi) h + 3 h^2/a^2]`.
* J2 gravitation (NESC): `U = GM/r [1 - J2 (a/r)^2 (3 z^2/r^2 - 1)/2]`,
  `a_x = -GM x/r^3 [1 + 3/2 J2 (a/r)^2 (1 - 5 z^2/r^2)]` (same for y),
  `a_z = -GM z/r^3 [1 + 3/2 J2 (a/r)^2 (3 - 5 z^2/r^2)]`.

## 6. Wind and Dryden turbulence (`env/wind.py`)

Wind is the air-mass velocity w.r.t. the ground in NED; the vehicle's
air-relative velocity is `v_ground - wind`. Models: constant, power-law shear
`u(h) = u_ref (h/h_ref)^alpha`, sum of models, Dryden gusts.

Dryden filters (MIL-HDBK-1797 / MIL-F-8785C), gusts in turbulence axes, airspeed
`V`, scale lengths `L`, intensities `sigma`:

```
H_u = sigma_u sqrt(2 L_u/(pi V)) / (1 + (L_u/V) s)
H_v = sigma_v sqrt(  L_v/(pi V)) (1 + sqrt3 (L_v/V) s)/(1 + (L_v/V) s)^2
H_w = sigma_w sqrt(  L_w/(pi V)) (1 + sqrt3 (L_w/V) s)/(1 + (L_w/V) s)^2
H_p = sigma_w sqrt(0.8/V) (pi/(4b))^(1/6) / (L_w^(1/3) (1 + (4b/(pi V)) s))
H_q = (s/V)/(1 + (4b/(pi V)) s) H_w,    H_r = (s/V)/(1 + (3b/(pi V)) s) H_v
```

Low altitude (`h` in ft, `W20` = 20-ft wind): `L_w = h`,
`L_u = L_v = h/(0.177 + 0.000823 h)^1.2`, `sigma_w = 0.1 W20`,
`sigma_u = sigma_v = sigma_w/(0.177 + 0.000823 h)^0.4`, valid for
10 ft <= h <= 1000 ft (clamped outside). The MIL spectra are one-sided in
spatial frequency, equivalent to white noise of intensity `pi` in the time
domain (the code scales `B` by `sqrt(pi)`).

Discretisation: each channel set is a state-space system `x' = A x + B n`,
`y = C x`. For step `dt`, the exact equivalent
`x_{k+1} = Ad x_k + w_k`, `Ad = expm(A dt)`, `w_k ~ N(0, Qd)`,
`Qd = P - Ad P Ad^T`, where `P` solves `A P + P A^T + B B^T = 0`. The initial
state is drawn from `N(0, P)`; the process is stationary with exactly the
target variance and the Dryden correlation at the sampling instants. A seeded
`numpy.random.Generator` makes realisations reproducible (SIM-REQ-021).

## 7. NESC rotating-Earth EOM (`verification/nesc`)

Kept separate from the flat-Earth EOM. Inertial formulation in ECI with state
`[r, v, q_b2i, omega_bi]`:

```
r_dot = v;   v_dot = g_J2(r) + R F_aero/m
q_dot = 1/2 q (x) [0, omega_bi];   omega_dot = I^-1 (M_aero - omega_bi x I omega_bi)
```

ECI -> ECEF: `Rz(omega_E t)`, `omega_E = 7.292115e-5 rad/s`; ECEF <-> geodetic on
WGS-84; NED at geodetic `(phi, lambda)`. Initial conditions:
`v_eci = C_ned2ecef v_ned + omega_E x r`; `omega_bi = omega_b/ned + C_b<-ned omega_E`.
Aerodynamics: `F = -qbar S C_D v_air/|v_air|` with `v_air = v - omega_E x r`,
`L = qbar S b (C_lp p b/2V + C_lr r b/2V)`, `M = qbar S c C_mq q c/2V`,
`N = qbar S b (C_np p b/2V + C_nr r b/2V)`, `V >= 0.5 ft/s`. See
`verification/nesc/README.md` for the comparison results.

## 8. Rotor shaft power (`vehicle/rotor_power.py`)

One model for the simulator's battery energy and the performance trim. Per rotor, `v_h = sqrt(T/(2 rho A))`, `V_a` and `V_p` the
air-relative velocity components along and in the plane of the disc, `mu = V_p/(w R)`:

```
P_shaft = max(kappa T v_i + T V_a, 0) + (1 - phi) kQ sigma w^3 (1 + k_mu mu^2),     v_i = nu v_h
nu sqrt(y^2 + (x + nu)^2) = 1        x = V_a/v_h, y = V_p/v_h      (Glauert, climb and forward flight)
nu = 1 - 1.125 x - 1.372 x^2 - 1.718 x^3 - 0.655 x^4     vortex-ring fit, -2 <= x < 0, blended with the Glauert solution
nu = -x/2 - sqrt(x^2/4 - 1)                              windmill brake, x < -2
```

`phi` makes the hover shaft power exactly `4 kQ sigma w_h^3`; there is no energy recovery. Details, parameters (`kappa`, `k_mu`)
and use: `performance.md` section 1.2, `simulator.md` section 5; identification: `sysid.md`.
