# NESC 6-DoF atmospheric check-cases (SIM-REQ-010)

Harness for the NASA Engineering and Safety Center 6-DoF verification cases
(NASA/TM-2015-218675, *Check-Cases for Verification of Six-Degree-of-Freedom
Flight Vehicle Simulations*; case definitions and participant results on
<https://nescacademy.nasa.gov/flightsim/2015>).

| Case | Body | Description | Status |
|---|---|---|---|
| 1 | sphere | dropped from 30 000 ft, dragless, J2 gravity, WGS-84 rotating Earth, US-1976 atmosphere | implemented, compared with reference data |
| 2 | brick | as 1, tumbling at inertial `[10, 20, 30]` deg/s, dragless, undamped | implemented, compared with reference data |
| 3 | brick | as 2 with rate damping `C_lp = C_mq = C_nr = -1` | implemented, compared with reference data |
| 4-8 | sphere | spherical / rotating / ellipsoidal Earth, steady and varying wind | **not implemented** |

## What was compared, and against what

**Reference data are real NESC data, not synthetic.** The NESC site publishes
the output of several independent simulations per case (`Atmos_0N_sim_MM.csv`,
0.1 s or 0.01 s sampling, 30 s). `build_reference.py` downloads them and stores,
per case, the **median over the participants** (6 sims for case 1, 5 for cases
2 and 3, sampled every 0.1 s) in `data/atmos_0N_ref.csv`, plus
`data/participants.json` with every participant's maximum deviation from that
median. Total data size ~0.4 MB. Source URL pattern:
`https://nescacademy.nasa.gov/workshop/FlightSim/2015/atmos_scn_0N/Atmos_0N_sim_MM.csv`.
Run `python -m mini2sim.verification.nesc.build_reference` (network needed) to
regenerate them. The NESC pages note that the data may differ slightly from the
printed report (errata); the web data are what is used here.

The harness (`harness.run_case`) integrates the rotating-Earth EOM with
fixed-step RK4 (`dt = 0.05 s`; `dt = 0.01 s` in the slow test) and writes the
NESC column set (ft, deg, slug...). `harness.compare` checks, for each variable
in `tolerances.TOLERANCES[case]`, the maximum absolute difference over all 301
samples (angles modulo 360 deg). The rationale of every bound is in
`tolerances.py`: at or above the agreement of the bulk of the NESC
participants, well below the signal size.

Achieved maximum errors (against bounds), selected:

| Variable | Case 1 | Case 2 | Case 3 | Tolerance (1 / 2 / 3) |
|---|---|---|---|---|
| ECEF x position [ft] | 7e-6 | 7e-6 | 7e-6 | 3e-3 |
| Altitude MSL [ft] | 5e-6 | 4e-6 | 4e-6 | 3e-3 |
| NED vertical velocity [ft/s] | 2e-7 | 2e-7 | 2e-8 | 2e-4 |
| Euler roll [deg] | 3e-8 | 6e-5 | 2.7e-2 | 1e-6 / 5e-2 / 1e-1 |
| Euler pitch / yaw [deg] | 0 / 0 | 5e-5 / 9e-5 | 9e-3 / 4e-3 | same |
| Inertial body rates [deg/s] | 1e-9 | 5e-5 | 2e-3 | 1e-6 / 1e-2 / 1e-2 |
| Air density [slug/ft^3] | 1e-8 | 2e-8 | 2e-8 | 2e-6 |

Case 3 is the least constrained: the participating simulations themselves
disagree by 0.08-0.5 deg in attitude (the damping moments depend on the very
small early-time airspeed and on the `V >= 0.5 ft/s` clamp of the NESC aero
model); the result here lies inside that cluster, 0.004-0.03 deg from its
median.

## Independent analytical checks (no reference data needed)

`tests/verification/test_nesc.py` additionally verifies, for the same runs:

* case 1: drop `= g_eff t^2/2` and `v = g_eff t` within 1e-3, Coriolis eastward
  deflection `omega g t^3/3` within 2 %, roll relative to NED `= -omega_E t`;
* cases 1-2: conservation of inertial specific energy `v^2/2 - U_J2(r)` (1e-8);
* case 2: conservation of rotational energy and inertial angular momentum (1e-8);
* case 3: monotone dissipation of rotational energy, damping power <= 0;
* initial conditions (inertial rates `[10, 20, 30]` deg/s, `v_eci = omega_E x r`,
  body-to-ECI attitude), geodetic/ECEF round trips.

## Modelling notes and assumptions

* Kept strictly apart from the flat-Earth EOM (`core/eom.py`): state in ECI,
  body rate relative to the inertial frame, J2 gravitation
  (`env/gravity.j2_gravitation`, WGS-84 `GM`, `J2`), Earth rate
  `7.292115e-5 rad/s`, `ECI = ECEF` at `t = 0`.
* NESC "local gravity" is tabulated as the magnitude of the J2 *gravitation*
  (no centrifugal term); the harness follows that definition.
* The atmosphere co-rotates with the Earth (no wind). The analytic US-1976
  troposphere (`env/atmosphere.py`, geometric-to-geopotential conversion)
  reproduces the analytically evaluated participants to 3e-7 relative in
  density; participants using coarse table interpolation differ by up to
  0.2 %, which is why atmosphere bounds are 0.1-0.2 %.
* Initial body rates in the NESC tables are relative to NED (erratum on the
  case pages); the inertial rate is `omega_b/NED + C_b<-NED omega_E`.
* Not done: cases 4-8 (inverse-square gravity, spherical Earth, wind fields).
