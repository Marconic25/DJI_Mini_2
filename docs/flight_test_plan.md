# Flight-test plan: DJI Mini 2 identification campaign

Purpose: record the flights from which WP5 identifies the closed-loop dynamics, drag, hover power and battery model of the
DJI Mini 2, plus independent flights for validation (WP6). Every card names the parameter it feeds, so no flight time is
spent on data nobody uses. The cards are also the manoeuvre library of the segmentation (`mini2sim.logs.segment`): the
hold times below are chosen so that stick steps (short holds) and constant-speed legs / climbs (long holds) are told
apart automatically. **Respect the hold times.**

Quantities that only the manufacturer knows (mode speed limits, climb rate limits, wind rating) are deliberately not
quoted as facts here: take them from the current DJI spec sheet if you want a reference, and treat the log as truth.

## 0. General rules

| Item | Rule |
|---|---|
| Aircraft state | Same propellers, battery type, no accessories (no ND filters, no prop guards, no stickers) for the whole campaign. Gimbal fixed at the same pitch angle every flight (e.g. level, 0 deg). Record any change. |
| Conditions | Wind at flight height below ~3 m/s mean, gusts below ~5 m/s (anemometer or local weather station, note the source), no rain or fog, air temperature 10 to 28 deg C, flat open ground. Wind below 2 m/s for the drag legs (card FT-06) if at all possible. |
| Battery | Fully charged (>= 95 %), pack warmed to >= 20 deg C before take-off (note the temperature shown in the app), one flight per pack for FT-08, otherwise up to ~12 min of manoeuvres per pack and land at >= 30 %. Log the pack serial / cycle count. |
| Mode | The mode (C Cine, N Normal, S Sport) is selected with the RC switch **before** the manoeuvre, never during it. |
| Application | DJI Fly, record the flight record normally; keep video off or on, but the same in all flights. Set max altitude 120 m, return-to-home altitude at least 30 m above obstacles. Do not enable beginner mode (it limits distance and speed). |
| Stick technique | Move the stick to the target deflection in well under 0.5 s, hold it constant, return to centre in under 0.5 s. Do not mix axes during a step (cross-talk is tolerated below ~8 % stick; larger values make the interval unusable for identification). The target amplitudes are 25 %, 50 %, 100 % of stick travel; the log records the true amplitude, so approximate is fine, but constant is important. |
| Spacing | After each manoeuvre release all sticks and wait 6 to 8 s (the aircraft must be at rest again; waits longer than 10 s are detected as hovers, which is harmless). |
| Alternating signs | Fly the opposite sign right after each step so the aircraft stays near the start point. |
| Repetitions | Each condition at least twice, on different days where possible (repeatability gives the uncertainty needed by ID-REQ-001). |
| Run sheet | For each flight fill in: date, time, location (lat/lon), pilot, aircraft mass with battery (g), battery serial and start level, ground temperature, wind speed/direction/gust and source, QNH or pressure, cards flown, anomalies, name of the exported `DJIFlightRecord_*.txt`. |
| Data | Export the flight records from the phone the same day, decode with `scripts/decode_dji_log.sh`, run `diagnose_conventions` (see `docs/data_pipeline.md`) after the first flight. Never commit logs. |

## 1. Regulatory and safety notes (read first)

This section is general guidance only and is **not legal advice**. Rules change and differ by country, so check the
current text with your authority before flying: **FOCA / BAZL** (Federal Office of Civil Aviation) in Switzerland, **EASA**
and your national authority in the EU. Things to verify there, as of the date of the flight:

* The category and subcategory you fly in. The intended scenario is the **open category, subcategory A1**, flying a
  sub-250 g aircraft (the Mini 2 is marketed as under 250 g; weigh yours with the exact payload, card FT-00).
  Confirm what applies to the class marking (e.g. C0) or the legacy-aircraft transitional rules for your unit.
* Operator registration, pilot competence or training requirements and insurance (liability) for your case, including
  whether a camera on a sub-250 g aircraft triggers registration, and whether Remote ID / a registration number on the
  aircraft is required.
* The general open-category operating limits, which you should be able to confirm in the official text: visual line
  of sight (VLOS) at all times, maximum height 120 m above ground level, no flights over assemblies of people, and keeping the
  required distance from uninvolved persons. A sub-250 g aircraft has relaxed rules for overflight of uninvolved people,
  but this campaign is planned away from people anyway.
* Airspace restrictions and geo-zones (airports, nature reserves, critical infrastructure). Use the official drone map
  of your country (in Switzerland the federal drone-restriction map published by the authorities) on the day.
* Landowner permission and local municipal rules.

Operational safety:

* The pilot must be ready to take over at any moment; fly with the RC in hand and the mode switch reachable. A second
  person acting as spotter is strongly recommended. **Never rely on automatic modes.**
* The Mini 2 has no obstacle sensing. Choose a site with at least 100 m free in every direction and 30 m free height
  around the manoeuvre area; do not fly upwind of the pilot such that a failed return would cross people or roads.
* Keep full-stick and Sport-mode manoeuvres for the end of a battery cycle only if the site is clear; abort and land
  if the app shows a warning (compass, IMU, GNSS loss, low battery, strong wind, link loss).
* Check the home point is recorded and that the number of satellites is at least 12 before take-off (the adapter
  uses the home point as the NED origin).
* Do not suppress low-battery return or landing. Endurance flights (FT-08) are to be flown over open ground with the
  aircraft close enough that an automatic landing is acceptable.
* Stop flying when wind or gusts exceed the limits of section 0, or when a bird or another aircraft appears.
* No flights for this campaign under the influence of fatigue, alcohol or medication; keep sessions short (the batteries
  limit this anyway).

## 2. Manoeuvre cards

Notation: stick amplitude is a fraction of full deflection, signed per `docs/CONVENTIONS.md` (rc_pitch + = forward,
rc_roll + = right, rc_throttle + = climb, rc_yaw + = yaw right). Altitudes are metres above ground (AGL, above the
take-off point). "Identifies" refers to the WP5 system-identification targets.

### FT-00 Pre-flight (ground)

* **Purpose**: mass and initial conditions for the model; log hygiene.
* **Identifies**: vehicle mass (hover thrust consistency, power per kg), battery state, ambient density (pressure + temperature).
* **Steps**
  1. Weigh the aircraft ready to fly (props, battery, gimbal cover removed, microSD inserted if used), to the nearest gram;
     weigh the battery alone. Repeat 3 times and note the mean.
  2. Check propellers for damage, tighten, same set every flight; note the firmware versions of aircraft and RC.
  3. Note the battery temperature and level, ambient temperature, pressure (weather service QNH and site elevation) and wind.
  4. Perform a compass calibration only if the app asks for one or the site is new (away from metal, cars, rebar);
     record that you did. Wait for IMU/compass status green and at least 12 satellites, home point recorded.
  5. Place the aircraft on a level surface facing a known heading (note it): later checks of the yaw sign and north reference.
* **Duration**: 10 min. **Mode**: any. **Repetitions**: once per flight session.

### FT-01 Hover, 60 s

* **Purpose**: steady hover power and thrust level, position/attitude noise floor, wind-induced tilt, yaw drift.
* **Identifies**: hover power and hover thrust coefficient consistency with mass (`sysid/hover`), battery internal resistance
  at constant load, sensor noise levels for the estimator weights, wind estimate (mean tilt, mean ground speed).
* **Mode**: N (main). One extra hover in S and one in C once, to check that hover is mode independent.
* **Stick input**: all sticks centred for 60 s (plus 10 s settle after climbing to the height). No stick touching.
* **Altitude**: 10 m and 30 m AGL (the ground effect and the vision-positioning range differ).
* **Duration**: 10 s settle + 60 s hover each. **Repetitions**: >= 2 per altitude in N, 1 in S, 1 in C.
* **Conditions**: wind below 2 m/s preferred (a hover in calm air gives the cleanest power value).
* **Safety**: stay within 30 m of the pilot, keep the aircraft upwind-offset so that a loss of GNSS drifts it away from people.

### FT-02 Pitch steps (forward / backward)

* **Purpose**: closed-loop longitudinal velocity response to a stick step.
* **Identifies**: first/second-order velocity response (time constant, delay), maximum speed per mode (steady
  ground speed vs stick), tilt angle per m/s, braking behaviour after release (decay), speed command scaling.
* **Mode**: N and S (C once at 100 %).
* **Stick input**: `rc_pitch` steps to +/-0.25, +/-0.5, +/-1.0, held **4 s**, then released and wait 6 to 8 s. Fly the + step and then
  the - step of the same amplitude back to back.
* **Altitude**: 30 m AGL. **Duration**: 4 s hold + 6 to 8 s rest per step, ~ 12 min per mode for the full set.
* **Repetitions**: N: 2 per condition (amplitude, sign). S: 1 per condition for 0.5 and 1.0 (0.25 optional).
* **Conditions**: wind below 3 m/s; fly in the same compass direction each time, then repeat once in the opposite direction.
* **Safety**: a 100 % step in S reaches high speed and tilt within 4 s: keep >= 60 m of clear space in the direction of
  motion, abort the step early if the aircraft approaches the boundary (a shortened step is simply not used).

### FT-03 Roll steps (right / left)

* **Purpose**: lateral velocity response, symmetric to FT-02.
* **Identifies**: lateral velocity response (time constant, gain), roll tilt per m/s, differences between the pitch and roll
  channels (cross-coupling in the inertia and the equivalent autopilot).
* **Mode**: N and S. **Stick input**: `rc_roll` steps to +/-0.25, +/-0.5, +/-1.0 held **4 s**, release, rest 6 to 8 s;
  right then left of each amplitude. **Altitude**: 30 m AGL.
* **Duration / repetitions / conditions / safety**: as FT-02.

### FT-04 Throttle steps (up / down)

* **Purpose**: vertical speed response.
* **Identifies**: climb/descent rate vs stick (rate limits per mode), vertical time constant, thrust margin (power in climb),
  descent asymmetry.
* **Mode**: N and S. **Stick input**: `rc_throttle` steps to +/-0.25, +/-0.5, +/-1.0 held **3 s**, release, rest 6 to 8 s. Start at
  >= 30 m AGL and always fly the up step before the down step so the net height stays constant.
* **Altitude**: 30 to 60 m AGL (never above 100 m, never below 20 m for a down step).
* **Duration**: ~ 8 min per mode. **Repetitions**: N: 2, S: 1.
* **Safety**: a full down step in S may produce a high descent rate: keep 20 m of free height below the aircraft at the start.

### FT-05 Yaw-rate steps (right / left)

* **Purpose**: yaw dynamics.
* **Identifies**: yaw-rate response (time constant, maximum rate per mode, yaw inertia relative to torque authority),
  yaw sign and north reference (check against the placement heading of FT-00).
* **Mode**: N and S. **Stick input**: `rc_yaw` steps to +/-0.25, +/-0.5, +/-1.0 held **3 s**, release, rest 6 to 8 s; right then left.
  Note that a full-stick hold of more than 3 s completes a large turn; keep the aircraft in hover (no other sticks).
* **Altitude**: 30 m AGL. **Duration**: ~ 6 min per mode. **Repetitions**: N: 2, S: 1.
* **Safety**: the pilot must keep orientation; announce the nose direction before every step.

### FT-06 Constant-speed legs in opposite headings

* **Purpose**: steady forward flight at several speeds, in two opposite headings, to separate aerodynamic drag from wind.
* **Identifies**: tilt angle vs ground speed (the drag curve, `C_D A` and rotor-drag coefficient), steady power vs speed
  (power model, best-range / best-endurance speed), wind vector (half the difference of ground velocities in opposite
  headings gives air-speed; the mean gives wind).
* **Mode**: N: `rc_pitch` = 0.25, 0.5, 0.75, 1.0. S: 0.5, 1.0.
* **Stick input**: from hover, `rc_pitch` to the value and **hold >= 12 s** (the steady part is the last ~6 s, so the leg
  must be long enough to settle), then release, wait until at rest. Turn around with a yaw step (`rc_yaw` ~0.6 for ~ 3 s,
  note it is detected as a yaw step), rest, fly the same leg back **in the opposite heading with the same amplitude**.
  Never touch roll/yaw/throttle during the leg.
* **Altitude**: 30 m AGL, constant (the throttle stick stays centred; note any altitude drift).
* **Distance**: speed x 12 s plus braking distance, e.g. 100 to 200 m at the highest speeds: pick a leg line that stays in
  VLOS from the pilot position; for the S 100 % leg choose a line at least 250 m long or keep the leg to the 12 s minimum.
* **Duration**: ~ 3 min per amplitude pair. **Repetitions**: 2 pairs per amplitude, flown with the first leg in
  different directions (e.g. N-S and E-W legs) when wind exceeds 1.5 m/s.
* **Conditions**: wind below 2 m/s preferred and steady in direction; if wind is higher fly the legs along the wind line.
* **Safety**: a turn-around at the end of a high-speed leg needs braking distance: end the leg early rather than late.

### FT-07 Climbs and descents at constant throttle

* **Purpose**: steady vertical speed and power while climbing/descending.
* **Identifies**: climb rate vs stick, power in climb (thrust margin and motor/ESC efficiency model), descent behaviour
  (vortex-ring avoidance limits, flagged if the descent rate seems to be restricted), battery response under high load.
* **Mode**: N (S once). **Stick input**: `rc_throttle` +1.0, -1.0, +0.5, -0.5 (in this order, so the height returns to the
  start), each **held >= 8 s** (these are climbs/descents, not steps: steps are the 3 s holds of FT-04), rest 6 to 8 s between.
* **Altitude**: start at 20 to 25 m AGL; never exceed 100 m.
* **Duration**: ~ 2 min per set. **Repetitions**: 2 sets in N, 1 in S.
* **Safety**: check that the climb stops below 120 m AGL even at full stick; abort the descent by centring the stick above 10 m AGL.

### FT-08 Endurance to low battery (optional)

* **Purpose**: battery model over the full discharge; validate the endurance prediction VAL-REQ-002.
* **Identifies**: open-circuit-voltage curve, internal resistance, usable capacity, power vs state of charge; hover endurance.
* **Mode**: N. **Stick input**: hover (all sticks centred) at 10 to 15 m AGL from ~95 % until the battery reaches about 25 %, then
  land by hand. If the aircraft starts an automatic low-battery action, let it complete.
* **Duration**: ~ 20 to 25 min. **Repetitions**: 1 (2 if time permits).
* **Conditions**: wind below 2 m/s, ambient temperature noted. **Safety**: the aircraft must be at a height and place where
  an automatic landing is acceptable, and the pilot must be able to take over; stay within VLOS and check the app regularly.

### FT-09 Validation flights (kept out of identification)

* **Purpose**: independent data to test the identified model (VAL-REQ-001, VAL-REQ-002).
* **Identifies**: nothing: these logs are **not used by any fit**. Mark the files `validation_*` and store them separately
  from the identification set before any analysis, to avoid leakage.
* **Mode**: N and S. **Stick input**: free, but realistic: rectangle patterns, figure-eight, mixed climbs and turns,
  start/stop sequences, a pass at moderate speed against and with the wind, a descending spiral. Typical stick use of a
  casual pilot is the intended test case; include 3 flights of 3 to 5 min.
* **Altitude**: 20 to 60 m AGL. **Repetitions**: 3 flights on at least 2 days.
* **Safety**: as for all cards; keep a pattern within 100 m of the pilot.

## 3. Suggested flight sessions

| Session | Cards | Notes |
|---|---|---|
| A (battery 1) | FT-00, FT-01 (10 m, 30 m, N), FT-05, FT-04 (N), FT-02 (N, one direction) | the first flight; run `diagnose_conventions` and check the mode/stick mapping afterwards (section 3 of `data_pipeline.md`) |
| B (battery 2) | FT-02 (N, opposite direction), FT-03 (N) | |
| C (battery 3) | FT-06 (N, all amplitudes, both headings) | calm wind only |
| D (battery 4) | FT-02/03/04/05 (S), FT-06 (S), FT-01 (S, C) | Sport mode: large clear area |
| E (battery 5) | FT-07, FT-04 repeats, FT-01 repeats | |
| F (battery 6) | FT-08 (optional) | |
| V1..V3 | FT-09 | different days, never mixed with the identification set |

Total: about 6 batteries of identification data plus 3 validation flights. The first calm day should aim for
A, B, C: they contain everything needed for a first identification pass.

## 4. What the analysis expects from every flight

* a decoded `data/raw/<name>.json` loadable with `mini2sim.logs.dji.load_dji_json`;
* `preprocess(load_dji_json(...))` yields at least 5 min airborne at 10 Hz without NaN positions;
* `segment_flight` finds the cards flown (count by kind against the run sheet; a mismatch is a hold-time or cross-talk
  problem, not a software failure, until proven otherwise);
* GNSS satellites >= 10 throughout, no stick saturation outside the intended steps, mode column consistent with the run sheet.
