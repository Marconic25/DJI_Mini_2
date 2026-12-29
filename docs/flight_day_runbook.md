# Flight-day run-book: performance map + held-out validation

A one-page card for the first flight day. It reuses the cards of [`flight_test_plan.md`](flight_test_plan.md)
(read sections 0 and 1 there first: rules, regulations, safety) and changes only what the flight-measured
performance map ([`performance_map.md`](performance_map.md)) needs. **Two flights, two batteries**, about 40 min on site:
flight 1 holds all identification data, flight 2 is the held-out validation.

## Before leaving

- [ ] Batteries charged to 100 %, kept warm (inside a jacket or car): pack >= 20 degC at take-off.
- [ ] DJI developer API key available (needed to decode log version >= 13), `dji-log` CLI installed.
- [ ] Kitchen scale (1 g resolution), anemometer or a weather app with station data, this card, a pen.
- [ ] Site: open ground, a straight line of >= 400 m in VLOS (pilot at the middle), no people, legal to fly.
  The 14 m/s leg needs ~340 m including run-up and braking.

## Flight 1: identification (battery 1, ~16 min with take-off and landing, land at >= 25 %)

In the dress rehearsal (simulator, 3 m/s wind, pack 5 % below nominal) this flight used 64 % of the battery.

Order: hover at four headings, then steps (they also warm the pack), then the speed pairs in a **mixed order**.
Height 30 m throughout.

| # | Card | What | Time | Notes |
|---|---|---|---|---|
| 0 | FT-00 | on the ground: weigh 3x, note mass, pack temp, air temp, wind, pressure, site elevation | - | mass and air density enter every drag number |
| 1 | FT-01* | climb to **30 m**, settle 10 s, **hover 15 s at each of 4 headings** (yaw 90 deg between), N mode, hands off | 1.5 min | hover power; the tilt that turns with the nose is the attitude offset, the tilt that stays put is the wind |
| 2 | FT-02..05 | N-mode stick steps, table A | ~3.5 min | closed-loop response, X_u / Y_v |
| 3 | FT-06* | speed pairs, out and back on the same line, table B, in the order given | ~11 min | performance map |

**Table A: steps** (release all sticks between steps and wait 6 to 8 s until at rest; + then - of each amplitude):

| Axis | Amplitudes | Hold | Count |
|---|---|---|---|
| `rc_pitch` | +-0.5, +-1.0 | 4 s | 4 |
| `rc_roll` | +-0.5, +-1.0 | 4 s | 4 |
| `rc_throttle` | +-0.5, +-1.0 (up before down) | 3 s | 4 |
| `rc_yaw` | +-0.5, +-1.0 | 3 s | 4 |

`run_identification.py` needs >= 3 step windows per mode and axis, otherwise it keeps the nominal closed-loop
response and the validation would test a nominal model. Four per axis leaves one spare.

**Table B: speed pairs, flown in this order** (forward stick only, nose first in **both** directions: turn with yaw,
never fly backwards; touch only the pitch stick during a leg, any other stick input cuts the leg):

| Order | Target speed | Mode | rc_pitch (approx.) | Leg hold | Leg length |
|---|---|---|---|---|---|
| 1 | 6 m/s | N | ~0.8 | 20 s | ~150 m |
| 2 | 12 m/s | S | ~0.8 | 25 s | ~300 m |
| 3 | 2 m/s | C | ~0.35 | 20 s | ~50 m |
| 4 | 10 m/s | S | ~0.65 | 25 s | ~250 m |
| 5 | 4 m/s | C | ~0.7 | 20 s | ~100 m |
| 6 | 14 m/s | S | ~0.9 | 25 s | ~350 m |
| 7 | 8 m/s | S | ~0.55 | 25 s | ~200 m |
| 8 | 6 m/s again | N | same stick as #1 | 20 s | ~150 m |

**Doublets for X_u / Y_v** (~40 s in total): at the end of the **outbound** leg of the 6, 2, 10, 4 and 8 m/s pairs
(not 12, 14 or the repeat), after the full 20 to 25 s hold and with the pitch stick still at the cruise value:
**roll first** +0.20 for 2 s, -0.20 for 2 s, **then pitch** +0.10 for 2 s, -0.10 for 2 s, then release all sticks
(the deceleration is used too). Crisp stick moves, **no drift correction during a doublet**, yaw and throttle centred.
The stick is the instrument that separates the aircraft's response from gusts; a pilot correction would follow the
gusts and spoil it. **Roll first is essential**: the roll input ends the steady leg cleanly; a pitch doublet first
stretches the leg into the doublet and the analysis then rejects the whole leg (lost 8 and 10 m/s pairs in simulation).
In the rehearsal the doublets cost ~40 s and 3 % of battery (landing at ~33 %).

Why mixed order: flown slow to fast, any slow drift over the flight (pack temperature, falling voltage, wind) would
bend the power curve and shift the best-endurance speed; mixed, it becomes scatter, and the repeated 6 m/s pair at the
end measures it directly. Why 20 to 25 s: the analysis drops the first 4 s of each leg and needs >= 8 s of steady
data; in simulation the aircraft is still ~0.7 m/s short of its final speed 4 s after a large Sport-mode stick input.
Opposite headings cancel the wind; if wind is above ~2 m/s fly the line **along** the wind (a crosswind biases drag).

Change mode only while hovering at rest. The stick values are guesses: hold the stick **constant** (the same value
out and back) and let the log say what speed it was. At each end: release, wait until at rest, yaw 180 deg
(hold `rc_yaw` ~0.6 **until the nose points back along the line**: ~10 s in C, ~5 s in N, ~2.5 s in S;
**alternate right and left turns** so heading errors do not accumulate), rest, fly the same leg back. Throttle
centred during the leg. If the end of the line arrives early in S, end the leg there, but not before 20 s.

Skip rules:
- wind >= 2 m/s along the line: skip the 2 m/s pair (the downwind leg would fly backwards through the air);
- pack below 50 % before the 14 m/s pair (#6): skip it;
- pack below 45 % before the 8 m/s pair (#7): skip the final 6 m/s repeat instead;
- never skip 10 or 12 m/s; land at >= 25 % in any case.

Rehearsal values for comparison, SOC at the start of each pair: 84, 79, 73, 67, 61, 56, 48, 42 %.

## Flight 2: held-out validation (battery 2), card FT-09

Free but realistic flying for 3 to 5 min: rectangle, figure-eight, start/stop, a pass upwind and downwind, a climb and
a descent, at 20 to 60 m. **This log is never used in any fit.** Name it `validation_<date>` as soon as it is exported
and keep it in a separate folder.

## Run sheet (one per flight; keep it off the public repo)

Date, time, pilot, mass with battery (g, mean of 3), battery serial and start %, pack temperature at take-off and
landing, air temperature, pressure / QNH, wind speed / direction / gusts and source, cards flown, anomalies, log file
name. Location goes on paper only: **never commit logs or coordinates.**

## Same day, after landing

```bash
scripts/decode_dji_log.sh DJIFlightRecord_*.txt          # -> data/raw/*.json (git-ignored)
python scripts/check_flight_log.py data/raw/<flight1>.json  # columns, pack temperature, legs and steps found
python scripts/check_flight_log.py data/raw/validation_<date>.json --step-modes   # no steps needed here
python scripts/run_performance_map.py data/raw/<flight1>.json --mass <kg> --altitude <site elevation + 30 m> --delta-t <T_air - T_ISA> --transient 6 --out build/perf_map
#   T_ISA = 15 - 0.0065 * altitude [degC]; e.g. 500 m site, 5 degC air: --altitude 530 --delta-t -6.6
#   --transient 6: in the rehearsal the 4 s default left the 14 m/s legs flagged unsettled_legs
python scripts/run_identification.py data/raw/<flight1>.json --mass <kg> --rho <density printed by the map> --out build/identified.yaml
#   stick dead band unknown for the real RC: default 0; the simulator assumes 0.03 (K values ~1-4 % apart)
python scripts/run_translational.py data/raw/<flight1>.json --mass <kg> --rho <density> --out build/translational
python scripts/run_validation.py build/identified.yaml data/raw/validation_<date>.json --windows 0.5 5 10 20 --out build/validation
#   wind: the identification-flight wind is used; never estimate it from the validation log (held out)
```

If `check_flight_log.py` shows battery current missing or mostly invalid, the map degrades to tilt/drag only:
re-check the decoder version before flying again.
