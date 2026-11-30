# Data pipeline: DJI flight record to canonical FlightLog

```
DJIFlightRecord_*.txt  --(dji-log, Rust, needs DJI API key for v13+)-->  data/raw/*.json
   --> mini2sim.logs.dji.load_dji_json()      canonical FlightLog (SI, rad, NED about home, sticks in [-1, 1])
   --> mini2sim.logs.preprocess.preprocess()   clean time, uniform grid, SLERP attitude, trim to airborne, [low-pass]
   --> mini2sim.logs.segment.segment_flight()  hover / step / cruise / climb / descent segments
   --> sysid (WP5), validation (WP6)
```

Requirements covered: LOG-REQ-001 (field mapping), LOG-REQ-002 (segmentation), LOG-REQ-003 (schema),
LOG-REQ-010 (exact geodesy), LOG-REQ-011 (pre-processing).

## 1. Decoding with `dji-log-parser`

The DJI Fly app stores `DJIFlightRecord_<date>_[<time>].txt` on the phone (commonly reported location on Android:
`Android/data/dji.go.v5/files/FlightRecord/`; on iOS via the Files app / iTunes file sharing; the exact paths depend on the app
version and are not verified here). Logs of format version 13 and later are AES-encrypted; the keychain must be fetched
from DJI with a developer API key (SDK key, created at https://developer.dji.com, "Open API" app type).

```bash
export DJI_API_KEY=...                       # never commit it, never put it in code
scripts/decode_dji_log.sh ~/flights/DJIFlightRecord_2025-05-01_[10-00-00].txt
# -> data/raw/DJIFlightRecord_2025-05-01_[10-00-00].json  (git-ignored)
```

The script wraps `dji-log --api-key $DJI_API_KEY --output out.json <file>` (CLI options verified in
`dji-log-cli/src/main.rs`, lines 12 to 58, of the upstream repository: `--output/-o`, `--csv`, `--api-key/-a`, `--raw/-r`;
the key is mandatory for `version >= 13`, `main.rs` lines 70 to 90). The key is only passed through from the
environment variable; the repository never stores keys, keychains or logs (`.gitignore`: `data/raw/*`, `*.keychain.json`, `.env`).
The CLI ships as a binary on the GitHub releases page of `lvauvillier/dji-log-parser`.

The adapter consumes the **frames JSON** (default output, not `--raw`). The CSV export uses *different*
column names (`OSD.flyTime`, `RC.aileron`, ...) and is not read by the adapter.

### 1.1 JSON structure (verified)

Source: `dji-log-cli/src/exporters/json.rs` (`struct FrameJsonData`, lines 20 to 24, serialisation lines 49 to 54) and
`dji-log-parser/src/frame/*.rs` (`#[serde(rename_all = "camelCase")]` on every frame struct):

```
{ "version": <u8 log version>,
  "details": { "totalTime", "totalDistance", "maxHeight", "aircraftName", ... },
  "frames": [ { "custom":  { "dateTime": "<RFC 3339 UTC>" },
                "osd":     { "flyTime", "latitude", "longitude", "height", "altitude", "xSpeed", "ySpeed", "zSpeed",
                             "pitch", "roll", "yaw", "flycState", "gpsNum", "isOnGround", "isMotorOn", "droneType", ... },
                "rc":      { "aileron", "elevator", "throttle", "rudder", "uplinkSignal", "downlinkSignal" },
                "battery": { "chargeLevel", "voltage", "current", "temperature", "cellVoltages", ... },
                "home":    { "latitude", "longitude", "altitude", "isHomeRecord", ... },
                "gimbal", "camera", "recover", "app" } , ... ] }
```

Unit enum variants (`flycState`, `droneType`, ...) are serialised by serde as the **variant name string**
(e.g. `"GPSSport"`, `"Mini2"`); the variant `Unknown(u8)` is `#[serde(untagged)]` and appears as a bare **number**.
`Option` fields are `null` when absent. The adapter also accepts a bare list of frames.

The version of the crate checked is **0.5.7** (docs.rs "latest" on 2026-11-19; the tarball
`static.crates.io/crates/dji-log-parser/dji-log-parser-0.5.7.crate` was read file by file). Line numbers below refer to that
version, paths relative to `dji-log-parser/src/`.

## 2. Mapping table

"Status": **V** = verified in the crate source; **U** = NOT verifiable from the source, current value is a documented
assumption implemented as a field of `DjiMapping` (change it there, no code edit needed); see section 3 for how to
check each U against a real log. Resolutions are those of the raw binary record (quantisation of the real data).

| Canonical column | JSON path | Raw unit / resolution | Source (crate 0.5.7) | Conversion | Status |
|---|---|---|---|---|---|
| `t` | `osd.flyTime` | s; u16/10, i.e. 0.1 s steps, wraps at 6553.5 s | `record/osd.rs` L127-128; `frame/mod.rs` L173 | `t - t[0]` after dropping frames whose time does not exceed the running maximum (the many `flyTime = 0` pre-start frames, repeated ticks) | V (units); U (that `flyTime` starts at motor start and ticks at the OSD rate, check `attrs['dji_dropped_frames']`; alternatives `time_source='date_time'` or `'index'`) |
| `lat` | `osd.latitude` | deg (f64, converted from rad in the parser) | `record/osd.rs` L15-20; `frame/mod.rs` L174 | deg -> rad; exact `0.0, 0.0` (parser default before first fix) -> NaN | V |
| `lon` | `osd.longitude` | deg | `record/osd.rs` L15-17; `frame/mod.rs` L175 | deg -> rad; same no-fix rule | V |
| `pos_n`, `pos_e` | `osd.latitude/longitude`, `osd.height` | deg, m | as above | exact WGS-84 geodetic -> ECEF -> NED about the home point (`logs/geodesy.py`), sample ellipsoidal height taken as `height` (home h0 = 0; the choice changes `pos_n/e` by < 3e-5 relative) | V (input units); home point choice see `home_*` |
| `pos_d` | `osd.height` | m; i16/10, 0.1 m | `record/osd.rs` L21-23; `frame/mod.rs` L178 (`height = osd.altitude`) | `pos_d = -height`. `height` is the OSD *relative* altitude (the parser adds the home altitude to get `osd.altitude`, L177), not a measured AGL; its source (barometer / vision sensors) is not documented | V (relative to home, metres); U (sensor, behaviour near the ground) |
| `vel_n` | `osd.xSpeed` | m/s; i16/10, 0.1 m/s | `record/osd.rs` L24-26; `frame/mod.rs` L181 | none (north) | U: doc says only "meters / sec"; north/east/down assumed, as in the DJI SDK velocity convention; `xy_order='en'` swaps |
| `vel_e` | `osd.ySpeed` | m/s; 0.1 m/s | `record/osd.rs` L27-29; L182 | none (east) | U |
| `vel_d` | `osd.zSpeed` | m/s; 0.1 m/s | `record/osd.rs` L30-32; L183 | `vel_d = z_speed_to_down * zSpeed`, default +1 (positive down) | U: sign of `zSpeed` not documented (`finalize()` keeps a running *max* of `zSpeed`, which does not settle it) |
| `pitch` | `osd.pitch` | deg; i16/10, 0.1 deg | `record/osd.rs` L33-35; L184 | deg -> rad, `pitch_sign` default +1 (nose up positive) | V (deg); U (sign) |
| `roll` | `osd.roll` | deg; 0.1 deg | `record/osd.rs` L36-38; L186 | deg -> rad, `roll_sign` default +1 (right wing down positive) | V (deg); U (sign) |
| `yaw` | `osd.yaw` | deg; 0.1 deg | `record/osd.rs` L39-41; L185 | deg -> rad, wrapped to (-pi, pi], `yaw_sign` default +1 (clockwise from north) | V (deg); U (sign, reference: assumed north of the magnetic compass as fused by the aircraft) |
| `rc_roll` | `rc.aileron` | raw u16, right stick horizontal | `record/rc.rs` L14-16, `record/rc_display_field.rs`; `frame/mod.rs` L259 (RC) and L265 (RCDisplayField), `frame/rc.rs` | `clip((raw - 1024) / 660, -1, 1)`; raw `0` (no RC record yet) -> 0 | V (which stick: right-horizontal = aileron); U (range 364..1024..1684, centre 1024, half range 660, Mode-2 layout; the crate does not scale or document the raw range) |
| `rc_pitch` | `rc.elevator` | raw u16, right stick vertical | `record/rc.rs` L17-18; L260 | same | V / U as above |
| `rc_throttle` | `rc.throttle` | raw u16, left stick vertical | `record/rc.rs` L19-20; L261 | same | V / U |
| `rc_yaw` | `rc.rudder` | raw u16, left stick horizontal | `record/rc.rs` L21-22; L262 | same | V / U |
| `batt_voltage` | `battery.voltage` | V (mV/1000 in the record) | `record/smart_battery_group.rs` (SmartBatteryDynamic `current_voltage`, `x/1000`, L47-60); `record/center_battery.rs` L14-16; `frame/mod.rs` L272, L300, L307 | none; exactly `0.0` -> NaN (not yet reported) | V |
| `batt_current` | `battery.current` | A, **magnitude only** (`x.abs()/1000`) | `record/smart_battery_group.rs` (SmartBatteryDynamic `current_current`); `frame/mod.rs` L308 | none; `0.0` -> NaN. Sign information is lost by the parser: all values are assumed discharge (positive). The older `CenterBattery` record has a signed current but the parser does **not** copy it into the frame | V (unit); U (whether the Mini 2 log contains `SmartBatteryDynamic` at all, otherwise the column is all NaN) |
| `batt_soc` | `battery.chargeLevel` | percent, u8 | `frame/mod.rs` L271, L299, L311 | `/100` | V |
| `batt_temp` | `battery.temperature` | deg C (`x/10` in `SmartBatteryDynamic`; `x/10 - 273.15` from kelvin in `CenterBattery` v>=8, but the latter is not copied to the frame) | `record/smart_battery_group.rs`; `frame/mod.rs` L312 | `+ 273.15`; `0.0` -> NaN | V (unit); U (availability) |
| `flight_mode` | `osd.flycState` | enum name, from 7 bits of the OSD record | `record/osd.rs` L45 and `FlightMode` L231-300, `From<u8>` L302-349 | `DjiMapping.mode_map` (below); `Hover`, `GPSBlake` hold the previous C/N/S value; anything else (take-off, landing, go-home, unknown numbers) -> `OTHER` | V (enum names/numbers, Sport = `GPSSport`=31 is documented "Shown as Sport in DJI app"); **U** (which variants the Mini 2 reports for Normal and Cine) |
| `is_flying` | `osd.isOnGround`, `osd.isMotorOn` | bool | `record/osd.rs` L57 (`GroundOrSky`: raw 0,1 = Ground; 2,3 = Sky, L430-437); `frame/mod.rs` L210-211 | `not isOnGround and isMotorOn` | V |
| `gps_sats` | `osd.gpsNum` | count, u8 | `record/osd.rs` L109; `frame/mod.rs` L201 | none | V |
| `wind_n`, `wind_e` | -- | -- | no wind field exists in `Frame` | column omitted (optional in the schema); wind must be estimated (WP5) | V (absent) |
| attrs `home_lat/lon` | `home.latitude/longitude` (first frame with `home.isHomeRecord` and non-zero position) | deg | `record/home.rs` L14-20; `frame/mod.rs` L339-340, L347 | deg -> rad; fallback `home_source='first_fix'` (first valid OSD fix, with a warning) | V |
| attrs `home_alt` | `home.altitude` | m; `f32/10` | `record/home.rs` L21-23; `frame/mod.rs` L342-346 | median over frames, information only (the reference, MSL vs ellipsoid, is not documented; not used in the NED conversion) | V (unit); U (datum) |
| attrs `aircraft` | `osd.droneType` | enum | `record/osd.rs` L141-227 (`Mini2` = 63, L218) | `"DJI Mini 2"` if `Mini2`, else the variant string / `details.aircraftName` | V |

### 2.1 Flight modes (Mini 2: Cine / Normal / Sport)

The OSD record carries a 7-bit flight-mode number (`record/osd.rs` L45) that the crate turns into the `FlightMode`
enum (DJI's own mode list shared by all products). What the source documents:

* `GPSSport` (31): "Sport mode. Shown as Sport in DJI app" (L282-283).
* `GPSAtti` (6) is documented as shown as "P-GPS" in the DJI app (L244-245); this is the plain positioning mode, which
  for the Mini 2 is the Normal mode.
* `Cinematic` (19) and `GPSGentle` (43) exist without comment.
* `Hover` (4) and `GPSBlake` (5) are transient states of the positioning mode.

The Mini 2 RC also has a three-position mode switch which the *raw* record exposes as `flightModeSwitch`
(`One`/`Two`/`Three`, `record/rc.rs` L42-43 and L70-115) but which is **not** part of the normalised frame (`frame/rc.rs`);
the doc comments there describe positions per product family and do not say which one is Cine on a Mini 2.

Default mapping (`DEFAULT_MODE_MAP` in `logs/dji.py`): `GPSAtti -> N`, `GPSSport -> S`, `Tripod -> C`, `Cinematic -> C`, `GPSGentle -> C`.

**Verified on real Mini 2 logs (2026-11-30):** with the switch in Cine the aircraft reports `Tripod`; the steady full-stick
cruise speed in those segments is 6.0 m/s, the Cine limit (Normal 7.5 m/s, Sport 15 m/s in the same flight).
Only `GPSSport -> S` is documented; the others are the most probable encoding and **must be checked**
(section 3). If the Mini 2 reports Cine through another variant it appears as `OTHER`, which the adapter does not hide.

### 2.2 Notes and quirks of the frame stream (verified in `frame/mod.rs`)

* One `Frame` is emitted per **OSD record** (~10 Hz). All other records (RC, battery, home, gimbal) are sample-and-hold
  into the next OSD frame; battery fields in particular update much more slowly than 10 Hz. A frame is only pushed when
  the *next* OSD record arrives (L166-169), so the last OSD record of the log never appears.
* Before the first RC / battery / home record arrives their frame fields hold the Rust defaults (0). The adapter treats
  raw stick `0` as centred, battery `0.0` as missing and an exact `(0, 0)` position as no fix.
* `osd.height` is quantised to 0.1 m, speeds to 0.1 m/s and angles to 0.1 deg. Identification must not use finite
  differences of these signals naively (see `docs/model_limitations.md` when available).
* The aircraft positions are GNSS (+ vision/baro) fused values already filtered by the flight controller; they are
  not raw measurements, and the velocity reported is the one used by the flight controller.

## 3. Checking the unverified conventions on a real log

`mini2sim.logs.dji.diagnose_conventions(df)` returns correlations that must all be close to +1 for a correct mapping:

| key | what it checks | wrong convention shows as |
|---|---|---|
| `corr_vn_dpos_n`, `corr_ve_dpos_e` | `xSpeed/ySpeed` vs derivative of the geodetic position | near 0 (swapped) or -1 (sign) |
| `corr_vd_dpos_d` | sign of `zSpeed` vs derivative of `-height` | -1 |
| `corr_pitch_forward_acc` | `-pitch` vs body-forward acceleration (nose-down accelerates forward) | -1 (pitch sign flipped) |
| `corr_yaw_course` | mean cosine of (yaw - course over ground) in fast flight | -1 (yaw 180 deg off), near 0 (90 deg) |

Procedure for the first real log (do this once, record the result in the PR/commit that fixes the defaults):

1. Load with defaults, call `diagnose_conventions`; fix `DjiMapping` fields for any key that is not near +1.
2. Stick range: print `min/max` of `rc.*` raw values from the JSON; confirm 364/1024/1684 (or fix `rc_center`, `rc_half_range`;
   the adapter warns when raw values exceed centre +- half range by more than `rc_range_tolerance`).
   Confirm the layout by flying single-axis stick inputs (card FT-02..05): the active column must match the stick moved.
3. Flight modes: during the first flight switch C -> N -> S in the air (open area, hover) and read back `value_counts()` of
   `osd.flycState` in the JSON (for certainty also decode with `--raw` and read the RC `flightModeSwitch`); update `mode_map`.
4. Time base: check that `attrs['dji_dropped_frames']` is small (only the pre-start frames) and `sample_rate` is ~10 Hz.
5. Battery: check that voltage/current/temperature columns are not all NaN (else the Mini 2 log has no `SmartBatteryDynamic`).

## 4. Geodesy (`logs/geodesy.py`)

Exact WGS-84 (a = 6 378 137 m, 1/f = 298.257223563): geodetic -> ECEF with the prime-vertical radius, ECEF -> NED by the
rotation with rows (north, east, down) at the home latitude/longitude, inverse by Bowring's iteration. Not a flat-Earth
approximation: 1 km from home the tangent plane is 7.8 cm above the ellipsoid. `pos_d` in the FlightLog is taken from the
logged height (`-height`), because that is the quantity the vehicle controls, not from the ECEF round trip.
Verified against a published enu2geodetic example (42 N, -82 E, h 200 m) and closed-form equator cases
(`tests/logs/test_geodesy.py`).

## 5. Pre-processing (`logs/preprocess.py`)

`clean_time` -> `resample(rate_hz)` -> `trim_airborne` -> optional `lowpass(cutoff_hz)`; `preprocess()` chains them and
validates the schema. Vectors are interpolated linearly (NaN-aware), attitude by SLERP of the 3-2-1 quaternion (no
wrap artefacts, yaw re-wrapped to (-pi, pi]), flight mode / `is_flying` / `gps_sats` by zero-order hold. The low-pass is
a zero-phase Butterworth (`sosfiltfilt`, effective order 2n) on kinematic columns, never on sticks. With a 10 Hz log the
usable bandwidth is below ~2 Hz; do not filter above that.

## 6. Segmentation (`logs/segment.py`)

See the module docstring for the algorithm; defaults (`SegmentParams`): stick deadband 0.08, gap fill 0.3 s, step 1 to
20 s, hover >= 10 s with horizontal speed < 0.3 m/s and |vertical speed| < 0.3 m/s (0.5 s median-smoothed), cruise leg >= 10 s
with ground-speed std <= 0.3 m/s and course std <= 5 deg (last half of the leg), climb/descent >= 6 s with
vertical-speed std <= 0.3 m/s. The flight-test cards (`docs/flight_test_plan.md`) prescribe stick holds consistent with these
durations: steps shorter than 10 s, legs and climbs longer. Steps vs legs are separated **by duration**, so pilots
must respect the hold times of the cards.

## 7. Tests

`tests/logs/` with the synthetic fixture `tests/fixtures/dji_frames_synthetic.json` (hand-written to the structure
above, **not** produced by dji-log-parser; values chosen for hand-computed expectations) and a kinematic stick
-> response generator (`tests/logs/synth_log.py`, to be replaced by the WP4 simulator-based generator) that produces a log
containing every manoeuvre of the flight-test plan.
