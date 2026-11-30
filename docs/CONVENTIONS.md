# Conventions (binding)

All modules follow these conventions. If a module needs to deviate, it converts
at its boundary and says so in its docstring.

## Units
SI everywhere inside the package: m, s, kg, N, rad, rad/s, V, A, W, Pa, K.
Degrees, feet, knots, percent, etc. only at I/O boundaries (parsers, plots,
NESC harness), converted immediately.

## Frames
- **World (flat Earth): NED** — x North, y East, z Down. Origin = home point
  (take-off location) for flight logs.
- **Body: FRD** — x Forward, y Right, z Down. Origin at the centre of mass.
- **WGS-84 / ECEF / ECI** are used only in `logs/` (geodetic → NED conversion)
  and `verification/nesc/`.

## Attitude
- Quaternion **scalar-first** `q = [qw, qx, qy, qz]`, unit norm, Hamilton
  convention, representing the rotation **body → NED**:
  `v_ned = R(q) @ v_body`.
- Euler angles: aerospace 3-2-1 sequence (yaw ψ, pitch θ, roll φ), radians,
  `R = Rz(ψ) Ry(θ) Rx(φ)`.
- Yaw ∈ (-π, π]; unwrap explicitly where continuity is needed.

## Rigid-body state (`mini2sim.core.state.RigidBodyState`)
13-element vector, in this order:

| idx | symbol | meaning | frame |
|---|---|---|---|
| 0–2 | `pos_ned` | position of CoM | NED [m] |
| 3–5 | `vel_body` | velocity of CoM w.r.t. NED, expressed in body (u, v, w) | body [m/s] |
| 6–9 | `quat` | attitude body → NED | – |
| 10–12 | `omega_body` | angular rate w.r.t. NED (p, q, r) | body [rad/s] |

Vehicle-internal states (e.g. motor speeds) are kept in a separate vector by
the vehicle model and concatenated by the simulator; the rigid-body block
always comes first.

## Forces and moments
Models return forces and moments **in body axes about the CoM**:
`(force_body[3] N, moment_body[3] N·m)`. Gravity is added by the EOM, never by
force models.

## Rotor numbering (X-quad, top view, FRD)
| motor | position | spin (viewed from above) |
|---|---|---|
| 1 | front-right | counter-clockwise |
| 2 | rear-left | counter-clockwise |
| 3 | front-left | clockwise |
| 4 | rear-right | clockwise |

(PX4 "quad X" convention.) The DJI Mini 2 physical spin directions must be
checked against the aircraft and noted in `vehicle/params`; the mixer only
depends on this table.

## Stick inputs
Normalised to **[-1, 1]**, Mode 2 semantics, independent of the RC hardware:

| name | +1 means |
|---|---|
| `rc_pitch` | forward (nose-down) |
| `rc_roll` | right |
| `rc_throttle` | climb |
| `rc_yaw` | yaw right (clockwise from above) |

## Flight log (`mini2sim.logs.schema`)
The canonical in-memory representation of any flight, real or synthetic, is a
`pandas.DataFrame` validated by `mini2sim.logs.schema.validate_flight_log`.
See that module for the authoritative column list.

## Code
- Python ≥ 3.11, `numpy` arrays (float64), type hints, NumPy-style docstrings
  with the governing equations in the docstring where relevant.
- Pure functions where possible; no global state; no plotting in library code
  except under `mini2sim.plotting` / `scripts/`.
- Tests next to the requirement they verify, marked
  `@pytest.mark.req("XXX-REQ-NNN")`.
- `ruff check` and `ruff format` clean.
- No real flight data committed; `data/raw/` is git-ignored. Small synthetic
  fixtures live in `tests/fixtures/`.
