"""Vehicle parameter containers and YAML I/O.

All values are SI inside the package.  The nominal file
``data/mini2_nominal.yaml`` documents the source or assumption of every number;
:func:`save_params` writes a plain YAML dump (comments are not preserved), which
is what the identification pipeline emits.

Rotor numbering and spin directions follow ``docs/CONVENTIONS.md`` (PX4 quad-X)::

    motor 1 front-right (+x, +y) CCW      motor 3 front-left (+x, -y) CW
    motor 2 rear-left   (-x, -y) CCW      motor 4 rear-right (-x, +y) CW
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

RHO0 = 1.225
"""ISA sea-level density [kg/m^3] at which ``kt`` and ``kq`` are defined."""
G0 = 9.80665
"""Standard gravity [m/s^2] (used by the autopilot feed-forward only)."""

NOMINAL_PATH = Path(__file__).parent / "data" / "mini2_nominal.yaml"


@dataclass(frozen=True)
class MassProperties:
    """Mass [kg] and inertia tensor about the CoM in body axes [kg m^2]."""

    mass: float
    ixx: float
    iyy: float
    izz: float
    ixz: float = 0.0

    @property
    def inertia(self) -> np.ndarray:
        """Symmetric inertia matrix (Ixy = Iyz = 0)."""
        return np.array(
            [[self.ixx, 0.0, -self.ixz], [0.0, self.iyy, 0.0], [-self.ixz, 0.0, self.izz]]
        )


@dataclass(frozen=True)
class InertiaBreakdown:
    """Point-mass / box breakdown used to estimate the inertia (documentation + test)."""

    body_mass: float
    body_dims: tuple[float, float, float]
    battery_mass: float
    battery_dims: tuple[float, float, float]
    motor_mass: float
    motor_z: float

    def total_mass(self) -> float:
        return self.body_mass + self.battery_mass + 4 * self.motor_mass

    def diagonal_inertia(self, arm_length: float) -> tuple[float, float, float]:
        """Return (Ixx, Iyy, Izz) from uniform boxes plus four point-mass motors.

        Box: ``I = m/12 (b^2 + c^2)`` about each centroidal axis.  Motors at
        ``(+-a, +-a, motor_z)`` with ``a = arm_length / sqrt(2)``.
        """
        a = arm_length / np.sqrt(2.0)
        mm, z = self.motor_mass, self.motor_z
        ixx = 4 * mm * (a * a + z * z)
        iyy = 4 * mm * (a * a + z * z)
        izz = 4 * mm * 2 * a * a
        for m, (dx, dy, dz) in (
            (self.body_mass, self.body_dims),
            (self.battery_mass, self.battery_dims),
        ):
            ixx += m / 12 * (dy**2 + dz**2)
            iyy += m / 12 * (dx**2 + dz**2)
            izz += m / 12 * (dx**2 + dy**2)
        return float(ixx), float(iyy), float(izz)


@dataclass(frozen=True)
class RotorParams:
    """Rotor geometry and aerodynamic coefficients (all four rotors identical).

    ``T = kt (rho/rho0) w^2`` and ``Q = kq (rho/rho0) w^2`` at zero inflow.
    """

    arm_length: float
    rotor_height: float
    diameter: float
    kt: float
    kq: float
    spin_dir: tuple[int, int, int, int] = (1, 1, -1, -1)
    inflow_gain: float = 0.0
    #: induced-power factor (non-uniform inflow, tip losses), ideal = 1; small rotors 1.1-1.3
    kappa: float = 1.15
    #: profile-power growth ``1 + k_mu mu^2`` with advance ratio mu (Leishman ch. 5: 4.65)
    k_mu: float = 4.65

    @property
    def positions(self) -> np.ndarray:
        """(4, 3) rotor hub positions in body FRD [m] (z negative = above the CoM)."""
        a = self.arm_length / np.sqrt(2.0)
        z = -self.rotor_height
        return np.array([[a, a, z], [-a, -a, z], [a, -a, z], [-a, a, z]])

    @property
    def disk_area(self) -> float:
        return float(np.pi * self.diameter**2 / 4.0)


@dataclass(frozen=True)
class MotorParams:
    """First-order motor + ESC + propeller speed response and speed limits."""

    tau: float
    omega_min: float
    omega_max: float


@dataclass(frozen=True)
class AeroParams:
    """Airframe aerodynamics (see :mod:`mini2sim.vehicle.aero`)."""

    cda: tuple[float, float, float]
    rotor_drag_k: float
    cp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BatteryParams:
    """Battery and drive-train energy parameters."""

    capacity_mah: float
    nominal_voltage: float
    energy_wh: float
    usable_fraction: float
    drive_efficiency: float
    avionics_power: float
    max_flight_time_min: float
    #: series cells in the pack (Mini 2: 2S)
    cells: int = 2
    #: lumped pack internal resistance [ohm] (terminal V = OCV - I R)
    internal_resistance: float = 0.12
    #: per-cell open-circuit-voltage curve OCV(soc): state-of-charge breakpoints in [0, 1] ...
    ocv_soc: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    #: ... and the cell voltages [V] at those breakpoints (mean 3.85 V = 7.7 V / 2 cells)
    ocv_cell: tuple[float, ...] = (
        3.20,
        3.45,
        3.55,
        3.66,
        3.73,
        3.78,
        3.83,
        3.89,
        3.97,
        4.07,
        4.20,
        4.35,
    )


@dataclass(frozen=True)
class ModeLimits:
    """Flight-mode (C / N / S) envelope limits of the equivalent autopilot."""

    max_speed_h: float
    max_climb: float
    max_descent: float
    max_tilt_deg: float
    max_accel_h: float
    max_yaw_rate_deg_s: float
    #: horizontal deceleration limit while braking (sticks centred); 0 = use ``max_accel_h``
    max_decel_h: float = 0.0
    #: horizontal speed at the stick deflections ``AutopilotParams.stick_knots``, as fractions of
    #: ``max_speed_h`` (linear in between, last value 1), applied to
    #: pitch and roll separately.  Empty = ``stick_expo_h`` for this mode.
    stick_curve_h: tuple[float, ...] = ()
    #: yaw rate at the stick deflections ``AutopilotParams.yaw_knots``, as fractions of
    #: ``max_yaw_rate_deg_s``.  Empty = ``stick_expo_yaw`` for this mode.
    yaw_curve: tuple[float, ...] = ()
    #: tilt available to push along the commanded velocity [deg], in level flight or descent and in
    #: a full-stick climb (linear in the commanded climb rate in between).  Lifting the aircraft
    #: faster leaves less to pull it forward.  Braking and turning keep ``max_tilt_deg``.
    #: 0 (legacy) = no separate limit; the climb value needs the first one.
    push_tilt_deg: float = 0.0
    push_tilt_climb_deg: float = 0.0
    #: tilt available to the side of the nose [deg], wind correction included; used only with
    #: ``AutopilotParams.stick_tilt_gain``.  0 = no separate limit.
    side_tilt_deg: float = 0.0

    def push_tilt(self, climb_fraction: float) -> float:
        """Push tilt limit [rad] at a commanded climb of ``climb_fraction`` times ``max_climb``."""
        full = self.push_tilt_climb_deg or self.push_tilt_deg
        f = min(max(climb_fraction, 0.0), 1.0)
        return float(np.deg2rad(self.push_tilt_deg + (full - self.push_tilt_deg) * f))

    @property
    def max_tilt(self) -> float:
        """Maximum tilt angle [rad]."""
        return float(np.deg2rad(self.max_tilt_deg))

    @property
    def max_yaw_rate(self) -> float:
        """Maximum yaw rate [rad/s]."""
        return float(np.deg2rad(self.max_yaw_rate_deg_s))


@dataclass(frozen=True)
class AutopilotParams:
    """Gains of the equivalent flight controller, expressed as (wn, zeta) / bandwidths."""

    modes: dict[str, ModeLimits]
    stick_deadband: float = 0.03
    #: stick shaping ("expo") after the dead band: ``(1 - e) s + e s^3``.  0 = linear.
    #: ``stick_expo_h`` acts on pitch/roll (horizontal speed command), ``stick_expo_yaw`` on the
    #: yaw-rate command, ``stick_expo_v`` on the throttle (vertical speed command).
    #: Identified by :mod:`mini2sim.sysid.stick_curve`.
    stick_expo_h: float = 0.0
    stick_expo_yaw: float = 0.0
    stick_expo_v: float = 0.0
    vel_h_wn: float = 1.6
    vel_h_zeta: float = 0.95
    vel_v_wn: float = 3.0
    vel_v_zeta: float = 0.95
    pos_h_gain: float = 0.8
    pos_v_gain: float = 1.5
    hold_speed_max: float = 1.5
    hold_latch_speed: float = 0.25
    accel_v_up: float = 4.0
    accel_v_down: float = 3.0
    att_bw: float = 5.0
    att_yaw_bw: float = 4.0
    rate_wn: float = 18.0
    rate_zeta: float = 1.0
    rate_yaw_wn: float = 8.0
    rate_yaw_zeta: float = 1.0
    yaw_error_max_deg: float = 30.0
    #: ``False`` (legacy): ``max_accel_h`` caps the *total* horizontal thrust acceleration, so the
    #: drag at high speed eats into it and the steady speed depends on the wind.  ``True``: it caps
    #: the acceleration *beyond* the drag-compensating part (what a step from rest measures), and
    #: the steady speed is then the stick limit whatever the wind (the tilt limit still applies).
    accel_limit_net: bool = False
    #: braking with the horizontal sticks centred: the acceleration command is ``-brake_gain_h * v``
    #: (limited to the mode ``max_decel_h``) until the hold latches; 0 = legacy (the normal I-P
    #: velocity loop tracks a zero command).  The Mini 2 stops about twice as fast as it speeds up.
    brake_gain_h: float = 0.0
    #: apply the brake law to the *net* deceleration (the drag is part of it, not added to it) and
    #: balance the wind: the push of the wind is estimated from thrust, tilt and acceleration with
    #: this time constant [s].  0 (legacy) = drag adds to the brake, wind drift after the stop.
    brake_net_tau: float = 0.0
    #: stick deflections of the per-mode speed curves ``ModeLimits.stick_curve_h``; the first one
    #: is the dead band (zero speed there), the last one 1.
    stick_knots: tuple[float, ...] = ()
    #: same for the yaw curves ``ModeLimits.yaw_curve``.
    yaw_knots: tuple[float, ...] = ()
    #: lag of the yaw-rate command [s].  The Mini 2 coasts through a few degrees when the yaw stick
    #: is released and holds the heading where it stops; with 0 (legacy) the heading reference
    #: stops at once and the aircraft swings back to it.  The lag measured in flight is all here,
    #: so use it with a fast inner loop (``rate_yaw_wn`` about 20 rad/s).
    yaw_cmd_tau: float = 0.0
    #: share of the speed command in the proportional path of the horizontal velocity loop:
    #: ``a = Ki I + Kp (b v_cmd - v)``.  0 (legacy) = the command acts through the integral only.
    #: In a fast turn the command rotates with the nose; the Mini 2 leans towards the new
    #: direction at once, while a loop with ``b = 0`` averages the old directions and turns wide.
    vel_h_cmd_weight: float = 0.0
    #: height limit above the take-off point [m] (0 = none).  The DJI limit is a soft one: the
    #: climb rate is at most ``height_limit_gain`` [1/s] times the height still available
    #: (measured in three flights at 120 m; 0.7 with the lag of the vertical loop).
    max_height: float = 0.0
    height_limit_gain: float = 1.0
    #: stick-to-tilt law [1/s], 0 (legacy) = the velocity loop above.  With the horizontal sticks
    #: pushed the Mini 2 does not chase a speed: it holds a push proportional to the shaped stick,
    #: ``stick_tilt_gain * max_speed_h`` at full stick, fixed to the nose, and adds what is needed
    #: to cancel the wind (needs ``brake_net_tau`` > 0).  The speed settles where the drag balances
    #: the push; in a turn nothing corrects the slip, so the aircraft drifts wide.  The gain is the
    #: calm-air drag per unit mass and speed that the correction leaves uncancelled.
    stick_tilt_gain: float = 0.0
    #: fraction by which the wind correction of the stick-to-tilt law exceeds the wind push
    #: (0.08 in flight: the aircraft creeps slightly into the wind).
    wind_overcomp: float = 0.0


@dataclass(frozen=True)
class VehicleParams:
    """Complete parameter set of the vehicle model."""

    mass_properties: MassProperties
    rotor: RotorParams
    motor: MotorParams
    aero: AeroParams
    battery: BatteryParams
    autopilot: AutopilotParams
    inertia_breakdown: InertiaBreakdown | None = None
    name: str = "mini2"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def mass(self) -> float:
        return self.mass_properties.mass

    def replace(self, **sections: Any) -> VehicleParams:
        """Return a copy with top-level sections replaced (``dataclasses.replace``)."""
        return dataclasses.replace(self, **sections)


# --------------------------------------------------------------------------- I/O
def _build(cls: type, data: dict[str, Any]) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    hints = {f.name: f.type for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if isinstance(value, list):
            value = tuple(float(v) for v in value)
        if key == "modes":
            value = {m: _build(ModeLimits, lim) for m, lim in data[key].items()}
        elif key == "spin_dir":
            value = tuple(int(v) for v in value)
        elif "float" in str(hints[key]) and isinstance(value, int | float):
            value = float(value)
        kwargs[key] = value
    return cls(**kwargs)


def params_from_dict(d: dict[str, Any]) -> VehicleParams:
    """Build :class:`VehicleParams` from a nested mapping (as stored in YAML)."""
    d = dict(d)
    sections = {
        "mass_properties": MassProperties,
        "rotor": RotorParams,
        "motor": MotorParams,
        "aero": AeroParams,
        "battery": BatteryParams,
        "autopilot": AutopilotParams,
        "inertia_breakdown": InertiaBreakdown,
    }
    out: dict[str, Any] = {}
    for key, cls in sections.items():
        if key in d:
            out[key] = _build(cls, d.pop(key))
    if "name" in d:
        out["name"] = d.pop("name")
    if d:
        raise ValueError(f"unknown top-level keys: {sorted(d)}")
    return VehicleParams(**out)


def _to_plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple | list):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def params_to_dict(p: VehicleParams) -> dict[str, Any]:
    """Nested plain-Python mapping of the parameters (inverse of :func:`params_from_dict`)."""
    d = _to_plain(p)
    d.pop("extra", None)
    if d.get("inertia_breakdown") is None:
        d.pop("inertia_breakdown", None)
    return d


def load_params(path: str | Path | None = None) -> VehicleParams:
    """Load parameters from YAML (default: the packaged nominal file)."""
    with open(path or NOMINAL_PATH, encoding="utf-8") as fh:
        return params_from_dict(yaml.safe_load(fh))


def save_params(p: VehicleParams, path: str | Path) -> None:
    """Write parameters as YAML (no comments; provenance lives in the nominal file)."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(params_to_dict(p), fh, sort_keys=False)
