"""End-to-end identification: FlightLogs -> parameters with uncertainties -> vehicle parameters.

``identify`` depends only on the canonical flight-log schema and the segmentation of
:mod:`mini2sim.logs.segment`::

    logs --segment_flight--> segments
         --drag (cruise legs, opposite headings)--> CdA_x, k_lin, wind per flight
         --hover (needs drag for the wind)--------> trim, hover power, SOC rate, endurance, hold
         --response (step windows per mode/channel)> K, tau | wn zeta, a_max, delay
         --battery----------------------------------> OCV(soc), R_int, capacity, P(v)

``to_vehicle_params`` maps the results that have a defensible physical meaning onto
:class:`~mini2sim.vehicle.params.VehicleParams`; every mapped number is labelled *direct*
(the identified quantity is the model parameter) or *effective* (the closed-loop equivalent of a
parameter of the equivalent autopilot), see ``docs/sysid.md``.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import platform
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq, least_squares

from mini2sim.logs.segment import Segment, SegmentParams, segment_flight
from mini2sim.perf.config import PerfConfig, isa_density
from mini2sim.perf.trim import TrimModel
from mini2sim.vehicle.params import RHO0, VehicleParams, load_params

from ._common import Estimate, G, to_plain
from .battery import BatteryResult, identify_battery
from .drag import DragResult, assign_pairs, cruise_speed_gain, extract_legs, fit_drag
from .hover import HoverResult, identify_hover
from .response import MODELS, ResponseResult, extract_windows, fit_response


@dataclass
class IdentificationConfig:
    """All tunables of :func:`identify` (defaults are the documented ones)."""

    segment_params: SegmentParams = field(default_factory=SegmentParams)
    #: air density [kg/m^3] used for CdA (ISA at the flight altitude)
    rho: float = RHO0
    #: assumed CdA_y / CdA_x (not identifiable from forward flight)
    cda_y_ratio: float = 0.0080 / 0.0065
    drag_wind_scope: str = "flight"
    drag_fit_bias: bool = False
    #: airframe drag along the body axes (as the vehicle model); see drag.extract_legs
    drag_body_axes: bool = False
    drag_n_boot: int = 200
    drag_steady_fraction: float = 0.5
    response_models: tuple[str, ...] = MODELS
    response_delay: bool | str = False
    response_criterion: str = "bic"
    response_n_boot: int = 0
    response_stick_interp: str = "linear"
    response_min_windows: int = 3
    #: stick dead-band of the controller (input, not identified); see response.extract_windows
    response_stick_deadband: float = 0.0
    min_step_amplitude: float = 0.15
    hover_bias_sigma_deg: float = 0.3
    hover_min_duration: float = 10.0
    soc_reserve: float = 0.2
    #: rated pack values, used only when the log has no current (SOC-based power) and for endurance
    rated_capacity_ah: float = 2.25
    rated_energy_wh: float = 17.32
    nominal_voltage: float = 7.7
    usable_fraction: float = 0.9
    ocv_degree: int = 3
    power_powers: tuple[int, ...] = (0, 2, 3)
    seed: int = 0


@dataclass
class RotorPowerFit:
    """Induced-power factor ``kappa`` and profile growth ``k_mu`` fitted to the power curve."""

    kappa: Estimate
    k_mu: Estimate
    #: correlation coefficient of (kappa, k_mu)
    correlation: float
    #: drive efficiency used (hover-power calibration) and its source
    eta: float
    eta_source: str
    n_points: int
    v_range: tuple[float, float]
    rms: float  # [W]
    chi2_red: float
    at_bound: bool = False


@dataclass
class IdentificationResult:
    """Identified parameters, uncertainties, diagnostics and provenance."""

    mass_kg: float
    config: IdentificationConfig
    drag: DragResult | None
    hover: HoverResult | None
    response: dict[str, ResponseResult]
    battery: BatteryResult | None
    parameters: dict[str, Estimate]
    provenance: dict
    warnings: list[str] = field(default_factory=list)
    #: steady-state horizontal speed gain K per mode from cruise legs (drag.cruise_speed_gain)
    speed_gain: dict[str, Estimate] = field(default_factory=dict)
    #: rotor power factors fitted to the power-versus-airspeed curve (nominal base parameters)
    rotor_power: RotorPowerFit | None = None

    def get_response(self, mode: str, channel: str) -> ResponseResult | None:
        return self.response.get(f"{mode}/{channel}")

    def to_dict(self) -> dict:
        return to_plain(self)


def _log_name(df: pd.DataFrame, i: int) -> str:
    for key in ("name", "source_file", "path"):
        if df.attrs.get(key):
            return str(df.attrs[key])
    return f"log{i}"


def _seg_dict(i: int, s: Segment) -> dict:
    return {
        "log": i,
        "kind": s.kind,
        "axis": s.axis,
        "mode": s.metadata.get("mode"),
        "t_start": round(float(s.t_start), 3),
        "t_end": round(float(s.t_end), 3),
        "amplitude": s.metadata.get("amplitude"),
    }


def identify(
    logs: list[pd.DataFrame],
    mass_kg: float,
    config: IdentificationConfig | None = None,
    names: list[str] | None = None,
    segments: list[list[Segment]] | None = None,
) -> IdentificationResult:
    """Identify drag, wind, hover, closed-loop response and battery parameters from flight logs.

    Parameters
    ----------
    logs
        canonical flight logs on a uniform grid (``mini2sim.logs.preprocess.preprocess``).
    mass_kg
        measured take-off mass (FT-00); the drag force scales with it.
    config
        see :class:`IdentificationConfig`.
    names
        optional log names for the provenance record.
    segments
        pre-computed segments (default: :func:`~mini2sim.logs.segment.segment_flight`).
    """
    cfg = config or IdentificationConfig()
    rng = np.random.default_rng(cfg.seed)
    warnings: list[str] = []
    if not logs:
        raise ValueError("no logs")
    segs = segments or [segment_flight(df, cfg.segment_params) for df in logs]
    for i, df in enumerate(logs):
        dt = np.diff(df["t"].to_numpy(dtype=float))
        if np.ptp(dt) > 0.05 * np.median(dt):
            warnings.append(f"log {i}: non-uniform time grid; resample before identification")

    used: list[dict] = []

    # ---- drag + wind ------------------------------------------------------------------
    legs = []
    for i, (df, sg) in enumerate(zip(logs, segs, strict=True)):
        legs += extract_legs(df, sg, i, cfg.drag_steady_fraction, body_axes=cfg.drag_body_axes)
    legs = assign_pairs(legs)
    drag: DragResult | None = None
    if len(legs) >= 3:
        drag = fit_drag(
            legs,
            mass_kg,
            cfg.rho,
            cfg.cda_y_ratio,
            cfg.drag_wind_scope,
            cfg.drag_fit_bias,
            cfg.drag_n_boot,
            rng,
        )
        used += [
            {
                "log": leg.log_index,
                "kind": "cruise",
                "used_by": "drag",
                "mode": leg.mode,
                "t_start": round(leg.t_start, 3),
                "t_end": round(leg.t_end, 3),
                "amplitude": leg.amplitude,
            }
            for leg in drag.legs
        ]
        warnings += drag.warnings
    else:
        warnings.append(f"only {len(legs)} usable cruise legs: drag/wind not identified")

    speed_gain = cruise_speed_gain(legs, cfg.response_stick_deadband)

    wind_by_log: dict[int, tuple[float, float]] = {}
    if drag is not None:
        for g, (wn, we) in drag.wind.items():
            wind_by_log[g] = (wn.value, we.value)

    # ---- hover ----------------------------------------------------------------------------
    hover = identify_hover(
        logs,
        segs,
        mass_kg,
        drag,
        energy_wh=cfg.rated_energy_wh,
        soc_reserve=cfg.soc_reserve,
        usable_fraction=cfg.usable_fraction,
        bias_sigma_deg=cfg.hover_bias_sigma_deg,
        min_duration=cfg.hover_min_duration,
        seed=cfg.seed,
    )
    if hover is not None:
        used += [
            {
                "log": h.log_index,
                "kind": "hover",
                "used_by": "hover",
                "mode": h.mode,
                "t_start": round(h.t_start, 3),
                "t_end": round(h.t_end, 3),
            }
            for h in hover.segments
        ]
        warnings += hover.warnings

    # ---- closed-loop responses ----------------------------------------------------------------
    wins: dict[tuple[str, str], list] = {}
    for i, (df, sg) in enumerate(zip(logs, segs, strict=True)):
        for w in extract_windows(
            df,
            sg,
            i,
            min_amplitude=cfg.min_step_amplitude,
            stick_deadband=cfg.response_stick_deadband,
        ):
            wins.setdefault((w.mode, w.channel), []).append(w)
    response: dict[str, ResponseResult] = {}
    for (mode, ch), lst in sorted(wins.items()):
        if len(lst) < cfg.response_min_windows:
            warnings.append(
                f"{mode}/{ch}: only {len(lst)} step windows (< {cfg.response_min_windows})"
            )
            continue
        r = fit_response(
            lst,
            ch,
            mode,
            cfg.response_models,
            cfg.response_delay,
            cfg.response_criterion,
            cfg.response_n_boot,
            rng,
            stick_interp=cfg.response_stick_interp,
        )
        response[f"{mode}/{ch}"] = r
        used += [
            {
                "log": w.log_index,
                "kind": "step",
                "used_by": f"response:{mode}/{ch}",
                "mode": mode,
                "axis": "rc_" + ch,
                "t_start": round(w.t_start, 3),
                "amplitude": w.amplitude,
            }
            for w in lst
        ]
        warnings += [f"{mode}/{ch}: {m}" for m in r.warnings]

    # ---- battery -------------------------------------------------------------------------------
    battery = identify_battery(
        logs,
        segs,
        wind_by_log,
        capacity_ah=cfg.rated_capacity_ah,
        nominal_voltage=cfg.nominal_voltage,
        degree=cfg.ocv_degree,
        powers=cfg.power_powers,
    )
    if battery is not None:
        warnings += battery.warnings
        used += [
            {
                "log": p.log_index,
                "kind": p.kind,
                "used_by": "battery:power",
                "mode": p.mode,
                "t_start": round(p.t_start, 3),
                "t_end": round(p.t_end, 3),
                "v_air": round(p.v_air, 3),
            }
            for p in battery.points
        ]

    result = IdentificationResult(
        mass_kg=mass_kg,
        config=cfg,
        drag=drag,
        hover=hover,
        response=response,
        battery=battery,
        parameters={},
        provenance={},
        warnings=warnings,
        speed_gain=speed_gain,
    )
    result.rotor_power = fit_rotor_power(result, None, warnings)
    result.parameters = collect_parameters(result)
    result.provenance = {
        "created_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "logs": [
            {
                "index": i,
                "name": (names[i] if names else _log_name(df, i)),
                "n_samples": len(df),
                "duration_s": round(float(df["t"].iloc[-1] - df["t"].iloc[0]), 3),
                "source": df.attrs.get("source"),
                "aircraft": df.attrs.get("aircraft"),
                "sample_rate_hz": df.attrs.get("sample_rate"),
            }
            for i, df in enumerate(logs)
        ],
        "segments_detected": [_seg_dict(i, s) for i, sg in enumerate(segs) for s in sg],
        "segments_used": used,
        "mass_kg": mass_kg,
        "seed": cfg.seed,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "mini2sim": "sysid",
        },
    }
    return result


def collect_parameters(r: IdentificationResult) -> dict[str, Estimate]:
    """Flat ``name -> Estimate`` view of all identified scalars."""
    out: dict[str, Estimate] = {}
    if r.drag is not None:
        out["drag.cda_x"] = r.drag.cda_x
        out["drag.k_lin"] = r.drag.k_lin
        for g, (wn, we) in r.drag.wind.items():
            out[f"wind.log{g}.north"] = wn
            out[f"wind.log{g}.east"] = we
    for m, e in r.speed_gain.items():
        out[f"cruise.{m}.K"] = e
    if r.hover is not None:
        h = r.hover
        for k in ("power", "power_per_kg", "power_from_soc", "soc_rate", "endurance_min"):
            if getattr(h, k) is not None:
                out[f"hover.{k}"] = getattr(h, k)
        if h.endurance_from_power_min is not None:
            out["hover.endurance_from_power_min"] = h.endurance_from_power_min
        if h.trim_tilt_deg is not None:
            out["hover.trim_roll_deg"], out["hover.trim_pitch_deg"] = h.trim_tilt_deg
    for key, resp in r.response.items():
        for n, e in resp.params.items():
            out[f"response.{key}.{n}"] = e
        out[f"response.{key}.tau_eq"] = resp.tau_eq
    if r.battery is not None:
        b = r.battery
        if b.voltage is not None and b.voltage.r_int is not None:
            out["battery.r_int"] = b.voltage.r_int
        if b.capacity_ah is not None:
            out["battery.capacity_ah"] = b.capacity_ah
        if b.power_curve is not None:
            for n, e in b.power_curve.estimates().items():
                out[f"battery.power.{n}"] = e
        if b.climb_slope is not None:
            out["battery.climb_slope"] = b.climb_slope
    if r.rotor_power is not None:
        out["rotor.kappa"] = r.rotor_power.kappa
        out["rotor.k_mu"] = r.rotor_power.k_mu
    return out


def save_result(result: IdentificationResult, path: str | Path) -> None:
    """Write the result (parameters with uncertainties, diagnostics, provenance) as YAML."""
    d = result.to_dict()
    d["parameters"] = {k: v.to_dict() for k, v in result.parameters.items()}
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(d, fh, sort_keys=False, default_flow_style=None, width=100)


# ------------------------------------------------------------------------- rotor power fit
KAPPA_BOUNDS = (1.0, 1.6)
K_MU_BOUNDS = (1.0, 10.0)
#: minimum airspeed span [m/s] of the level power points to constrain kappa and k_mu
MIN_SPEED_SPAN = 4.0
#: relative floor of the point uncertainty (unmodelled transients, quantisation)
POWER_REL_FLOOR = 0.003


def _perf_config(rho: float) -> PerfConfig:
    """:class:`PerfConfig` whose ISA density equals ``rho`` (altitude by root finding)."""
    if abs(rho - RHO0) < 1e-9:
        return PerfConfig()
    alt = brentq(lambda h: isa_density(h, 0.0) - rho, -4500.0, 10900.0)
    return PerfConfig(altitude_m=float(alt))


def _hover_air_speed(result: IdentificationResult) -> float:
    """Mean horizontal air-relative speed in the hovers [m/s] (the ground speed is zero).

    Duration-weighted mean over the hover segments of the horizontal wind magnitude estimated per
    log (hover-tilt wind, else the cruise-leg wind of the drag fit); 0 if no wind is available.
    """
    h = result.hover
    if h is None or not h.segments:
        return 0.0
    winds: dict[int, tuple[float, float]] = {}
    if result.drag is not None:
        winds = {g: (wn.value, we.value) for g, (wn, we) in result.drag.wind.items()}
    winds.update({g: (wn.value, we.value) for g, (wn, we) in h.wind.items()})
    num = den = 0.0
    for s in h.segments:
        w = winds.get(s.log_index)
        if w is None:
            continue
        num += s.duration * float(np.hypot(*w))
        den += s.duration
    return num / den if den > 0 else 0.0


def _eta_from_power(
    p: VehicleParams, rho: float, p_el: float, v_air: float
) -> tuple[float | None, float]:
    """Drive efficiency so that the trim power at ``v_air`` equals ``p_el`` (None if implausible).

    Returns ``(eta or None, eta)`` where the second value is the unclipped implied efficiency.
    """
    p_shaft = TrimModel(p, _perf_config(rho)).solve(v_air).p_shaft
    eta = p_shaft / max(p_el - p.battery.avionics_power, 1e-6)
    return (eta if 0.3 <= eta <= 1.0 else None), float(eta)


def _with_rotor(p: VehicleParams, kappa: float, k_mu: float, eta: float) -> VehicleParams:
    return p.replace(
        rotor=dataclasses.replace(p.rotor, kappa=kappa, k_mu=k_mu),
        battery=dataclasses.replace(p.battery, drive_efficiency=eta),
    )


def fit_rotor_power(
    result: IdentificationResult,
    base: VehicleParams | None,
    warnings: list[str] | None = None,
    max_rel_std: float = 0.5,
) -> RotorPowerFit | None:
    """Fit ``kappa`` and ``k_mu`` so that the trim electrical power matches the power curve.

    The model is ``TrimModel(params, PerfConfig(rho)).solve(v).p_electrical`` at the air speeds
    ``v`` of the level (hover and cruise) power points of the battery analysis; the hover-power
    calibration (the drive efficiency ``eta``) is kept, i.e. ``eta`` is derived from the hover
    power at the estimated hover air speed (:func:`_hover_air_speed`) and the fit only changes
    the *shape* of ``P(v)``.  Weighted bounded least squares; the covariance is
    ``(J^T W J)^-1 max(chi2_red, 1)`` (Jacobian at the solution).  ``base`` defaults to the
    nominal vehicle with the measured mass.  Problems are appended to ``warnings``.
    """

    def warn(msg: str) -> None:
        if warnings is not None:
            warnings.append(msg)

    b = result.battery
    if b is None or b.power_curve is None:
        return None
    pts = [p for p in b.points if p.kind in ("hover", "cruise") and abs(p.vz) <= 0.5]
    if len(pts) < 4:
        return None
    v = np.array([p.v_air for p in pts])
    y = np.array([p.power for p in pts])
    sd = np.maximum(
        np.array([p.std for p in pts]), np.maximum(POWER_REL_FLOOR * y, 0.05 * np.median(y) * 0.1)
    )
    span = float(np.ptp(v))
    if span < MIN_SPEED_SPAN:
        warn(
            f"rotor power: power points span only {span:.1f} m/s (< {MIN_SPEED_SPAN} m/s): "
            "kappa and k_mu not identified (nominal kept)"
        )
        return None
    if base is None:
        base = load_params()
        base = base.replace(
            mass_properties=dataclasses.replace(base.mass_properties, mass=result.mass_kg)
        )
    rho = result.config.rho
    cfg = _perf_config(rho)
    # hover-power calibration -> eta (curve value at v = 0 if there is no hover power)
    h = result.hover
    if h is not None and h.power is not None and _rel_ok(h.power, max_rel_std):
        p_ref, v_ref, src = h.power.value, _hover_air_speed(result), "hover power"
    else:
        p_ref, v_ref, src = float(b.power_curve.predict(0.0)[0][0]), 0.0, "power curve at v=0"
    kappa0, kmu0 = base.rotor.kappa, base.rotor.k_mu
    x = np.array([kappa0, kmu0])
    eta = base.battery.drive_efficiency
    cov = np.full((2, 2), np.inf)
    res = None
    for _ in range(2):  # eta depends (weakly) on kappa through the trim power at v_ref
        eta_c, eta_raw = _eta_from_power(_with_rotor(base, *x, eta), rho, p_ref, v_ref)
        if eta_c is None:
            warn(
                f"rotor power: implied drive efficiency {eta_raw:.2f} outside (0.3, 1); "
                "kappa and k_mu not identified"
            )
            return None
        eta = eta_c

        def resid(xx, eta=eta):
            m = TrimModel(_with_rotor(base, xx[0], xx[1], eta), cfg)
            return np.array(
                [(m.solve(vi).p_electrical - yi) / si for vi, yi, si in zip(v, y, sd, strict=True)]
            )

        res = least_squares(
            resid,
            np.clip(x, [KAPPA_BOUNDS[0], K_MU_BOUNDS[0]], [KAPPA_BOUNDS[1], K_MU_BOUNDS[1]]),
            bounds=([KAPPA_BOUNDS[0], K_MU_BOUNDS[0]], [KAPPA_BOUNDS[1], K_MU_BOUNDS[1]]),
            x_scale=[0.1, 1.0],
            diff_step=1e-4,
        )
        x = res.x
    assert res is not None
    n = len(y)
    chi2_red = float(res.fun @ res.fun) / max(n - 2, 1)
    jac = res.jac
    cov = np.linalg.pinv(jac.T @ jac) * max(chi2_red, 1.0)
    s = np.sqrt(np.maximum(np.diag(cov), 0.0))
    corr = float(cov[0, 1] / (s[0] * s[1])) if s[0] > 0 and s[1] > 0 else 0.0
    at_bound = bool(
        min(abs(x[0] - KAPPA_BOUNDS[0]), abs(x[0] - KAPPA_BOUNDS[1])) < 1e-3
        or min(abs(x[1] - K_MU_BOUNDS[0]), abs(x[1] - K_MU_BOUNDS[1])) < 1e-3
    )
    model = res.fun * sd + y
    fit = RotorPowerFit(
        kappa=Estimate(float(x[0]), float(s[0]), "-", method="least squares vs trim power"),
        k_mu=Estimate(float(x[1]), float(s[1]), "-", method="least squares vs trim power"),
        correlation=corr,
        eta=float(eta),
        eta_source=src,
        n_points=n,
        v_range=(float(v.min()), float(v.max())),
        rms=float(np.sqrt(np.mean((model - y) ** 2))),
        chi2_red=chi2_red,
        at_bound=at_bound,
    )
    if at_bound:
        warn("rotor power: kappa or k_mu at its bound (model or power curve inconsistent)")
    if not (_rel_ok(fit.kappa, max_rel_std) and _rel_ok(fit.k_mu, max_rel_std)):
        warn(
            f"rotor power: kappa = {x[0]:.2f} +- {s[0]:.2f}, k_mu = {x[1]:.2f} +- {s[1]:.2f} "
            f"poorly determined (> {max_rel_std:.0%}); nominal values kept in vehicle parameters"
        )
    return fit


# ------------------------------------------------------------------------------ mapping
def _wmean(vals: list[tuple[float, float]]) -> float:
    """Inverse-variance weighted mean of ``(value, std)`` pairs (equal weights if std is 0)."""
    v = np.array([a for a, _ in vals])
    s = np.array([max(b, 1e-12) for _, b in vals])
    w = 1.0 / s**2
    return float(np.sum(w * v) / np.sum(w))


def _rel_ok(e: Estimate, max_rel: float) -> bool:
    return bool(np.isfinite(e.std) and e.value != 0 and e.std <= max_rel * abs(e.value))


def _at_bound(r: ResponseResult) -> bool:
    """True if any fitted parameter of a closed-loop response sits on its search bound."""
    return any("at its bound" in w for w in r.warnings)


def to_vehicle_params(
    result: IdentificationResult, base: VehicleParams, max_rel_std: float = 0.5
) -> VehicleParams:
    """Map identified numbers onto ``base`` (a new :class:`VehicleParams`; ``base`` is unchanged).

    Mapping (``direct`` = the identified quantity *is* the parameter; ``effective`` = closed-loop
    equivalent of the parameter of the equivalent autopilot / depends on assumed base values):

    =========================================== ============================ =========
    identified                                  vehicle parameter            kind
    =========================================== ============================ =========
    measured mass                               mass_properties.mass         direct
    drag CdA_x (CdA_y by the assumed ratio)     aero.cda[0], aero.cda[1]     direct / assumed
    k_lin / sum(omega_hover)                    aero.rotor_drag_k            effective (uses kt)
    cruise steady-state speed / step K          modes[m].max_speed_h         direct
    pitch/roll a_pos (limit model chosen)       modes[m].max_accel_h         effective
    throttle K_up / K_dn                        modes[m].max_climb/descent   direct
    yaw K                                       modes[m].max_yaw_rate_deg_s  direct
    pitch/roll (wn, zeta) or tau (-> 2/tau, 1)  autopilot.vel_h_wn / zeta    effective
    throttle (wn, zeta) or tau                  autopilot.vel_v_wn / zeta    effective
    throttle a_pos / a_neg                      autopilot.accel_v_up / down  effective
    yaw tau_eq (-> 2/tau_eq)                    autopilot.rate_yaw_wn        effective
    capacity                                    battery.capacity_mah         direct
    power curve P(v) (trim model)               rotor.kappa, rotor.k_mu      effective
    hover power (at the hover air speed)        battery.drive_efficiency     effective
    =========================================== ============================ =========

    A parameter is only mapped when its relative standard deviation is below ``max_rel_std``.
    Global (not per-mode) autopilot gains are taken from mode N if identified, else the first
    mode; a response with any parameter at its fit bound is never used for them.  The applied
    changes are recorded in ``extra['sysid_mapping']``.
    """
    log: list[dict] = []

    def note(path, old, new, kind, source):
        log.append({"param": path, "old": old, "new": new, "kind": kind, "source": source})

    p = base
    # ---- mass and aerodynamics ------------------------------------------------------------
    if abs(result.mass_kg - p.mass_properties.mass) > 1e-12:
        note("mass_properties.mass", p.mass_properties.mass, result.mass_kg, "direct", "input")
        p = p.replace(mass_properties=dataclasses.replace(p.mass_properties, mass=result.mass_kg))
    d = result.drag
    if d is not None:
        aero = p.aero
        cda = list(aero.cda)
        if _rel_ok(d.cda_x, max_rel_std):
            note("aero.cda[0]", cda[0], d.cda_x.value, "direct", "drag.cda_x")
            cda[0] = d.cda_x.value
            y_new = d.cda_x.value * d.cda_y_ratio
            note("aero.cda[1]", cda[1], y_new, "assumed ratio", "drag.cda_x * cda_y_ratio")
            cda[1] = y_new
        rk = aero.rotor_drag_k
        if _rel_ok(d.k_lin, max_rel_std):
            sigma = result.config.rho / RHO0
            w_h = np.sqrt(p.mass * G / (4.0 * p.rotor.kt * sigma))
            rk = d.k_lin.value / (4.0 * w_h)
            note(
                "aero.rotor_drag_k",
                aero.rotor_drag_k,
                rk,
                "effective",
                "drag.k_lin/sum(omega_hover)",
            )
        p = p.replace(aero=dataclasses.replace(aero, cda=tuple(cda), rotor_drag_k=rk))

    # ---- autopilot ----------------------------------------------------------------------------
    ap = p.autopilot
    modes = dict(ap.modes)
    glob: dict[str, dict] = {}  # global gains, first mode in priority order wins

    def est(mode, ch, name):
        r = result.get_response(mode, ch)
        if r is None or name not in r.params:
            return None
        e = r.params[name]
        return e if _rel_ok(e, max_rel_std) else None

    def dyn(r: ResponseResult):
        """(wn, zeta) of a fitted response (first order -> wn = 2/tau, zeta = 1)."""
        d_ = r.param_dict()
        if "tau" in d_:
            return 2.0 / d_["tau"], 1.0
        return d_["wn"], d_["zeta"]

    mode_order = sorted(
        {k.split("/")[0] for k in result.response} | set(result.speed_gain),
        key=lambda m: (m != "N", m),
    )
    for m in mode_order:
        if m not in modes:
            continue
        lim = modes[m]
        ks = [(e.value, e.std) for ch in ("pitch", "roll") if (e := est(m, ch, "K")) is not None]
        sg = result.speed_gain.get(m)
        if sg is not None and _rel_ok(sg, max_rel_std):
            note(
                f"autopilot.modes.{m}.max_speed_h",
                lim.max_speed_h,
                sg.value,
                "direct",
                "cruise steady-state speed",
            )
            lim = dataclasses.replace(lim, max_speed_h=sg.value)
        elif ks:
            v = _wmean(ks)
            note(f"autopilot.modes.{m}.max_speed_h", lim.max_speed_h, v, "direct", "response K")
            lim = dataclasses.replace(lim, max_speed_h=v)
        acc = [
            (e.value, e.std) for ch in ("pitch", "roll") if (e := est(m, ch, "a_pos")) is not None
        ]
        if acc:
            v = _wmean(acc)
            note(
                f"autopilot.modes.{m}.max_accel_h",
                lim.max_accel_h,
                v,
                "effective",
                "response a_pos",
            )
            lim = dataclasses.replace(lim, max_accel_h=v)
        e = est(m, "throttle", "K_up")
        if e is not None:
            note(
                f"autopilot.modes.{m}.max_climb", lim.max_climb, e.value, "direct", "response K_up"
            )
            lim = dataclasses.replace(lim, max_climb=e.value)
        e = est(m, "throttle", "K_dn")
        if e is not None:
            note(
                f"autopilot.modes.{m}.max_descent",
                lim.max_descent,
                e.value,
                "direct",
                "response K_dn",
            )
            lim = dataclasses.replace(lim, max_descent=e.value)
        e = est(m, "yaw", "K")
        if e is not None:
            deg = float(np.degrees(e.value))
            note(
                f"autopilot.modes.{m}.max_yaw_rate_deg_s",
                lim.max_yaw_rate_deg_s,
                deg,
                "direct",
                "response K",
            )
            lim = dataclasses.replace(lim, max_yaw_rate_deg_s=deg)
        modes[m] = lim
        # global gains: first available (mode N first)
        for ch, key in (
            ("pitch", "vel_h"),
            ("roll", "vel_h"),
            ("throttle", "vel_v"),
            ("yaw", "rate_yaw"),
        ):
            r = result.get_response(m, ch)
            if r is None or key in glob:
                continue
            if _at_bound(r):
                # a dynamic parameter pinned at its bound is not a measurement (e.g. a yaw
                # response fitted on turn-arounds): keep looking in the next mode, else base
                note(f"autopilot.{key}", None, None, "skipped", f"{m}/{ch}: parameter at bound")
                continue
            if key == "rate_yaw":
                if _rel_ok(r.tau_eq, max_rel_std):
                    glob[key] = {"wn": 2.0 / r.tau_eq.value, "src": f"{m}/{ch}"}
            elif all(
                _rel_ok(e, 2 * max_rel_std)
                for e in r.params.values()
                if e.unit in ("s", "rad/s", "-")
            ):
                wn, z = dyn(r)
                glob[key] = {"wn": wn, "zeta": z, "src": f"{m}/{ch}"}
                if ch == "throttle" and "a_pos" in r.params:
                    glob[key]["a_up"], glob[key]["a_dn"] = (
                        r.param_dict()["a_pos"],
                        r.param_dict()["a_neg"],
                    )
    new_ap = dataclasses.replace(ap, modes=modes)
    upd: dict[str, float] = {}
    if "vel_h" in glob:
        g = glob["vel_h"]
        upd["vel_h_wn"], upd["vel_h_zeta"] = g["wn"], g["zeta"]
    if "vel_v" in glob:
        g = glob["vel_v"]
        upd["vel_v_wn"], upd["vel_v_zeta"] = g["wn"], g["zeta"]
        if "a_up" in g:
            upd["accel_v_up"], upd["accel_v_down"] = g["a_up"], g["a_dn"]
    if "rate_yaw" in glob:
        upd["rate_yaw_wn"] = glob["rate_yaw"]["wn"]
    for k, v in upd.items():
        key = {"vel_h": "vel_h", "vel_v": "vel_v"}.get(k[:5].rstrip("_"), None)
        src = next(
            (g["src"] for g in glob.values() if g.get("wn") == v or g.get("zeta") == v), "response"
        )
        note(f"autopilot.{k}", getattr(ap, k), v, "effective", f"response {src}")
    new_ap = dataclasses.replace(new_ap, **upd)
    p = p.replace(autopilot=new_ap)

    # ---- battery --------------------------------------------------------------------------------
    b = result.battery
    bat = p.battery
    if b is not None and b.capacity_ah is not None and _rel_ok(b.capacity_ah, max_rel_std):
        mah = b.capacity_ah.value * 1000.0
        note("battery.capacity_mah", bat.capacity_mah, mah, "direct", "coulomb counting")
        bat = dataclasses.replace(bat, capacity_mah=mah)
    p = p.replace(battery=bat)
    rp = fit_rotor_power(result, p) if result.battery is not None else None
    if rp is not None:
        rot = p.rotor
        if _rel_ok(rp.kappa, max_rel_std) and _rel_ok(rp.k_mu, max_rel_std):
            for name, e in (("kappa", rp.kappa), ("k_mu", rp.k_mu)):
                note(f"rotor.{name}", getattr(rot, name), e.value, "effective", f"rotor.{name}")
            rot = dataclasses.replace(rot, kappa=rp.kappa.value, k_mu=rp.k_mu.value)
        else:
            note(
                "rotor.kappa/k_mu",
                (rot.kappa, rot.k_mu),
                None,
                "skipped",
                "power curve does not determine kappa and k_mu well enough",
            )
        p = p.replace(rotor=rot)
        bat = p.battery
    h = result.hover
    if h is not None and h.power is not None and _rel_ok(h.power, max_rel_std):
        # the hover is flown in the (estimated) mean wind: use the air-relative speed
        v_air = _hover_air_speed(result)
        eta, eta_raw = _eta_from_power(p, result.config.rho, h.power.value, v_air)
        if eta is not None:
            note(
                "battery.drive_efficiency",
                bat.drive_efficiency,
                eta,
                "effective",
                f"hover power at v_air = {v_air:.2f} m/s, base kt/kq/avionics",
            )
            bat = dataclasses.replace(bat, drive_efficiency=eta)
        else:
            note(
                "battery.drive_efficiency",
                bat.drive_efficiency,
                None,
                "skipped",
                f"implied efficiency {eta_raw:.2f} outside (0.3, 1): "
                "base kt/kq/avionics inconsistent",
            )
    p = p.replace(battery=bat)
    extra = dict(p.extra)
    extra["sysid_mapping"] = log
    return p.replace(extra=extra)
