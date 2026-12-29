"""Flight-measured performance and trim map from steady level legs (PERF-REQ-007).

What it measures
----------------
A speed sweep (a hover on four headings, then legs at 6, 12, 2, 10, 4, 14, 8 and again 6 m/s,
each flown out and back on reciprocal headings at constant altitude) is reduced to one point per
steady leg:

* air speed ``V`` (ground velocity minus the wind of the flight),
* trim attitude (mean pitch, roll, equivalent tilt) and the drag it implies,
  ``D = m (a_h - dv/dt) . v_air_hat`` (``= m g tan(tilt)`` when steady),
* electrical power ``P = V_batt * I_batt``,
* effective drag areas ``CdA_total = 2 D / (rho V^2)`` and the parasitic part with the linear
  rotor drag ``k_lin V`` removed (body-axis form, comparable with the vehicle ``CdA_x``),
* battery pack temperature.

These are *closed-loop trim* quantities of the aircraft as flown (autopilot included): they are
not bare-airframe stability derivatives.  The logs have no motor commands, a 10 Hz rate and an
autopilot that hides the open-loop dynamics, so only steady-state balances are measured here
(``docs/performance_map.md``, "Method notes").

Pipeline (:func:`flight_map`)
-----------------------------
1. :func:`mini2sim.perf.leg_measure.prepare_log` -- short kinematic gaps interpolated, current
   sign and temperature unit checked;
2. :func:`select_legs` -- cruise segments of :func:`mini2sim.logs.segment.segment_flight`, the
   first ``transient_s`` seconds dropped, kept if the rest is steady;
3. :func:`mini2sim.perf.leg_measure.estimate_offset` -- body-fixed roll/pitch offset of the
   logged attitude from the hover on several headings;
4. the wind of the flight from the opposite-heading pairs with
   :func:`mini2sim.sysid.drag.fit_drag` (body-axis drag model, offset removed);
5. :func:`measure_leg` -- means and uncertainties of every quantity (:class:`Quantity`), then the
   leg type-A terms inflated by the Birge ratio of the legs about the fitted drag and power
   curves (:func:`birge_factors`);
6. :func:`pair_table` -- the legs of a pair averaged, wind check per pair;
7. :func:`mini2sim.perf.power_fit.fit_power_curve` -- cubic ``P(V)``, ``V_be``, ``V_br``,
   ``P_min`` with a pair bootstrap (wind error included), small-sample and model-form widening;
8. :func:`sanity_flags` -- warnings that are reported, never tuned away.

Uncertainty (GUM: type A from the data, type B from specifications)
-------------------------------------------------------------------
* type A: larger of the ``N_eff`` and batch-means SEM (:mod:`mini2sim.perf.leg_measure`), then
  multiplied by the Birge ratio ``sqrt(chi2_red)`` of the legs when it exceeds 1;
* type B (rectangular, ``u = half-width / sqrt(3)``): current +-3 % of reading, mass +-0.002 kg,
  density +-1 % (altitude/temperature of the day), attitude resolution 0.1 deg
  (``u = 0.1/sqrt(12)``), attitude offset (estimated, or a 0.3 deg prior when not calibrated);
* terms common to every leg (current gain, mass, density, ``k_lin``, attitude offset) are kept
  apart (``Quantity.u_corr``): they move the whole curve, not its minimum, and are left out of the
  bootstrap of ``V_be`` and ``V_br``; ``U95 = 2 u_c``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mini2sim.logs.segment import Segment, SegmentParams, segment_flight
from mini2sim.sysid._common import G, seg_slice
from mini2sim.sysid.battery import _hold_length
from mini2sim.sysid.drag import CruiseLeg, DragResult, extract_legs, fit_drag

from .config import PerfConfig, isa_density
from .leg_measure import (
    C0,
    AttitudeOffset,
    Quantity,
    circ_mean,
    combine,
    corrected,
    estimate_offset,
    held_sem,
    prepare_log,
    quant_u,
    rect_u,
    sem_neff,
    spec_force,
    window,
    window_sem,
)
from .power_fit import POWER_BASIS, Optimum, PowerFit, fit_power_curve, optimum_speeds
from .sweep_synth import (
    SWEEP_SPEEDS,
    SWEEP_TRUTH_OVERRIDES,
    sweep_mode,
    sweep_scenario,
    synthetic_sweep,
)

__all__ = [
    "POWER_BASIS", "SWEEP_SPEEDS", "SWEEP_TRUTH_OVERRIDES", "AttitudeOffset", "FlightMap",
    "LegResult", "MapConfig", "Optimum", "PowerFit", "Quantity", "check_log", "combine",
    "fit_power_curve", "flight_map", "held_sem", "leg_table", "map_table", "model_curves",
    "model_optimum_speeds", "optimum_speeds", "power_profile", "quant_u", "rect_u",
    "repeat_checks", "sem_neff", "speed_coverage", "summary", "sweep_mode", "sweep_scenario",
    "synthetic_sweep",
]  # fmt: skip


# ------------------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class MapConfig:
    """Settings of the flight map (SI units unless the name says otherwise)."""

    #: seconds dropped at the start of every leg and hover (acceleration / yaw transient)
    transient_s: float = 6.0
    #: a leg is kept if what remains is at least this long [s] ...
    min_steady_s: float = 8.0
    #: ... with ground-speed std below this [m/s] ...
    max_speed_std: float = 0.3
    #: ... and a mean climb rate below this in magnitude [m/s]
    max_climb_rate: float = 0.2
    #: take-off mass and the half-width of its rectangular uncertainty [kg]
    mass_kg: float = 0.242
    mass_halfwidth_kg: float = 0.002
    #: battery current accuracy, +- this fraction of reading (rectangular, u = 0.03/sqrt(3))
    current_accuracy_rel: float = 0.03
    #: battery voltage accuracy, +- this fraction of reading (rectangular; 0 = neglected)
    voltage_accuracy_rel: float = 0.0
    #: attitude resolution of the log [deg] (quantisation, u = lsb / sqrt(12))
    tilt_lsb_deg: float = 0.1
    #: standard uncertainty of the attitude offset when no multi-heading hover is flown [deg]
    offset_prior_deg: float = 0.3
    #: density altitude (ISA + delta_t) of the flight [m MSL, K] and density half-width (rel.)
    altitude_m: float = 0.0
    delta_t: float = 0.0
    rho_halfwidth_rel: float = 0.01
    #: batch length of the batch-means SEM [s]
    batch_s: float = 3.0
    #: power SEM used when it cannot be estimated (too few battery updates), fraction of P
    power_sem_floor_rel: float = 0.02
    #: drag model of the wind fit along the body axes (as the identification scripts)
    body_axes: bool = True
    #: bootstrap of the power curve: replicates, scheme ('pairs' | 'wild'), wind error drawn
    n_boot: int = 2000
    boot_method: str = "pairs"
    perturb_wind: bool = True
    seed: int = 0
    #: power curve against the air speed read from the tilt (gust-corrected, see tilt_airspeeds);
    #: off by default: tighter but biased by drag-law errors (docs/performance_map.md)
    airspeed_from_tilt: bool = False
    #: drag areas are not reported below this air speed [m/s] (2 D / rho V^2 diverges)
    cda_min_speed: float = 2.5
    #: sanity-flag thresholds
    cold_pack_c: float = 20.0
    pmin_max_speed: float = 10.0
    cda_variation_limit: float = 0.30
    wind_residual_ms: float = 0.3
    crosswind_ratio: float = 0.2
    power_plausible_w: tuple[float, float] = (10.0, 200.0)
    edge_fraction_limit: float = 0.025
    #: a leg ends where the pitch stick leaves its median by more than this (end-of-leg doublets)
    stick_tol: float = 0.03
    #: flag legs whose first steady second differs from the settled speed by more than this [m/s]
    settle_tol: float = 0.3
    segment: SegmentParams = field(default_factory=SegmentParams)

    @property
    def rho(self) -> float:
        """Air density of the flight [kg/m^3] (ISA at ``altitude_m``, ``delta_t``)."""
        return isa_density(float(self.altitude_m), float(self.delta_t))

    @property
    def perf_config(self) -> PerfConfig:
        return PerfConfig(altitude_m=self.altitude_m, delta_t=self.delta_t)


def _dt(df: pd.DataFrame) -> float:
    """Median sample interval of the log [s]."""
    t = df["t"].to_numpy(float)
    return float(np.median(np.diff(t))) if len(t) > 1 else 0.1


def _block(df: pd.DataFrame, cfg: MapConfig) -> int:
    """Samples per batch of the batch-means SEM."""
    return max(int(round(cfg.batch_s / _dt(df))), 2)


# ------------------------------------------------------------------------------ leg selection
def select_legs(
    df: pd.DataFrame, segments: list[Segment], cfg: MapConfig
) -> tuple[list[Segment], list[dict]]:
    """Steady parts of the cruise legs: the first ``transient_s`` dropped, steadiness tested.

    Non-finite kinematic samples are masked (counted in ``n_masked``), not a reason to drop the
    leg unless too few finite samples remain.  Returns the trimmed segments and one record per
    cruise segment saying why it was kept or rejected.
    """
    kept, log = [], []
    for seg in segments:
        if seg.kind != "cruise":
            continue
        t_end = _stick_hold_end(df, seg, cfg.stick_tol, cfg.transient_s)
        trimmed = dataclasses.replace(seg, t_start=seg.t_start + cfg.transient_s, t_end=t_end)
        sl = seg_slice(df, trimmed)
        w = window(df, trimmed)
        sp = np.hypot(w["vel_n"], w["vel_e"])
        rec = {
            "t_start": seg.t_start,
            "duration_steady": trimmed.t_end - trimmed.t_start,
            "cut_end_s": seg.t_end - t_end,
            "n_masked": int(sl.stop - sl.start - len(sp)),
            "finite_s": len(sp) * _dt(df),
            "speed_std": float(np.std(sp)) if len(sp) > 1 else np.nan,
            "climb_rate": float(np.mean(-w["vel_d"])) if len(sp) else np.nan,
            "settle": _settle(sp, _dt(df)),
        }
        reason = _reject_reason(rec, cfg)
        rec["kept"], rec["reason"] = reason is None, reason or ""
        log.append(rec)
        if reason is None:
            kept.append(trimmed)
    return kept, log


def _stick_hold_end(df: pd.DataFrame, seg: Segment, tol: float, skip_s: float = 0.0) -> float:
    """End of the constant-stick part of a cruise leg [s].

    The plan puts small pitch doublets at the end of some legs with the cruise stick still
    held; the segmenter keeps them inside the cruise (the pitch stick never returns to centre).
    The window ends 0.5 s before the pitch stick first leaves its leg median by more than
    ``tol`` (the aircraft responds within a few tenths of a second); the first ``skip_s`` (the
    stick ramp at the start of the leg) are not searched.
    """
    if "rc_pitch" not in df.columns:
        return seg.t_end
    sl = seg_slice(df, dataclasses.replace(seg, t_start=seg.t_start + skip_s))
    u = df["rc_pitch"].to_numpy(float)[sl]
    t = df["t"].to_numpy(float)[sl]
    off = np.flatnonzero(np.abs(u - np.nanmedian(u)) > tol)
    return float(t[off[0]] - 0.5) if len(off) else seg.t_end


def _settle(sp: np.ndarray, dt: float) -> float:
    """Speed in the first second of the window minus the mean of its second half [m/s].

    Large values mean the acceleration transient was not over when the window started
    (``transient_s`` too short for that leg): tilt and power there are biased high.
    """
    if len(sp) < 4:
        return float("nan")
    n1 = max(int(round(1.0 / dt)), 1)
    return float(np.mean(sp[:n1]) - np.mean(sp[len(sp) // 2 :]))


def _reject_reason(rec: dict, cfg: MapConfig) -> str | None:
    """Why a cruise window is not steady enough for the map (``None`` = kept).

    Tested in order: length of the window after the transient, length of its finite samples,
    ground-speed scatter (speed still changing or gusty), mean climb rate (not level).
    """
    if rec["duration_steady"] < cfg.min_steady_s:
        return f"steady part {rec['duration_steady']:.1f} s < {cfg.min_steady_s} s"
    if rec["finite_s"] < cfg.min_steady_s:
        return f"only {rec['finite_s']:.1f} s of finite samples < {cfg.min_steady_s} s"
    if not rec["speed_std"] < cfg.max_speed_std:
        return f"speed std {rec['speed_std']:.2f} m/s >= {cfg.max_speed_std}"
    if not abs(rec["climb_rate"]) < cfg.max_climb_rate:
        return f"climb rate {rec['climb_rate']:.2f} m/s, |.| >= {cfg.max_climb_rate}"
    return None


def hover_segments(segments: list[Segment], cfg: MapConfig) -> list[Segment]:
    """Hovers with the same transient drop (power point at zero ground speed, attitude offset)."""
    out = []
    for seg in segments:
        if seg.kind == "hover" and seg.duration - cfg.transient_s >= cfg.min_steady_s:
            out.append(dataclasses.replace(seg, t_start=seg.t_start + cfg.transient_s))
    return out


# ------------------------------------------------------------------------------ per-leg means
@dataclass
class LegResult:
    """Steady-state measurement of one leg (or hover); see the module docstring."""

    kind: str  # 'cruise' | 'hover'
    pair: int
    mode: str
    amplitude: float
    t_start: float
    t_end: float
    n: int
    airspeed: Quantity  # |v_ground - wind| [m/s]
    u_fwd: float  # forward air speed in the heading frame [m/s]
    v_cross: float  # lateral (crosswind) air speed in the heading frame [m/s]
    v_ground: float  # ground speed [m/s]
    pitch_deg: Quantity
    roll_deg: Quantity
    tilt_deg: Quantity  # equivalent tilt atan(|a_h - dv/dt| / g) [deg]
    drag: Quantity  # [N]
    cda_total: Quantity  # [m^2] (NaN below cfg.cda_min_speed)
    cda_parasitic: Quantity  # [m^2] (NaN below cfg.cda_min_speed)
    power: Quantity | None  # [W]
    temp_c: float
    cos_pitch: float = 1.0
    cos_roll: float = 1.0
    d_hat: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(2))
    notes: list[str] = field(default_factory=list)
    p_resid: float = float("nan")  # power minus the fitted curve at this air speed [W]
    v_tilt: float = float("nan")  # air speed read from the tilt through the fitted drag law [m/s]


@dataclass(frozen=True)
class _Ctx:
    """What every leg measurement shares: wind, its std, ``k_lin``, attitude offset, settings."""

    wind: np.ndarray
    wind_std: np.ndarray
    k_lin: tuple[float, float]
    offset: AttitudeOffset
    cfg: MapConfig
    block: int


def _wind_u_along(direction: np.ndarray, wind_std: np.ndarray) -> float:
    """Standard uncertainty of the wind component along the unit vector ``direction``."""
    return float(np.sqrt(np.sum((direction * wind_std) ** 2)))


def _offset_u_along(off: AttitudeOffset, beta: float) -> float:
    """Offset uncertainty [rad] of the tilt along a flow at angle ``beta`` from the nose."""
    return float(np.hypot(off.u_pitch * np.cos(beta), off.u_roll * np.sin(beta)))


def _attitude(w: dict, a: np.ndarray, ctx: _Ctx, beta: float) -> list[Quantity]:
    """Mean pitch, roll, equivalent tilt [deg] with SEM, resolution and offset terms.

    The equivalent tilt ``atan(|a_h - dv/dt| / g)`` removes the mean ground acceleration of the
    window (as the drag does), so a leg still slowly accelerating does not read as extra drag.
    """
    u_q = quant_u(ctx.cfg.tilt_lsb_deg)
    off = ctx.offset
    tilt = np.degrees(np.arctan(np.hypot(a[:, 0], a[:, 1]) / G))
    series = (np.degrees(w["pitch"]), np.degrees(w["roll"]), tilt)
    u_off = (off.u_pitch, off.u_roll, _offset_u_along(off, beta))
    return [
        Quantity(float(np.mean(x)), window_sem(x, ctx.block), u_q, float(np.degrees(uo)))
        for x, uo in zip(series, u_off, strict=True)
    ]


def _drag(dser: np.ndarray, tilt: Quantity, ctx: _Ctx, beta: float) -> Quantity:
    """Mean drag with SEM; resolution (leg-to-leg) and mass and offset (common) terms.

    ``dD/dtilt = m g sec^2(tilt)``: an angle error ``e`` reads as a drag error ``m g sec^2 e``.
    """
    cfg = ctx.cfg
    m = cfg.mass_kg
    sens = m * G / np.cos(np.radians(tilt.value)) ** 2
    d = float(np.mean(dser))
    u_corr = combine(abs(d) * rect_u(cfg.mass_halfwidth_kg) / m,
                     sens * _offset_u_along(ctx.offset, beta))  # fmt: skip
    return Quantity(d, window_sem(dser, ctx.block), sens * np.radians(tilt.u_b), u_corr)


def _power(df: pd.DataFrame, seg: Segment, ctx: _Ctx) -> tuple[Quantity | None, list[str]]:
    """Mean electrical power ``V I`` (finite samples) with SEM, gain terms and notes.

    Battery fields are held between updates: the ``N_eff`` part of the SEM is computed on one
    sample per hold period.  When the SEM cannot be estimated (too few updates) a floor of
    ``power_sem_floor_rel * P`` is used and noted.
    """
    if not has_current(df):
        return None, []
    sl = seg_slice(df, seg)
    v = df["batt_voltage"].to_numpy(dtype=float)[sl]
    i = df["batt_current"].to_numpy(dtype=float)[sl]
    p = (v * i)[np.isfinite(v * i)]
    if len(p) < 5:
        return None, ["no_power_samples"]
    hold = max(_hold_length(v[np.isfinite(v)]), _hold_length(i[np.isfinite(i)]), 1)
    pm, cfg = float(np.mean(p)), ctx.cfg
    u_a, notes = window_sem(p, ctx.block, hold), []
    if not np.isfinite(u_a) or u_a <= 0:
        u_a, notes = cfg.power_sem_floor_rel * abs(pm), ["power_sem_floor"]
    lo, hi = cfg.power_plausible_w
    if not lo <= pm <= hi:
        notes.append("power_implausible")
    u_corr = abs(pm) * combine(rect_u(cfg.current_accuracy_rel), rect_u(cfg.voltage_accuracy_rel))
    return Quantity(pm, u_a, 0.0, u_corr), notes


def has_current(df: pd.DataFrame, min_fraction: float = 0.5) -> bool:
    """True if battery voltage and current are both present on most samples."""
    cols = ("batt_voltage", "batt_current")
    if not all(c in df.columns for c in cols):
        return False
    ok = np.isfinite(df["batt_voltage"].to_numpy(float)) & np.isfinite(
        df["batt_current"].to_numpy(float)
    )
    return bool(ok.mean() >= min_fraction)


def _cda(
    drag: Quantity, v: Quantity, cfg: MapConfig, k: float = 0.0, u_k: float = 0.0,
    c: float = 1.0, kfac: float = 1.0,
) -> Quantity:  # fmt: skip
    """``CdA = 2 (D - k kfac V) / (rho V^2 c)`` with first-order propagation per category.

    ``k = 0`` gives the total effective drag area ``2 D / (rho V^2)``.  With the body-axis drag
    model of the identification (``c = cos(pitch)``, ``kfac = 1/sqrt(cos(pitch) cos(roll))``) the
    parasitic value is directly comparable with the vehicle parameter ``CdA_x``.  The density
    (+-1 % half-width) is a common term.  Below ``cda_min_speed`` the value is NaN: the dynamic
    pressure is too small for the ratio to mean anything.
    """
    if not v.value >= cfg.cda_min_speed:
        return Quantity(float("nan"), float("nan"), float("nan"), float("nan"))
    rho, vv = cfg.rho, v.value
    val = 2.0 * (drag.value - k * kfac * vv) / (rho * vv**2 * c)
    dd = 2.0 / (rho * vv**2 * c)  # d CdA / d D
    dv = dd * (-k * kfac) - 2.0 * val / vv  # d CdA / d V
    dk = dd * (-kfac * vv)
    return Quantity(
        float(val),
        combine(dd * drag.u_a, dv * v.u_a),
        combine(dd * drag.u_b, dv * v.u_b),
        combine(dd * drag.u_corr, dk * u_k, abs(val) * rect_u(cfg.rho_halfwidth_rel)),
    )


def measure_leg(df: pd.DataFrame, seg: Segment, ctx: _Ctx, pair: int = -1) -> LegResult:
    """Mean air speed, attitude, drag, drag areas, power and temperature of one steady window.

    ``df`` is the log with the attitude offset already removed (``leg_measure.corrected``); only
    finite kinematic samples are used.
    """
    w, cfg = window(df, seg), ctx.cfg
    va = np.stack([w["vel_n"], w["vel_e"]], -1) - ctx.wind
    va_mean = va.mean(axis=0)
    d_hat = va_mean / max(np.hypot(*va_mean), 1e-9)
    psi = circ_mean(w["yaw"])
    u_fwd = float(np.cos(psi) * va_mean[0] + np.sin(psi) * va_mean[1])
    v_cross = float(-np.sin(psi) * va_mean[0] + np.cos(psi) * va_mean[1])
    beta = float(np.arctan2(v_cross, u_fwd))
    airspeed = Quantity(float(np.hypot(*va_mean)),
                        window_sem(np.hypot(va[:, 0], va[:, 1]), ctx.block),
                        _wind_u_along(d_hat, ctx.wind_std))  # fmt: skip
    a = spec_force(w)
    pitch, roll, tilt = _attitude(w, a, ctx, beta)
    drag = _drag(cfg.mass_kg * (a @ d_hat), tilt, ctx, beta)
    cp, cr = float(np.mean(np.cos(w["pitch"]))), float(np.mean(np.cos(w["roll"])))
    kfac, c = (1.0 / np.sqrt(cp * cr), cp) if cfg.body_axes else (1.0, 1.0)
    power, notes = _power(df, seg, ctx)
    return LegResult(
        kind=seg.kind, pair=pair, mode=str(seg.metadata.get("mode", "")),
        amplitude=float(seg.metadata.get("amplitude", np.nan)), t_start=seg.t_start,
        t_end=seg.t_end, n=len(w["t"]), airspeed=airspeed, u_fwd=u_fwd, v_cross=v_cross,
        v_ground=float(np.hypot(np.mean(w["vel_n"]), np.mean(w["vel_e"]))), pitch_deg=pitch,
        roll_deg=roll, tilt_deg=tilt, drag=drag, cda_total=_cda(drag, airspeed, cfg),
        cda_parasitic=_cda(drag, airspeed, cfg, ctx.k_lin[0], ctx.k_lin[1], c, kfac),
        power=power, temp_c=_temp_c(df, seg), cos_pitch=cp, cos_roll=cr, d_hat=d_hat,
        notes=notes,
    )  # fmt: skip


def _temp_c(df: pd.DataFrame, seg: Segment) -> float:
    """Mean pack temperature of the window [degC] (the log stores kelvin)."""
    if "batt_temp" not in df.columns:
        return float("nan")
    x = df["batt_temp"].to_numpy(float)[seg_slice(df, seg)]
    return float(np.nanmean(x)) - C0 if np.isfinite(x).any() else float("nan")


# ------------------------------------------------------------------------------ wind
def fit_wind(
    df: pd.DataFrame, steady: list[Segment], cfg: MapConfig, offset: AttitudeOffset | None = None,
    log_index: int = 0,
) -> tuple[list[CruiseLeg], DragResult | None]:  # fmt: skip
    """Wind of the flight (and ``CdA_x``, ``k_lin``) from the steady legs with :func:`fit_drag`.

    Opposite headings make the wind observable: the aircraft holds *ground* speed, so a leg into
    the wind and its reverse fly at air speeds ``V - w`` and ``V + w``; the part of the tilt that
    changes sign with the heading is the wind, the part that does not is drag.  The attitude
    offset is removed first (``bias_rad``): it turns with the heading as drag does and would
    otherwise be read as drag.
    """
    off = offset or AttitudeOffset()
    legs = extract_legs(df, steady, log_index=log_index, steady_fraction=1.0,
                        bias_rad=(off.roll, off.pitch), body_axes=cfg.body_axes)  # fmt: skip
    if len(legs) < 2:
        return legs, None
    return legs, fit_drag(legs, cfg.mass_kg, rho=cfg.rho)


def _wind_of(drag: DragResult | None, group: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Wind vector (north, east, the direction the air moves *towards*) and its std [m/s].

    Zero with zero uncertainty when there is no wind fit (air speed = ground speed).
    """
    if drag is None or group not in drag.wind:
        return np.zeros(2), np.zeros(2)
    wn, we = drag.wind[group]
    return np.array([wn.value, we.value]), np.array([wn.std, we.std])


def wind_cov(drag: DragResult | None, group: int = 0) -> np.ndarray | None:
    """2x2 covariance of the flight's wind estimate (from the drag fit), or ``None``."""
    if drag is None or f"wind_n[{group}]" not in drag.param_names:
        return None
    i = drag.param_names.index(f"wind_n[{group}]")
    return np.array(drag.cov[i : i + 2, i : i + 2])


def _pair_of(seg: Segment, legs: list[CruiseLeg]) -> int:
    """Pair id of the :class:`CruiseLeg` extracted from ``seg`` (matched by time)."""
    hit = _leg_of(seg.t_start, seg.t_end, legs)
    return -1 if hit is None else hit[1].pair


def _leg_of(t0: float, t1: float, legs: list[CruiseLeg]) -> tuple[int, CruiseLeg] | None:
    """Index and :class:`CruiseLeg` whose start lies in ``[t0, t1]`` (or ``None``)."""
    for k, leg in enumerate(legs):
        if t0 - 0.15 <= leg.t_start <= t1:
            return k, leg
    return None


# ------------------------------------------------------------------------------ Birge ratios
def drag_residuals(legs: list[LegResult], drag: DragResult | None) -> np.ndarray:
    """Drag the fitted drag/wind model misses on each leg, along its flow [N] (NaN = none).

    :func:`fit_drag` returns normalised residuals ``(model - y)/sigma`` per leg (NED); times
    ``-m sigma`` and projected on the leg's flow direction they are measured minus model drag.
    """
    out = np.full(len(legs), np.nan)
    if drag is None or len(drag.residuals) != len(drag.legs):
        return out
    for i, lg in enumerate(legs):
        hit = _leg_of(lg.t_start, lg.t_end, drag.legs) if lg.kind == "cruise" else None
        if hit is not None:
            k, cl = hit
            out[i] = -drag.mass * cl.sigma * float(drag.residuals[k] @ lg.d_hat)
    return out


def tilt_airspeeds(legs: list[LegResult], drag: DragResult | None) -> list[LegResult]:
    """Air speed of each cruise leg read from its tilt through the fitted drag law.

    ``V_meas = |v_ground - w|`` uses the mean wind of the flight; a gust with a wavelength of
    hundreds of metres (Dryden ``L_u`` ~200 m at 30 m height) changes the wind of one leg by
    several tenths of a m/s, which ``V_meas`` misses (simulated: 0.44 m/s rms over 48 legs).
    The aircraft's own tilt follows the air it actually flies in: with the drag law fitted on
    all legs, the drag residual ``r`` of a leg over ``dD/dV`` is its air-speed error, so
    ``V_tilt = V_meas + r / (dD/dV)`` (simulated: 0.16 m/s rms).  Used for the power curve only;
    the drag map itself stays on ``V_meas`` (it would be circular).
    """
    if drag is None:
        return legs
    r = drag_residuals(legs, drag)
    out = []
    for lg, ri in zip(legs, r, strict=True):
        v = lg.airspeed.value
        slope = drag.rho * drag.cda_x.value * v * lg.cos_pitch + drag.k_lin.value / np.sqrt(
            lg.cos_pitch * lg.cos_roll
        )
        vt = v + ri / slope if np.isfinite(ri) and slope > 1e-3 else float("nan")
        out.append(dataclasses.replace(lg, v_tilt=float(vt)))
    return out


def birge_factors(
    legs: list[LegResult], drag: DragResult | None, fit: PowerFit | None
) -> dict[str, float]:
    """Birge ratios ``sqrt(chi2_red)`` of the leg scatter about the fitted drag and power curves.

    A ratio above 1 says the legs scatter more than their type-A uncertainties allow (gusts,
    slow drifts, a model that misses something); their ``u_a`` is then multiplied by it.  Below
    1 nothing is changed (the uncertainties are not deflated).
    """
    r = drag_residuals(legs, drag)
    u = np.array([lg.drag.u_indep for lg in legs])
    ok = np.isfinite(r) & (u > 0)
    n_par = 2 + 2 * (len(drag.wind) if drag is not None else 0)
    dof = int(ok.sum()) - n_par
    chi_d = float(np.sum((r[ok] / u[ok]) ** 2) / dof) if dof > 0 else float("nan")
    chi_p = fit.chi2_red if fit is not None else float("nan")
    return {"drag_chi2_red": chi_d, "power_chi2_red": chi_p,
            "drag": _ratio(chi_d), "power": _ratio(chi_p)}  # fmt: skip


def _ratio(chi2: float) -> float:
    """``sqrt(max(chi2, 1))`` (1 when undefined)."""
    return float(np.sqrt(max(chi2, 1.0))) if np.isfinite(chi2) else 1.0


def _inflate(legs: list[LegResult], f: dict[str, float]) -> list[LegResult]:
    """Legs with type-A terms of drag-derived quantities and power multiplied by the ratios."""
    out = []
    for lg in legs:
        fd = f["drag"] if lg.kind == "cruise" else 1.0
        out.append(dataclasses.replace(
            lg, tilt_deg=lg.tilt_deg.inflate_a(fd), drag=lg.drag.inflate_a(fd),
            cda_total=lg.cda_total.inflate_a(fd), cda_parasitic=lg.cda_parasitic.inflate_a(fd),
            power=None if lg.power is None else lg.power.inflate_a(f["power"]),
        ))  # fmt: skip
    return out


# ------------------------------------------------------------------------------ pairs
_QUANTS = ("airspeed", "tilt_deg", "drag", "cda_total", "cda_parasitic", "power")


def average_legs(qs: list[Quantity | None]) -> Quantity | None:
    """Mean of legs: independent parts add in quadrature (``/n``), the common part does not."""
    qs = [q for q in qs if q is not None]
    if not qs:
        return None
    n = len(qs)
    return Quantity(
        float(np.mean([q.value for q in qs])),
        float(np.sqrt(np.sum([q.u_a**2 for q in qs])) / n),
        float(np.sqrt(np.sum([q.u_b**2 for q in qs])) / n),
        float(np.mean([q.u_corr for q in qs])),
    )


def average_pair(a: Quantity | None, b: Quantity | None) -> Quantity | None:
    """Mean of two legs (see :func:`average_legs`)."""
    return average_legs([a, b])


def half_difference(a: Quantity, b: Quantity) -> Quantity:
    """``(a - b)/2`` of two legs; the correlated part cancels."""
    return Quantity(
        0.5 * (a.value - b.value), 0.5 * np.hypot(a.u_a, b.u_a), 0.5 * np.hypot(a.u_b, b.u_b)
    )


def pair_table(legs: list[LegResult], residuals: np.ndarray | None = None) -> list[dict]:
    """One row per opposite-heading pair, one for all hovers, unpaired legs on their own row.

    ``wind_err`` is the wind error along the pair implied by the drag-model residuals of its two
    legs (:func:`_wind_error`); a pair whose wind differs from the flight's shows up there.
    """
    res = np.full(len(legs), np.nan) if residuals is None else np.asarray(residuals)
    groups: dict[tuple[str, int], list[int]] = {}
    for i, leg in enumerate(legs):
        pid = leg.pair if leg.pair >= 0 and leg.kind == "cruise" else -1000 - i
        groups.setdefault((leg.kind, -1 if leg.kind == "hover" else pid), []).append(i)
    rows = [_pair_row(kind, pid, [legs[i] for i in idx], res[idx])
            for (kind, pid), idx in groups.items()]  # fmt: skip
    rows.sort(key=lambda r: (r["kind"] != "hover", r["airspeed"].value))
    return rows


def _pair_row(kind: str, pid: int, grp: list[LegResult], res: np.ndarray) -> dict:
    """Averaged quantities of one pair (or the hovers) and its wind check."""
    row = {"kind": kind, "pair": pid if pid >= 0 else -1, "n_legs": len(grp), "mode": grp[0].mode,
           "t_start": min(g.t_start for g in grp)}  # fmt: skip
    for name in _QUANTS:
        row[name] = average_legs([getattr(g, name) for g in grp])
    temps = [g.temp_c for g in grp if np.isfinite(g.temp_c)]
    row["temp_c"] = float(np.mean(temps)) if temps else float("nan")
    row["v_cross"] = float(np.mean([abs(g.v_cross) for g in grp]))
    row["v_ground"] = float(np.mean([g.v_ground for g in grp]))
    row["notes"] = sorted({n for g in grp for n in g.notes})
    row["p_resid"] = float(np.mean([g.p_resid for g in grp]))
    ok = kind == "cruise" and len(grp) == 2 and bool(np.all(np.isfinite(res)))
    row["wind_err"] = _wind_error(grp, res) if ok else None
    return row


def _wind_error(grp: list[LegResult], res: np.ndarray) -> Quantity:
    """Wind error along a pair [m/s] from the half-difference of its drag residuals.

    A wind error ``dw`` along the track makes one leg fly ``dw`` faster through the air and the
    other ``dw`` slower: their drag residuals are ``+-dD/dV dw``.  ``dD/dV ~ 2 D / V`` (drag
    mostly quadratic), from the mean of the pair.
    """
    a, b = grp
    v = 0.5 * (a.airspeed.value + b.airspeed.value)
    slope = max(2.0 * abs(0.5 * (a.drag.value + b.drag.value)) / max(v, 0.5), 1e-3)
    h = 0.5 * (res[0] - res[1])
    u = 0.5 * np.hypot(a.drag.u_indep, b.drag.u_indep)
    return Quantity(float(h / slope), float(u / slope))


# ------------------------------------------------------------------------------ model
def model_curves(params, cfg: MapConfig, speeds) -> pd.DataFrame:
    """Trim-model ``P(V)``, tilt and the same effective drag areas as measured.

    The model drag area is computed through the *measurement* definition,
    ``CdA_total = 2 m g tan(tilt_model) / (rho V^2)``, so model and flight are compared like with
    like; the parasitic line is the model's ``CdA_x``.
    """
    from .trim import TrimModel

    model = TrimModel(params, cfg.perf_config, mass=cfg.mass_kg)
    rows = []
    for v in np.asarray(speeds, dtype=float):
        r = model.solve(float(v))
        vv = max(float(v), 1e-6)
        rows.append({
            "airspeed": float(v),
            "power": r.p_electrical,
            "tilt_deg": r.tilt_deg,
            "cda_total": 2.0 * cfg.mass_kg * G * np.tan(r.tilt) / (cfg.rho * vv**2),
            "cda_parasitic": float(params.aero.cda[0]),
        })  # fmt: skip
    return pd.DataFrame(rows)


def model_optimum_speeds(params, cfg: MapConfig, v_max: float = 16.0) -> tuple[float, float]:
    """``V_be``, ``V_br`` of the trim model (bounded scalar minimisation)."""
    from scipy.optimize import minimize_scalar

    from .trim import TrimModel

    model = TrimModel(params, cfg.perf_config, mass=cfg.mass_kg)

    def p(v: float) -> float:
        return model.solve(v).p_electrical

    vbe = minimize_scalar(p, bounds=(0.5, v_max), method="bounded", options={"xatol": 1e-4}).x
    vbr = minimize_scalar(
        lambda v: p(v) / v, bounds=(1.0, v_max), method="bounded", options={"xatol": 1e-4}
    ).x
    return float(vbe), float(vbr)


# ------------------------------------------------------------------------------ data checks
KEY_COLUMNS = (
    "vel_n", "vel_e", "vel_d", "pos_d", "roll", "pitch", "yaw", "rc_pitch", "rc_yaw",
    "batt_voltage", "batt_current", "batt_soc", "batt_temp", "flight_mode",
)  # fmt: skip


def check_log(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-flight-analysis data check: valid fraction and hold period of the key columns.

    ``valid`` is the fraction of finite (or non-empty) samples; ``hold`` the typical number of
    10 Hz samples a value is repeated (sample-and-hold, battery fields); ``ok`` is ``valid >=
    0.9``.  Missing battery current means the power part of the map cannot be computed.
    """
    rows = []
    for c in KEY_COLUMNS:
        if c not in df.columns:
            rows.append({"column": c, "present": False, "valid": 0.0, "hold": 0, "ok": False})
            continue
        x = df[c]
        if not pd.api.types.is_numeric_dtype(x):
            valid, hold = float(x.astype(str).str.len().gt(0).mean()), 1
        else:
            arr = x.to_numpy(dtype=float)
            fin = np.isfinite(arr)
            valid = float(fin.mean()) if len(arr) else 0.0
            hold = _hold_length(arr[fin]) if fin.sum() > 2 else 0
        rows.append({"column": c, "present": True, "valid": valid, "hold": hold,
                     "ok": valid >= 0.9})  # fmt: skip
    return pd.DataFrame(rows)


def power_profile(df: pd.DataFrame, segments: list[Segment]) -> tuple[pd.DataFrame, dict]:
    """Electrical power over the flight labelled by segment kind, and energy per kind [Wh].

    Samples outside every detected segment are labelled ``transition`` (turns, accelerations,
    stick moves the segmenter does not classify); non-finite samples add no energy.
    """
    t = df["t"].to_numpy(float)
    p = df["batt_voltage"].to_numpy(float) * df["batt_current"].to_numpy(float)
    kind = np.full(len(t), "transition", dtype=object)
    for s in segments:
        kind[(t >= s.t_start) & (t < s.t_end)] = s.kind
    dt = np.gradient(t) if len(t) > 1 else np.zeros_like(t)
    e = np.where(np.isfinite(p), p, 0.0) * dt / 3600.0
    energy = {k: float(e[kind == k].sum()) for k in np.unique(kind)}
    energy["total"] = float(e.sum())
    return pd.DataFrame({"t": t, "power": p, "kind": kind}), energy


def speed_coverage(fm: FlightMap, planned, tol: float = 1.0) -> pd.DataFrame:
    """Usable legs and complete pairs per planned ground speed (on-site check of a flight).

    A planned speed is covered when at least one opposite-heading pair of kept legs flew within
    ``tol`` of it: without a pair the wind at that speed is not separated from the drag.
    """
    rows = []
    for s in sorted(set(float(x) for x in planned)):
        legs = [lg for lg in fm.legs if lg.kind == "cruise" and abs(lg.v_ground - s) < tol]
        pairs = [p for p in fm.pairs if p["kind"] == "cruise" and p["n_legs"] == 2
                 and abs(p["v_ground"] - s) < tol]  # fmt: skip
        rows.append({"speed": s, "legs": len(legs), "pairs": len(pairs), "ok": len(pairs) >= 1})
    return pd.DataFrame(rows)


def repeat_checks(pairs: list[dict], tol: float = 1.0) -> list[dict]:
    """Drift check: first and last pair flown at the same ground speed, power difference vs U95.

    Interleaving puts the 6 m/s pair at the start and at the end of the sweep; the same speed
    should need the same power.  A difference beyond its U95 (leg-to-leg terms of both pairs;
    the current gain is common and cancels) means a drift (battery, wind, temperature) that the
    fit would mistake for a speed effect.  When the legs carry their residual about the fitted
    curve (``p_resid``) the residuals are compared: the same ground speed is not the same air
    speed if the heading or the wind changed in between.
    """
    cr = sorted([p for p in pairs if p["kind"] == "cruise" and p["n_legs"] == 2
                 and p["power"] is not None], key=lambda p: p["t_start"])  # fmt: skip
    out, used = [], set()
    for i, a in enumerate(cr):
        later = [j for j in range(i + 1, len(cr)) if abs(cr[j]["v_ground"] - a["v_ground"]) < tol]
        if not later or i in used:
            continue
        b = cr[later[-1]]
        used.update(later)
        key = (
            "p_resid"
            if np.isfinite([a.get("p_resid", np.nan), b.get("p_resid", np.nan)]).all()
            else None
        )
        dp = b[key] - a[key] if key else b["power"].value - a["power"].value
        u95 = 2.0 * np.hypot(a["power"].u_indep, b["power"].u_indep)
        out.append({"speed": round(a["v_ground"], 1), "t_first": a["t_start"],
                    "t_last": b["t_start"], "dP": float(dp), "U95": float(u95),
                    "ok": bool(abs(dp) <= u95)})  # fmt: skip
    return out


# ------------------------------------------------------------------------------ flags
def sanity_flags(fm: FlightMap) -> list[str]:
    """Physical-plausibility and data warnings (reported with the map, never used to change it)."""
    cfg, flags = fm.config, []
    if not fm.has_power:
        flags.append("no_battery_current: power map not computed, tilt/drag only")
    flags += _prep_flags(fm.prep_info) + _offset_flags(fm.offset, cfg)
    flags += _power_flags(fm.fit, cfg) if fm.has_power else []
    flags += _cda_flags(fm.pairs, cfg) + _leg_flags(fm.legs, cfg)
    if fm.drag is None:
        flags.append("no_wind_fit: fewer than two steady legs, air speed = ground speed")
    else:
        flags += [f"wind_fit: {w}" for w in fm.drag.warnings]
    slow = [r for r in fm.selection if r["kept"] and abs(r["settle"]) > cfg.settle_tol]
    if slow:
        flags.append(
            f"unsettled_legs: {len(slow)} leg(s) still accelerating after {cfg.transient_s:.0f} s "
            f"(up to {max(abs(r['settle']) for r in slow):.2f} m/s below the settled speed): "
            "increase transient_s or fly longer legs"
        )
    unpaired = [p for p in fm.pairs if p["kind"] == "cruise" and p["n_legs"] < 2]
    if unpaired:
        flags.append(f"unpaired_legs: {len(unpaired)} leg(s) without an opposite-heading partner")
    for r in repeat_checks(fm.pairs):
        if not r["ok"]:
            flags.append(f"repeat_drift: {r['speed']:.0f} m/s pairs differ by {r['dP']:+.2f} W "
                         f"(U95 {r['U95']:.2f} W) between t={r['t_first']:.0f} and "
                         f"t={r['t_last']:.0f} s")  # fmt: skip
    return flags


def _prep_flags(info: dict) -> list[str]:
    """Flags from the log cleaning (current sign, temperature unit)."""
    out = []
    if info.get("current_sign_flipped"):
        out.append("current_sign_flipped: median battery current < 0, magnitude used")
    if info.get("temp_celsius"):
        out.append("temp_celsius_assumed: pack temperature median < 100, read as degC")
    return out


def _offset_flags(off: AttitudeOffset, cfg: MapConfig) -> list[str]:
    """Flag a missing attitude-offset calibration (zero offset with the prior uncertainty).

    The scatter of the hovers about the offset model is not flagged: in wind an anisotropic
    airframe adds a pattern at twice the heading frequency that the model leaves in the
    residuals (it does not bias the offset); it only inflates the offset uncertainty.
    """
    if off.calibrated:
        return []
    return [f"attitude_offset_uncalibrated: no hovers on headings >= 90 deg apart "
            f"(found {off.n_hovers}, spread {off.heading_spread_deg:.0f} deg); offset 0 +- "
            f"{cfg.offset_prior_deg:.1f} deg, CdA below ~6 m/s is offset-limited"]  # fmt: skip


def _power_flags(fit: PowerFit | None, cfg: MapConfig) -> list[str]:
    """Power-curve flags: optima on the range edges, open intervals, no minimum."""
    if fit is None:
        return ["power_fit: not enough legs with power for the curve fit"]
    out = []
    if fit.be.edge:
        lo, hi = fit.v_range
        out.append(f"v_be_at_edge: P(V) lowest at the {fit.be.edge} edge of the flown range "
                   f"({lo:.1f}-{hi:.1f} m/s); no V_be reported")  # fmt: skip
    elif fit.v_be > cfg.pmin_max_speed:
        out.append(f"no_power_minimum: P(V) minimum at {fit.v_be:.1f} m/s, above "
                   f"{cfg.pmin_max_speed:.0f} m/s (implausible for a multirotor)")  # fmt: skip
    if fit.br.edge == "upper":
        out.append("v_br_at_upper_edge: P/V still falling at the fastest flown air speed; "
                   "no V_br reported")  # fmt: skip
    elif fit.br.edge:
        out.append(f"v_br_at_edge: P/V lowest at the {fit.br.edge} edge; no V_br reported")
    for name, o in (("v_be", fit.be), ("v_br", fit.br)):
        if not o.edge and o.edge_fraction > cfg.edge_fraction_limit:
            out.append(f"{name}_interval_open: {100 * o.edge_fraction:.0f} % of the bootstrap "
                       "optima on a range edge, interval open on that side")  # fmt: skip
    return out


def _cda_flags(pairs: list[dict], cfg: MapConfig) -> list[str]:
    """Drag-area flags: parasitic CdA varies with speed; pair wind differs from the flight's."""
    out = []
    cr = [p for p in pairs if p["kind"] == "cruise"]
    cpar = np.array([p["cda_parasitic"].value for p in cr])
    cpar = cpar[np.isfinite(cpar)]
    if len(cpar) >= 2 and np.mean(cpar) > 0:
        spread = (cpar.max() - cpar.min()) / np.mean(cpar)
        if spread > cfg.cda_variation_limit:
            out.append(
                f"cda_parasitic_varies: {100 * spread:.0f} % across speeds "
                f"(> {100 * cfg.cda_variation_limit:.0f} %): drag law or k_lin inconsistent"
            )
    for p in cr:
        if _wind_flag(p, cfg):
            we = p["wind_err"]
            out.append(f"wind_residual: pair {p['pair']} at {p['airspeed'].value:.1f} m/s, drag "
                       f"residuals imply a wind {we.value:+.2f} +- {we.u95:.2f} m/s off the "
                       "flight's (gust or changing wind)")  # fmt: skip
    return out


def _wind_flag(p: dict, cfg: MapConfig) -> bool:
    """True if a pair's implied wind error is both large and significant."""
    we = p.get("wind_err")
    return we is not None and abs(we.value) > max(cfg.wind_residual_ms, we.u95)


def _crosswind(kind: str, v_cross: float, v: float, cfg: MapConfig) -> bool:
    """Cruise leg flown with sideslip: ``|v_cross| / V > crosswind_ratio``.

    Only above ``cda_min_speed``: at a lower air speed any wind is a large fraction of it and
    the drag there is not used for the drag areas.
    """
    return kind == "cruise" and v >= cfg.cda_min_speed and abs(v_cross) > cfg.crosswind_ratio * v


def _sideslip(lg: LegResult, cfg: MapConfig) -> bool:
    """Leg or hover with ``|v_cross| / V > crosswind_ratio`` above ``cda_min_speed``."""
    v = lg.airspeed.value
    return v >= cfg.cda_min_speed and abs(lg.v_cross) > cfg.crosswind_ratio * v


def _leg_flags(legs: list[LegResult], cfg: MapConfig) -> list[str]:
    """Per-leg flags: cold pack, crosswind, implausible power, SEM floor used."""
    out = []
    cold = [lg for lg in legs if np.isfinite(lg.temp_c) and lg.temp_c < cfg.cold_pack_c]
    if cold:
        t_min = min(lg.temp_c for lg in cold)
        out.append(f"cold_pack: {len(cold)} leg(s) below {cfg.cold_pack_c:.0f} C "
                   f"(min {t_min:.1f} C): higher internal resistance")  # fmt: skip
    cross = [lg for lg in legs if _crosswind(lg.kind, lg.v_cross, lg.airspeed.value, cfg)]
    if cross:
        worst = max(abs(lg.v_cross) / lg.airspeed.value for lg in cross)
        out.append(f"crosswind: {len(cross)} leg(s) with |v_cross|/V > {cfg.crosswind_ratio} "
                   f"(max {worst:.2f}): sideslip, drag along the flow, not the nose")  # fmt: skip
    lo, hi = cfg.power_plausible_w
    texts = {"power_implausible": f"mean power outside {lo:g}-{hi:g} W",
             "power_sem_floor": "power SEM not estimable, floor used"}  # fmt: skip
    for note, text in texts.items():
        n = sum(note in lg.notes for lg in legs)
        if n:
            out.append(f"{note}: {n} leg(s), {text}")
    return out


# ------------------------------------------------------------------------------ main entry
@dataclass
class FlightMap:
    """Everything :func:`flight_map` computes for one flight."""

    config: MapConfig
    legs: list[LegResult]
    pairs: list[dict]
    fit: PowerFit | None
    drag: DragResult | None
    flags: list[str]
    selection: list[dict]
    segments: list[Segment]
    has_power: bool
    data_check: pd.DataFrame
    offset: AttitudeOffset = field(default_factory=AttitudeOffset)
    prep_info: dict = field(default_factory=dict)
    birge: dict = field(default_factory=dict)


def measure_all(
    df: pd.DataFrame, steady: list[Segment], hovers: list[Segment], legs, drag, cfg: MapConfig,
    offset: AttitudeOffset | None = None,
) -> list[LegResult]:  # fmt: skip
    """:func:`measure_leg` for every steady leg and hover (fitted wind, ``k_lin``, offset)."""
    off = offset or AttitudeOffset()
    wind, wind_std = _wind_of(drag)
    k = (drag.k_lin.value, drag.k_lin.std) if drag is not None else (0.0, 0.0)
    ctx = _Ctx(wind, wind_std, k, off, cfg, _block(df, cfg))
    dfc = corrected(df, off)
    out = [measure_leg(dfc, s, ctx, pair=_pair_of(s, legs)) for s in steady]
    return out + [measure_leg(dfc, s, ctx) for s in hovers]


def flight_map(
    df: pd.DataFrame, cfg: MapConfig | None = None, segments: list[Segment] | None = None
) -> FlightMap:
    """Flight-measured performance and trim map of one flight (see the module docstring)."""
    cfg = cfg or MapConfig()
    df, info = prepare_log(df)
    segs = segments if segments is not None else segment_flight(df, cfg.segment)
    steady, selection = select_legs(df, segs, cfg)
    hovers = hover_segments(segs, cfg)
    off = estimate_offset(df, hovers, _block(df, cfg), np.radians(cfg.offset_prior_deg))
    cruise_legs, drag = fit_wind(df, steady, cfg, off)
    legs = measure_all(df, steady, hovers, cruise_legs, drag, cfg, off)
    legs = tilt_airspeeds(legs, drag)
    power_ok = has_current(df)
    fit = _fit_from_legs(legs, cfg, drag) if power_ok else None
    birge = birge_factors(legs, drag, fit)
    legs = _with_resid(_inflate(legs, birge), fit, cfg)
    pairs = pair_table(legs, drag_residuals(legs, drag))
    fm = FlightMap(cfg, legs, pairs, fit, drag, [], selection, segs, power_ok, check_log(df),
                   off, info, birge)  # fmt: skip
    fm.flags = sanity_flags(fm)
    return fm


def _with_resid(legs: list[LegResult], fit: PowerFit | None, cfg: MapConfig) -> list[LegResult]:
    """Legs with their power residual about the fitted curve (drift check)."""
    if fit is None:
        return legs
    out = []
    for lg in legs:
        r = (
            float("nan")
            if lg.power is None
            else lg.power.value - fit.predict(_curve_speed(lg, cfg))
        )
        out.append(dataclasses.replace(lg, p_resid=float(r)))
    return out


def _fit_from_legs(
    legs: list[LegResult], cfg: MapConfig, drag: DragResult | None = None
) -> PowerFit | None:
    """Power curve on the legs with power; bootstrap unit = pair, all hovers one unit.

    Hovers with the wind from the side (:func:`_sideslip`) are left out: the curve is ``P`` of
    forward flight and sideways flow costs more power (larger side area; +0.2 W at 6 m/s in the
    simulator).  Cruise legs with sideslip stay in (in a crosswind most legs have some), flagged.

    With ``perturb_wind`` every replicate also draws the flight's wind error (from the drag fit
    covariance): it is common to all legs and changes sign with the heading.
    """
    use = [lg for lg in legs if lg.power is not None and np.isfinite(lg.power.value)
           and not (lg.kind == "hover" and _sideslip(lg, cfg))]  # fmt: skip
    if len({round(lg.airspeed.value) for lg in use}) < 4:
        return None
    units = np.array([lg.pair if lg.pair >= 0 else (-1 if lg.kind == "hover" else -2 - i)
                      for i, lg in enumerate(use)])  # fmt: skip
    v = np.array([_curve_speed(lg, cfg) for lg in use])
    va = np.array([lg.airspeed.value * lg.d_hat for lg in use])
    cov = wind_cov(drag) if cfg.perturb_wind and not cfg.airspeed_from_tilt else None
    return fit_power_curve(
        v, np.array([lg.power.value for lg in use]),
        np.array([lg.power.u_indep for lg in use]), units, cfg.n_boot, cfg.seed,
        method=cfg.boot_method, va_vec=va, wind_cov=cov,
    )  # fmt: skip


def _curve_speed(lg: LegResult, cfg: MapConfig) -> float:
    """Air speed of a leg on the power curve: from the tilt when available, else measured."""
    if cfg.airspeed_from_tilt and np.isfinite(lg.v_tilt):
        return lg.v_tilt
    return lg.airspeed.value


def _qcols(name: str, q: Quantity | None) -> dict:
    """``{name: value, name_U95: U95}`` columns of a quantity (NaN when absent)."""
    if q is None:
        return {name: np.nan, f"{name}_U95": np.nan}
    return {name: q.value, f"{name}_U95": q.u95}


def map_table(fm: FlightMap) -> pd.DataFrame:
    """``map.csv``: one row per leg pair (and the hovers) with values, U95, temperature, flags."""
    rows = []
    for p in fm.pairs:
        row = {"kind": p["kind"], "pair": p["pair"], "mode": p["mode"], "n_legs": p["n_legs"],
               "v_ground": p["v_ground"]}  # fmt: skip
        for name in _QUANTS:
            row.update(_qcols(name, p[name]))
        row.update(_qcols("wind_err", p["wind_err"]))
        row["temp_c"] = p["temp_c"]
        row["v_cross"] = p["v_cross"]
        row["flags"] = ";".join(_row_flags(p, fm.config))
        rows.append(row)
    return pd.DataFrame(rows)


def leg_table(fm: FlightMap) -> pd.DataFrame:
    """Per-leg values (both headings separately), same columns as :func:`map_table`."""
    rows = []
    for lg in fm.legs:
        row = {"kind": lg.kind, "pair": lg.pair, "mode": lg.mode, "t_start": lg.t_start,
               "t_end": lg.t_end, "u_fwd": lg.u_fwd, "v_cross": lg.v_cross,
               "v_ground": lg.v_ground, "v_tilt": lg.v_tilt}  # fmt: skip
        for name in (*_QUANTS, "pitch_deg", "roll_deg"):
            row.update(_qcols(name, getattr(lg, name)))
        row["temp_c"] = lg.temp_c
        row["notes"] = ";".join(lg.notes)
        rows.append(row)
    return pd.DataFrame(rows)


def _row_flags(p: dict, cfg: MapConfig) -> list[str]:
    """Flags of one ``map.csv`` row."""
    out = list(p.get("notes", []))
    if np.isfinite(p["temp_c"]) and p["temp_c"] < cfg.cold_pack_c:
        out.append("cold_pack")
    if p["kind"] == "cruise" and p["n_legs"] < 2:
        out.append("unpaired")
    if not p["airspeed"].value >= cfg.cda_min_speed:
        out.append(f"cda_not_reported_below_{cfg.cda_min_speed:g}_m/s")
    if _crosswind(p["kind"], p["v_cross"], p["airspeed"].value, cfg):
        out.append("crosswind")
    if _wind_flag(p, cfg):
        out.append("wind_residual")
    return out


def p_min_total(fm: FlightMap) -> dict | None:
    """``P_min`` with its interval and the U95 including the common current-gain term.

    The bootstrap interval is the shape/scatter part; the current gain (+-3 %, rectangular)
    scales every point and adds to the absolute level in quadrature.
    """
    if fm.fit is None or not np.isfinite(fm.fit.p_min):
        return None
    o, cfg = fm.fit.pmin, fm.config
    lo, hi = o.ci95
    half = 0.5 * (hi - lo) if lo is not None and hi is not None else float("nan")
    u_gain = o.value * combine(rect_u(cfg.current_accuracy_rel), rect_u(cfg.voltage_accuracy_rel))
    return {**o.to_dict(), "U95_fit": half, "U95_gain": 2.0 * u_gain,
            "U95": float(np.hypot(half, 2.0 * u_gain))}  # fmt: skip


def summary(fm: FlightMap) -> dict:
    """``summary.json`` content: optima with intervals, P_min, drag fit, offset, flags."""
    cfg = fm.config
    out: dict = {"flags": fm.flags, "has_power": fm.has_power, "n_legs": len(fm.legs),
                 "n_pairs": sum(p["n_legs"] == 2 for p in fm.pairs if p["kind"] == "cruise"),
                 "rho": cfg.rho, "rho_U95_rel": 2 * rect_u(cfg.rho_halfwidth_rel),
                 "altitude_m": cfg.altitude_m, "delta_t": cfg.delta_t, "mass_kg": cfg.mass_kg,
                 "attitude_offset_deg": _offset_dict(fm.offset), "birge": fm.birge,
                 "log_cleaning": fm.prep_info,
                 "repeat_checks": repeat_checks(fm.pairs)}  # fmt: skip
    if fm.fit is not None:
        f = fm.fit
        out.update(
            p_min=p_min_total(fm), v_be=f.be.to_dict(), v_br=f.br.to_dict(),
            power_coef={f"p{k}": float(c) for k, c in zip(f.basis, f.coef, strict=True)},
            power_chi2_red=f.chi2_red, v_range=list(f.v_range),
            bootstrap={"method": f.method, "n_boot": f.n_boot,
                       "kept_fraction": f.kept_fraction, "n_units": f.n_units},
        )  # fmt: skip
    if fm.drag is not None:
        d = fm.drag
        wn, we = d.wind[min(d.wind)]
        out["drag_fit"] = {
            "cda_x": [d.cda_x.value, d.cda_x.std], "k_lin": [d.k_lin.value, d.k_lin.std],
            "wind_towards_ne": {"north": [wn.value, wn.std], "east": [we.value, we.std],
                                "note": "velocity of the air (the direction it blows towards), "
                                        "value and std [m/s]"},
            "chi2_red": d.chi2_red,
        }  # fmt: skip
    return out


def _offset_dict(off: AttitudeOffset) -> dict:
    """Attitude offset in degrees for the summary."""
    return {"roll": float(np.degrees(off.roll)), "pitch": float(np.degrees(off.pitch)),
            "u_roll": float(np.degrees(off.u_roll)), "u_pitch": float(np.degrees(off.u_pitch)),
            "calibrated": off.calibrated, "n_hovers": off.n_hovers,
            "heading_spread_deg": off.heading_spread_deg, "chi2_red": off.chi2_red}  # fmt: skip
