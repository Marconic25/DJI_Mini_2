"""Design the flight test in simulation before flying it ("virtual flight test").

Two questions are answered with the simulator acting as the aircraft
(see ``docs/test_design.md``):

(A) **How long must each steady leg of a level speed sweep be?**  A Monte Carlo of an
    out-and-back speed sweep (legs at 2..14 m/s ground speed, constant wind of ~3 m/s from a
    random direction, light Dryden turbulence, DJI-like 10 Hz log with battery voltage and
    current noise).  Each run is processed by a small, self-contained estimator: per-leg mean
    battery power with an autocorrelation-corrected standard error, the two legs of a
    reciprocal pair averaged (the wind cancels to first order), a weighted fit
    ``P(V) = p0 + p2 V^2 + p3 V^3`` and ``V_be = argmin P``.  The spread of ``V_be`` over the
    seeds is the uncertainty that a given leg duration buys.

(B) **Which bare-airframe derivatives can be identified with which instrumentation?**  The
    simulator flies with its closed-loop autopilot while an orthogonal multisine is injected
    (i) into the motor speed commands as a pitch differential, ahead of the motor limiter,
    and (ii) on disjoint low frequencies into the pitch stick.  A linear pitch-axis model::

        u_dot = X_u u + X_d d - g cos(theta0) theta - w0 q      (body-x)
        q_dot = M_u u + M_q q + M_d d                           (pitch)
        theta_dot = q

    is identified by frequency-domain equation-error least squares (Klein & Morelli,
    *Aircraft System Identification*, 2006, ch. 7) from four data sets of the same flight:
    1 kHz IMU + motor commands, 100 Hz, 10 Hz DJI-like with motor commands, and the 10 Hz
    DJI-like log with only the sticks.  The truth is the numerical linearisation of
    ``Mini2Vehicle.forces_moments`` at the trim.  ``d`` is the motor speed differential
    ``d = (w_front - w_rear) / 2`` per rotor [rad/s].

The physics is not changed: the excitation enters through a thin wrapper around the
unmodified :class:`~mini2sim.vehicle.autopilot.EquivalentAutopilot`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.optimize import brentq

from mini2sim.core.quaternion import quat_to_dcm
from mini2sim.env.wind import CompositeWind, ConstantWind, DrydenTurbulence
from mini2sim.sim.simulator import SimResult, Simulator
from mini2sim.sim.synthetic import SensorNoise, make_synthetic_log
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import G0, VehicleParams

from .power import best_endurance_speed
from .trim import TrimModel, trim_state

# ============================================================================ shared helpers


def stick_for_speed(params: VehicleParams, mode: str, speed: float) -> float:
    """Pitch stick that commands the ground speed ``speed`` [m/s] in ``mode``.

    The autopilot maps the stick through a dead-band and an expo curve and scales by the mode
    speed limit (``vehicle/autopilot.py``); this inverts that map numerically.
    """
    ap = params.autopilot
    vmax = ap.modes[mode].max_speed_h
    if speed <= 0.0:
        return 0.0
    if speed >= vmax:
        return 1.0
    db, e = ap.stick_deadband, ap.stick_expo_h

    def cmd(s: float) -> float:
        x = (s - db) / (1.0 - db)
        return ((1.0 - e) * x + e * x**3) * vmax - speed

    return float(brentq(cmd, db, 1.0, xtol=1e-12))


def _map(func: Callable, args: Sequence, workers: int) -> list:
    """``map`` over processes (``workers > 1``) or in this process."""
    if workers <= 1:
        return [func(a) for a in args]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(func, args))


def integrated_autocorr_time(x: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time ``tau = 1 + 2 sum rho_k`` [samples] (Sokal window).

    Consecutive power samples are not independent (sample-and-hold battery fields, gusts):
    the effective number of independent samples is ``n / tau``.  The sum is truncated at the
    first lag ``M >= c tau(M)`` (Sokal's automatic window), which is robust for short series.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = x.size
    if n < 4 or not np.any(x):
        return 1.0
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    rho = acf / acf[0]
    tau = 1.0
    for m in range(1, n):
        tau += 2.0 * rho[m]
        if m >= c * tau:
            break
    return float(max(tau, 1.0))


def mean_and_sem(x: np.ndarray) -> tuple[float, float]:
    """Mean and autocorrelation-corrected standard error of the mean."""
    x = np.asarray(x, dtype=float)
    tau = integrated_autocorr_time(x)
    sem = float(np.std(x, ddof=1) / math.sqrt(x.size / tau))
    return float(np.mean(x)), sem


# ============================================================================ (A) speed sweep


@dataclass(frozen=True)
class SweepConfig:
    """Level speed sweep flown as reciprocal (out-and-back) legs along a north-south track."""

    speeds: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
    leg_durations: tuple[float, ...] = (8.0, 10.0, 15.0, 20.0, 30.0)
    settle: float = 10.0  # s discarded at the start of each leg (speed and power settle)
    wind_speed: float = 3.0  # mean wind [m/s], random direction per seed
    w20: float = 3.0  # 20-ft wind for the Dryden intensities (MIL-F-8785C: light)
    height: float = 30.0
    mode: str = "S"
    log_rate: float = 10.0

    @property
    def leg_time(self) -> float:
        return self.settle + max(self.leg_durations)


def _leg_wind(cfg: SweepConfig, wind_ned: np.ndarray, airspeed: float, seed: int):
    """Constant wind plus light Dryden turbulence aligned with the mean wind."""
    heading = math.atan2(wind_ned[1], wind_ned[0])
    turb = DrydenTurbulence.low_altitude(
        cfg.height, cfg.w20, max(airspeed, 1.0), dt=0.008, seed=seed, heading_rad=heading
    )
    return CompositeWind(ConstantWind(tuple(wind_ned)), turb)


def fly_leg(
    vehicle: Mini2Vehicle, cfg: SweepConfig, speed: float, heading: float, wind_ned, seed: int
) -> dict[str, np.ndarray]:
    """Fly one steady leg at ground speed ``speed`` along ``heading``; return the DJI-like log.

    The aircraft starts at the commanded ground speed (heading ``heading``) and holds the
    pitch stick constant.  The returned power is what an analyst has: logged battery voltage
    times current (2 Hz sample-and-hold, noise and LSBs of ``SensorNoise``).
    """
    track = np.array([math.cos(heading), math.sin(heading), 0.0])
    air = np.linalg.norm(speed * track - np.asarray(wind_ned))
    sim = Simulator(vehicle, wind=_leg_wind(cfg, np.asarray(wind_ned), air, seed))
    x0 = sim.initial_state(height=cfg.height, yaw=heading, vel_ned=tuple(speed * track))
    s = stick_for_speed(vehicle.params, cfg.mode, speed)
    res = sim.run(cfg.leg_time, sticks=lambda t: (s, 0.0, 0.0, 0.0), modes=cfg.mode, x0=x0,
                  record_rate_hz=50.0)  # fmt: skip
    log = make_synthetic_log(res, cfg.log_rate, SensorNoise(), seed=seed + 7919)
    keep = log["t"].to_numpy() >= cfg.settle - 1e-9
    v_along = log["vel_n"] * track[0] + log["vel_e"] * track[1]
    tr = res.truth
    tk = tr["t"].to_numpy() >= cfg.settle
    return {
        "t": log["t"].to_numpy()[keep] - cfg.settle,
        "power": (log["batt_voltage"] * log["batt_current"]).to_numpy()[keep],
        "v_ground": v_along.to_numpy()[keep],
        "true_airspeed": float(tr["airspeed"].to_numpy()[tk].mean()),
        "true_power": float(tr["p_el"].to_numpy()[tk].mean()),
    }


def fly_sweep(args: tuple[int, SweepConfig, VehicleParams | None]) -> dict:
    """One Monte Carlo sample: random wind direction, all legs out and back."""
    seed, cfg, params = args
    rng = np.random.default_rng(seed)
    chi = rng.uniform(0.0, 2.0 * math.pi)
    wind = cfg.wind_speed * np.array([math.cos(chi), math.sin(chi), 0.0])
    vehicle = Mini2Vehicle(params)
    legs = []
    for i, v in enumerate(cfg.speeds):
        for j, heading in enumerate((0.0, math.pi)):
            leg = fly_leg(vehicle, cfg, v, heading, wind, seed * 1000 + 10 * i + j)
            legs.append({"speed": v, "dir": j, **leg})
    return {"seed": seed, "wind_dir_deg": math.degrees(chi), "legs": legs}


def pair_points(legs: list[dict], duration: float) -> tuple[np.ndarray, ...]:
    """Per speed: pair-averaged ground speed, power and the standard error of the power.

    Only the first ``duration`` seconds of each steady leg are used.  Averaging the out and
    back legs cancels the along-track wind to first order (the residual is ``P''(V) W^2/2``).
    """
    by_speed: dict[float, list[tuple[float, float, float]]] = {}
    for leg in legs:
        m = leg["t"] < duration - 1e-9
        p, sp = mean_and_sem(leg["power"][m])
        by_speed.setdefault(leg["speed"], []).append((float(np.mean(leg["v_ground"][m])), p, sp))
    v, p, s = [], [], []
    for _, pts in sorted(by_speed.items()):
        a = np.array(pts)
        v.append(a[:, 0].mean())
        p.append(a[:, 1].mean())
        s.append(math.sqrt(np.sum(a[:, 2] ** 2)) / len(pts))
    return np.array(v), np.array(p), np.array(s)


def fit_power_curve(v: np.ndarray, p: np.ndarray, sigma: np.ndarray):
    """Weighted least squares ``P = p0 + p2 V^2 + p3 V^3``; returns ``(coef, cov)``.

    ``p0`` is the hover-like constant, ``p2 < 0`` stands in for the falling induced power and
    ``p3 > 0`` for the parasitic power.  The covariance is scaled by the reduced chi-square
    when the fit is worse than the error bars say (it is never scaled down).
    """
    a = np.column_stack([np.ones_like(v), v**2, v**3])
    w = 1.0 / np.maximum(sigma, 1e-6)
    aw, pw = a * w[:, None], p * w
    coef, *_ = np.linalg.lstsq(aw, pw, rcond=None)
    cov = np.linalg.inv(aw.T @ aw)
    dof = max(v.size - 3, 1)
    chi2 = float(np.sum((aw @ coef - pw) ** 2) / dof)
    return coef, cov * max(chi2, 1.0)


def vbe_from_fit(coef: np.ndarray, v_lo: float, v_hi: float) -> float:
    """Speed of minimum fitted power on ``[v_lo, v_hi]`` (stationary point or boundary)."""
    p0, p2, p3 = coef
    cands = [v_lo, v_hi]
    if p3 > 0 and p2 < 0:
        cands.append(min(max(-2.0 * p2 / (3.0 * p3), v_lo), v_hi))
    return float(min(cands, key=lambda x: p0 + p2 * x * x + p3 * x**3))


def vbe_sigma_delta_method(coef: np.ndarray, cov: np.ndarray) -> float:
    """1-sigma of ``V_be = -2 p2 / (3 p3)`` by linear error propagation (NaN if no minimum)."""
    _, p2, p3 = coef
    if not (p3 > 0 and p2 < 0):
        return float("nan")
    grad = np.array([0.0, -2.0 / (3.0 * p3), 2.0 * p2 / (3.0 * p3 * p3)])
    return float(math.sqrt(grad @ cov @ grad))


def leg_points(legs: list[dict], duration: float) -> tuple[np.ndarray, ...]:
    """Per leg: mean ground speed, track sign (+1 north, -1 south), mean power and its SEM."""
    rows = []
    for leg in legs:
        m = leg["t"] < duration - 1e-9
        p, sp = mean_and_sem(leg["power"][m])
        rows.append((float(np.mean(leg["v_ground"][m])), 1.0 - 2.0 * leg["dir"], p, sp))
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


W_MAX_FIT = 8.0  # m/s, bound on the fitted wind components (a sweep is never flown in more)


def fit_power_curve_wind(legs: list[dict], duration: float, v_hi: float):
    """Fit ``P(V_a)`` and the wind together: ``V_a = |V_g t - W|`` per leg (t = track).

    The pair average leaves a bias of order ``P''(V) W^2 / 2`` that shifts ``V_be`` towards
    lower speeds.  Here the along-track wind is found from the power asymmetry of the two
    legs of each pair and the crosswind from the low-speed legs, by nonlinear weighted least
    squares on all legs at once (5 unknowns: p0, p2, p3, W_n, W_e), the wind bounded to
    ``W_MAX_FIT`` (without the bound 2 of 40 runs ran off to a 30 m/s crosswind).  Returns
    ``(V_be, wind_ned_2d, coef)``; only ``|W_e|`` is observable (north-south track), the start
    value 1 m/s keeps the solver off the symmetric point ``W_e = 0``.
    """
    from scipy.optimize import least_squares

    vg, sign, p, s = leg_points(legs, duration)
    w = 1.0 / np.maximum(s, 1e-3)

    def airspeed(x):
        return np.hypot(vg * sign - x[3], x[4])

    def resid(x):
        va = airspeed(x)
        return (x[0] + x[1] * va**2 + x[2] * va**3 - p) * w

    v, pp, sp = pair_points(legs, duration)
    c0, _ = fit_power_curve(v, pp, sp)
    wmax = W_MAX_FIT
    lo_b = np.r_[-np.inf, -np.inf, -np.inf, -wmax, 0.0]
    hi_b = np.r_[np.inf, np.inf, np.inf, wmax, wmax]
    sol = least_squares(resid, np.r_[c0, 0.0, 1.0], bounds=(lo_b, hi_b),
                        x_scale=np.r_[np.abs(c0) + 1e-3, 1.0, 1.0])  # fmt: skip
    va = airspeed(sol.x)
    lo, hi = max(float(va.min()), 0.5), min(float(va.max()), v_hi)
    return vbe_from_fit(sol.x[:3], lo, hi), sol.x[3:5], sol.x[:3]


def analyse_sweep(run: dict, cfg: SweepConfig) -> list[dict]:
    """``V_be`` for every leg duration of one Monte Carlo run, with both estimators.

    ``pair``: reciprocal-pair average vs ground speed (simple, wind cancels to first order);
    ``wind_fit``: power curve vs airspeed with the wind estimated from the same legs.
    """
    out = []
    for d in cfg.leg_durations:
        v, p, s = pair_points(run["legs"], d)
        coef, cov = fit_power_curve(v, p, s)
        vbe_w, wind, cw = fit_power_curve_wind(run["legs"], d, max(cfg.speeds) + cfg.wind_speed)
        vbe_p = vbe_from_fit(coef, min(cfg.speeds), max(cfg.speeds))
        out.append({
            "duration": d,
            "v_be": vbe_p,
            "v_be_wind_fit": vbe_w,
            "p_min": float(np.polyval([coef[2], coef[1], 0.0, coef[0]], vbe_p)),
            "p_min_wind_fit": float(np.polyval([cw[2], cw[1], 0.0, cw[0]], vbe_w)),
            "wind_fit": wind.tolist(),
            "sigma_pred": vbe_sigma_delta_method(coef, cov),
            "sem_mean": float(np.mean(s)),
        })  # fmt: skip
    return out


def true_vbe(params: VehicleParams | None, cfg: SweepConfig) -> dict[str, float]:
    """Reference ``V_be``: exact trim curve, and the same cubic fitted to the trim curve.

    The second number isolates the model-form bias of the 3-term polynomial on the legs flown.
    """
    tm = TrimModel(Mini2Vehicle(params).params)
    opt = best_endurance_speed(tm, v_min=0.5, v_max=max(cfg.speeds))
    v = np.array(cfg.speeds)
    p = np.array([tm.solve(x).p_electrical for x in v])
    coef, _ = fit_power_curve(v, p, np.ones_like(v))
    return {
        "exact": float(opt.speed),
        "p_min": float(opt.power),
        "cubic_on_trim": vbe_from_fit(coef, v.min(), v.max()),
    }


def run_vbe_study(
    cfg: SweepConfig | None = None,
    n_seeds: int = 40,
    workers: int = 4,
    params: VehicleParams | None = None,
) -> dict:
    """Monte Carlo of the speed sweep; U95 and bias of ``V_be`` per leg duration.

    Longer legs are not flown separately: the first ``T`` seconds of the 30 s legs are the
    ``T``-second legs (common random numbers; the wind is stationary so this is equivalent).
    """
    cfg = cfg or SweepConfig()
    runs = _map(fly_sweep, [(s, cfg, params) for s in range(n_seeds)], workers)
    ref = true_vbe(params, cfg)
    per = [analyse_sweep(r, cfg) for r in runs]
    rows = []
    for est, key in (("pair_average", "v_be"), ("wind_fit", "v_be_wind_fit")):
        pkey = key.replace("v_be", "p_min")
        for k, d in enumerate(cfg.leg_durations):
            vb = np.array([p[k][key] for p in per])
            pm = np.array([p[k][pkey] for p in per])
            lo, hi = np.percentile(vb, [2.5, 97.5])
            rows.append({
                "estimator": est,
                "duration_s": d,
                "v_be_mean": float(vb.mean()),
                "v_be_std": float(vb.std(ddof=1)),
                "u95_2sigma": float(2.0 * vb.std(ddof=1)),
                "u95_percentile_halfwidth": float(0.5 * (hi - lo)),
                "bias": float(vb.mean() - ref["exact"]),
                "u95_total": float(2.0 * math.hypot(vb.std(ddof=1), vb.mean() - ref["exact"])),
                "u95_predicted_median": float(2.0 * np.nanmedian(
                    [p[k]["sigma_pred"] for p in per])) if est == "pair_average" else None,
                "power_sem_mean_w": float(np.mean([p[k]["sem_mean"] for p in per])),
                "p_min_mean_w": float(pm.mean()),
                "p_min_u95_w": float(2.0 * pm.std(ddof=1)),
                "p_min_bias_w": float(pm.mean() - ref["p_min"]),
            })  # fmt: skip
    samples = {
        f"{key}@{d:g}": [p[k][key] for p in per]
        for key in ("v_be", "v_be_wind_fit")
        for k, d in enumerate(cfg.leg_durations)
    }
    winds = [(r["wind_dir_deg"], per[i][-1]["wind_fit"]) for i, r in enumerate(runs)]
    return {
        "config": asdict(cfg),
        "n_seeds": n_seeds,
        "v_be_true": ref,
        "rows": rows,
        "v_be_samples": samples,
        "wind_dir_deg_and_fitted_wind": winds,
    }


# ============================================================================ (B) bare airframe


@dataclass(frozen=True)
class PitchDerivatives:
    """Bare-airframe pitch-axis derivatives at a trim (SI, per kg / per kg m^2).

    ``X_*`` are body-x specific forces [m/s^2 per unit], ``M_*`` pitch accelerations
    [rad/s^2 per unit]; ``d`` is the front-minus-rear motor speed differential [rad/s].
    """

    airspeed: float
    theta0: float
    u0: float
    w0: float
    X_u: float
    X_w: float
    X_d: float
    M_u: float
    M_w: float
    M_q: float
    M_d: float

    @property
    def omega_ref(self) -> float:
        """Pitch "hover cubic" frequency ``(g |M_u|)^(1/3)`` [rad/s], a scale for ``M_q``."""
        return float((G0 * abs(self.M_u)) ** (1.0 / 3.0))


def pitch_pattern(params: VehicleParams) -> np.ndarray:
    """+1 for front rotors (x > 0), -1 for rear: ``w = w_trim + d * pattern``."""
    return np.sign(params.rotor.positions[:, 0])


def linearise_pitch(vehicle: Mini2Vehicle, airspeed: float = 0.0, h: float = 1e-4):
    """Central finite differences of ``forces_moments`` about the level-flight trim.

    The trim (pitch, rotor speeds) comes from :class:`~mini2sim.perf.trim.TrimModel` in calm
    air.  Each state is perturbed by ``+-h`` with the rotor speeds frozen, so the numbers are
    the bare airframe, without the autopilot.  Returns ``(PitchDerivatives, x_rb, omega)``.
    """
    tm = TrimModel(vehicle)
    trim = tm.solve(airspeed)
    x0, w0 = trim_state(tm, trim)
    m, iyy = vehicle.mass, vehicle.inertia[1, 1]
    pat = pitch_pattern(vehicle.params)

    def ax_my(dx: np.ndarray, dd: float) -> np.ndarray:
        f, mom = vehicle.forces_moments(x0 + dx, w0 + dd * pat, tm.rho)
        return np.array([f[0] / m, mom[1] / iyy])

    def diff(idx: int | None) -> np.ndarray:
        e = np.zeros(13)
        if idx is None:
            return (ax_my(e, h) - ax_my(e, -h)) / (2 * h)
        e[idx] = h
        return (ax_my(e, 0.0) - ax_my(-e, 0.0)) / (2 * h)

    du, dw, dq, dd = diff(3), diff(5), diff(11), diff(None)
    d = PitchDerivatives(airspeed=float(airspeed), theta0=float(trim.pitch), u0=float(x0[3]),
                         w0=float(x0[5]), X_u=du[0], X_w=dw[0], X_d=dd[0], M_u=du[1],
                         M_w=dw[1], M_q=dq[1], M_d=dd[1])  # fmt: skip
    return d, x0, w0


# ---------------------------------------------------------------------------- excitation


@dataclass(frozen=True)
class Multisine:
    """Sum of cosines on harmonics ``k / period`` with Schroeder phases (low crest factor).

    ``rms`` is the total rms; every component gets the same amplitude.  Using harmonics of a
    common period makes the excitation periodic, so an analysis window of whole periods puts
    every component exactly on a DFT bin (no leakage).  Two multisines on disjoint harmonic
    sets are orthogonal over a period.
    """

    harmonics: tuple[int, ...]
    period: float
    rms: float

    def __call__(self, t: float) -> float:
        k = np.asarray(self.harmonics, dtype=float)
        n = k.size
        amp = self.rms * math.sqrt(2.0 / n)
        phase = -np.pi * np.arange(n) * (np.arange(n) + 1) / n
        return float(amp * np.sum(np.cos(2 * np.pi * k * t / self.period + phase)))


@dataclass(frozen=True)
class ExcitationConfig:
    """Orthogonal multisine test design for one flight condition."""

    airspeed: float = 0.0  # 0 = hover, else level flight at this ground speed (calm air)
    mode: str = "C"
    period: float = 20.0
    n_periods: int = 3
    lead_in: float = 10.0
    motor_rms: float = 15.0  # rad/s, pitch differential injected into the motor commands
    motor_harmonics: tuple[int, ...] = tuple(range(3, 162, 2))  # odd: 0.15..8.05 Hz
    stick_rms: float = 0.05  # pitch stick, low frequencies (drives u and theta)
    stick_harmonics: tuple[int, ...] = (2, 4, 6, 8, 10, 12)  # even: 0.10..0.60 Hz
    w20: float = 0.0  # light turbulence as unmeasured disturbance (0 = calm)
    height: float = 30.0
    label: str = "hover"

    @property
    def duration(self) -> float:
        return self.lead_in + self.n_periods * self.period

    def motor_signal(self) -> Multisine:
        return Multisine(self.motor_harmonics, self.period, self.motor_rms)

    def stick_signal(self) -> Multisine:
        return Multisine(self.stick_harmonics, self.period, self.stick_rms)


class ExcitedAutopilot:
    """Unmodified autopilot plus an additive pitch differential on its motor commands.

    The injection point is the controller output (motor speed commands) ahead of the motor
    speed limiter, so the rate loop sees and fights the excitation as it would in flight.
    Every command actually sent (after the limiter) is recorded.
    """

    def __init__(self, inner, signal: Callable[[float], float], pattern, w_lim):
        self.inner = inner
        self.signal = signal
        self.pattern = np.asarray(pattern, dtype=float)
        self.w_lim = w_lim
        self.commands: list[np.ndarray] = []
        self._t = 0.0

    def reset(self, state=None) -> None:
        self.inner.reset(state)
        self.commands = []
        self._t = 0.0

    def step(self, dt, state, sticks, mode, rho):
        cmd = self.inner.step(dt, state, sticks, mode, rho)
        cmd = np.clip(cmd + self.signal(self._t) * self.pattern, *self.w_lim)
        self.commands.append(cmd)
        self._t += dt
        return cmd


class ExcitedVehicle(Mini2Vehicle):
    """``Mini2Vehicle`` whose autopilot factory returns an :class:`ExcitedAutopilot`."""

    def __init__(self, params, signal: Callable[[float], float]):
        super().__init__(params)
        self.signal = signal
        self.last_autopilot: ExcitedAutopilot | None = None

    def make_autopilot(self):
        mot = self.params.motor
        self.last_autopilot = ExcitedAutopilot(
            super().make_autopilot(), self.signal, pitch_pattern(self.params),
            (mot.omega_min, mot.omega_max),
        )  # fmt: skip
        return self.last_autopilot


def fly_excitation(
    cfg: ExcitationConfig, seed: int, params: VehicleParams | None = None
) -> tuple[SimResult, np.ndarray]:
    """Fly the multisine test at 1 kHz physics; returns the truth and the 1 kHz motor commands."""
    veh = ExcitedVehicle(params, cfg.motor_signal())
    wind = None
    if cfg.w20 > 0:
        wind = DrydenTurbulence.low_altitude(
            cfg.height, cfg.w20, max(cfg.airspeed, 1.0), dt=0.008, seed=seed
        )
    sim = Simulator(veh, wind=wind, dt=0.001)
    x0 = sim.initial_state(height=cfg.height, vel_ned=(cfg.airspeed, 0.0, 0.0))
    s0 = stick_for_speed(veh.params, cfg.mode, cfg.airspeed)
    stick = cfg.stick_signal()
    res = sim.run(cfg.duration, sticks=lambda t: (s0 + stick(t), 0.0, 0.0, 0.0),
                  modes=cfg.mode, x0=x0, record_rate_hz=1000.0)  # fmt: skip
    cmds = np.repeat(np.array(veh.last_autopilot.commands), sim.substeps, axis=0)
    cmds = np.vstack([cmds, cmds[-1]])  # final truth sample
    return res, cmds


# ---------------------------------------------------------------------------- instrumentation


@dataclass(frozen=True)
class ImuNoise:
    """White noise of the 1 kHz research logger (assumptions; vibration-dominated MEMS IMU)."""

    gyro: float = 0.005  # rad/s
    accel: float = 0.3  # m/s^2 (propeller vibration after the usual notch filters)
    velocity: float = 0.02  # m/s, INS-fused body velocity
    attitude: float = 0.001  # rad, INS pitch


CMD_HOLD = 0.001  # s, the logged 1 kHz motor command holds over [t, t + 1 ms)
INSTRUMENTATION = ("1kHz_imu_motor", "100Hz_imu_motor", "10Hz_dji_motor", "10Hz_dji_sticks")
LABELS = {
    "1kHz_imu_motor": "1 kHz IMU + motor cmds",
    "100Hz_imu_motor": "100 Hz IMU + motor cmds",
    "10Hz_dji_motor": "10 Hz DJI log + motor cmds",
    "10Hz_dji_sticks": "10 Hz DJI log, sticks only",
}


def _research_log(res: SimResult, cmds, params, noise: ImuNoise, rng) -> dict[str, np.ndarray]:
    """1 kHz log: gyro q, accelerometer a_x, INS u and theta, exact motor commands."""
    tr = res.truth
    n = len(tr)
    return {
        "t": tr["t"].to_numpy(),
        "q": tr["q"].to_numpy() + noise.gyro * rng.standard_normal(n),
        "ax": _specific_force_x(res, params) + noise.accel * rng.standard_normal(n),
        "u": tr["u"].to_numpy() + noise.velocity * rng.standard_normal(n),
        "theta": tr["pitch"].to_numpy() + noise.attitude * rng.standard_normal(n),
        "d": cmds @ pitch_pattern(params) / 4.0,
    }


def _specific_force_x(res: SimResult, params: VehicleParams) -> np.ndarray:
    """Body-x specific force (what an accelerometer reads), ``F_x / m``, from the truth.

    Rotor thrust is along body z, so ``F_x`` is the airframe drag of ``vehicle/aero.py``:
    ``-1/2 rho CdA_x |u_a| u_a - k_d (sum w_i) u_a`` with the air-relative body ``u_a``.
    """
    tr = res.truth
    q = tr[["q0", "q1", "q2", "q3"]].to_numpy()
    wind = tr[["wind_n", "wind_e", "wind_d"]].to_numpy()
    wind_x = np.einsum("nij,ni->nj", quat_to_dcm(q), wind)[:, 0]  # (R^T wind)_x
    ua = tr["u"].to_numpy() - wind_x
    sw = tr[["w1", "w2", "w3", "w4"]].to_numpy().sum(axis=1)
    a = params.aero
    fx = -0.5 * tr["rho"].to_numpy() * a.cda[0] * np.abs(ua) * ua - a.rotor_drag_k * sw * ua
    return fx / params.mass_properties.mass


def _block_mean(log: dict[str, np.ndarray], k: int) -> dict[str, np.ndarray]:
    """Decimate by ``k`` with a boxcar (on-board averaging); time stamps at block centres."""
    out = {}
    for key, v in log.items():
        n = (v.size // k) * k
        out[key] = v[:n].reshape(-1, k).mean(axis=1)
    return out


def _dji_log(res: SimResult, cmds, pat, seed: int, with_motor: bool) -> dict[str, np.ndarray]:
    """10 Hz DJI-like log (noise + 0.1 deg / 0.1 m/s quantisation); no gyro, no accelerometer.

    Body ``u`` is reconstructed from the logged NED velocity, yaw and pitch.  The input is
    the point-sampled motor command (hypothetical) or the pitch stick (what DJI logs have).
    """
    log = make_synthetic_log(res, 10.0, SensorNoise(), seed=seed)
    th, psi = log["pitch"].to_numpy(), log["yaw"].to_numpy()
    vh = np.cos(psi) * log["vel_n"].to_numpy() + np.sin(psi) * log["vel_e"].to_numpy()
    u = np.cos(th) * vh - np.sin(th) * log["vel_d"].to_numpy()
    t = log["t"].to_numpy()
    idx = np.round(t * 1000.0).astype(int)
    d = cmds[idx] @ pat / 4.0 if with_motor else log["rc_pitch"].to_numpy()
    return {"t": t, "u": u, "theta": th, "d": d}


def make_measurements(res, cmds, params, config: str, seed: int, noise: ImuNoise | None = None):
    """Log of one instrumentation configuration (see :data:`INSTRUMENTATION`)."""
    pat = pitch_pattern(params)
    rng = np.random.default_rng(seed)
    if config == "1kHz_imu_motor":
        return _research_log(res, cmds, params, noise or ImuNoise(), rng)
    if config == "100Hz_imu_motor":
        return _block_mean(_research_log(res, cmds, params, noise or ImuNoise(), rng), 10)
    if config == "10Hz_dji_motor":
        return _dji_log(res, cmds, pat, seed, with_motor=True)
    if config == "10Hz_dji_sticks":
        return _dji_log(res, cmds, pat, seed, with_motor=False)
    raise ValueError(f"unknown instrumentation {config!r}")


# ---------------------------------------------------------------------------- estimator


def _window_dft(meas: dict, t0: float, length: float, f_lo: float, f_hi: float):
    """Fourier transforms of every signal over ``[t0, t0 + length)`` at bins in the band.

    The window is whole multisine periods, so the bins ``k / length`` hold the excitation
    without leakage.  ``X(f) = sum x_n exp(-j 2 pi f t_n) dt`` (finite Fourier transform);
    the mean is removed and the zero-frequency bin never used, so trims and biases drop out.
    """
    t = meas["t"]
    sel = (t >= t0 - 1e-9) & (t < t0 + length - 1e-9)
    dt = float(np.median(np.diff(t)))
    freqs = np.fft.rfftfreq(int(sel.sum()), dt)
    band = (freqs >= f_lo - 1e-9) & (freqs <= f_hi + 1e-9)
    tt = t[sel]
    shift = np.exp(-2j * np.pi * freqs[band] * (tt[0] - t0))  # common time origin
    out = {}
    for key, v in meas.items():
        if key != "t":
            x = v[sel] - np.mean(v[sel])
            out[key] = np.fft.rfft(x)[band] * dt * shift
    return freqs[band], out


def _complex_ls(y: np.ndarray, a: np.ndarray):
    """Real-valued LS on stacked real/imaginary parts; estimates, std, condition number."""
    ar = np.vstack([a.real, a.imag])
    yr = np.concatenate([y.real, y.imag])
    coef, *_ = np.linalg.lstsq(ar, yr, rcond=None)
    res = yr - ar @ coef
    s2 = float(res @ res) / max(yr.size - coef.size, 1)
    cov = s2 * np.linalg.inv(ar.T @ ar)
    return coef, np.sqrt(np.diag(cov)), float(np.linalg.cond(ar))


def identify_pitch(
    meas: dict,
    trim: PitchDerivatives,
    t0: float,
    length: float,
    f_hi: float,
    f_lo: float = 0.05,
    motor_tau: float | None = None,
    input_lead: float = 0.0,
) -> dict[str, dict[str, float]]:
    """Frequency-domain equation error for the pitch and body-x equations.

    Pitch: ``jw Q = M_u U + M_q Q + M_d D``.  Body x: with an accelerometer the specific force
    is regressed directly, ``A_x = X_u U + X_d D`` (no derivative needed); without one,
    ``jw U + g cos(theta0) TH + w0 Q = X_u U + X_d D``.  Without a gyro ``Q = jw TH``.

    A derivative in the frequency domain is ``F{x'} = jw X + (x(T) - x(0))``: the end-point
    term is not zero when the record is not exactly periodic (closed-loop drift, gusts), so
    it is estimated as a nuisance regressor (a constant, and ``jw`` times a constant when the
    derivative is taken twice).  ``motor_tau`` (bench-measured motor + ESC lag) turns the
    commanded into the effective motor speed, ``D = (D_cmd - tau dw_end) / (1 + jw tau)``,
    again with its end-point term as a nuisance regressor.  Doing the lag in the frequency
    domain avoids the half-sample delay of a time-domain filter on decimated data.
    ``input_lead`` [s] corrects the time stamp of held input samples: a command logged at
    ``t`` and held until ``t + 1 ms`` acts, on average, at ``t + 0.5 ms``.  The closed loop
    makes the pitch equation very sensitive to input timing (the rate loop ties ``d`` to
    ``q``), so even this half millisecond matters for ``M_q``.
    """
    f, X = _window_dft(meas, t0, length, f_lo, f_hi)
    jw = 2j * np.pi * f
    one = np.ones_like(jw)
    gyro = "q" in X
    q = X["q"] if gyro else jw * X["theta"]
    ends = [one] if gyro else [one, jw]
    X["d"] = X["d"] * np.exp(-jw * input_lead)
    if motor_tau:
        X["d"] = X["d"] / (1.0 + jw * motor_tau)
        ends.append(one / (1.0 + jw * motor_tau))
    est: dict[str, dict[str, float]] = {}
    coef, sd, cond = _complex_ls(jw * q, np.column_stack([X["u"], q, X["d"], *ends]))
    for name, c, s in zip(("M_u", "M_q", "M_d"), coef, sd, strict=False):
        est[name] = {"est": float(c), "std": float(s), "cond": cond}
    if "ax" in X:
        y, ends = X["ax"], []
    else:
        y = jw * X["u"] + G0 * math.cos(trim.theta0) * X["theta"] + trim.w0 * q
        ends = [one, jw]
    coef, sd, cond = _complex_ls(y, np.column_stack([X["u"], X["d"], *ends]))
    for name, c, s in zip(("X_u", "X_d"), coef, sd, strict=False):
        est[name] = {"est": float(c), "std": float(s), "cond": cond}
    return est


def _band_top(config: str) -> float:
    """Upper analysis frequency: 10 Hz for the research logger, 3 Hz (0.6 Nyquist) at 10 Hz."""
    return 10.0 if config.startswith(("1kHz", "100Hz")) else 3.0


def identify_one(args: tuple) -> dict:
    """One Monte Carlo sample of (B): fly once, identify with every instrumentation set."""
    cfg, seed, params, configs = args
    vehicle = Mini2Vehicle(params)
    truth, _, _ = linearise_pitch(vehicle, cfg.airspeed)
    res, cmds = fly_excitation(cfg, seed, params)
    tau = vehicle.params.motor.tau
    out = {}
    for k, c in enumerate(configs):
        meas = make_measurements(res, cmds, vehicle.params, c, seed * 100 + k)
        out[c] = identify_pitch(
            meas, truth, cfg.lead_in, cfg.n_periods * cfg.period, _band_top(c),
            motor_tau=None if c.endswith("sticks") else tau,
            input_lead=0.0 if c.endswith("sticks") else CMD_HOLD / 2.0,
        )  # fmt: skip
    return out


DERIVATIVES = ("X_u", "M_u", "M_q", "M_d")


def _identifiable(name: str, config: str, rel_std: float, rel_bias: float) -> tuple[bool, str]:
    """Verdict per derivative: structural first, then the 95 % error against 50 %.

    Structural: without the motor input the pitch equation regresses the airframe on the
    stick, so ``M_u, M_q, M_d`` become closed-loop mixtures whatever their numbers look like
    (``X_u`` needs no input and is judged on its numbers).  Statistical: identifiable when
    ``2 sqrt(std^2 + bias^2) < 0.5`` of the reference scale.
    """
    if name.startswith("M_") and config.endswith("sticks"):
        return False, "motor input not logged: pitch equation is a closed-loop mixture"
    u95 = 2.0 * math.hypot(rel_std, rel_bias)
    if not np.isfinite(u95) or u95 > 0.5:
        why = "bias dominates" if abs(rel_bias) > rel_std else "scatter dominates"
        return False, f"relative U95 > 50 % ({why})"
    return True, ""


def summarise_sysid(
    samples: list[dict], truth: PitchDerivatives, configs, w20: float = 0.0, label: str = ""
) -> list[dict]:
    """Bias, empirical and LS-predicted std per derivative and configuration.

    Relative numbers divide by ``|truth|``; ``M_q`` is 0 in this model (no aerodynamic pitch
    damping), so it is scaled by the pitch reference frequency ``omega_ref`` instead.
    """
    rows = []
    for c in configs:
        for name in DERIVATIVES:
            est = np.array([s[c][name]["est"] for s in samples])
            ls = np.array([s[c][name]["std"] for s in samples])
            tv = getattr(truth, name)
            scale = truth.omega_ref if name == "M_q" else abs(tv)
            bias = float(est.mean() - tv)
            std = float(est.std(ddof=1)) if est.size > 1 else float(ls.mean())
            rel_std, rel_bias = std / scale, bias / scale
            ok, why = _identifiable(name, c, rel_std, rel_bias)
            rows.append({
                "condition": label, "condition_airspeed": truth.airspeed, "w20": w20,
                "instrumentation": c, "derivative": name,
                "truth": tv, "mean_estimate": float(est.mean()), "bias": bias, "std": std,
                "ls_std_mean": float(ls.mean()), "scale": scale, "rel_std": rel_std,
                "rel_bias": rel_bias, "rel_u95": 2.0 * math.hypot(rel_std, rel_bias),
                "identifiable": ok, "reason": why,
            })  # fmt: skip
    return rows


def run_sysid_study(
    conditions: Sequence[ExcitationConfig] | None = None,
    n_seeds: int = 12,
    workers: int = 4,
    params: VehicleParams | None = None,
    configs: Sequence[str] = INSTRUMENTATION,
) -> dict:
    """Monte Carlo of the virtual identification flight for each flight condition."""
    conditions = conditions or default_conditions()
    out = {"conditions": [], "rows": []}
    for cfg in conditions:
        truth, _, _ = linearise_pitch(Mini2Vehicle(params), cfg.airspeed)
        samples = _map(identify_one, [(cfg, s, params, tuple(configs)) for s in range(n_seeds)],
                       workers)  # fmt: skip
        out["conditions"].append({"excitation": asdict(cfg), "truth": asdict(truth),
                                  "omega_ref": truth.omega_ref})  # fmt: skip
        out["rows"] += summarise_sysid(samples, truth, configs, cfg.w20, cfg.label)
    out["n_seeds"] = n_seeds
    out["imu_noise"] = asdict(ImuNoise())
    return out


def default_forward_config() -> ExcitationConfig:
    """5 m/s level flight in Normal mode (stick trim + the same orthogonal multisines)."""
    return ExcitationConfig(airspeed=5.0, mode="N", stick_rms=0.03, label="level_5ms")


def default_conditions() -> tuple[ExcitationConfig, ...]:
    """Main conditions (calm hover, calm 5 m/s) and two sensitivities.

    ``hover_turbulent``: light turbulence (W20 = 3 m/s) as unmeasured disturbance;
    ``level_5ms_lowband``: motor excitation kept below 3 Hz (0.6 x the 10 Hz Nyquist).
    """
    hover = ExcitationConfig()
    fwd = default_forward_config()
    return (
        hover,
        fwd,
        replace(hover, w20=3.0, label="hover_turbulent"),
        replace(fwd, motor_harmonics=tuple(range(3, 61, 2)), label="level_5ms_lowband"),
    )


__all__ = [
    "DERIVATIVES",
    "INSTRUMENTATION",
    "ExcitationConfig",
    "ExcitedAutopilot",
    "ExcitedVehicle",
    "ImuNoise",
    "Multisine",
    "PitchDerivatives",
    "SweepConfig",
    "fit_power_curve",
    "fly_excitation",
    "identify_pitch",
    "integrated_autocorr_time",
    "linearise_pitch",
    "make_measurements",
    "mean_and_sem",
    "run_sysid_study",
    "run_vbe_study",
    "stick_for_speed",
    "true_vbe",
    "vbe_from_fit",
]
