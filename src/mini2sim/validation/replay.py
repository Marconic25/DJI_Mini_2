"""Log replay: drive the simulator with the *recorded* sticks and modes of a flight.

The identified vehicle model (:class:`~mini2sim.vehicle.params.VehicleParams`) is flown with the
pilot's stick history of a held-out flight and its response (position, velocity, attitude,
battery) is compared with what the aircraft logged.

Replay types
------------
``window_s=None``
    *Open-loop full-horizon replay*: the state is initialised from the first airborne sample
    and then propagated for the whole flight.  Errors grow without bound (the simulator is not
    fed back with measurements, wind is unknown, ...).
``window_s=H``
    *Windowed replay*: every ``H`` seconds the simulator is re-initialised from the log (position,
    velocity, attitude, state of charge) and run for ``H`` seconds.  The error as a function of the
    time since the last re-initialisation (the *horizon*) characterises how fast the model drifts
    from the aircraft and is what the validation requirements are written against.

Initial condition
-----------------
Position, velocity and Euler angles come from the log (optionally a local linear least-squares
fit over the first ``init_samples`` samples, which averages measurement noise), the body rates
are zero and the motor speeds are the hover trim.  The equivalent autopilot is *warm-started*
(:class:`WarmStartAutopilot`): its velocity-loop integrators are set to the values that hold the
logged velocity against the modelled drag, otherwise a mid-flight re-initialisation would start
with an artificial braking transient (the integrator is what supplies the thrust that balances
the drag).  Disable with ``warm_start=False`` for diagnostics.

Wind
----
The simulator is fed a constant wind estimate (``wind=(north, east[, down])`` [m/s], e.g. from
:mod:`mini2sim.sysid`) or any model with ``velocity_ned(t, pos)``.  Turbulence and gusts of the
real flight are *not* known and are the main source of replay error besides parameter errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mini2sim.core.quaternion import euler_to_quat, quat_to_dcm, wrap_angle
from mini2sim.env.wind import ConstantWind
from mini2sim.logs.schema import validate_flight_log
from mini2sim.sim.inputs import Schedule
from mini2sim.sim.plant import N_STATE, SOC
from mini2sim.sim.simulator import Simulator
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.aero import airframe_force_moment
from mini2sim.vehicle.autopilot import EquivalentAutopilot
from mini2sim.vehicle.params import G0, RHO0, VehicleParams

#: compared signals (log column names; the simulated frame uses the same names)
SIGNALS: tuple[str, ...] = (
    "pos_n",
    "pos_e",
    "pos_d",
    "vel_n",
    "vel_e",
    "vel_d",
    "roll",
    "pitch",
    "yaw",
    "batt_soc",
    "batt_voltage",
)
_STICKS = ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw")


# ---------------------------------------------------------------------------- autopilot warm start
class WarmStartAutopilot(EquivalentAutopilot):
    """Equivalent autopilot whose velocity-loop integrators start at the steady-state values.

    For the I-P loop ``a_cmd = Ki I - Kp v`` the integral that holds the velocity ``v`` against
    the airframe force ``F`` (zero acceleration: thrust vector ``= -F - m g``, i.e.
    ``a_cmd = -F / m``) is ``I = (a_cmd + Kp v) / Ki``.  ``F`` is evaluated with the vehicle's own
    airframe model at the initial air-relative velocity and the hover rotor speed.
    """

    def __init__(self, params: VehicleParams, mixer=None, wind_ned=(0.0, 0.0, 0.0), rho=RHO0):
        super().__init__(params, mixer)
        self._wind0 = np.asarray(wind_ned, dtype=float).reshape(3)
        self._rho0 = float(rho)

    def reset(self, state: np.ndarray | None = None) -> None:
        super().reset(state)
        if state is None:
            return
        x = np.asarray(state, dtype=float)
        p, ap = self.p, self.ap
        rot = quat_to_dcm(x[6:10])
        v_ned = rot @ x[3:6]
        v_rel = x[3:6] - rot.T @ self._wind0
        w_h = np.sqrt(p.mass * G0 / (4.0 * p.rotor.kt * self._rho0 / RHO0))
        f_body, _ = airframe_force_moment(v_rel, self._rho0, np.full(4, w_h), p.aero, p.rotor)
        a_cmd = -(rot @ f_body) / p.mass
        kp_h, ki_h = 2 * ap.vel_h_zeta * ap.vel_h_wn, ap.vel_h_wn**2
        kp_v, ki_v = 2 * ap.vel_v_zeta * ap.vel_v_wn, ap.vel_v_wn**2
        self.set_velocity_integrators(
            (a_cmd[:2] + kp_h * v_ned[:2]) / ki_h,
            float((a_cmd[2] + kp_v * v_ned[2]) / ki_v),
        )


class _WarmVehicle(Mini2Vehicle):
    """:class:`Mini2Vehicle` whose autopilot is a :class:`WarmStartAutopilot`."""

    def __init__(self, params, wind_ned, rho):
        super().__init__(params)
        self._warm = (wind_ned, rho)

    def make_autopilot(self) -> EquivalentAutopilot:
        return WarmStartAutopilot(self.params, self.mixer, *self._warm)


# ---------------------------------------------------------------------------- result container
@dataclass
class ReplayResult:
    """Simulated and logged signals at the compared log samples.

    Attributes
    ----------
    t : log time of every compared sample [s].
    sim, ref : DataFrames with the columns :data:`SIGNALS` (simulation / log) plus ``t``.
    horizon : time since the last (re-)initialisation of each sample [s].
    window : index of the replay window of each sample.
    window_s : window length, ``None`` for full-horizon replay.
    window_starts : log time of each window start.
    """

    t: np.ndarray
    sim: pd.DataFrame
    ref: pd.DataFrame
    horizon: np.ndarray
    window: np.ndarray
    window_s: float | None
    window_starts: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def error(self) -> pd.DataFrame:
        """``sim - ref`` per signal (yaw wrapped), with the extra columns ``horizon``, ``window``,
        ``pos_h`` / ``vel_h`` (horizontal error norms) and ``t``."""
        e = pd.DataFrame({"t": self.t})
        for c in SIGNALS:
            d = self.sim[c].to_numpy() - self.ref[c].to_numpy()
            e[c] = wrap_angle(d) if c == "yaw" else d
        e["pos_h"] = np.hypot(e["pos_n"], e["pos_e"])
        e["vel_h"] = np.hypot(e["vel_n"], e["vel_e"])
        e["horizon"] = self.horizon
        e["window"] = self.window
        return e


# ---------------------------------------------------------------------------- helpers
def _wind_model(wind):
    if wind is None:
        return None, np.zeros(3)
    if hasattr(wind, "velocity_ned"):
        return wind, np.asarray(wind.velocity_ned(0.0, np.zeros(3)), dtype=float)
    w = np.asarray(wind, dtype=float).ravel()
    ned = np.array([w[0], w[1], w[2] if w.size > 2 else 0.0])
    return ConstantWind(ned), ned


def _modes(df: pd.DataFrame) -> list[str]:
    out: list[str] = []
    last = "N"
    for m in df["flight_mode"].to_numpy():
        if m in ("C", "N", "S"):
            last = str(m)
        out.append(last)
    return out


def _airborne_range(df: pd.DataFrame) -> tuple[int, int]:
    fly = df["is_flying"].to_numpy(dtype=bool)
    if not fly.any():
        raise ValueError("log has no airborne samples")
    idx = np.flatnonzero(fly)
    return int(idx[0]), int(idx[-1])


def _initial_fit(df: pd.DataFrame, i0: int, n: int) -> dict[str, float]:
    """Log state at sample ``i0``.

    ``n = 1``: the sample itself (Euler rates zero).  ``n >= 3``: local linear least-squares fit
    over ``n`` samples centred on ``i0`` (clipped at the ends of the log), evaluated at ``t0``;
    the slopes of the attitude angles give the initial Euler rates.
    """
    m = max((n - 1) // 2, 0)
    lo, hi = max(i0 - m, 0), min(i0 + m + 1, len(df))
    t = df["t"].to_numpy(dtype=float)[lo:hi] - float(df["t"].iloc[i0])
    out: dict[str, float] = {}
    for c in ("pos_n", "pos_e", "pos_d", "vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw"):
        v = df[c].to_numpy(dtype=float)[lo:hi]
        if c == "yaw":
            v = np.unwrap(v)
        if len(t) >= 3:
            slope, icpt = np.polyfit(t, v, 1)
            out[c] = float(icpt)
            if c in ("roll", "pitch", "yaw"):
                out[c + "_rate"] = float(slope)
        else:
            out[c] = float(df[c].iloc[i0])
            if c in ("roll", "pitch", "yaw"):
                out[c + "_rate"] = 0.0
    s = df["batt_soc"].to_numpy(dtype=float)[lo:hi] if "batt_soc" in df.columns else None
    soc = float(s[i0 - lo]) if s is not None and np.isfinite(s[i0 - lo]) else np.nan
    out["soc"] = soc if np.isfinite(soc) else 1.0
    return out


def _x0(sim: Simulator, st: dict[str, float]) -> np.ndarray:
    """Extended initial state from a log state dictionary."""
    x = np.zeros(N_STATE)
    x[0:3] = (st["pos_n"], st["pos_e"], st["pos_d"])
    q = euler_to_quat(st["roll"], st["pitch"], st["yaw"])
    x[6:10] = q
    vel = np.array([st["vel_n"], st["vel_e"], st["vel_d"]])
    x[3:6] = quat_to_dcm(q).T @ vel
    ph, th = st["roll"], st["pitch"]
    dph, dth, dps = st["roll_rate"], st["pitch_rate"], st["yaw_rate"]
    x[10:13] = (  # Euler rates -> body rates (3-2-1)
        dph - dps * np.sin(th),
        dth * np.cos(ph) + dps * np.sin(ph) * np.cos(th),
        -dth * np.sin(ph) + dps * np.cos(ph) * np.cos(th),
    )
    rho = sim.air_density(max(-st["pos_d"], 0.0))
    w_h, _ = sim.vehicle.hover_trim(rho)
    x[13:17] = w_h
    x[SOC] = st["soc"]
    return x


# ---------------------------------------------------------------------------- replay
def replay(
    log: pd.DataFrame,
    params: VehicleParams,
    wind=None,
    window_s: float | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    init_samples: int = 5,
    warm_start: bool = True,
    stick_delay_s: float = 0.0,
    home_altitude: float = 0.0,
    atmosphere_dT: float = 0.0,  # noqa: N803
    min_window_s: float = 1.0,
    simulator_kwargs: dict | None = None,
) -> ReplayResult:
    """Replay the sticks and modes of ``log`` through the simulator with ``params``.

    Parameters
    ----------
    log
        canonical, uniformly sampled flight log (:func:`mini2sim.logs.preprocess.preprocess`).
    params
        vehicle model (e.g. :func:`mini2sim.sysid.to_vehicle_params`).
    wind
        ``None`` (calm), ``(north, east[, down])`` in m/s (the wind the air moves *towards*), or
        a wind model with ``velocity_ned(t, pos)``.
    window_s
        ``None``: one open-loop replay of the whole airborne part.  Otherwise the replay is
        re-initialised from the log every ``window_s`` seconds (last partial window kept when it
        is at least ``min_window_s`` long).
    t_start, t_end
        restrict the replayed part of the log (default: first to last airborne sample).
    init_samples
        number of samples of the local linear fit (centred on the window start) that provides
        the initial state and body rates (1 = the sample itself, rates zero); >= 3 averages the
        measurement noise of the log.
    warm_start
        initialise the autopilot integrators at the steady-state values (see module docstring).
    stick_delay_s
        the simulator sees the stick history delayed by this time (log latency compensation).
    """
    validate_flight_log(log)
    t = log["t"].to_numpy(dtype=float)
    dts = np.diff(t)
    if np.ptp(dts) > 0.05 * np.median(dts):
        raise ValueError("log is not uniformly sampled; use mini2sim.logs.preprocess first")
    dt_log = float(np.median(dts))
    i_a, i_b = _airborne_range(log)
    if t_start is not None:
        i_a = max(i_a, int(np.searchsorted(t, t_start - 1e-9)))
    if t_end is not None:
        i_b = min(i_b, int(np.searchsorted(t, t_end + 1e-9, side="right")) - 1)
    if i_b - i_a < 2:
        raise ValueError("replay range has fewer than three samples")

    wind_model, wind_ned = _wind_model(wind)
    sticks = np.nan_to_num(log[list(_STICKS)].to_numpy(dtype=float))
    modes = _modes(log)

    # window boundaries as sample indices
    if window_s is None:
        bounds = [(i_a, i_b)]
    else:
        n_w = max(int(round(window_s / dt_log)), 1)
        bounds = []
        i = i_a
        while i < i_b:
            j = min(i + n_w, i_b)
            if (j - i) * dt_log >= min_window_s - 1e-9:
                bounds.append((i, j))
            i = j
        if not bounds:
            raise ValueError("replay range shorter than min_window_s")

    # one simulator (vehicle build, battery tables) reused for every window
    skw = dict(simulator_kwargs or {})
    rho0 = float(
        Simulator(Mini2Vehicle(params), home_altitude=home_altitude).air_density(
            max(-float(log["pos_d"].iloc[i_a]), 0.0)
        )
    )
    veh = _WarmVehicle(params, wind_ned, rho0) if warm_start else Mini2Vehicle(params)
    sim = Simulator(
        veh, wind=wind_model, atmosphere_dT=atmosphere_dT, home_altitude=home_altitude, **skw
    )
    period = sim.substeps * sim.dt

    sim_rows: list[pd.DataFrame] = []
    ref_rows: list[pd.DataFrame] = []
    horizon: list[np.ndarray] = []
    window: list[np.ndarray] = []
    starts: list[float] = []
    for k, (i0, i1) in enumerate(bounds):
        st = _initial_fit(log, i0, init_samples)
        x0 = _x0(sim, st)
        t_rel = t[i0 : i1 + 1] - t[i0]
        # stick history seen by the simulator (optionally delayed); the schedule is evaluated at
        # the autopilot ticks, clamped at its ends
        sch = Schedule.from_table(t_rel + stick_delay_s, sticks[i0 : i1 + 1], modes[i0 : i1 + 1])
        dur = max(np.floor(t_rel[-1] / period + 1e-9) * period, period)
        res = sim.run(dur, sch, modes=sch.mode_at(np.arange(int(round(dur / period))) * period),
                      x0=x0, record_rate_hz=100.0)  # fmt: skip
        keep = t_rel <= dur + 1e-9
        # the last window sample (h = H) belongs to the next window as its h = 0, except at the end
        last = k == len(bounds) - 1
        sel = keep if last else keep & (np.arange(len(t_rel)) < len(t_rel) - 1)
        samp = res.sample(t_rel[sel])
        sim_df = pd.DataFrame({"t": t[i0 : i1 + 1][sel]})
        for c in SIGNALS:
            sim_df[c] = samp[c].to_numpy() if c in samp else np.nan
        # yaw of the simulation is wrapped to (-pi, pi]; keep it as is (errors are wrapped later)
        ref_df = log.iloc[i0 : i1 + 1].reindex(columns=["t", *SIGNALS]).iloc[np.flatnonzero(sel)]
        sim_rows.append(sim_df.reset_index(drop=True))
        ref_rows.append(ref_df.reset_index(drop=True))
        horizon.append(t_rel[sel])
        window.append(np.full(int(sel.sum()), k))
        starts.append(float(t[i0]))

    sim_all = pd.concat(sim_rows, ignore_index=True)
    ref_all = pd.concat(ref_rows, ignore_index=True)
    for c in SIGNALS:  # signals the log does not carry compare as NaN
        if c not in ref_all:
            ref_all[c] = np.nan
    return ReplayResult(
        t=sim_all["t"].to_numpy(),
        sim=sim_all,
        ref=ref_all,
        horizon=np.concatenate(horizon),
        window=np.concatenate(window),
        window_s=window_s,
        window_starts=np.asarray(starts),
        meta={
            "wind_ned": wind_ned.tolist(),
            "init_samples": init_samples,
            "warm_start": warm_start,
            "stick_delay_s": stick_delay_s,
            "n_windows": len(bounds),
            "params_name": params.name,
        },
    )


def replay_horizons(
    log: pd.DataFrame,
    params: VehicleParams,
    wind=None,
    horizons: Sequence[float | None] = (5.0, 10.0, 20.0, None),
    **kwargs,
) -> dict[float | None, ReplayResult]:
    """Replay for several window lengths (``None`` = full open-loop horizon)."""
    return {h: replay(log, params, wind, window_s=h, **kwargs) for h in horizons}
