"""Fixed-step 6-DoF simulator of the DJI Mini 2 with the equivalent autopilot.

Architecture (see ``docs/simulator.md``)::

    sticks/mode schedule --> EquivalentAutopilot (zero-order hold, f_ap) --> motor cmds
                                         ^                                      |
                              true state |                                      v
        wind(t, pos), ISA rho(h) --> plant derivative (RK4, dt) --> state (13 rigid body
                                                                       + 4 motor speeds
                                                                       + soc + E_el)

Loop timing
-----------
The physics step ``dt`` (default 2 ms) must divide the autopilot period
``1 / autopilot_rate_hz`` an integer number of times (default 125 Hz = 8 ms = 4 physics
steps; 250 Hz = 2 steps also works, 200 Hz would be 2.5 steps and is rejected).  At every
autopilot tick the controller reads the true state and computes the four motor speed
commands, which are held constant (zero-order hold) until the next tick.  Air density
(ISA at ``home_altitude - pos_d`` with offset ``atmosphere_dT``, refreshed at
``density_update_hz``) and the wind vector at the vehicle position are sampled at the
autopilot tick and held across the physics sub-steps (error ``O(T_ap |dwind/dt|)``,
negligible for the smooth Dryden / shear models).  The default 125 Hz is a speed /
accuracy compromise: the autopilot dominates run time, and 250 Hz changes a 10 m/s step
response by < 0.3 % of the speed (see ``docs/simulator.md``).

Ground model
------------
The ground is the plane ``pos_d = 0`` (take-off point; flat terrain).  After every
physics step, if ``pos_d >= 0`` the vehicle is in contact.  If the rotors cannot lift
the weight (``sum T_i <= m g``) the vehicle is *parked*: ``pos_d = 0``, body velocity
and rates are zeroed, roll and pitch are levelled (yaw is kept) -- an infinite-friction
landing-gear idealisation with no bounce.  If thrust exceeds the weight (take-off) the
vehicle is only prevented from sinking (the downward NED velocity is clamped to zero,
``pos_d = 0``) and is free to lift off.  ``is_flying`` is the negation of the contact
flag.  The autopilot is unaware of the ground; its integrators wind up while parked.

Integration
-----------
Classical RK4 on the 19-element state (rigid body, motors, soc, drawn energy) with
quaternion renormalisation after every step.  Two evaluation paths exist for the
derivative: the fused scalar implementation (:class:`~mini2sim.sim.plant.FusedPlant`,
default, ~12x faster) and the reference composition of ``Mini2Vehicle.forces_moments``
and ``core.eom.rigid_body_derivative`` (``fused=False``); they agree to rounding.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from mini2sim.core.quaternion import euler_to_quat, quat_to_dcm, quat_to_euler
from mini2sim.env.atmosphere import atmosphere
from mini2sim.logs.schema import validate_flight_log
from mini2sim.vehicle import Mini2Vehicle, Sticks
from mini2sim.vehicle.params import RHO0, params_to_dict

from .battery import BatteryModel
from .inputs import AXES, Schedule
from .plant import ENERGY, N_STATE, SOC, FusedPlant

StickInput = Schedule | Callable[[float], Sticks | Sequence[float]] | None
ModeInput = str | Callable[[float], str] | Sequence[str] | None


def _wind_models(wind) -> list:
    if wind is None:
        return []
    if hasattr(wind, "models"):
        out = []
        for m in wind.models:
            out += _wind_models(m)
        return out
    return [wind]


@dataclass
class SimResult:
    """Output of :meth:`Simulator.run`.

    Attributes
    ----------
    truth : full-rate truth DataFrame (columns described in ``docs/simulator.md``):
        time, NED position / ground velocity, body velocity, quaternion, body rates,
        Euler angles, motor speeds, sticks, mode, ground-contact flag, wind, air
        density, airspeed, electrical power, battery current / voltage / soc, drawn energy.
    meta : run metadata (timing, vehicle parameters as plain dict, seeds, ...).
    """

    truth: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)
    _battery: BatteryModel | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ properties
    @property
    def duration(self) -> float:
        return float(self.truth["t"].iloc[-1])

    @property
    def final_state(self) -> np.ndarray:
        """Last extended state vector (19,) (can seed the next run)."""
        return self.meta["final_state"].copy()

    # ------------------------------------------------------------------ resampling
    def sample(self, t: np.ndarray) -> pd.DataFrame:
        """Truth at arbitrary times ``t`` (clipped to the run): linear for continuous
        quantities, SLERP for attitude, zero-order hold for modes and contact flags."""
        tr = self.truth
        tt = tr["t"].to_numpy()
        t = np.clip(np.asarray(t, dtype=float), tt[0], tt[-1])
        out: dict[str, np.ndarray] = {"t": t}
        lin = [
            "pos_n", "pos_e", "pos_d", "vel_n", "vel_e", "vel_d",
            "rc_pitch", "rc_roll", "rc_throttle", "rc_yaw",
            "batt_current", "batt_voltage", "batt_soc", "p_el", "wind_n", "wind_e", "wind_d",
            "rho", "airspeed",
        ]  # fmt: skip
        for c in lin:
            out[c] = np.interp(t, tt, tr[c].to_numpy())
        quat = tr[["q0", "q1", "q2", "q3"]].to_numpy()
        rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
        qs = Slerp(tt, rot)(t).as_quat()[:, [3, 0, 1, 2]]
        eul = quat_to_euler(qs)
        out["roll"], out["pitch"], out["yaw"] = eul[:, 0], eul[:, 1], eul[:, 2]
        idx = np.clip(np.searchsorted(tt, t + 1e-9, side="right") - 1, 0, tt.size - 1)
        out["flight_mode"] = tr["flight_mode"].to_numpy()[idx]
        out["on_ground"] = tr["on_ground"].to_numpy()[idx]
        return pd.DataFrame(out)

    def to_flight_log(self, rate_hz: float = 10.0) -> pd.DataFrame:
        """Canonical, noise-free :class:`~mini2sim.logs.schema` flight log at ``rate_hz``.

        Samples are taken at ``t = k / rate_hz`` (``k = 0, 1, ...``) up to the end of
        the run.  Sticks are the commanded values (unquantised); the battery columns are
        the model outputs.  ``attrs`` carry ``source='synthetic'`` and the truth parameters.
        """
        n = int(math.floor(self.duration * rate_hz + 1e-9)) + 1
        t = np.arange(n) / rate_hz
        s = self.sample(t)
        df = pd.DataFrame(
            {
                "t": t,
                "pos_n": s["pos_n"], "pos_e": s["pos_e"], "pos_d": s["pos_d"],
                "vel_n": s["vel_n"], "vel_e": s["vel_e"], "vel_d": s["vel_d"],
                "roll": s["roll"], "pitch": s["pitch"], "yaw": s["yaw"],
                "rc_roll": s["rc_roll"], "rc_pitch": s["rc_pitch"],
                "rc_throttle": s["rc_throttle"], "rc_yaw": s["rc_yaw"],
                "batt_voltage": s["batt_voltage"],
                "batt_current": s["batt_current"],
                "batt_soc": np.clip(s["batt_soc"], 0.0, 1.0),
                "flight_mode": s["flight_mode"].astype(object),
                "is_flying": ~s["on_ground"].to_numpy(dtype=bool),
            }
        )  # fmt: skip
        df.attrs.update(self.log_attrs(rate_hz))
        return validate_flight_log(df)

    def log_attrs(self, rate_hz: float) -> dict[str, Any]:
        """``DataFrame.attrs`` of a synthetic log produced from this run."""
        return {
            "source": "synthetic",
            "aircraft": "DJI Mini 2 (simulated)",
            "home_lat": float("nan"),
            "home_lon": float("nan"),
            "home_alt": float(self.meta.get("home_altitude", float("nan"))),
            "sample_rate": float(rate_hz),
            "truth_params": self.meta.get("truth_params", {}),
        }


class Simulator:
    """6-DoF Mini 2 simulator (see module docstring).

    Parameters
    ----------
    vehicle : :class:`~mini2sim.vehicle.Mini2Vehicle` (default: nominal parameters).
    wind : wind model with ``velocity_ned(t, pos_ned)`` (``mini2sim.env.wind``) or None.
        Stateful models (Dryden) are reset at the start of every :meth:`run`, so a run
        is reproducible.
    atmosphere_dT : ISA temperature offset [K].
    dt : physics step [s] (RK4).
    autopilot_rate_hz : controller rate; ``1 / (autopilot_rate_hz * dt)`` must be an
        integer (default 125 Hz = 4 physics steps of 2 ms).
    home_altitude : altitude of the take-off point above MSL [m] (ISA density source).
    fused : use the fast scalar plant derivative (default) or the reference composition.
    """

    def __init__(
        self,
        vehicle: Mini2Vehicle | None = None,
        wind=None,
        atmosphere_dT: float = 0.0,  # noqa: N803
        dt: float = 0.002,
        autopilot_rate_hz: float = 125.0,
        home_altitude: float = 0.0,
        fused: bool = True,
        density_update_hz: float = 20.0,
    ):
        self.vehicle = vehicle or Mini2Vehicle()
        self.wind = wind
        self.dT = float(atmosphere_dT)
        self.dt = float(dt)
        self.autopilot_rate_hz = float(autopilot_rate_hz)
        self.home_altitude = float(home_altitude)
        self.density_update_hz = float(density_update_hz)
        self.fused = fused
        sub = 1.0 / (self.autopilot_rate_hz * self.dt)
        if abs(sub - round(sub)) > 1e-6 or round(sub) < 1:
            raise ValueError("1 / (autopilot_rate_hz * dt) must be a positive integer")
        self.substeps = int(round(sub))
        self.battery = BatteryModel(self.vehicle.params.battery)
        self.plant = FusedPlant(self.vehicle, self.battery)

    # ------------------------------------------------------------------ initial state
    def air_density(self, height: float) -> float:
        """ISA density [kg/m^3] at ``height`` above the take-off point."""
        return float(atmosphere(self.home_altitude + height, self.dT).rho)

    def initial_state(
        self,
        height: float = 10.0,
        pos_ne: Sequence[float] = (0.0, 0.0),
        yaw: float = 0.0,
        vel_ned: Sequence[float] = (0.0, 0.0, 0.0),
        soc: float = 1.0,
        on_ground: bool = False,
    ) -> np.ndarray:
        """Extended state in hover trim at ``height`` m (or parked on the ground).

        Motor speeds are the hover trim for the local density; with ``on_ground=True``
        (or ``height = 0``) the vehicle is parked with idle motors.
        """
        rho = self.air_density(height)
        w_h, _ = self.vehicle.hover_trim(rho)
        x = np.zeros(N_STATE)
        x[0:2] = pos_ne
        parked = on_ground or height <= 0.0
        x[2] = 0.0 if parked else -height
        q = euler_to_quat(0.0, 0.0, yaw)
        x[6:10] = q
        x[3:6] = quat_to_dcm(q).T @ np.asarray(vel_ned, dtype=float)
        x[13:17] = self.vehicle.params.motor.omega_min if parked else w_h
        x[SOC] = soc
        return x

    # ------------------------------------------------------------------ helpers
    def _reset_wind(self) -> None:
        for m in _wind_models(self.wind):
            if hasattr(m, "reset"):
                m.reset()

    def _inputs_on_grid(
        self, sticks: StickInput, modes: ModeInput, n_ctrl: int, t_ctrl: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        if sticks is None:
            stk = np.zeros((n_ctrl, 4))
        elif isinstance(sticks, Schedule):
            stk = sticks.sample(t_ctrl)
        else:
            stk = np.array([tuple(sticks(float(t))) for t in t_ctrl], dtype=float)
        stk = np.clip(stk, -1.0, 1.0)
        if modes is None:
            modes = sticks.mode_at(t_ctrl) if isinstance(sticks, Schedule) else "N"
        if isinstance(modes, str):
            mode_list = [modes] * n_ctrl
        elif callable(modes):
            mode_list = [str(modes(float(t))) for t in t_ctrl]
        else:
            mode_list = list(modes)
            if len(mode_list) != n_ctrl:
                raise ValueError("per-tick mode list must match the number of autopilot ticks")
        bad = set(mode_list) - set(self.vehicle.params.autopilot.modes)
        if bad:
            raise ValueError(f"unknown flight modes {bad}")
        return stk, mode_list

    # ------------------------------------------------------------------ run
    def run(
        self,
        t_end: float,
        sticks: StickInput = None,
        modes: ModeInput = None,
        x0: np.ndarray | None = None,
        record_rate_hz: float | None = None,
        truth_params: dict | None = None,
    ) -> SimResult:
        """Simulate ``t_end`` seconds and return a :class:`SimResult`.

        Parameters
        ----------
        sticks : :class:`~mini2sim.sim.inputs.Schedule`, callable ``t -> Sticks``
            (evaluated at the autopilot ticks) or None (all centred).
        modes : mode string, callable ``t -> mode``, per-tick list, or None (taken from
            the schedule if it is a :class:`Schedule`, else ``'N'``).
        x0 : initial extended state (19,); default hover at 10 m (:meth:`initial_state`).
        record_rate_hz : truth sampling rate; default = physics rate. Must divide
            ``1 / dt`` (the truth samples are the states at the start of physics steps).
        """
        dt, sub = self.dt, self.substeps
        t_ctrl_step = sub * dt
        n_ctrl = int(round(t_end / t_ctrl_step))
        if n_ctrl < 1 or abs(n_ctrl * t_ctrl_step - t_end) > 1e-6:
            raise ValueError("t_end must be a positive multiple of the autopilot period")
        n_steps = n_ctrl * sub
        rec_every = 1
        if record_rate_hz is not None:
            r = 1.0 / (record_rate_hz * dt)
            if abs(r - round(r)) > 1e-6 or round(r) < 1:
                raise ValueError("1 / (record_rate_hz * dt) must be a positive integer")
            rec_every = int(round(r))
        t_ctrl = np.arange(n_ctrl) * t_ctrl_step
        stk, mode_list = self._inputs_on_grid(sticks, modes, n_ctrl, t_ctrl)

        x = self.initial_state() if x0 is None else np.asarray(x0, dtype=float).copy()
        if x.shape != (N_STATE,):
            raise ValueError(f"x0 must have {N_STATE} elements")
        x[6:10] /= np.linalg.norm(x[6:10])
        ap = self.vehicle.make_autopilot()
        ap.reset(x[:13])
        self._reset_wind()

        fused = self.fused
        deriv = self.plant.derivative if fused else self.plant.derivative_reference
        plant = self.plant
        mass_g = self.vehicle.mass * 9.80665
        clip_cmd = plant.clip_command
        zero3 = np.zeros(3)
        wind_model = self.wind

        n_rec = (n_steps + rec_every - 1) // rec_every + 1
        X = np.empty((n_rec, N_STATE))
        RC = np.empty((n_rec, 4))
        WIND = np.empty((n_rec, 3))
        RHO = np.empty(n_rec)
        GND = np.zeros(n_rec, dtype=bool)
        MODE = np.empty(n_rec, dtype=np.int8)
        mode_code = {"C": 0, "N": 1, "S": 2}
        irec = 0
        step_idx = 0
        parked = bool(x[2] >= 0.0)
        rho = self.air_density(-x[2])
        rho_every = max(1, int(round(1.0 / (self.density_update_hz * t_ctrl_step))))
        h6 = dt / 6.0
        hh = 0.5 * dt

        for k in range(n_ctrl):
            t = k * t_ctrl_step
            if k % rho_every == 0:
                rho = self.air_density(-x[2])
            wind = zero3 if wind_model is None else np.asarray(wind_model.velocity_ned(t, x[:3]))
            row = stk[k]
            cmd = clip_cmd(ap.step(t_ctrl_step, x[:13], Sticks(*row.tolist()), mode_list[k], rho))
            mcode = mode_code[mode_list[k][0]]  # "N0" (camera-level variant) is logged as "N"
            for _ in range(sub):
                if step_idx % rec_every == 0:
                    X[irec] = x
                    RC[irec] = row
                    WIND[irec] = wind
                    RHO[irec] = rho
                    GND[irec] = parked
                    MODE[irec] = mcode
                    irec += 1
                k1 = deriv(x, cmd, wind, rho)
                k2 = deriv(x + hh * k1, cmd, wind, rho)
                k3 = deriv(x + hh * k2, cmd, wind, rho)
                k4 = deriv(x + dt * k3, cmd, wind, rho)
                x = x + h6 * (k1 + 2.0 * (k2 + k3) + k4)
                x[6:10] /= math.sqrt(x[6] * x[6] + x[7] * x[7] + x[8] * x[8] + x[9] * x[9])
                if x[2] >= 0.0:
                    parked = self._ground_contact(x, rho, mass_g)
                else:
                    parked = False
                step_idx += 1
        # final sample (state after the last step)
        if step_idx % rec_every == 0:
            X[irec] = x
            RC[irec] = row
            WIND[irec] = wind
            RHO[irec] = rho
            GND[irec] = parked
            MODE[irec] = mcode
            irec += 1
        X, RC, WIND, RHO, GND, MODE = (a[:irec] for a in (X, RC, WIND, RHO, GND, MODE))

        truth = self._truth_frame(X, RC, WIND, RHO, GND, MODE, dt * rec_every)
        meta: dict[str, Any] = {
            "dt": dt,
            "autopilot_rate_hz": self.autopilot_rate_hz,
            "t_end": t_end,
            "record_every": rec_every,
            "home_altitude": self.home_altitude,
            "atmosphere_dT": self.dT,
            "fused": fused,
            "final_state": x.copy(),
            "truth_params": {
                "vehicle": params_to_dict(self.vehicle.params),
                "sim": {
                    "dt": dt,
                    "autopilot_rate_hz": self.autopilot_rate_hz,
                    "atmosphere_dT": self.dT,
                    "home_altitude": self.home_altitude,
                },
                **(truth_params or {}),
            },
        }
        return SimResult(truth, meta, self.battery)

    # ------------------------------------------------------------------ ground model
    def _ground_contact(self, x: np.ndarray, rho: float, weight: float) -> bool:
        """Apply the ground model in place; return True if the vehicle is parked."""
        thrust = self.plant._kt * rho / RHO0 * float(np.dot(x[13:17], x[13:17]))
        q = x[6:10]
        if thrust <= weight:
            yaw = math.atan2(
                2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
            )
            x[2] = 0.0
            x[3:6] = 0.0
            x[10:13] = 0.0
            x[6:10] = euler_to_quat(0.0, 0.0, yaw)
            return True
        # take-off / hard landing under thrust: only stop the sink
        r_row2 = quat_to_dcm(q)[2]
        vd = float(r_row2 @ x[3:6])
        if vd > 0.0:
            x[3:6] -= vd * r_row2
        x[2] = 0.0
        return False

    # ------------------------------------------------------------------ outputs
    def _truth_frame(self, X, RC, WIND, RHO, GND, MODE, dt_rec) -> pd.DataFrame:
        n = X.shape[0]
        t = np.arange(n) * dt_rec
        q = X[:, 6:10]
        u, v, ww = X[:, 3], X[:, 4], X[:, 5]
        vn, ve, vd = np.einsum("nij,nj->in", quat_to_dcm(q), X[:, 3:6])  # body -> NED
        eul = quat_to_euler(q)
        # air-relative speed: |v_body - R^T wind| = |v_ned - wind|
        va = np.stack([vn, ve, vd], axis=1) - WIND
        p_el = np.array(
            [self.plant.electrical_power(X[i], WIND[i], RHO[i]) for i in range(n)], dtype=float
        )
        soc = X[:, SOC]
        cur = self.battery.current(soc, p_el)
        volt = self.battery.ocv(soc) - cur * self.battery.resistance
        mode_names = np.array(["C", "N", "S"], dtype=object)[MODE]
        return pd.DataFrame(
            {
                "t": t,
                "pos_n": X[:, 0], "pos_e": X[:, 1], "pos_d": X[:, 2],
                "vel_n": vn, "vel_e": ve, "vel_d": vd,
                "u": u, "v": v, "w": ww,
                "q0": q[:, 0], "q1": q[:, 1], "q2": q[:, 2], "q3": q[:, 3],
                "p": X[:, 10], "q": X[:, 11], "r": X[:, 12],
                "roll": eul[:, 0], "pitch": eul[:, 1], "yaw": eul[:, 2],
                "w1": X[:, 13], "w2": X[:, 14], "w3": X[:, 15], "w4": X[:, 16],
                "rc_pitch": RC[:, 0], "rc_roll": RC[:, 1],
                "rc_throttle": RC[:, 2], "rc_yaw": RC[:, 3],
                "flight_mode": mode_names,
                "on_ground": GND,
                "wind_n": WIND[:, 0], "wind_e": WIND[:, 1], "wind_d": WIND[:, 2],
                "airspeed": np.linalg.norm(va, axis=1),
                "rho": RHO,
                "p_el": p_el,
                "batt_current": cur,
                "batt_voltage": volt,
                "batt_soc": soc,
                "e_el": X[:, ENERGY],
            }
        )  # fmt: skip


__all__ = ["AXES", "SimResult", "Simulator"]
