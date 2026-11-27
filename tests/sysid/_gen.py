"""Quasi-steady physics generators for the identification tests (truth parameters known).

NOT the simulator.  Each generator returns a canonical flight log (10 Hz, noise and quantisation
like a DJI log) plus the dictionary of truth parameters used to build it.

* :func:`cruise_log`    -- cruise legs in chosen headings with wind: tilt from the force balance
  ``m g tan(tilt) = D(v_air)``, ``D = 1/2 rho CdA |v| v + k_lin v`` (aircraft regulates *ground*
  velocity), optional battery (voltage = OCV(soc) - R I, current from the electrical power).
* :func:`response_log`  -- stick steps through known first/second-order (optionally rate-limited)
  models of the closed-loop channels, integrated with a fine RK4 (independent of the estimator).
* :func:`hover_log`     -- hover with wind-induced tilt, position noise and battery decay.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "logs"))

from mini2sim.logs.schema import validate_flight_log  # noqa: E402

G = 9.80665
VMAX = {"C": 6.0, "N": 10.0, "S": 16.0}
LSB_V = 0.1  # GNSS velocity resolution of DJI logs [m/s]
LSB_ANG = np.deg2rad(0.1)


def wrap(x):
    return np.pi - np.mod(np.pi - x, 2 * np.pi)


@dataclass
class DragTruth:
    mass: float = 0.242
    rho: float = 1.225
    cda_x: float = 0.0065
    cda_y: float = 0.0080
    k_lin: float = 0.02
    tau: float = 0.8  # ground-velocity response of the autopilot [s]


@dataclass
class BatteryTruth:
    """OCV(soc) polynomial (V, highest power first would confuse: coefficients c0 + c1 s + ...)."""

    ocv: tuple = (6.55, 2.2, -2.4, 1.9)  # 2S: 6.55 V empty -> 8.25 V full
    r_int: float = 0.16  # ohm (pack)
    capacity_ah: float = 2.25
    p0: float = 24.0  # electrical power at zero air speed [W]
    p2: float = 0.0  # W / (m/s)^2
    p3: float = 0.012  # W / (m/s)^3
    soc0: float = 0.97
    with_current: bool = True
    #: optional air-speed -> electrical power [W] function replacing the polynomial
    power_fn: object = None

    def ocv_at(self, soc):
        return sum(c * np.asarray(soc) ** k for k, c in enumerate(self.ocv))

    def power(self, v_air):
        if self.power_fn is not None:
            return np.vectorize(self.power_fn, otypes=[float])(v_air)
        return self.p0 + self.p2 * v_air**2 + self.p3 * v_air**3


def _quant(x, lsb):
    return np.round(x / lsb) * lsb


def _finish(clean: pd.DataFrame, rng, noise: bool, att_noise=0.003, vel_noise=0.05) -> pd.DataFrame:
    df = clean.copy()
    n = len(df)
    if noise:
        for c in ("pos_n", "pos_e", "pos_d"):
            df[c] += rng.normal(0, 0.3, n)
        for c in ("vel_n", "vel_e", "vel_d"):
            df[c] = _quant(df[c] + rng.normal(0, vel_noise, n), LSB_V)
        for c in ("roll", "pitch"):
            df[c] = _quant(df[c] + rng.normal(0, att_noise, n), LSB_ANG)
        df["yaw"] = wrap(_quant(df["yaw"] + rng.normal(0, att_noise, n), LSB_ANG))
        for c in ("rc_roll", "rc_pitch", "rc_throttle", "rc_yaw"):
            df[c] = np.clip(np.round(df[c] * 660) / 660, -1, 1)  # exact stick, 11-bit quantised
    df.attrs.update(source="synthetic", aircraft="sysid test generator", sample_rate=10.0)
    return validate_flight_log(df)


def _blank(n: int, mode) -> pd.DataFrame:
    z = np.zeros(n)
    return pd.DataFrame(
        {
            "t": np.arange(n) * 0.1,
            "pos_n": z.copy(),
            "pos_e": z.copy(),
            "pos_d": np.full(n, -30.0),
            "vel_n": z.copy(),
            "vel_e": z.copy(),
            "vel_d": z.copy(),
            "roll": z.copy(),
            "pitch": z.copy(),
            "yaw": z.copy(),
            "rc_roll": z.copy(),
            "rc_pitch": z.copy(),
            "rc_throttle": z.copy(),
            "rc_yaw": z.copy(),
            "flight_mode": np.asarray(mode, dtype=object),
            "is_flying": np.ones(n, dtype=bool),
        }
    )


def drag_accel(v_air_body, t: DragTruth):
    u, v = v_air_body
    return (
        np.array(
            [
                0.5 * t.rho * t.cda_x * abs(u) * u + t.k_lin * u,
                0.5 * t.rho * t.cda_y * abs(v) * v + t.k_lin * v,
            ]
        )
        / t.mass
    )


def _battery_series(bt: BatteryTruth, v_air: np.ndarray, rng, noise: bool, dt=0.1):
    """Integrate soc, voltage and current for a given air-speed history."""
    n = len(v_air)
    soc = np.zeros(n)
    volt = np.zeros(n)
    cur = np.zeros(n)
    s = bt.soc0
    for k in range(n):
        p = bt.power(v_air[k])
        ocv = float(bt.ocv_at(s))
        # R I^2 - OCV I + P = 0  ->  smaller root
        i = (ocv - np.sqrt(ocv**2 - 4 * bt.r_int * p)) / (2 * bt.r_int)
        soc[k], volt[k], cur[k] = s, ocv - bt.r_int * i, i
        s -= i * dt / 3600.0 / bt.capacity_ah
    return soc, volt, cur


def cruise_log(
    legs: list[tuple[float, float, str]],
    wind: tuple[float, float] = (0.0, 0.0),
    truth: DragTruth | None = None,
    battery: BatteryTruth | None = None,
    seed: int = 0,
    noise: bool = True,
    leg_dur: float = 14.0,
    rest_dur: float = 8.0,
    lead_in: float = 12.0,
    trim: tuple[float, float] = (0.0, 0.0),
):
    """Cruise legs ``(heading_deg, rc_pitch, mode)``; returns ``(log, truth_dict)``.

    ``trim`` = (roll, pitch) sensor offset [rad] added to the logged attitude.
    """
    tr = truth or DragTruth()
    rng = np.random.default_rng(seed)
    w = np.asarray(wind, dtype=float)
    plan = [(None, 0.0, "N", lead_in)]
    for hd, amp, mode in legs:
        plan += [(hd, amp, mode, leg_dur), (None, 0.0, mode, rest_dur)]
    n = int(round(sum(p[3] for p in plan) / 0.1))
    df = _blank(n, ["N"] * n)
    a = np.exp(-0.1 / tr.tau)
    vg = np.zeros(2)
    psi = 0.0
    k = 0
    vair = np.zeros(n)
    arr = {c: np.zeros(n) for c in ("vel_n", "vel_e", "roll", "pitch", "yaw", "rc_pitch")}
    modes = np.empty(n, dtype=object)
    for hd, amp, mode, dur in plan:
        m = int(round(dur / 0.1))
        if hd is not None:
            psi = np.deg2rad(hd)
        c, s = np.cos(psi), np.sin(psi)
        rot = np.array([[c, -s], [s, c]])
        vcmd = amp * VMAX[mode] * np.array([c, s])
        for _ in range(m):
            ag = (vcmd - vg) / tr.tau
            va_ned = vg - w
            d_b = drag_accel(rot.T @ va_ned, tr)
            at_b = rot.T @ ag + d_b  # thrust specific force in the heading frame
            pitch = -np.arctan(at_b[0] / G)
            roll = np.arctan(at_b[1] * np.cos(pitch) / G)
            arr["vel_n"][k], arr["vel_e"][k] = vg
            arr["roll"][k], arr["pitch"][k] = roll + trim[0], pitch + trim[1]
            arr["yaw"][k], arr["rc_pitch"][k], modes[k] = wrap(psi), amp, mode
            vair[k] = np.linalg.norm(va_ned)
            vg = a * vg + (1 - a) * vcmd
            k += 1
    for c, v in arr.items():
        df[c] = v
    df["flight_mode"] = modes
    df["pos_n"] = np.cumsum(arr["vel_n"]) * 0.1
    df["pos_e"] = np.cumsum(arr["vel_e"]) * 0.1
    clean = df.copy()
    tdict = {"drag": tr, "wind": tuple(w), "trim": trim}
    if battery is not None:
        soc, volt, cur = _battery_series(battery, vair, rng, noise)
        clean["batt_soc"], clean["batt_voltage"], clean["batt_current"] = soc, volt, cur
        tdict["battery"] = battery
    out = _finish(clean, rng, noise)
    if battery is not None:
        nn = len(out)
        out["batt_voltage"] = clean["batt_voltage"] + (rng.normal(0, 0.01, nn) if noise else 0)
        out["batt_soc"] = (
            np.clip(np.round(clean["batt_soc"] * 100) / 100, 0, 1) if noise else clean["batt_soc"]
        )
        if battery.with_current:
            out["batt_current"] = clean["batt_current"] + (rng.normal(0, 0.05, nn) if noise else 0)
        else:
            out = out.drop(columns=["batt_current"])
    return out, tdict


def standard_legs(modes=("N",), amps=(0.25, 0.5, 0.75, 1.0), headings=(0.0, 180.0), pairs=1):
    """Out-and-back legs per amplitude (opposite headings), ``pairs`` repetitions."""
    legs = []
    for mode in modes:
        for amp in amps if mode == "N" else (0.5, 1.0):
            for _ in range(pairs):
                for hd in headings:
                    legs.append((hd, amp, mode))
    return legs


# =============================================================== stick-step response generator
HOLD = {"pitch": 4.0, "roll": 4.0, "throttle": 3.0, "yaw": 3.0}
STICK_COL = {"pitch": "rc_pitch", "roll": "rc_roll", "throttle": "rc_throttle", "yaw": "rc_yaw"}
C_VEL = 0.06  # tilt-per-velocity coefficient of the generated attitude [m/s^2 per m/s]


def _truth_rhs(p: dict, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Independent implementation of the channel models (state columns: v [, I], psi)."""
    m = p["model"]
    d = np.zeros_like(x)
    v = x[:, 0]
    an = p.get("a_neg", p.get("a_pos", np.inf))
    ap = p.get("a_pos", np.inf)
    if m in ("fo", "fo_lim"):
        a = (u - v) / p["tau"]
        d[:, 0] = np.clip(a, -an, ap) if m == "fo_lim" else a
    else:
        a_un = p["wn"] ** 2 * x[:, 1] - 2 * p["zeta"] * p["wn"] * v
        if m == "so_lim":
            d[:, 0] = np.clip(a_un, -an, ap)
            d[:, 1] = np.where((a_un > ap) | (a_un < -an), 0.0, u - v)
        else:
            d[:, 0] = a_un
            d[:, 1] = u - v
    d[:, -1] = v  # integral of the output (yaw angle / not used otherwise)
    return d


def _simulate_events(p: dict, amps: np.ndarray, holds: np.ndarray, total: float, pre: float):
    """RK4 (dt = 10 ms) of a batch of events; returns t_fine, u_fine, v, a, integral."""
    dt = 0.01
    n = int(round(total / dt)) + 1
    t = np.arange(n) * dt
    ramp = 0.2
    u = np.zeros((len(amps), n))
    td = p.get("delay", 0.0)  # pure delay between the logged stick and the vehicle response
    for i, (a, h) in enumerate(zip(amps, holds, strict=True)):
        up = np.clip((t - pre) / ramp, 0, 1)
        down = np.clip((t - (pre + h)) / ramp, 0, 1)
        u[i] = a * (up - down)
    K = np.where(u >= 0, p.get("K_up", p.get("K", 1.0)), p.get("K_dn", p.get("K", 1.0)))
    ud = np.array([np.interp(t - td, t, row, left=0.0) for row in u])
    ue = K * ud
    nx = (1 if p["model"].startswith("fo") else 2) + 1
    x = np.zeros((len(amps), nx))
    v = np.zeros((len(amps), n))
    ps = np.zeros((len(amps), n))
    for k in range(n - 1):
        v[:, k], ps[:, k] = x[:, 0], x[:, -1]
        u0, u1 = ue[:, k], ue[:, k + 1]
        um = 0.5 * (u0 + u1)
        k1 = _truth_rhs(p, x, u0)
        k2 = _truth_rhs(p, x + 0.5 * dt * k1, um)
        k3 = _truth_rhs(p, x + 0.5 * dt * k2, um)
        k4 = _truth_rhs(p, x + dt * k3, u1)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    v[:, -1], ps[:, -1] = x[:, 0], x[:, -1]
    return t, u, v, np.gradient(v, dt, axis=1), ps


def step_schedule(
    channels=("pitch", "roll", "throttle", "yaw"), modes=("N",), amps=(0.25, 0.5, 1.0), reps=1
):
    """List of ``(channel, amplitude, mode)`` events, +/- sign pairs back to back."""
    ev = []
    for mode in modes:
        for ch in channels:
            for _ in range(reps):
                for a in amps:
                    ev += [(ch, a, mode), (ch, -a, mode)]
    return ev


def default_response_truth(mode="N"):
    vh = VMAX[mode]
    rmax = {"C": 0.52, "N": 1.047, "S": 2.27}[mode]
    a_lim = {"N": 4.0, "S": 7.0, "C": 2.0}[mode]
    k_up = {"N": 3.0, "S": 5.0, "C": 2.0}[mode]
    k_dn = {"N": 3.0, "S": 3.5, "C": 1.5}[mode]
    return {
        "pitch": dict(model="so_lim", K=vh, wn=1.6, zeta=0.95, a_pos=a_lim),
        "roll": dict(model="so_lim", K=vh, wn=1.7, zeta=0.9, a_pos=a_lim),
        "throttle": dict(
            model="so_lim", K_up=k_up, K_dn=k_dn, wn=3.0, zeta=0.95, a_pos=4.0, a_neg=3.0
        ),
        "yaw": dict(model="fo_lim", K=rmax, tau=0.3, a_pos=6.0),
    }


_CACHE: dict = {}


def response_log(
    events: list[tuple[str, float, str]],
    truth: dict | None = None,
    seed: int = 0,
    noise: bool = True,
    pre: float = 1.5,
    rest: float = 8.0,
    heading_seed: int = 7,
):
    """Stick-step flight through the truth channel models.

    ``truth[(mode, channel)]`` or ``truth[channel]`` (same for all modes) = parameter dict with
    ``model`` in {fo, fo_lim, so, so_lim}.  Events are simulated from rest one after another (the
    rest between them lets every channel settle).  Returns ``(log, truth_dict)``.
    """
    rng = np.random.default_rng(seed)
    hrng = np.random.default_rng(heading_seed)
    truth = truth or {}

    def tr_for(mode, ch):
        return truth.get((mode, ch)) or truth.get(ch) or default_response_truth(mode)[ch]

    # batch the noise-free simulations by (mode, channel)
    sims = {}
    for mode, ch in sorted({(m, c) for c, _, m in events}):
        sel = [(a) for c, a, m in events if (c, m) == (ch, mode)]
        holds = np.full(len(sel), HOLD[ch])
        total = pre + HOLD[ch] + rest
        key = (mode, ch, tuple(sel), repr(sorted(tr_for(mode, ch).items())), pre, rest)
        if key not in _CACHE:
            _CACHE[key] = _simulate_events(tr_for(mode, ch), np.array(sel), holds, total, pre)
        sims[(mode, ch)] = _CACHE[key]
    counters = dict.fromkeys(sims, 0)
    chunks = []
    psi = 0.0
    n_pad = int(round(1.0 / 0.1))
    chunks.append(_blank(n_pad, ["N"] * n_pad))
    pos = np.zeros(3)
    for ch_name, _amp, mode in events:
        t, u, v, a, ps = sims[(mode, ch_name)]
        i = counters[(mode, ch_name)]
        counters[(mode, ch_name)] += 1
        s = slice(0, None, 10)
        n = len(t[s])
        blk = _blank(n, [mode] * n)
        vv, aa, uu = v[i, s], a[i, s], u[i, s]
        blk[STICK_COL[ch_name]] = uu
        if ch_name in ("pitch", "roll"):
            psi_e = hrng.uniform(-np.pi, np.pi)
            c, sn = np.cos(psi_e), np.sin(psi_e)
            vf, vr = (vv, 0 * vv) if ch_name == "pitch" else (0 * vv, vv)
            blk["vel_n"], blk["vel_e"] = c * vf - sn * vr, sn * vf + c * vr
            if ch_name == "pitch":
                af, ar = aa + C_VEL * vv, 0 * vv
            else:
                af, ar = 0 * vv, aa + C_VEL * vv
            pitch = -np.arctan(af / G)
            blk["pitch"], blk["roll"] = pitch, np.arctan(ar * np.cos(pitch) / G)
            blk["yaw"] = wrap(psi_e)
            psi = psi_e
        elif ch_name == "throttle":
            blk["vel_d"] = -vv
            blk["pitch"] = 0 * vv
            blk["yaw"] = wrap(psi)
        else:
            blk["yaw"] = wrap(psi + ps[i, s])
            psi = psi + ps[i, s][-1]
        # positions from integrating velocity
        for k, col in enumerate(("vel_n", "vel_e", "vel_d")):
            blk[("pos_n", "pos_e", "pos_d")[k]] = pos[k] + np.cumsum(blk[col]) * 0.1
        pos = blk[["pos_n", "pos_e", "pos_d"]].iloc[-1].to_numpy().copy()
        chunks.append(blk)
    clean = pd.concat(chunks, ignore_index=True)
    clean["t"] = np.arange(len(clean)) * 0.1
    log = _finish(clean, rng, noise)
    return log, {"channels": {(m, c): tr_for(m, c) for _, _, m in events for c in HOLD if True}}
