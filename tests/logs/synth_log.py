"""Test helper: simple kinematic generator of canonical flight logs.

NOT the simulator (that is WP4). A stick schedule drives first-order responses
of body-frame horizontal velocity, climb rate and yaw rate, with noise and
quantisation resembling a 10 Hz DJI log. It is only used to test segmentation
and pre-processing on logs that contain every manoeuvre of the flight-test plan
with exactly known boundaries.

Model (per mode: max horizontal speed ``vh``)::

    d(u, v)/dt = ((rc_pitch, rc_roll) * vh - (u, v)) / tau_h      (body, FRD)
    d(climb)/dt = (rc_throttle * v_climb|v_desc - climb) / tau_v
    d(yaw_rate)/dt = (rc_yaw * r_max - yaw_rate) / tau_r
    pitch = -atan(du/dt / g),  roll = atan(dv/dt / g)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini2sim.logs.schema import validate_flight_log
from mini2sim.logs.segment import Segment

G = 9.80665
VH = {"C": 6.0, "N": 10.0, "S": 16.0}  # max horizontal speed per mode [m/s]
V_CLIMB, V_DESC, R_MAX = 4.0, 3.0, 1.5
TAU_H, TAU_V, TAU_R = 0.8, 0.5, 0.3
DT_SIM = 0.01
STICK = {"rc_pitch": 0, "rc_roll": 1, "rc_throttle": 2, "rc_yaw": 3}


@dataclass
class Item:
    """One scheduled stick action (``axis=None``: all sticks centred)."""

    kind: str  # truth label: hover/step/cruise/climb/descent/rest
    axis: str | None
    amp: float
    dur: float
    mode: str = "N"


def simulate(items: list[Item], seed: int = 0, noise: bool = True, h0: float = 40.0):
    """Run the schedule; return ``(df, clean_df, truth)``.

    ``clean_df`` has the same columns without noise/quantisation (used to derive
    the truth of hover intervals). ``truth`` holds the scheduled non-rest items
    as :class:`Segment` (hover truth is derived separately, see
    :func:`truth_hovers`).
    """
    rng = np.random.default_rng(seed)
    n_sim = [int(round(it.dur / DT_SIM)) for it in items]
    total = sum(n_sim)
    stick = np.zeros((total, 4))
    mode = np.empty(total, dtype=object)
    truth: list[Segment] = []
    k = 0
    for it, n in zip(items, n_sim, strict=True):
        if it.axis is not None:
            stick[k : k + n, STICK[it.axis]] = it.amp
        mode[k : k + n] = it.mode
        if it.kind not in ("rest", "hover"):
            truth.append(
                Segment(
                    it.kind,
                    k * DT_SIM,
                    (k + n) * DT_SIM,
                    it.axis,
                    {"amplitude": it.amp, "mode": it.mode},
                )
            )
        k += n

    u = v = climb = r = 0.0
    yaw, n_, e_, d_ = 0.0, 0.0, 0.0, -h0
    out = np.zeros((total, 9))  # n e d vn ve vd yaw af ar
    for i in range(total):
        vh = VH[mode[i]]
        sp, sr, st, sy = stick[i]
        a = np.exp(-DT_SIM / TAU_H)
        u_new = a * u + (1 - a) * sp * vh
        v_new = a * v + (1 - a) * sr * vh
        af, ar = (u_new - u) / DT_SIM, (v_new - v) / DT_SIM
        u, v = u_new, v_new
        cmd = st * (V_CLIMB if st > 0 else V_DESC)
        b = np.exp(-DT_SIM / TAU_V)
        climb = b * climb + (1 - b) * cmd
        c = np.exp(-DT_SIM / TAU_R)
        r = c * r + (1 - c) * sy * R_MAX
        yaw += r * DT_SIM
        vn = np.cos(yaw) * u - np.sin(yaw) * v
        ve = np.sin(yaw) * u + np.cos(yaw) * v
        n_ += vn * DT_SIM
        e_ += ve * DT_SIM
        d_ += -climb * DT_SIM
        out[i] = (n_, e_, d_, vn, ve, -climb, yaw, af, ar)
    af, ar = out[:, 7], out[:, 8]
    pitch = -np.arctan(af / G)
    roll = np.arctan(ar / G)

    s = slice(0, total, 10)  # 10 Hz
    nn = len(out[s])

    def wrap(x):
        return np.pi - np.mod(np.pi - x, 2 * np.pi)

    clean = pd.DataFrame(
        {
            "t": np.arange(nn) * 0.1,
            "pos_n": out[s, 0],
            "pos_e": out[s, 1],
            "pos_d": out[s, 2],
            "vel_n": out[s, 3],
            "vel_e": out[s, 4],
            "vel_d": out[s, 5],
            "roll": roll[s],
            "pitch": pitch[s],
            "yaw": wrap(out[s, 6]),
            "rc_roll": stick[s, 1],
            "rc_pitch": stick[s, 0],
            "rc_throttle": stick[s, 2],
            "rc_yaw": stick[s, 3],
            "flight_mode": mode[s],
            "is_flying": np.ones(nn, dtype=bool),
        }
    )
    df = clean.copy()
    if noise:
        for c in ("pos_n", "pos_e", "pos_d"):
            df[c] += rng.normal(0, 0.3, nn)
        for c in ("vel_n", "vel_e", "vel_d"):
            df[c] = np.round((df[c] + rng.normal(0, 0.05, nn)) / 0.1) * 0.1  # 0.1 m/s LSB
        for c in ("roll", "pitch"):
            df[c] += rng.normal(0, 0.003, nn)
        for c in ("rc_roll", "rc_pitch", "rc_throttle", "rc_yaw"):
            df[c] = np.clip(np.round((df[c] + rng.normal(0, 0.004, nn)) * 660) / 660, -1, 1)
    df.attrs.update(source="synthetic", aircraft="kinematic test generator", sample_rate=10.0)
    clean.attrs.update(df.attrs)
    return validate_flight_log(df), clean, truth


def truth_hovers(clean: pd.DataFrame, min_duration=10.0, vmax=0.3, vzmax=0.3) -> list[Segment]:
    """Hover truth from the noise-free log: sticks exactly centred and at rest."""
    sticks = clean[["rc_roll", "rc_pitch", "rc_throttle", "rc_yaw"]].to_numpy()
    ok = (
        np.all(sticks == 0.0, axis=1)
        & (np.hypot(clean["vel_n"], clean["vel_e"]).to_numpy() < vmax)
        & (np.abs(clean["vel_d"].to_numpy()) < vzmax)
    )
    t = clean["t"].to_numpy()
    out = []
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            t1 = t[j] if j < len(t) else t[-1] + 0.1
            if t1 - t[i] >= min_duration:
                out.append(Segment("hover", float(t[i]), float(t1)))
            i = j
        else:
            i += 1
    return out


def plan_schedule(offset: float = 0.0) -> list[Item]:
    """Stick schedule containing every manoeuvre card of docs/flight_test_plan.md.

    Holds: steps 4 s (throttle/yaw 3 s), legs 14 s, climbs/descents 8 s;
    6 s of centred sticks after every manoeuvre (shorter than the 10 s hover
    minimum, so the rests are not reported as hovers).
    """
    items: list[Item] = [
        Item("hover", None, 0.0, 61.7 + offset, "N")
    ]  # FT-01 hover 60 s (+ settle)

    def rest(mode="N", dur=6.0):
        items.append(Item("rest", None, 0.0, dur, mode))

    def step(axis, amp, mode="N", dur=4.0):
        items.append(Item("step", axis, amp, dur, mode))
        rest(mode)

    # FT-02/03: pitch & roll steps, several amplitudes, both signs, N and S
    for mode in ("N", "S"):
        for axis in ("rc_pitch", "rc_roll"):
            for amp in (0.25, 0.5, 1.0):
                for sgn in (1, -1):
                    step(axis, sgn * amp, mode)
    # FT-04: throttle steps (3 s)
    for mode in ("N", "S"):
        for amp in (0.25, 0.5, 1.0):
            for sgn in (1, -1):
                step("rc_throttle", sgn * amp, mode, dur=3.0)
    # FT-05: yaw steps (3 s)
    for mode in ("N", "S"):
        for amp in (0.25, 0.5, 1.0):
            for sgn in (1, -1):
                step("rc_yaw", sgn * amp, mode, dur=3.0)
    # FT-06: constant-speed legs out and back (turn-around = yaw step)
    for mode, amps in (("N", (0.25, 0.5, 0.75, 1.0)), ("S", (0.5, 1.0))):
        for amp in amps:
            items.append(Item("cruise", "rc_pitch", amp, 14.0, mode))
            rest(mode, 8.0)
            step("rc_yaw", 1.0, mode, dur=2.1)  # ~180 deg turn (r_max = 1.5 rad/s)
            items.append(Item("cruise", "rc_pitch", amp, 14.0, mode))
            rest(mode, 8.0)
            step("rc_yaw", 1.0, mode, dur=2.1)
    # FT-07: climbs and descents at full and half stick (8 s)
    for amp in (1.0, -1.0, 0.5, -0.5):
        items.append(Item("climb" if amp > 0 else "descent", "rc_throttle", amp, 8.0, "N"))
        rest()
    items.append(Item("hover", None, 0.0, 30.0, "N"))
    return items


def plan_flight(seed: int = 0, noise: bool = True, offset: float = 0.0):
    """Return ``(df, truth_segments)`` of the full test-plan flight."""
    df, clean, truth = simulate(plan_schedule(offset), seed=seed, noise=noise)
    truth = sorted(truth + truth_hovers(clean), key=lambda s: s.t_start)
    return df, truth
