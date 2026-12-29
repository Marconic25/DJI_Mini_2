"""Simulator-fidelity metrics in the form used by the literature and by simulator qualification.

Two complementary views of how well the replayed model matches a flight:

**Error versus prediction horizon** (:func:`horizon_profile`).  The windowed replay is
re-initialised from the log every ``window_s`` seconds; the error of every sample is binned by
the time since its re-initialisation.  This is how learned and physics-based multirotor models
are compared in the literature (open-loop multi-step prediction error versus horizon), and it is
independent of the flight length, unlike the error of one open-loop replay.  A few published
reference points are in :data:`LITERATURE`.

**Step responses against tolerance bands** (:func:`step_events`, :func:`step_fidelity`).
Simulator qualification (e.g. FAA 14 CFR Part 60 objective tests, rotorcraft fidelity
criteria) does not use a global error: it compares specific manoeuvres with tolerances such as
"±10 % of the response or an absolute value, whichever is less restrictive".  Here every clean
stick step in the log (stick centred, then moved and held; or released after being held) is
replayed on its own from the logged state, and the steady response, the response time and the
overshoot of the simulation are compared with those of the aircraft.

Signals: ``pitch`` and ``roll`` sticks -> body-forward / body-right ground speed [m/s],
``throttle`` -> climb rate [m/s], ``yaw`` -> yaw rate [deg/s].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import CHANNELS
from .replay import ReplayResult, replay

# ------------------------------------------------------------------------------- literature
#: published reference points (horizontal position error at a prediction horizon, or over a
#: whole mission).  ``horizon_s = None``: mission-level replay with the autopilot tracking
#: waypoints, which keeps the position anchored (not comparable with a replay from sticks).
LITERATURE: list[dict] = [
    {
        "source": "Busetto et al. 2025, nano-drone system-identification benchmark",
        "url": "https://arxiv.org/abs/2512.14450",
        "vehicle": "Crazyflie 2.1 Brushless (45 g), indoor, motion capture 100 Hz",
        "model": "physics-based",
        "metric": "MAE",
        "horizon_s": 0.5,
        "pos_m": 0.127,
    },
    {
        "source": "Busetto et al. 2025, nano-drone system-identification benchmark",
        "url": "https://arxiv.org/abs/2512.14450",
        "vehicle": "Crazyflie 2.1 Brushless (45 g), indoor, motion capture 100 Hz",
        "model": "physics + learned residual",
        "metric": "MAE",
        "horizon_s": 0.5,
        "pos_m": 0.112,
    },
    {
        "source": "Busetto et al. 2025, nano-drone system-identification benchmark",
        "url": "https://arxiv.org/abs/2512.14450",
        "vehicle": "Crazyflie 2.1 Brushless (45 g), indoor, motion capture 100 Hz",
        "model": "LSTM",
        "metric": "MAE",
        "horizon_s": 0.5,
        "pos_m": 0.257,
    },
    {
        "source": "PX4 SITL / Gazebo digital twin, Eng. Proc. 115 (2025) 12",
        "url": "https://www.mdpi.com/2673-4591/115/1/12",
        "vehicle": "5.9 kg quadcopter, outdoor autonomous missions, GNSS",
        "model": "Gazebo multirotor model + PX4",
        "metric": "RMSE",
        "horizon_s": None,
        "pos_m": 3.35,
    },
    {
        "source": "PX4 SITL / Gazebo digital twin, Eng. Proc. 115 (2025) 12",
        "url": "https://www.mdpi.com/2673-4591/115/1/12",
        "vehicle": "5.9 kg quadcopter, outdoor autonomous missions, GNSS",
        "model": "Gazebo multirotor model + PX4",
        "metric": "RMSE",
        "horizon_s": None,
        "pos_m": 4.44,
    },
]


# --------------------------------------------------------------------------- error vs horizon
HORIZON_COLUMNS = ("pos_h", "pos_d", "vel_h", "yaw")


def horizon_profile(
    result: ReplayResult | list[ReplayResult], columns=HORIZON_COLUMNS, bin_s: float = 0.5
) -> pd.DataFrame:
    """Error of a windowed replay (or several, pooled) versus the time since re-initialisation.

    Bins of ``bin_s`` seconds starting at 0 (labelled by their upper edge, so the row ``0.5`` is
    ``0 < horizon <= 0.5``; horizon 0, the re-initialisation sample, is left out).  For every
    column: ``<c>_mae`` (mean of ``|e|``), ``<c>_p50``, ``<c>_p95``, ``<c>_rmse`` in reporting
    units (m, m/s, deg); ``n`` = samples per bin.
    """
    results = result if isinstance(result, list | tuple) else [result]
    e = pd.concat([r.error for r in results], ignore_index=True)
    e = e[e["horizon"] > 1e-9]
    h = e["horizon"].to_numpy()
    k = np.ceil(h / bin_s - 1e-6).astype(int)
    rows = []
    for b in np.unique(k):
        sel = k == b
        row = {"horizon": b * bin_s, "n": int(sel.sum())}
        for c in columns:
            a = np.abs(e[c].to_numpy()[sel] * CHANNELS[c][1])
            a = a[np.isfinite(a)]
            row[f"{c}_mae"] = float(a.mean()) if a.size else np.nan
            row[f"{c}_p50"] = float(np.percentile(a, 50)) if a.size else np.nan
            row[f"{c}_p95"] = float(np.percentile(a, 95)) if a.size else np.nan
            row[f"{c}_rmse"] = float(np.sqrt(np.mean(a**2))) if a.size else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("horizon")


# ------------------------------------------------------------------------------- step events
#: stick channel -> (log stick column, response name, unit, absolute tolerance on the steady
#: response, minimum hold [s])
STEP_CHANNELS: dict[str, tuple[str, str, str, float, float]] = {
    "pitch": ("rc_pitch", "forward speed", "m/s", 0.3, 4.0),
    "roll": ("rc_roll", "lateral speed", "m/s", 0.3, 4.0),
    "throttle": ("rc_throttle", "climb rate", "m/s", 0.2, 3.0),
    "yaw": ("rc_yaw", "yaw rate", "deg/s", 3.0, 3.0),
}
_ALL_STICKS = ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw")


@dataclass(frozen=True)
class Tolerances:
    """FAA-style tolerances: the less restrictive of a relative and an absolute value."""

    steady_rel: float = 0.10  # of the logged steady change
    time_rel: float = 0.20  # of the logged response / stopping time
    time_abs: float = 0.3  # s (log sampled at 10 Hz)
    overshoot: float = 0.10  # absolute, as a fraction of the step


@dataclass
class StepEvent:
    channel: str
    kind: str  # "onset" (centred -> held) or "release" (held -> centred)
    t: float  # log time of the stick movement [s]
    stick: float  # held stick value (onset) or the value before release
    mode: str
    duration: float  # analysed length after t [s]


def response(df: pd.DataFrame, channel: str) -> np.ndarray:
    """Response signal of a stick channel from a log or simulated frame (see module doc)."""
    yaw = df["yaw"].to_numpy(dtype=float)
    vn, ve = df["vel_n"].to_numpy(dtype=float), df["vel_e"].to_numpy(dtype=float)
    if channel == "pitch":
        return vn * np.cos(yaw) + ve * np.sin(yaw)
    if channel == "roll":
        return -vn * np.sin(yaw) + ve * np.cos(yaw)
    if channel == "throttle":
        return -df["vel_d"].to_numpy(dtype=float)
    if channel == "yaw":
        t = df["t"].to_numpy(dtype=float)
        return np.degrees(np.gradient(np.unwrap(yaw), t))
    raise ValueError(f"unknown channel {channel!r}")


def step_events(
    log: pd.DataFrame,
    channels=tuple(STEP_CHANNELS),
    centred: float = 0.05,
    min_amp: float = 0.3,
    hold_tol: float = 0.08,
    rise_s: float = 0.6,
    pre_s: float = 1.0,
    others_max: float = 0.1,
    post_s: float = 3.0,
    release_hold_s: float = 2.0,
    max_s: float = 10.0,
) -> list[StepEvent]:
    """Clean stick steps of ``log``.

    *Onset*: the stick is within ``centred`` for ``pre_s`` seconds, reaches a value of at least
    ``min_amp`` within ``rise_s`` and stays within ``hold_tol`` of it for the channel's minimum
    hold; the analysed part runs while the stick stays held, up to ``max_s``.  *Release*: the
    stick is held (same tolerance, at least ``min_amp``) for ``release_hold_s``, comes back
    within ``centred`` in ``rise_s`` and stays there for ``post_s``.  The other sticks stay
    within ``others_max`` over the analysed part (for a release: from ``pre_s`` before it), the
    flight mode is constant and the aircraft is flying.
    """
    t = log["t"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    mode = log["flight_mode"].astype(str).to_numpy()
    flying = log["is_flying"].to_numpy(dtype=bool) if "is_flying" in log else np.ones(len(t), bool)
    n_pre, n_rise, n_post, n_rel, n_max = (
        int(round(x / dt)) for x in (pre_s, rise_s, post_s, release_hold_s, max_s)
    )
    out: list[StepEvent] = []
    for ch in channels:
        col, _, _, _, hold_s = STEP_CHANNELS[ch]
        n_hold = int(round(hold_s / dt))
        s = np.nan_to_num(log[col].to_numpy(dtype=float))
        others = np.nan_to_num(log[[c for c in _ALL_STICKS if c != col]].to_numpy(dtype=float))
        quiet = np.all(np.abs(others) <= others_max, axis=1)
        cen = np.abs(s) <= centred

        def ok(a: int, b: int, s=s, quiet=quiet) -> bool:
            return (
                a >= 0
                and b <= len(s)
                and bool(quiet[a:b].all())
                and bool(flying[a:b].all())
                and len(set(mode[a:b])) == 1
            )

        i = n_pre
        while i < len(s):
            # onset: centred before i, moving at i
            if cen[i - n_pre : i].all() and not cen[i]:
                for j in range(i, min(i + n_rise, len(s) - n_hold)):
                    v = float(np.median(s[j : j + n_hold]))
                    if abs(v) >= min_amp and np.all(np.abs(s[j : j + n_hold] - v) <= hold_tol):
                        e = j + n_hold
                        while e < min(len(s), i + n_max) and abs(s[e] - v) <= hold_tol:
                            e += 1
                        if ok(i - n_pre, e):
                            out.append(StepEvent(ch, "onset", t[i], v, mode[i], (e - i) * dt))
                        break
            # release: held before i, centred from i (within rise) and after
            if not cen[i - 1] and i >= n_rel:
                v = float(np.median(s[i - n_rel : i]))
                held = abs(v) >= min_amp and np.all(np.abs(s[i - n_rel : i] - v) <= hold_tol)
                if held and abs(s[i] - v) > hold_tol:
                    k = next((k for k in range(i, min(i + n_rise, len(s))) if cen[k]), None)
                    if k is not None and k + n_post <= len(s) and cen[k : k + n_post].all():
                        if ok(i - n_pre, k + n_post):
                            dur = (k + n_post - i) * dt
                            out.append(StepEvent(ch, "release", t[i], v, mode[i], dur))
            i += 1
    return sorted(out, key=lambda ev: ev.t)


def step_metrics(t: np.ndarray, y: np.ndarray, kind: str) -> dict[str, float]:
    """Steady value, response time and overshoot of a response ``y(t)``, ``t = 0`` at the step.

    ``y0`` = mean over ``-0.3 s <= t <= 0``; ``steady`` = median over the last 40 % of the
    analysed part (robust to a late disturbance such as the descent slow-down near the ground).
    onset: ``time`` = first time ``(y - y0) / (steady - y0)`` reaches 0.63, ``overshoot`` = peak
    of that ratio minus 1.  release: ``time`` = first time ``|y - steady|`` falls below 10 % of
    ``|y0 - steady|``, ``overshoot`` = largest excursion beyond ``steady`` on the far side, as a
    fraction of ``|y0 - steady|``.
    """
    pre = (t <= 1e-9) & (t >= -0.3 - 1e-9)
    y0 = float(np.mean(y[pre])) if pre.any() else float(y[0])
    ys = float(np.median(y[t >= 0.6 * t[-1]]))
    pre = t <= 1e-9
    post = ~pre
    tp, yp = t[post], y[post]
    a = ys - y0
    if kind == "onset":
        r = (yp - y0) / a if abs(a) > 1e-9 else np.zeros_like(yp)
        hit = np.nonzero(r >= 0.63)[0]
        tr = float(tp[hit[0]]) if hit.size else float("nan")
        ov = max(float(np.max(r)) - 1.0, 0.0)
    else:
        d = np.abs(yp - ys)
        hit = np.nonzero(d <= 0.1 * abs(a))[0]
        tr = float(tp[hit[0]]) if hit.size else float("nan")
        far = (ys - yp) * np.sign(y0 - ys)  # > 0 beyond the final value, away from the start
        ov = max(float(np.max(far)) / abs(a), 0.0) if abs(a) > 1e-9 else 0.0
    return {"initial": y0, "steady": ys, "change": a, "time": tr, "overshoot": ov}


@dataclass
class StepFidelity:
    table: pd.DataFrame  # one row per event: logged / simulated metrics, tolerances, pass flags
    traces: list[dict] = field(default_factory=list)  # t, log, sim per event (for figures)

    def summary(self) -> pd.DataFrame:
        """Pass rate per channel and kind, for each criterion and overall."""
        g = self.table.groupby(["channel", "kind"])
        cols = ["pass_steady", "pass_time", "pass_overshoot", "pass"]
        s = g[cols].mean().mul(100.0).round(0)
        s.insert(0, "events", g.size())
        return s


def step_fidelity(
    log: pd.DataFrame,
    params,
    wind=None,
    events: list[StepEvent] | None = None,
    tol: Tolerances | None = None,
    pre_s: float = 1.5,
    **replay_kw,
) -> StepFidelity:
    """Replay every step event from the logged state (``pre_s`` before the step, so that the
    re-initialisation transient has settled) and compare it with the aircraft."""
    tol = tol or Tolerances()
    events = step_events(log) if events is None else events
    rows, traces = [], []
    for ev in events:
        try:
            r = replay(log, params, wind, window_s=None, t_start=ev.t - pre_s,
                       t_end=ev.t + ev.duration, **replay_kw)  # fmt: skip
        except ValueError:
            continue
        keep = r.t >= ev.t - 0.5
        tt = r.t[keep] - ev.t
        yl = response(r.ref.assign(t=r.t), ev.channel)[keep]
        ys = response(r.sim.assign(t=r.t), ev.channel)[keep]
        ml, ms = step_metrics(tt, yl, ev.kind), step_metrics(tt, ys, ev.kind)
        abs_tol = STEP_CHANNELS[ev.channel][3]
        tol_ss = max(tol.steady_rel * abs(ml["change"]), abs_tol)
        tol_t = max(tol.time_rel * ml["time"], tol.time_abs) if np.isfinite(ml["time"]) else np.nan
        d_ss = ms["steady"] - ml["steady"]
        d_t = ms["time"] - ml["time"]
        d_ov = ms["overshoot"] - ml["overshoot"]
        row = {
            "channel": ev.channel,
            "kind": ev.kind,
            "t": ev.t,
            "mode": ev.mode,
            "stick": ev.stick,
            "log_steady": ml["steady"],
            "sim_steady": ms["steady"],
            "tol_steady": tol_ss,
            "log_change": ml["change"],
            "log_time": ml["time"],
            "sim_time": ms["time"],
            "tol_time": tol_t,
            "log_overshoot": ml["overshoot"],
            "sim_overshoot": ms["overshoot"],
            "pass_steady": bool(abs(d_ss) <= tol_ss),
            "pass_time": bool(np.isfinite(d_t) and abs(d_t) <= tol_t),
            "pass_overshoot": bool(abs(d_ov) <= tol.overshoot),
        }
        row["pass"] = row["pass_steady"] and row["pass_time"] and row["pass_overshoot"]
        rows.append(row)
        traces.append({"event": ev, "t": tt, "log": yl, "sim": ys, "tol_steady": tol_ss})
    return StepFidelity(pd.DataFrame(rows), traces)


# ---------------------------------------------------------------------------------- figures
def horizon_figure(profile: pd.DataFrame, path, title: str = "", literature=LITERATURE):
    """2 x 2 panels (horizontal / vertical position, horizontal speed, heading): median, mean
    and the band from the median to the 95th percentile, log scale; published points on the
    horizontal-position panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    h = profile.index.to_numpy()
    col = "#1f9bb0"
    for ax, c in zip(axs.flat, ("pos_h", "pos_d", "vel_h", "yaw"), strict=True):
        name, _, unit = CHANNELS[c]
        ax.fill_between(h, profile[f"{c}_p50"], profile[f"{c}_p95"], color=col, alpha=0.18,
                        lw=0, label="median to 95th percentile")  # fmt: skip
        ax.plot(h, profile[f"{c}_p50"], color=col, lw=2, label="median")
        ax.plot(h, profile[f"{c}_mae"], color="0.35", lw=1, ls="--", label="mean (MAE)")
        ax.set_yscale("log")
        ax.set_title(f"{name} error")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3, which="both")
        if c == "pos_h":
            pts = [r for r in literature if r["horizon_s"] is not None]
            for r in pts:
                ax.plot(r["horizon_s"], r["pos_m"], "o", ms=6, mfc="white", mec="#e0434f",
                        mew=1.5)  # fmt: skip
            if pts:
                ax.plot([], [], "o", mfc="white", mec="#e0434f", mew=1.5,
                        label="published MAE, indoor nano-quad (mocap)")  # fmt: skip
            ax.legend(loc="lower right", fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("prediction horizon: time since re-initialisation [s]")
    fig.suptitle(title or "Replay error versus prediction horizon")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def steps_figure(fid: StepFidelity, path, title: str = "", max_events: int = 16):
    """Small multiples of the replayed steps: aircraft (black) against simulation (blue), with the
    steady-response tolerance band around the aircraft's final value."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = fid.traces[:max_events]
    n = max(len(tr), 1)
    nc = min(4, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.5 * nr), squeeze=False)
    for ax in axs.flat[len(tr) :]:
        ax.axis("off")
    for ax, d, (_, row) in zip(axs.flat, tr, fid.table.iterrows(), strict=False):
        ev = d["event"]
        unit = STEP_CHANNELS[ev.channel][2]
        ys = float(np.median(d["log"][d["t"] >= 0.6 * d["t"][-1]]))
        ax.axhspan(ys - d["tol_steady"], ys + d["tol_steady"], color="0.85", lw=0)
        ax.plot(d["t"], d["log"], color="#111111", lw=1.8, label="aircraft")
        ax.plot(d["t"], d["sim"], color="#0b3fb5", lw=1.8, label="simulation")
        ax.axvline(0, color="0.6", lw=0.8)
        ok = "PASS" if row["pass"] else "FAIL"
        ax.set_title(f"{ev.channel} {ev.kind}, {ev.mode}, stick {ev.stick:+.2f}: {ok}",
                     fontsize=8, color="0.1" if row["pass"] else "#c0392b")  # fmt: skip
        ax.set_ylabel(f"{STEP_CHANNELS[ev.channel][1]} [{unit}]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    if tr:
        axs.flat[0].legend(fontsize=7, loc="best")
    fig.suptitle(title or "Stick steps: aircraft vs simulation (grey: steady tolerance)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
