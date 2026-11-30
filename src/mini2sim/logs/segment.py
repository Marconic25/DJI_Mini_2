"""Automatic manoeuvre segmentation of canonical flight logs.

Detects the manoeuvres of the flight-test plan (``docs/flight_test_plan.md``):

``hover``
    all four sticks centred and the aircraft at rest (ground speed and vertical
    speed below thresholds) for at least ``hover_min_duration``.
``step``
    exactly one stick axis deflected (rc_pitch, rc_roll, rc_throttle, rc_yaw)
    for ``step_min_duration`` .. ``step_max_duration``; ``metadata`` carries the
    signed ``amplitude`` (median stick value) and ``sign``.
``cruise``
    ``rc_pitch`` held forward (other sticks centred) for at least
    ``cruise_min_duration`` with near-constant ground speed and course over
    ground in the last ``steady_fraction`` of the interval.
``climb`` / ``descent``
    ``rc_throttle`` held up / down (others centred) for at least
    ``climb_min_duration`` with near-constant vertical speed in the last
    ``steady_fraction`` of the interval.

Algorithm
---------
1. Per axis, ``active = |stick| > deadband`` on airborne samples; inactive gaps
   shorter than ``gap_fill`` inside an active run are filled (stick jitter).
2. Each sample is labelled *idle* (no axis active), *single-axis* or *mixed*.
   Maximal runs of equal label are the candidate segments; mixed runs are
   discarded.
3. A single-axis run is classified by duration and steadiness (see above):
   long and steady -> cruise (rc_pitch > 0) / climb / descent (rc_throttle);
   otherwise short enough -> step; otherwise it is not reported.
4. Within idle runs, the sub-runs where the (median-smoothed) horizontal speed
   and vertical speed are below ``hover_max_speed`` / ``hover_max_vspeed`` and
   last >= ``hover_min_duration`` are hovers.

Segment intervals are half-open ``[t_start, t_end)`` where ``t_start`` is the
time of the first sample of the run and ``t_end`` the time of the first sample
after it, so boundaries are accurate to one sample period.

The step / cruise / climb distinction is by duration, therefore the flight-test
cards prescribe holds shorter than the cruise/climb minimum for steps and longer
for legs (see the cards' "Duration" fields).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

AXES: tuple[str, ...] = ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw")


@dataclass(frozen=True)
class SegmentParams:
    """Thresholds of the segmentation (all documented defaults, SI units)."""

    #: |stick| above this counts as deflected
    deadband: float = 0.08
    #: inactive gaps shorter than this inside an active run are filled [s]
    gap_fill: float = 0.3
    #: minimum / maximum duration of a stick step [s]
    step_min_duration: float = 1.0
    step_max_duration: float = 20.0
    #: minimum hover duration [s]
    hover_min_duration: float = 10.0
    #: hover: horizontal ground speed and |vertical speed| below these [m/s]
    hover_max_speed: float = 0.3
    hover_max_vspeed: float = 0.3
    #: minimum duration of a constant-speed leg / constant climb or descent [s]
    cruise_min_duration: float = 10.0
    climb_min_duration: float = 6.0
    #: the steadiness tests use the last this fraction of the interval
    steady_fraction: float = 0.5
    #: cruise: std of ground speed [m/s], std of course over ground [deg], min speed [m/s]
    cruise_speed_std: float = 0.3
    cruise_course_std_deg: float = 5.0
    cruise_min_speed: float = 0.5
    #: climb: std of vertical speed [m/s], min |rate| [m/s]
    climb_rate_std: float = 0.3
    climb_min_rate: float = 0.5
    #: median-filter window used for the speed signals [s]
    smooth_window: float = 0.5


@dataclass(frozen=True)
class Segment:
    """A detected manoeuvre: ``kind`` in {'hover','step','cruise','climb','descent'}."""

    kind: str
    t_start: float
    t_end: float
    axis: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def _fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Set False runs of length <= max_gap that lie between True samples to True."""
    out = mask.copy()
    if max_gap <= 0 or not mask.any():
        return out
    edges = np.flatnonzero(np.diff(np.r_[False, ~mask, False].astype(int)))
    for a, b in zip(edges[0::2], edges[1::2], strict=True):  # False runs [a, b)
        if a > 0 and b < len(mask) and (b - a) <= max_gap:
            out[a:b] = True
    return out


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Run-length encode: list of (label, start, stop) with stop exclusive."""
    if len(labels) == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.r_[0, change]
    stops = np.r_[change, len(labels)]
    return [(int(labels[a]), int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _median_smooth(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    return pd.Series(x).rolling(window, center=True, min_periods=1).median().to_numpy()


def _majority_mode(modes: np.ndarray) -> str:
    vals, counts = np.unique(modes.astype(str), return_counts=True)
    return str(vals[np.argmax(counts)])


def segment_flight(df: pd.DataFrame, params: SegmentParams | None = None) -> list[Segment]:
    """Detect manoeuvres in a canonical flight log (see module docstring).

    Parameters
    ----------
    df
        canonical FlightLog on a (near-)uniform time grid (use
        :func:`mini2sim.logs.preprocess.resample` for raw DJI logs).
    params
        thresholds, see :class:`SegmentParams`.

    Returns
    -------
    list[Segment]
        sorted by ``t_start``; non-overlapping.
    """
    p = params or SegmentParams()
    t = df["t"].to_numpy(dtype=float)
    n = len(t)
    dt = float(np.median(np.diff(t)))
    flying = df["is_flying"].to_numpy(dtype=bool)
    sticks = {a: np.nan_to_num(df[a].to_numpy(dtype=float), nan=0.0) for a in AXES}
    modes = df["flight_mode"].to_numpy()
    vn, ve, vd = (df[c].to_numpy(dtype=float) for c in ("vel_n", "vel_e", "vel_d"))

    win = max(1, int(round(p.smooth_window / dt)) | 1)
    speed = _median_smooth(np.hypot(vn, ve), win)
    vspeed = _median_smooth(np.abs(vd), win)
    vn_s, ve_s, vd_s = (_median_smooth(v, win) for v in (vn, ve, vd))

    gap = int(round(p.gap_fill / dt))
    active = np.stack(
        [_fill_short_gaps((np.abs(sticks[a]) > p.deadband) & flying, gap) for a in AXES]
    )
    n_active = active.sum(axis=0)
    # labels: -1 ground, 0 idle, 1..4 single axis, 5 mixed
    labels = np.full(n, -1, dtype=int)
    labels[flying] = 0
    single = flying & (n_active == 1)
    labels[single] = 1 + np.argmax(active[:, single], axis=0)
    labels[flying & (n_active >= 2)] = 5

    def t_end_of(stop: int) -> float:
        return float(t[stop]) if stop < n else float(t[-1] + dt)

    segments: list[Segment] = []
    for label, a, b in _runs(labels):
        if label < 0 or label == 5:
            continue
        t0, t1 = float(t[a]), t_end_of(b)
        dur = t1 - t0
        if label == 0:
            segments += _hover_segments(a, b, t, dt, speed, vspeed, modes, df, p)
            continue
        axis = AXES[label - 1]
        u = sticks[axis][a:b]
        amp = float(np.median(u))
        meta: dict = {
            "amplitude": amp,
            "sign": 1 if amp > 0 else -1,
            "mode": _majority_mode(modes[a:b]),
        }
        # steadiness window: last steady_fraction of the interval
        w0 = a + int(np.floor((1.0 - p.steady_fraction) * (b - a)))
        w0 = min(w0, b - 2) if b - a >= 2 else a
        sl = slice(w0, b)

        kind = None
        if axis == "rc_pitch" and amp > 0 and dur >= p.cruise_min_duration:
            sp = speed[sl]
            c = np.arctan2(ve_s[sl], vn_s[sl])
            r = float(np.hypot(np.mean(np.cos(c)), np.mean(np.sin(c))))
            course_std = float(np.degrees(np.sqrt(max(0.0, -2.0 * np.log(max(r, 1e-12))))))
            if (
                np.mean(sp) >= p.cruise_min_speed
                and np.std(sp) <= p.cruise_speed_std
                and course_std <= p.cruise_course_std_deg
            ):
                kind = "cruise"
                meta.update(
                    ground_speed=float(np.mean(sp)),
                    course=float(np.arctan2(np.mean(np.sin(c)), np.mean(np.cos(c)))),
                    course_std_deg=course_std,
                )
        elif axis == "rc_throttle" and dur >= p.climb_min_duration:
            rate = -vd_s[sl]  # climb rate, positive up
            if (
                np.mean(np.abs(rate)) >= p.climb_min_rate
                and np.std(rate) <= p.climb_rate_std
                and np.sign(np.mean(rate)) == np.sign(amp)
            ):
                kind = "climb" if amp > 0 else "descent"
                meta.update(climb_rate=float(np.mean(rate)))
        if kind is None and p.step_min_duration <= dur <= p.step_max_duration:
            kind = "step"
        if kind is not None:
            meta["duration"] = dur
            segments.append(Segment(kind, t0, t1, axis, meta))
    segments.sort(key=lambda s: s.t_start)
    return segments


def _hover_segments(a, b, t, dt, speed, vspeed, modes, df, p: SegmentParams) -> list[Segment]:
    still = (speed[a:b] < p.hover_max_speed) & (vspeed[a:b] < p.hover_max_vspeed)
    still = _fill_short_gaps(still, int(round(p.gap_fill / dt)))
    out = []
    for lab, s0, s1 in _runs(still.astype(int)):
        if lab != 1:
            continue
        i0, i1 = a + s0, a + s1
        t0 = float(t[i0])
        t1 = float(t[i1]) if i1 < len(t) else float(t[-1] + dt)
        if t1 - t0 >= p.hover_min_duration:
            out.append(
                Segment(
                    "hover",
                    t0,
                    t1,
                    None,
                    {
                        "mode": _majority_mode(modes[i0:i1]),
                        "duration": t1 - t0,
                        "height": float(-np.mean(df["pos_d"].to_numpy()[i0:i1])),
                        "max_speed": float(np.max(speed[i0:i1])),
                    },
                )
            )
    return out
