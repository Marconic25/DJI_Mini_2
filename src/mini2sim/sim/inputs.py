"""Stick and mode schedules, and builders for the flight-test-plan manoeuvres.

A :class:`Schedule` maps time to the four normalised sticks (Mode 2, see
``docs/CONVENTIONS.md``) and to the flight mode (C / N / S).  It is built from a list
of :class:`Action` objects laid end to end.  Within an action every stick follows a
linear profile ``v0 -> v1`` (a hold has ``v0 == v1``).  Transitions between actions
are *slew-rate limited* (default 1 / 0.15 s, i.e. a full-stick move takes 0.15 s, the
"well under 0.5 s" of the flight-test plan, section 0), so a step is a short ramp
rather than a discontinuity.  The schedule is piecewise linear and exactly
reproducible; :meth:`Schedule.sample` evaluates it on any time grid.

Truth labels
------------
Every action carries a ``kind`` (``hover``, ``rest``, ``step``, ``cruise``, ``climb``,
``descent``, ``doublet``, ``ramp``, ...) and the stick ``axis``/``amplitude``; they are
exposed by :meth:`Schedule.segments` as :class:`mini2sim.logs.segment.Segment` for
manoeuvres the segmentation knows (so tests can check detection against truth).

Flight-test plan
----------------
:func:`test_plan_actions` lays out the manoeuvre cards of ``docs/flight_test_plan.md``
with the hold times of the plan and of WP2's kinematic generator
(``tests/logs/synth_log.py``): steps 4 s (throttle and yaw 3 s), legs 14 s, climbs and
descents 8 s, rests 6 s (8 s around the turn-arounds, shorter than the 10 s hover
minimum so they are not reported as hovers).  Turn-around yaw steps last
``pi / (amplitude * r_max(mode))`` so that the heading changes by about 180 deg.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from mini2sim.logs.segment import Segment
from mini2sim.vehicle.autopilot import Sticks
from mini2sim.vehicle.params import VehicleParams, load_params

AXES: tuple[str, ...] = ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw")
_AXIS_INDEX = {a: i for i, a in enumerate(AXES)}
DEFAULT_RISE_TIME = 0.15
"""Time for a full-stick (0 -> 1) move [s]; slew rate = 1 / rise time."""
#: kinds that WP2's segmentation can detect (the others are labelled but not truth)
SEGMENT_KINDS = frozenset({"hover", "step", "cruise", "climb", "descent"})


@dataclass(frozen=True)
class Action:
    """One scheduled action: per-axis linear profiles over ``dur`` seconds.

    ``profile`` maps an axis name to ``(v_start, v_end)``; axes not listed are
    centred.  ``axis``/``amplitude`` are the truth labels for single-axis actions.
    """

    kind: str
    dur: float
    mode: str = "N"
    profile: tuple[tuple[str, float, float], ...] = ()
    axis: str | None = None
    amplitude: float = 0.0


@dataclass
class Schedule:
    """Piecewise-linear stick schedule plus piecewise-constant mode schedule."""

    t_knots: dict[str, np.ndarray]
    v_knots: dict[str, np.ndarray]
    mode_times: np.ndarray
    modes: list[str]
    t_end: float
    actions: list[tuple[float, float, Action]] = field(default_factory=list)

    # ------------------------------------------------------------------ evaluation
    def sample(self, t: np.ndarray | float) -> np.ndarray:
        """Stick values at times ``t``: array ``(n, 4)`` ordered as :data:`AXES`."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty((t.size, 4))
        for i, a in enumerate(AXES):
            out[:, i] = np.interp(t, self.t_knots[a], self.v_knots[a])
        return out

    def mode_at(self, t: np.ndarray | float) -> list[str]:
        """Flight mode at each time (piecewise constant, last switch at or before ``t``)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        idx = np.clip(np.searchsorted(self.mode_times, t + 1e-12, side="right") - 1, 0, None)
        return [self.modes[i] for i in idx]

    def __call__(self, t: float) -> Sticks:
        return Sticks(*self.sample(t)[0].tolist())

    @property
    def duration(self) -> float:
        return self.t_end

    # ------------------------------------------------------------------ truth labels
    def segments(self, kinds: Sequence[str] | None = None) -> list[Segment]:
        """Truth labels of the actions as :class:`~mini2sim.logs.segment.Segment`.

        ``kinds=None`` returns the manoeuvres the segmentation detects
        (:data:`SEGMENT_KINDS` except hover, whose truth depends on the aircraft
        being at rest and is derived from the log, see ``tests/logs/synth_log.py``).
        """
        wanted = set(kinds) if kinds is not None else (SEGMENT_KINDS - {"hover"})
        out = []
        for t0, t1, a in self.actions:
            if a.kind in wanted:
                out.append(
                    Segment(
                        a.kind,
                        t0,
                        t1,
                        a.axis,
                        {"amplitude": a.amplitude, "mode": a.mode},
                    )
                )
        return out

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_actions(
        cls, actions: Sequence[Action], rise_time: float = DEFAULT_RISE_TIME
    ) -> Schedule:
        """Lay ``actions`` end to end starting at ``t = 0`` (slew-limited transitions)."""
        if rise_time <= 0:
            raise ValueError("rise_time must be positive")
        tk = {a: [0.0] for a in AXES}
        vk = {a: [0.0] for a in AXES}
        mode_times: list[float] = []
        modes: list[str] = []
        placed: list[tuple[float, float, Action]] = []
        t = 0.0
        for act in actions:
            if act.dur <= 0:
                raise ValueError("action durations must be positive")
            t0, t1 = t, t + act.dur
            if not modes or modes[-1] != act.mode:
                mode_times.append(t0)
                modes.append(act.mode)
            prof = {ax: (v0, v1) for ax, v0, v1 in act.profile}
            for ax in AXES:
                v0, v1 = prof.get(ax, (0.0, 0.0))
                cur = float(np.interp(t0, tk[ax], vk[ax]))
                # move from the current value to v0 at the slew rate, then profile to v1
                tk[ax].append(t0)
                vk[ax].append(cur)
                t_arr = t0 + abs(v0 - cur) * rise_time
                if t_arr >= t1:
                    # transition not finished: stay on the slew line, truncated at the end
                    frac = (t1 - t0) / max(t_arr - t0, 1e-12)
                    tk[ax].append(t1)
                    vk[ax].append(cur + (v0 - cur) * frac)
                    continue
                if t_arr > t0:
                    tk[ax].append(t_arr)
                    vk[ax].append(v0)
                tk[ax].append(t1)
                vk[ax].append(v1)
            placed.append((t0, t1, act))
            t = t1
        t_knots, v_knots = {}, {}
        for ax in AXES:
            tt = np.asarray(tk[ax])
            vv = np.asarray(vk[ax])
            keep = np.r_[True, np.diff(tt) > 1e-12]  # drop zero-length intervals
            t_knots[ax], v_knots[ax] = tt[keep], np.clip(vv[keep], -1.0, 1.0)
        return cls(t_knots, v_knots, np.asarray(mode_times), modes, t, placed)

    @classmethod
    def from_table(
        cls, t: Sequence[float], sticks: np.ndarray, modes: str | Sequence[str] = "N"
    ) -> Schedule:
        """Piecewise-linear schedule from samples ``sticks[(n, 4)]`` at times ``t``."""
        t_arr = np.asarray(t, dtype=float)
        s = np.asarray(sticks, dtype=float)
        if s.shape != (t_arr.size, 4) or np.any(np.diff(t_arr) <= 0):
            raise ValueError("sticks must be (n, 4) with strictly increasing t")
        if isinstance(modes, str):
            mt, md = np.array([t_arr[0]]), [modes]
        else:
            if len(modes) != t_arr.size:
                raise ValueError("per-sample modes must match t")
            keep = [0] + [i for i in range(1, len(modes)) if modes[i] != modes[i - 1]]
            mt, md = t_arr[keep], [modes[i] for i in keep]
        return cls(
            {a: t_arr for a in AXES},
            {a: np.clip(s[:, i], -1, 1) for i, a in enumerate(AXES)},
            mt,
            list(md),
            float(t_arr[-1]),
        )

    @classmethod
    def constant(cls, duration: float, mode: str = "N") -> Schedule:
        """All sticks centred for ``duration`` seconds."""
        return cls.from_actions([hold(duration, mode)])


# ---------------------------------------------------------------------- builders
def _single(kind: str, axis: str, amp: float, dur: float, mode: str) -> Action:
    if axis not in _AXIS_INDEX:
        raise ValueError(f"unknown stick axis {axis!r}")
    return Action(kind, dur, mode, ((axis, amp, amp),), axis, amp)


def hold(dur: float, mode: str = "N", kind: str = "rest") -> Action:
    """All sticks centred (``kind='hover'`` marks an intended hover interval)."""
    return Action(kind, dur, mode)


def step(axis: str, amp: float, dur: float, mode: str = "N", rest: float = 0.0) -> list[Action]:
    """Stick step to ``amp`` held ``dur`` s, followed by ``rest`` s of centred sticks."""
    out = [_single("step", axis, amp, dur, mode)]
    if rest > 0:
        out.append(hold(rest, mode))
    return out


def doublet(
    axis: str, amp: float, pulse: float, mode: str = "N", rest: float = 0.0
) -> list[Action]:
    """Doublet: ``+amp`` for ``pulse`` s then ``-amp`` for ``pulse`` s."""
    out = [_single("doublet", axis, amp, pulse, mode), _single("doublet", axis, -amp, pulse, mode)]
    if rest > 0:
        out.append(hold(rest, mode))
    return out


def three_two_one_one(
    axis: str, amp: float, unit: float, mode: str = "N", rest: float = 0.0
) -> list[Action]:
    """3-2-1-1 multistep: ``+amp`` 3 u, ``-amp`` 2 u, ``+amp`` 1 u, ``-amp`` 1 u (u = ``unit``)."""
    out = [
        _single("3211", axis, s * amp, n * unit, mode)
        for s, n in ((1, 3), (-1, 2), (1, 1), (-1, 1))
    ]
    if rest > 0:
        out.append(hold(rest, mode))
    return out


def ramp(axis: str, a0: float, a1: float, dur: float, mode: str = "N") -> Action:
    """Linear stick sweep ``a0 -> a1`` over ``dur`` s (e.g. quasi-steady speed sweeps)."""
    return Action("ramp", dur, mode, ((axis, a0, a1),), axis, 0.5 * (a0 + a1))


def cruise(amp: float, dur: float = 14.0, mode: str = "N") -> Action:
    """Constant-speed leg: ``rc_pitch = amp`` held ``dur`` s (FT-06)."""
    return _single("cruise", "rc_pitch", amp, dur, mode)


def climb(amp: float, dur: float = 8.0, mode: str = "N") -> Action:
    """Constant climb (``amp > 0``) or descent (``amp < 0``) (FT-07)."""
    return _single("climb" if amp > 0 else "descent", "rc_throttle", amp, dur, mode)


def multi(
    profile: dict[str, tuple[float, float]], dur: float, mode: str = "N", kind: str = "free"
) -> Action:
    """Free multi-axis action with linear per-axis profiles (no truth label)."""
    return Action(kind, dur, mode, tuple((a, v0, v1) for a, (v0, v1) in profile.items()))


def turn(
    angle_deg: float, mode: str, params: VehicleParams, amp: float = 1.0, rest: float = 0.0
) -> list[Action]:
    """Yaw step that rotates about ``angle_deg`` at the mode yaw-rate limit (``amp`` of it)."""
    rate = abs(amp) * params.autopilot.modes[mode].max_yaw_rate
    dur = np.deg2rad(abs(angle_deg)) / rate
    return step("rc_yaw", float(np.sign(angle_deg)) * abs(amp), float(dur), mode, rest)


# ---------------------------------------------------------------------- test plan
def test_plan_actions(
    params: VehicleParams | None = None,
    hover_dur: float = 61.7,
    final_hover: float = 30.0,
    modes: Sequence[str] = ("N", "S"),
) -> list[Action]:
    """The manoeuvre cards FT-01..FT-07 of ``docs/flight_test_plan.md`` as actions.

    Order and timings are those of WP2's ``plan_schedule``: FT-01 hover; FT-02/03
    pitch and roll steps (0.25/0.5/1.0, both signs, 4 s) and FT-04/05 throttle and yaw
    steps (3 s) in each mode of ``modes``; FT-06 out-and-back legs (14 s) at several
    amplitudes; FT-07 climbs/descents (8 s); final hover.
    """
    params = params or load_params()
    acts: list[Action] = [hold(hover_dur, "N", "hover")]

    def rest(mode="N", dur=6.0):
        acts.append(hold(dur, mode))

    def stp(axis, amp, mode, dur=4.0):
        acts.extend(step(axis, amp, dur, mode, 6.0))

    for mode in modes:
        for axis in ("rc_pitch", "rc_roll"):
            for amp in (0.25, 0.5, 1.0):
                for sgn in (1, -1):
                    stp(axis, sgn * amp, mode)
    for mode in modes:
        for amp in (0.25, 0.5, 1.0):
            for sgn in (1, -1):
                stp("rc_throttle", sgn * amp, mode, 3.0)
    for mode in modes:
        for amp in (0.25, 0.5, 1.0):
            for sgn in (1, -1):
                stp("rc_yaw", sgn * amp, mode, 3.0)
    legs = {"N": (0.25, 0.5, 0.75, 1.0), "S": (0.5, 1.0), "C": (0.5, 1.0)}
    for mode in modes:
        for amp in legs[mode]:
            for _ in range(2):  # out, turn around, back, turn around
                acts.append(cruise(amp, 14.0, mode))
                rest(mode, 8.0)
                acts.extend(turn(180.0, mode, params, rest=6.0))
    for amp in (1.0, -1.0, 0.5, -0.5):
        acts.append(climb(amp, 8.0, "N"))
        rest()
    acts.append(hold(final_hover, "N", "hover"))
    return acts


def build_schedule(actions: Sequence[Action], rise_time: float = DEFAULT_RISE_TIME) -> Schedule:
    """Alias of :meth:`Schedule.from_actions`."""
    return Schedule.from_actions(actions, rise_time)


StickFn = Callable[[float], Sticks]
