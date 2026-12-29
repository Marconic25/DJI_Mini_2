"""Field check of a decoded flight log, to run right after landing (before any analysis).

    python scripts/check_flight_log.py data/raw/FLIGHT.json [--min-steps 3] [--step-modes N]

Prints, without writing anything:

* the valid fraction and sample-and-hold period of the key columns (battery V, I, temperature,
  attitude, velocity, sticks): missing battery current means no power map;
* the airborne duration and the battery pack temperature range (legs below 20 degC are flagged
  by the performance map: the pack's internal resistance is higher when cold);
* the manoeuvres the segmenter recognised: hovers, cruise legs (with mean ground speed) and
  stick-step windows per mode and axis.  The identification needs >= ``--min-steps`` step
  windows per mode/axis, otherwise it keeps the nominal closed-loop response; every axis of
  the ``--step-modes`` (default N) is checked.  Run it with ``--step-modes`` (empty) on the
  validation flight;
* the speed sweep as the performance map will use it (leg selection and pairing of
  :func:`mini2sim.perf.flight_map.flight_map`, no bootstrap): usable legs and complete
  opposite-heading pairs per planned ground speed (``--speeds``; default the flight plan
  2 4 6 8 10 12 14 on an identification flight, none when ``--step-modes`` is empty, i.e. on
  the validation flight; ``--speeds`` with no value skips it), and the drift check of the
  repeated 6 m/s pair (power of the last pair minus the first, against its U95).

Exit code 1 if a blocking problem was found (no current, too few steps, no cruise legs on an
identification flight, a planned speed without a usable pair, a drift beyond U95), so it can be
re-flown while still on site.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

import numpy as np

from mini2sim.logs.segment import segment_flight
from mini2sim.perf.flight_map import (
    MapConfig,
    check_log,
    flight_map,
    repeat_checks,
    speed_coverage,
)
from mini2sim.perf.sweep_synth import SWEEP_SPEEDS
from mini2sim.sysid.response import extract_windows
from mini2sim.validation.io import load_flight_log

#: stick axes whose closed-loop response the identification fits
CHANNELS = ("pitch", "roll", "throttle", "yaw")


def _columns_report(df) -> bool:
    """Print the column check; True if battery current is usable."""
    tab = check_log(df)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    cur = tab[tab.column == "batt_current"]
    return bool(len(cur) and cur.ok.iloc[0])


def _battery_report(df) -> None:
    """Airborne time and pack temperature range (cold packs bias the power map)."""
    t = df.index.to_numpy(dtype=float) if "t" not in df.columns else df["t"].to_numpy(float)
    print(f"\nairborne duration: {t[-1] - t[0]:.0f} s")
    if "batt_temp" in df.columns and np.isfinite(df["batt_temp"]).any():
        temp = df["batt_temp"].to_numpy(dtype=float)
        temp_c = temp - 273.15 if np.nanmean(temp) > 200 else temp
        print(f"pack temperature: {np.nanmin(temp_c):.1f} .. {np.nanmax(temp_c):.1f} degC")


def _manoeuvre_report(df, min_steps: int, modes: list[str]) -> list[str]:
    """Count recognised manoeuvres; return the blocking problems found."""
    segs = segment_flight(df)
    kinds = Counter(s.kind for s in segs)
    print("\nsegments:", dict(kinds))
    for s in (s for s in segs if s.kind == "cruise"):
        sl = (df.index >= s.t_start) & (df.index <= s.t_end) if "t" not in df.columns else (
            (df["t"] >= s.t_start) & (df["t"] <= s.t_end))  # fmt: skip
        v = np.hypot(df["vel_n"][sl], df["vel_e"][sl]).mean()
        print(f"  cruise {s.t_start:7.1f} s  {s.duration:5.1f} s  ~{v:4.1f} m/s")
    steps = Counter((w.mode, w.channel) for w in extract_windows(df, segs))
    print("step windows per mode/axis:", dict(steps))
    wanted = {(m, c) for m in modes for c in CHANNELS}
    problems = [f"{m}/{c}: {steps[(m, c)]} step windows < {min_steps}" for (m, c) in
                sorted(wanted) if steps[(m, c)] < min_steps]  # fmt: skip
    if modes and kinds["cruise"] == 0:  # identification flight: the speed sweep is missing
        problems.append("no cruise legs found")
    return problems


def _sweep_report(df, speeds: list[float], altitude: float) -> list[str]:
    """Usable legs / pairs per planned speed and the repeated-speed drift check."""
    if not speeds:
        return []
    fm = flight_map(df, MapConfig(n_boot=0, altitude_m=altitude))
    cov = speed_coverage(fm, speeds)
    print("\nspeed sweep (legs kept after the transient, pairs = opposite headings):")
    print(cov.to_string(index=False))
    rejected = [r for r in fm.selection if not r["kept"]]
    for r in rejected:
        print(f"  rejected leg at {r['t_start']:7.1f} s: {r['reason']}")
    problems = [f"{r.speed:g} m/s: no usable opposite-heading pair ({r.legs} leg(s))"
                for r in cov.itertuples() if not r.ok]  # fmt: skip
    for r in repeat_checks(fm.pairs):
        state = "ok" if r["ok"] else "DRIFT"
        print(f"repeat {r['speed']:g} m/s: dP = {r['dP']:+.2f} W, U95 {r['U95']:.2f} W  {state}")
        if not r["ok"]:
            problems.append(f"power drift at {r['speed']:g} m/s: {r['dP']:+.2f} W > U95")
    if not fm.offset.calibrated:
        print("attitude offset: NOT calibrated (no hovers on 4 headings found)")
    print("flags:\n  " + "\n  ".join(fm.flags) if fm.flags else "flags: none")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", help="decoded flight log (.json from dji-log, or .csv)")
    ap.add_argument("--min-steps", type=int, default=3)
    ap.add_argument(
        "--step-modes",
        nargs="*",
        default=["N"],
        help="modes where every stick axis needs >= --min-steps steps (empty: validation flight)",
    )
    ap.add_argument(
        "--speeds",
        nargs="*",
        type=float,
        default=None,
        help="planned ground speeds of the sweep [m/s] (default: the plan on an identification"
        " flight; empty: no sweep check)",
    )
    ap.add_argument("--altitude", type=float, default=0.0, help="flight altitude MSL [m]")
    args = ap.parse_args(argv)
    df = load_flight_log(args.log)
    problems = [] if _columns_report(df) else ["battery current missing: no power map"]
    _battery_report(df)
    problems += _manoeuvre_report(df, args.min_steps, args.step_modes)
    speeds = args.speeds if args.speeds is not None else (
        sorted(set(SWEEP_SPEEDS)) if args.step_modes else []
    )  # fmt: skip
    problems += _sweep_report(df, speeds, args.altitude)
    print("\n" + ("PROBLEMS:\n  " + "\n  ".join(problems) if problems else "OK"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
