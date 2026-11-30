#!/usr/bin/env python
"""Simulator-fidelity report of a calibrated model on one or more flights.

    python scripts/fidelity_report.py CALIBRATED.yaml LOG.json [LOG.json ...] --out build/fidelity

For each log (pooled in the outputs):

* windowed replay (``--window`` s, default 20) -> error versus prediction horizon for horizontal
  and vertical position, horizontal speed and heading, compared with published values
  (``horizon.png``, ``horizon.csv``);
* every clean stick step replayed on its own from the logged state and checked against
  FAA-style tolerances (steady response ±10 % or an absolute value, response time ±20 % or
  0.3 s, overshoot ±10 % of the step) -> ``steps.png``, ``steps.csv``;
* ``fidelity.md`` (tables) and ``fidelity.json`` (headline numbers).

Use a flight that was *not* used for calibration for a validation statement; ``--held-out``
only changes the wording of the report.  Wind: ``--wind N E`` [m/s, towards]; ``--use-cal-wind``
takes the mean of the calibration YAML; otherwise calm air (the replay error depends little on
it, see docs/calibration.md section 7).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mini2sim.validation.fidelity import (
    LITERATURE,
    Tolerances,
    horizon_figure,
    horizon_profile,
    step_fidelity,
    steps_figure,
)
from mini2sim.validation.io import load_flight_log, load_identification
from mini2sim.validation.replay import replay
from mini2sim.validation.report import md_table

REPORT_HORIZONS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("calibrated")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="build/fidelity")
    ap.add_argument("--window", type=float, default=20.0)
    ap.add_argument("--wind", type=float, nargs=2, metavar=("N", "E"))
    ap.add_argument("--use-cal-wind", action="store_true", help="use the YAML mean wind")
    ap.add_argument("--held-out", action="store_true", help="the logs were not used to calibrate")
    ap.add_argument("--title", default="")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params, winds, _ = load_identification(args.calibrated)
    if args.wind:
        wind = tuple(args.wind)
    elif args.use_cal_wind and winds:
        wind = tuple(np.mean(list(winds.values()), axis=0))
    else:
        wind = None

    results, tables, traces = [], [], []
    for lp in args.logs:
        log = load_flight_log(lp)
        results.append(replay(log, params, wind, window_s=args.window))
        f = step_fidelity(log, params, wind)
        if len(f.table):
            tables.append(f.table.assign(log=Path(lp).name))
            traces += f.traces
        print(f"{Path(lp).name}: {len(f.table)} step events")
    prof = horizon_profile(results)
    prof.to_csv(out / "horizon.csv")
    scope = "held-out flight(s)" if args.held_out else "flight(s) also used for calibration"
    title = args.title or f"Replay error vs prediction horizon, {len(args.logs)} {scope}"
    horizon_figure(prof, out / "horizon.png", title)

    from mini2sim.validation.fidelity import StepFidelity

    steps = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    fid = StepFidelity(steps, traces)
    if len(steps):
        steps.to_csv(out / "steps.csv", index=False)
        steps_figure(fid, out / "steps.png")

    rows = []
    for h in REPORT_HORIZONS:
        if h in prof.index:
            r = prof.loc[h]
            rows.append({"horizon_s": h, "pos_h_mae": r["pos_h_mae"], "pos_h_p50": r["pos_h_p50"],
                         "pos_h_p95": r["pos_h_p95"], "pos_d_p95": r["pos_d_p95"],
                         "vel_h_p95": r["vel_h_p95"], "yaw_p95": r["yaw_p95"]})  # fmt: skip
    head = pd.DataFrame(rows)
    tol = Tolerances()
    md = [f"# Simulator fidelity: {', '.join(Path(p).name for p in args.logs)}", ""]
    md += [f"Model `{Path(args.calibrated).name}`, {scope}, re-initialisation every "
           f"{args.window:g} s, wind {wind if wind else 'calm'}.", ""]  # fmt: skip
    md += ["## Error versus prediction horizon", "", md_table(head, "{:.2f}", index=False),
           "", "Units: m, m/s, deg. ![horizon](horizon.png)", ""]  # fmt: skip
    md += ["Published reference points:", ""]
    md += [f"* {r['source']} ({r['vehicle']}, {r['model']}): {r['metric']} {r['pos_m']} m "
           f"{'at ' + str(r['horizon_s']) + ' s' if r['horizon_s'] else 'over whole missions'}"
           for r in LITERATURE]  # fmt: skip
    md += ["", "## Stick steps against tolerance bands", ""]
    if len(steps):
        md += [f"Tolerances (the less restrictive of relative and absolute): steady "
               f"±{tol.steady_rel:.0%} or 0.3 m/s / 0.2 m/s / 3 deg/s, response time "
               f"±{tol.time_rel:.0%} or {tol.time_abs} s, overshoot ±{tol.overshoot:.0%} of "
               "the step.", "", md_table(fid.summary(), "{:.0f}"), "",
               "![steps](steps.png)", ""]  # fmt: skip
    else:
        md += ["No clean stick steps found (fly the step cards of docs/flight_test_plan.md).", ""]
    (out / "fidelity.md").write_text("\n".join(md))
    summary = {
        "logs": [Path(p).name for p in args.logs],
        "held_out": args.held_out,
        "window_s": args.window,
        "horizon": head.to_dict(orient="records"),
        "steps": {
            "events": int(len(steps)),
            "pass_rate": float(steps["pass"].mean()) if len(steps) else None,
        },  # fmt: skip
    }
    (out / "fidelity.json").write_text(json.dumps(summary, indent=1))
    print(head.round(2).to_string(index=False))
    if len(steps):
        print(fid.summary())
    print(f"report in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
