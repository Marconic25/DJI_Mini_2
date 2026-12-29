#!/usr/bin/env python
"""Validate an identified model on held-out flights (replay of the recorded sticks).

    python scripts/run_validation.py build/identified.yaml HELD_OUT_LOG [...] --out build/validation

``identified.yaml`` comes from ``scripts/run_identification.py``.  Every held-out log is replayed
through the simulator with the identified vehicle parameters and a constant wind estimate, as one
open-loop run and re-initialised from the log every ``--windows`` seconds; the report
(``report.md`` + PNG figures in ``--out``) contains the error statistics, the error growth with
horizon and the requirement verdicts.

* wind: ``--wind NORTH EAST`` [m/s, towards] overrides the wind of the identification flight(s)
  stored in the YAML (default: its mean) -- use the wind of the held-out flight when it differs;
* ``--threshold X`` evaluates VAL-REQ-001 (20 s windows, p95 of the window peak horizontal
  position error < X m).  Without it VAL-REQ-001 is reported NOT EVALUATED (threshold TBD);
* ``--endurance-log HOVER_LOG`` compares the predicted with the measured hover endurance
  (VAL-REQ-002, SOC slope of a hover of several minutes extrapolated to the reserve);
* ``--stick-delay S`` delays the recorded sticks in the replay (log latency compensation).

    python scripts/run_validation.py --synthetic-demo [--plan reduced|full] --out build/validation

runs the whole synthetic study (truth vehicle, identification, held-out flight, replay) and writes
the report; no logs are needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from mini2sim.validation.io import load_flight_log, load_identification
from mini2sim.validation.metrics import measured_hover_endurance, predict_hover_endurance
from mini2sim.validation.replay import replay
from mini2sim.validation.report import build_report, parameters_frame, replay_verdicts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("identified", nargs="?", help="identified YAML (run_identification.py)")
    ap.add_argument("logs", nargs="*", help="held-out flight logs (.json or .csv)")
    ap.add_argument("--out", default="build/validation")
    ap.add_argument("--windows", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    ap.add_argument("--no-full", action="store_true", help="skip the open-loop full-horizon replay")
    ap.add_argument(
        "--wind", type=float, nargs=2, metavar=("N", "E"), help="wind towards N/E [m/s]"
    )
    ap.add_argument("--threshold", type=float, help="VAL-REQ-001 threshold [m] (20 s windows)")
    ap.add_argument("--endurance-log", help="hover log for the endurance check")
    ap.add_argument("--soc-reserve", type=float, default=0.2)
    ap.add_argument("--stick-delay", type=float, default=0.0)
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--synthetic-demo", action="store_true")
    ap.add_argument("--plan", choices=("reduced", "full"), default="full", help="demo plan")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.synthetic_demo:
        from mini2sim.validation.demo import run_demo

        out = run_demo(args.out, plan=args.plan)
        print(f"report: {out['report']}")
        for v in out["verdicts"]:
            print(f"  {v.id}: {v.verdict}  {v.value}  ({v.threshold})")
        return 0
    if not args.identified or not args.logs:
        print("error: need IDENTIFIED.yaml and at least one held-out LOG (see --help)",
              file=sys.stderr)  # fmt: skip
        return 2
    params, winds, parameters = load_identification(args.identified)
    if args.wind is not None:
        wind = tuple(args.wind)
    elif winds:
        wind = tuple(np.mean(list(winds.values()), axis=0))
        print(f"using the mean identification wind {wind[0]:.2f} / {wind[1]:.2f} m/s (N/E)")
    else:
        wind = None
        print("warning: no wind estimate available, replaying in calm air")
    horizons = [*args.windows] + ([] if args.no_full else [None])
    out_root = Path(args.out)
    status = 0
    for path in args.logs:
        log = load_flight_log(path, args.rate)
        replays = {
            # windows shorter than 1 s (e.g. 0.5 s) must not be dropped by the 1 s default minimum
            h: replay(
                log,
                params,
                wind,
                window_s=h,
                stick_delay_s=args.stick_delay,
                min_window_s=min(1.0, h) if h else 1.0,
            )
            for h in horizons
        }
        endurance = None
        if args.endurance_log:
            hov = load_flight_log(args.endurance_log, args.rate)
            m = measured_hover_endurance(hov, 1.0, args.soc_reserve)
            pr = predict_hover_endurance(params, 1.0, args.soc_reserve)
            endurance = {"measured_s": m["endurance_s"], "predicted_s": pr["endurance_s"]}
        verdicts = replay_verdicts(
            replays, 20.0 if 20.0 in args.windows else args.windows[-1], args.threshold,
            None, endurance,
        )  # fmt: skip
        d = out_root / Path(path).stem if len(args.logs) > 1 else out_root
        rep = build_report(
            d,
            f"Validation report: {Path(path).name}",
            replays,
            verdicts,
            parameters=parameters_frame(parameters),
            requirement_horizon=20.0 if 20.0 in args.windows else args.windows[-1],
            requirement_threshold=args.threshold,
            provenance={
                "identified": args.identified,
                "log": str(path),
                "wind (N/E)": wind,
                "stick delay [s]": args.stick_delay,
            },  # fmt: skip
        )
        print(f"report: {rep}")
        for v in verdicts:
            print(f"  {v.id}: {v.verdict}  {v.value}  ({v.threshold})")
            status |= v.verdict == "FAIL"
    return int(status)


if __name__ == "__main__":
    sys.exit(main())
