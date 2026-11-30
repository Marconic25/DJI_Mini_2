#!/usr/bin/env python
"""Replay a flight with an identified model and export it for the 3D viewer.

    python scripts/export_replay.py IDENTIFIED.yaml LOG.json --out viewer/data/flight.json \\
        [--windows 20] [--t-start 250 --t-end 760] [--title "..."]

Runs the open-loop replay and the windowed replays (re-initialised from the log every
``--windows`` seconds) and writes the compact JSON read by ``viewer/index.html``.  The wind of
the identification is used unless ``--wind N E`` is given.  Geodetic coordinates are not
exported unless ``--geo``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from mini2sim.validation.io import load_flight_log, load_identification
from mini2sim.validation.replay import replay
from mini2sim.viz.export import export_replay


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("identified")
    ap.add_argument("log")
    ap.add_argument("--out", default="viewer/data/flight.json")
    ap.add_argument("--windows", type=float, nargs="*", default=[20.0])
    ap.add_argument("--no-full", action="store_true")
    ap.add_argument("--wind", type=float, nargs=2, metavar=("N", "E"))
    ap.add_argument("--t-start", type=float)
    ap.add_argument("--t-end", type=float)
    ap.add_argument("--title", default="")
    ap.add_argument("--geo", action="store_true", help="include the home point lat/lon")
    ap.add_argument("--rate", type=float, default=10.0)
    args = ap.parse_args(argv)

    params, winds, _ = load_identification(args.identified)
    wind = tuple(args.wind) if args.wind else (
        tuple(np.mean(list(winds.values()), axis=0)) if winds else None)  # fmt: skip
    log = load_flight_log(args.log, args.rate)
    kw = {"t_start": args.t_start, "t_end": args.t_end}
    reps = {}
    if not args.no_full:
        reps["open loop"] = replay(log, params, wind, window_s=None, **kw)
    for h in args.windows:
        reps[f"re-sync every {h:g} s"] = replay(log, params, wind, window_s=h, **kw)
    metrics = {}
    for k, r in reps.items():
        e = r.error
        pk = e.groupby("window")["pos_h"].max()
        metrics[k] = {
            "rmse_h": float(np.sqrt(np.mean(e["pos_h"] ** 2))),
            "p95_h": float(np.percentile(e["pos_h"], 95)),
            "peak_p95_h": float(np.percentile(pk, 95)),
            "n_windows": int(len(pk)),
        }
    ap_ = params.autopilot
    summary = {
        "mass_kg": params.mass,
        "cda_x_m2": params.aero.cda[0],
        "wind_ne": None if wind is None else [round(float(w), 2) for w in wind[:2]],
        "max_speed_h": {m: round(v.max_speed_h, 2) for m, v in ap_.modes.items()},
        "max_yaw_rate_deg_s": {m: round(v.max_yaw_rate_deg_s, 1) for m, v in ap_.modes.items()},
        "stick_expo": {"h": ap_.stick_expo_h, "v": ap_.stick_expo_v, "yaw": ap_.stick_expo_yaw},
        "vel_h_wn": round(ap_.vel_h_wn, 3),
        "battery_capacity_mah": round(params.battery.capacity_mah, 0),
    }
    p = export_replay(
        log, reps, args.out, title=args.title or Path(args.log).stem, raw_json=args.log,
        params_summary=summary, metrics=metrics, include_geo=args.geo,
        notes=[f"model: {Path(args.identified).name}"],
    )  # fmt: skip
    print(f"written {p} ({p.stat().st_size / 1e6:.2f} MB)")
    for k, m in metrics.items():
        print(f"  {k}: rmse {m['rmse_h']:.1f} m, p95 {m['p95_h']:.1f} m,", end=" ")
        print(f"window peak p95 {m['peak_p95_h']:.1f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
