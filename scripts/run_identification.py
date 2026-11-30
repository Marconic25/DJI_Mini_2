#!/usr/bin/env python
"""Identify the vehicle parameters from flight logs.

    python scripts/run_identification.py LOG [LOG ...] --mass 0.249 --out build/identified.yaml

``LOG`` is a ``dji-log`` JSON file (see ``scripts/decode_dji_log.sh``) or a CSV with the canonical
flight-log columns (``mini2sim.logs.schema``).  Logs are resampled to 10 Hz and trimmed to the
airborne part.  The output YAML holds every identified parameter with its uncertainty, the
diagnostics, the provenance (logs, segments detected and used, configuration, mass, seed) and the
vehicle parameter set ``vehicle_params`` obtained by mapping the identified quantities onto the
nominal parameter file (each change is listed under ``mapping`` as direct / effective).

    python scripts/run_identification.py --make-demo-logs build/demo [--plan reduced|full]

writes synthetic identification and validation logs (CSV, from a perturbed truth vehicle) that the
command above and ``scripts/run_validation.py`` can be tried on.

The stick dead-band of the controller is an input (``--deadband``, 0 reproduces a pure ``v = K u``
stick law; the simulator's equivalent autopilot uses 0.03).  Drag is modelled along the body axes
like the vehicle model (``--heading-frame`` selects the simpler heading-frame model).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mini2sim.sysid import IdentificationConfig, identify
from mini2sim.validation.io import load_flight_log, save_identification, write_csv_log
from mini2sim.vehicle.params import load_params


def make_demo_logs(out: Path, plan: str) -> None:
    """Write noisy synthetic identification and validation logs + the truth parameters."""
    from mini2sim.validation.synthetic_study import run_study, truth_wind_ned
    from mini2sim.vehicle.params import save_params

    out.mkdir(parents=True, exist_ok=True)
    st = run_study(plan, None, ("noisy",))
    write_csv_log(st.id_logs["noisy"], out / "identification_flight.csv")
    write_csv_log(st.val_logs["noisy"], out / "validation_flight.csv")
    save_params(st.truth, out / "truth_params.yaml")
    wn, we = truth_wind_ned()
    print(f"wrote {out}/identification_flight.csv, validation_flight.csv, truth_params.yaml")
    print(f"truth mass {st.truth.mass:.4f} kg, mean wind north/east {wn:.3f} / {we:.3f} m/s")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("logs", nargs="*", help="flight logs (.json from dji-log, or .csv)")
    ap.add_argument("--mass", type=float, help="measured take-off mass [kg] (required)")
    ap.add_argument("--out", default="build/identified.yaml", help="output YAML")
    ap.add_argument("--base", default=None, help="base parameter YAML (default: packaged nominal)")
    ap.add_argument("--rate", type=float, default=10.0, help="resampling rate [Hz]")
    ap.add_argument("--deadband", type=float, default=0.0, help="controller stick dead-band input")
    ap.add_argument("--rho", type=float, default=1.225, help="air density of the flights [kg/m^3]")
    ap.add_argument("--boot", type=int, default=0, help="bootstrap replicates (drag, responses)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heading-frame", action="store_true", help="heading-frame drag model")
    ap.add_argument("--make-demo-logs", metavar="DIR", help="write synthetic demo logs and exit")
    ap.add_argument("--plan", choices=("reduced", "full"), default="full", help="demo plan")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.make_demo_logs:
        make_demo_logs(Path(args.make_demo_logs), args.plan)
        return 0
    if not args.logs or args.mass is None:
        print("error: need at least one LOG and --mass (see --help)", file=sys.stderr)
        return 2
    logs = [load_flight_log(p, args.rate) for p in args.logs]
    cfg = IdentificationConfig(
        drag_body_axes=not args.heading_frame,
        response_stick_deadband=args.deadband,
        rho=args.rho,
        drag_n_boot=args.boot,
        response_n_boot=args.boot,
        seed=args.seed,
    )
    res = identify(logs, args.mass, cfg, names=[Path(p).name for p in args.logs])
    base = load_params(args.base)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_identification(res, base, out)
    print(f"identified {len(res.parameters)} quantities from {len(logs)} log(s) -> {out}")
    for k in ("drag.cda_x", "drag.k_lin", "hover.power", "battery.capacity_ah", "battery.r_int"):
        if k in res.parameters:
            e = res.parameters[k]
            print(f"  {k:24s} {e.value:10.4g} +- {e.std:.2g} {e.unit}")
    for g, (wn, we) in res.drag.wind.items() if res.drag else []:
        print(f"  wind log {g}: north {wn.value:.2f} +- {wn.std:.2f}, east {we.value:.2f} m/s")
    for w in res.warnings:
        print(f"  warning: {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
