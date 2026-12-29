"""Speed-damping derivatives X_u / Y_v of one identification flight, by two independent routes.

    python scripts/run_translational.py FLIGHT1.json --mass 0.242 --rho 1.24 --out build/transl

* steady route: the slope of the steady-leg drag fit, ``X_u = -(1/m) dD/dV`` (precise, but it
  assumes the drag law);
* dynamic route: the closed-loop translational equation ``du/dt = X_u u + X_theta theta + ...``
  identified with the stick as instrumental variable (no drag law assumed, noisier).  The tilt
  gain ``X_theta`` must come out near ``-g``: a built-in check of the method.

Writes ``forward.csv``, ``lateral.csv`` (per speed bin, IV and OLS), ``steady.csv`` (per leg)
and ``summary.json`` to ``--out``.  See docs/translational_derivatives.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mini2sim.logs.segment import segment_flight
from mini2sim.sysid.drag import extract_legs, fit_drag
from mini2sim.sysid.translational import identify_translational, steady_xu_legs, xu_line
from mini2sim.validation.io import load_flight_log


def _steady(df, mass: float, rho: float):
    """Drag fit of the reciprocal steady legs (body axes): wind and the drag law."""
    legs = extract_legs(df, segment_flight(df), body_axes=True)
    return fit_drag(legs, mass, rho=rho)


def _summary(res: dict, drag, rho: float) -> dict:
    """Pooled tilt gains, the dynamic X_u(V) line and the warnings, as plain numbers."""
    out = {"wind_ne_towards": [e.value for e in drag.wind[0]], "rho": rho}
    for axis, r in res.items():
        out[axis] = {
            "pooled_iv": {k: [e.value, e.std] for k, e in r.pooled_iv.items()},
            "pooled_ols": {k: [e.value, e.std] for k, e in r.pooled_ols.items()},
            "warnings": r.warnings,
        }
    line = xu_line(res["forward"], rho)
    out["forward"]["xu_line"] = {k: [e.value, e.std] for k, e in line.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", help="identification flight (.json from dji-log, or .csv)")
    ap.add_argument("--mass", type=float, required=True, help="take-off mass [kg]")
    ap.add_argument("--rho", type=float, default=1.225, help="air density [kg/m^3]")
    ap.add_argument("--out", default="build/translational")
    args = ap.parse_args(argv)
    df = load_flight_log(args.log)
    drag = _steady(df, args.mass, args.rho)
    wind = tuple(e.value for e in drag.wind[0])
    res = identify_translational([df], wind_ne=[wind])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for axis, r in res.items():
        r.table().to_csv(out / f"{axis}.csv", index=False)
        print(f"\n{axis}:\n{r.table().round(3).to_string(index=False)}")
        for w in r.warnings:
            print(f"  WARNING: {w}")
    steady_xu_legs(drag).to_csv(out / "steady.csv", index=False)
    summary = _summary(res, drag, args.rho)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("wind_ne_towards", "rho")}))
    print("forward pooled IV:", summary["forward"]["pooled_iv"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
