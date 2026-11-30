#!/usr/bin/env python
"""Merge identification results and add the identified stick curves into one calibrated model.

    python scripts/build_calibrated_model.py BASE.yaml LOG [LOG ...] \\
        [--drag-from RELAXED.yaml] --out build/calibrated.yaml

* ``BASE.yaml`` -- output of ``run_identification.py`` (step responses, battery, hover, ...);
* ``--drag-from`` -- a second identification whose drag fit, rotor drag and wind replace the
  ones of the base (e.g. a run with relaxed cruise-leg thresholds, which finds more legs);
* the logs are used to fit the stick shaping (:mod:`mini2sim.sysid.stick_curve`): yaw expo and
  full-stick yaw rate per mode, throttle expo and climb/descent limits per mode, horizontal expo
  (wind of the identification removed, speed limits kept from the cruise legs).

The output has the same format as ``run_identification.py`` (``vehicle_params``, ``wind_ned``,
``mapping``, ...), so ``run_validation.py`` and ``export_replay.py`` read it unchanged.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import yaml

from mini2sim.sysid.stick_curve import fit_stick_curve
from mini2sim.validation.io import load_flight_log


def _note(mapping, param, old, new, source, kind="direct"):
    mapping.append({"param": param, "old": old, "new": new, "kind": kind, "source": source})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--drag-from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=10.0)
    args = ap.parse_args(argv)

    with open(args.base) as fh:
        out = yaml.safe_load(fh)
    vp = out["vehicle_params"]
    mapping = out.setdefault("mapping", [])
    if args.drag_from:
        with open(args.drag_from) as fh:
            other = yaml.safe_load(fh)
        ovp = other["vehicle_params"]
        vp["aero"]["cda"] = ovp["aero"]["cda"]
        vp["aero"]["rotor_drag_k"] = ovp["aero"]["rotor_drag_k"]
        out["wind_ned"] = other.get("wind_ned", out.get("wind_ned"))
        out["drag"] = other.get("drag", out.get("drag"))
        what = "aero.cda, aero.rotor_drag_k, wind_ned"
        _note(mapping, what, None, "merged", args.drag_from, "merged")

    logs = [load_flight_log(p, args.rate) for p in args.logs]
    wind = out.get("wind_ned") or {}
    # wind per log index of *this* call: only usable when the logs are those of the identification
    winds = {int(k): v for k, v in wind.items()} if len(wind) else None
    apar = vp["autopilot"]
    modes = apar["modes"]
    fits = {}

    yaw = fit_stick_curve(logs, "yaw")
    fits["yaw"] = yaw.as_dict()
    apar["stick_expo_yaw"] = round(yaw.expo, 4)
    for m, k in yaw.gain.items():
        old = modes[m]["max_yaw_rate_deg_s"]
        modes[m]["max_yaw_rate_deg_s"] = round(k, 3)
        _note(
            mapping, f"autopilot.modes.{m}.max_yaw_rate_deg_s", old, round(k, 3), "stick_curve yaw"
        )
    _note(mapping, "autopilot.stick_expo_yaw", 0.0, apar["stick_expo_yaw"], "stick_curve yaw")

    v = fit_stick_curve(logs, "v")
    fits["v"] = v.as_dict()
    apar["stick_expo_v"] = round(v.expo, 4)
    for g, k in v.gain.items():
        m, sign = g[0], g[1]
        key = "max_climb" if sign == "+" else "max_descent"
        old = modes[m][key]
        modes[m][key] = round(k, 3)
        _note(mapping, f"autopilot.modes.{m}.{key}", old, round(k, 3), "stick_curve throttle")
    _note(mapping, "autopilot.stick_expo_v", 0.0, apar["stick_expo_v"], "stick_curve throttle")

    if winds:
        idx = [i for i in winds if i < len(logs)]
        hw = {j: winds[i] for j, i in enumerate(idx)}
        h = fit_stick_curve([logs[i] for i in idx], "h", winds=hw)
        fits["h"] = h.as_dict()
        if np.isfinite(h.expo_std) and h.expo_std < 0.1:
            apar["stick_expo_h"] = round(h.expo, 4)
            src = "stick_curve pitch/roll (wind removed)"
            _note(mapping, "autopilot.stick_expo_h", 0.0, apar["stick_expo_h"], src)

    out["stick_curves"] = fits
    with open(args.out, "w") as fh:
        yaml.safe_dump(out, fh, sort_keys=False)
    for ch, f in fits.items():
        print(f"{ch:3s} expo {f['expo']:.3f} +- {f['expo_std']:.3f}  gains {f['gain']}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
