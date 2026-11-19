"""Rebuild the shipped NESC reference files from the public NESC Academy data.

The NESC publishes, for each check-case, the trajectories of several
independent 6-DoF simulations ("Sim 01", "Sim 02", ...) from the 2015
assessment (NASA/TM-2015-218675). This script downloads them and writes, per
case,

* ``data/atmos_0N_ref.csv``  - the **median over the participating sims** at
  every common 0.1 s sample (Euler angles are unwrapped to the first sim
  before the median is taken), restricted to the columns the harness outputs;
* ``data/participants.json``  - for every column the maximum deviation of any
  single participant from that median (and the number of participants that
  report the column), which is the empirical agreement of the NESC sims and
  the basis of :mod:`mini2sim.verification.nesc.tolerances`.

Usage (needs network access)::

    python -m mini2sim.verification.nesc.build_reference

Source URLs: ``https://nescacademy.nasa.gov/workshop/FlightSim/2015/atmos_scn_0N/Atmos_0N_sim_MM.csv``
(listed in ``/workshop/FlightSim/js/2015/dates.js`` on the same host).
"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://nescacademy.nasa.gov/workshop/FlightSim/2015"
DATA_DIR = Path(__file__).parent / "data"
ANGLES = ("eulerAngle_deg_Yaw", "eulerAngle_deg_Pitch", "eulerAngle_deg_Roll")


def _fetch(url: str) -> pd.DataFrame | None:
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
            return pd.read_csv(io.BytesIO(resp.read()))
    except Exception:  # noqa: BLE001 - missing sim numbers are expected (404)
        return None


def build_case(
    case: int, sim_numbers=range(1, 10), sample_dt: float = 0.1
) -> tuple[pd.DataFrame, dict]:
    """Download all sims of ``case`` and return (median table, participant statistics)."""
    sims = {}
    for k in sim_numbers:
        df = _fetch(f"{BASE}/atmos_scn_{case:02d}/Atmos_{case:02d}_sim_{k:02d}.csv")
        if df is None:
            continue
        step = int(round(sample_dt / float(df["time"].iloc[1] - df["time"].iloc[0])))
        sims[k] = df.iloc[::step].reset_index(drop=True)
    n = min(len(d) for d in sims.values())
    cols = list(dict.fromkeys(c for d in sims.values() for c in d.columns if not c.endswith(".1")))
    out = {"time": sims[min(sims)]["time"].to_numpy()[:n]}
    stats = {}
    for c in cols:
        if c == "time":
            continue
        arrs = [d[c].to_numpy()[:n] for d in sims.values() if c in d.columns]
        arr = np.array(arrs)
        if c in ANGLES:
            ref = arr[0]
            arr = ref + (arr - ref + 180.0) % 360.0 - 180.0
        med = np.median(arr, axis=0)
        out[c] = med
        stats[c] = {
            "n_sims": int(len(arrs)),
            "max_dev_per_sim": [float(np.max(np.abs(a - med))) for a in arr],
        }
    return pd.DataFrame(out), {"sims": sorted(sims), "columns": stats}


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    summary = {}
    for case in (1, 2, 3):
        df, stats = build_case(case)
        df.to_csv(DATA_DIR / f"atmos_{case:02d}_ref.csv", index=False, float_format="%.15g")
        summary[f"case{case}"] = stats
    (DATA_DIR / "participants.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
