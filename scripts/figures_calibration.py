#!/usr/bin/env python
"""Figures of the real-flight calibration (README / docs/calibration.md).

    python scripts/figures_calibration.py CALIBRATED.yaml REPLAY_LOG LOG [LOG ...] --out docs/img

* ``stick_curves.png``: quasi-steady yaw rate and climb rate versus stick of all LOGs, with the
  identified curves ``K f(s)`` per mode (sysid.stick_curve);
* ``replay_before_after.png``: horizontal position error versus time since re-initialisation
  (20 s windows) on REPLAY_LOG, for the model without stick shaping (expo = 0, yaw limits from
  the step responses) and for the calibrated model.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from mini2sim.sysid.stick_curve import (  # noqa: E402
    _deadband,
    expo,
    fit_stick_curve,
    steady_samples,
)
from mini2sim.validation.io import load_flight_log, load_identification  # noqa: E402
from mini2sim.validation.replay import replay  # noqa: E402

COL = {"C": "#7a6ff0", "N": "#3aa655", "S": "#e0434f"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("calibrated")
    ap.add_argument("replay_log")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="docs/img")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = [load_flight_log(p) for p in args.logs]

    # ---- stick curves
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ch, unit in ((axs[0], "yaw", "yaw rate [deg/s]"), (axs[1], "v", "climb rate [m/s]")):
        fit = fit_stick_curve(logs, ch)
        d = np.concatenate([steady_samples(lg, ch).to_records() for lg in logs])
        s = np.linspace(-1, 1, 201)
        for g, k in fit.gain.items():
            m = g[0]
            sel = d["mode"] == g
            ax.scatter(d["s"][sel], d["y"][sel], s=4, alpha=0.25, color=COL[m], linewidths=0)
            ss = s[s > 0] if g.endswith("+") else (s[s < 0] if g.endswith("-") else s)
            if ch == "v":
                ax.plot(ss, k * expo(_deadband(ss, 0.03), fit.expo), color=COL[m], lw=2)
            else:
                ax.plot(ss, k * expo(_deadband(ss, 0.03), fit.expo), color=COL[m], lw=2, label=m)
        lin = max(fit.gain.values()) * _deadband(s, 0.03)
        if ch == "yaw":
            ax.plot(s, lin, color="0.6", lw=1, ls="--", label="linear")
        ax.set_xlabel("stick [-]")
        ax.set_ylabel(unit)
        ax.set_title(f"{ch}: expo e = {fit.expo:.2f} ± {fit.expo_std:.2f}")
        ax.grid(alpha=0.3)
    axs[0].legend(title="mode", loc="upper left")
    fig.suptitle("Stick shaping of the DJI flight controller, identified from 4 real flights")
    fig.tight_layout()
    fig.savefig(out / "stick_curves.png", dpi=130)
    plt.close(fig)

    # ---- replay error growth, before / after
    params, winds, _ = load_identification(args.calibrated)
    with open(args.calibrated) as fh:
        raw = yaml.safe_load(fh)
    wind = tuple(np.mean(list(winds.values()), axis=0)) if winds else None
    apn = params.autopilot
    # "before": no stick shaping, yaw limits of the step-response identification
    before_modes = {
        m: dataclasses.replace(lim, max_yaw_rate_deg_s=_old(raw, m, lim.max_yaw_rate_deg_s))
        for m, lim in apn.modes.items()
    }
    ap0 = dataclasses.replace(
        apn, stick_expo_h=0.0, stick_expo_v=0.0, stick_expo_yaw=0.0, modes=before_modes
    )
    before = params.replace(autopilot=ap0)
    log = load_flight_log(args.replay_log)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cases = (("linear sticks", before, "0.55"), ("identified stick curves", params, "#1f9bb0"))
    for lab, p, c in cases:
        e = replay(log, p, wind, window_s=20.0).error
        b = np.round(e["horizon"] / 1.0).astype(int)
        g = e.groupby(b)["pos_h"]
        h = g.median().index.to_numpy() * 1.0
        ax.plot(h, g.median().to_numpy(), color=c, lw=2, label=f"{lab}: median")
        ax.fill_between(h, g.quantile(0.25), g.quantile(0.95), color=c, alpha=0.18)
        print(f"{lab}: p95 at 20 s = {g.quantile(0.95).iloc[-1]:.1f} m")
    ax.set_xlabel("time since re-initialisation [s]")
    ax.set_ylabel("horizontal position error [m]")
    ax.set_title("Replay of the flight of 2026-11-30 (band: 25th-95th percentile)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "replay_before_after.png", dpi=130)
    plt.close(fig)
    print(f"figures in {out}")
    return 0


def _old(raw: dict, mode: str, default: float) -> float:
    """Yaw-rate limit before the stick-curve fit (``old`` value in the mapping)."""
    key = f"autopilot.modes.{mode}.max_yaw_rate_deg_s"
    olds = [m.get("old") for m in raw.get("mapping", []) if m.get("param") == key]
    return float(olds[-1]) if olds and olds[-1] is not None else default


if __name__ == "__main__":
    sys.exit(main())
