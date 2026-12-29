#!/usr/bin/env python
"""Flight-measured performance and trim map from a speed-sweep flight (PERF-REQ-007).

    PYTHONPATH=src python scripts/run_performance_map.py SWEEP.json [--identified ID.yaml]
        [--mass 0.242] [--altitude 0] [--delta-t 0] [--boot 2000] --out build/perf_map
    PYTHONPATH=src python scripts/run_performance_map.py --synthetic-demo --out build/perf_map

``SWEEP.json`` is a ``dji-log`` JSON (or canonical CSV) of a sweep flown as in
``docs/performance_map.md`` (a hover on four headings, then legs at 6, 12, 2, 10, 4, 14, 8 and
6 m/s again, out and back on reciprocal headings, constant altitude).  ``--identified`` is a
``run_identification.py`` YAML: its ``vehicle_params`` (already mapped with
``to_vehicle_params`` / ``fit_rotor_power``) give the "identified" model curves next to the
nominal ones.  ``--synthetic-demo`` simulates a sweep with a known truth vehicle and draws the
truth as the "identified" curve.

Outputs in ``--out``: ``data_check.csv`` (valid fraction of the key columns), ``map.csv`` (one
row per leg pair: values and U95), ``legs.csv`` (every leg), ``summary.json`` (P_min with U95,
V_be, V_br with 95 % intervals, attitude offset, density, flags) and the figures
``power_curve.png``, ``tilt.png``, ``cda.png``, ``power_profile.png``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mini2sim.perf.flight_map import (  # noqa: E402
    MapConfig,
    flight_map,
    leg_table,
    map_table,
    model_curves,
    model_optimum_speeds,
    power_profile,
    summary,
    synthetic_sweep,
)
from mini2sim.vehicle.params import load_params  # noqa: E402

# Okabe-Ito, colour-blind safe (validated adjacent pairs); text stays in the text colour
C = {"meas": "#000000", "nom": "#0072B2", "ident": "#D55E00", "par": "#009E73", "grey": "#666666"}
KIND_C = {"hover": "#0072B2", "cruise": "#009E73", "step": "#E69F00", "climb": "#D55E00",
          "descent": "#CC79A7", "transition": "#BBBBBB"}  # fmt: skip
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 130, "font.size": 9})  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("log", nargs="?", help="speed-sweep flight log (.json from dji-log or .csv)")
    ap.add_argument("--identified", help="identification YAML (run_identification.py)")
    ap.add_argument("--mass", type=float, default=0.242, help="take-off mass [kg]")
    ap.add_argument("--mass-halfwidth", type=float, default=0.002, help="scale accuracy [kg]")
    ap.add_argument("--altitude", type=float, default=0.0, help="flight altitude MSL [m] (density)")
    ap.add_argument("--delta-t", type=float, default=0.0, help="ISA temperature offset [K]")
    ap.add_argument("--transient", type=float, default=6.0, help="seconds dropped per leg")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replicates (pairs)")
    ap.add_argument("--tilt-airspeed", action="store_true",
                    help="power curve vs air speed from the tilt (gust-corrected)")  # fmt: skip
    ap.add_argument("--synthetic-demo", action="store_true", help="run on a simulated sweep")
    ap.add_argument("--out", default="build/perf_map")
    return ap


def load_models(args):
    """Model parameter sets to compare with: always the nominal, plus identified / truth."""
    models = {"nominal": load_params()}
    if args.identified:
        from mini2sim.validation.io import load_identification

        models["identified"] = load_identification(args.identified)[0]
    return models


# ------------------------------------------------------------------------------ figures
def _errorbar(ax, x, y, yerr, xerr=None, label="flight (U95)"):
    ax.errorbar(x, y, yerr=yerr, xerr=xerr, fmt="o", ms=4, color=C["meas"], ecolor=C["grey"],
                elinewidth=1, capsize=2, label=label, zorder=3)  # fmt: skip


def _models(ax, curves, col):
    for name, df in curves.items():
        ax.plot(df["airspeed"], df[col], lw=2, color=C["nom" if name == "nominal" else "ident"],
                label=f"model, {name}")  # fmt: skip


def fig_power(fm, curves, legs, optima, out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    f = fm.fit
    if f is not None:
        ax.fill_between(f.grid, f.band[0], f.band[1], color=C["grey"], alpha=0.15, lw=0,
                        label="fit, 95 % pair bootstrap")  # fmt: skip
        ax.plot(f.grid, f.predict(f.grid), color=C["meas"], lw=1, ls="--", label="fit")
    _models(ax, curves, "power")
    m = legs["power"].notna()
    _errorbar(ax, legs["airspeed"][m], legs["power"][m], legs["power_U95"][m],
              legs["airspeed_U95"][m])  # fmt: skip
    if f is not None:
        for o, name in ((f.be, "V_be"), (f.br, "V_br")):
            if np.isfinite(o.value):  # open interval bounds drawn to the edge of the flown range
                lo = f.v_range[0] if o.ci95[0] is None else o.ci95[0]
                hi = f.v_range[1] if o.ci95[1] is None else o.ci95[1]
                ax.axvspan(lo, hi, color=C["par"], alpha=0.12, lw=0)
                ax.axvline(o.value, color=C["par"], lw=1)
                ax.text(o.value, ax.get_ylim()[1], f" {name} {o.value:.1f} m/s", va="top",
                        fontsize=8)  # fmt: skip
    for name, (vbe, vbr) in optima.items():
        col = C["nom" if name == "nominal" else "ident"]
        ys = np.interp([vbe, vbr], curves[name]["airspeed"], curves[name]["power"])
        ax.plot([vbe, vbr], ys, "v", color=col, ms=6)
    ax.set(xlabel="air speed [m/s]", ylabel="electrical power [W]",
           title="Power required, level flight")  # fmt: skip
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "power_curve.png")
    plt.close(fig)


def fig_simple(legs, curves, col, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    _models(ax, curves, col)
    m = legs["kind"] == "cruise"
    _errorbar(ax, legs["airspeed"][m], legs[col][m], legs[f"{col}_U95"][m])
    ax.set(xlabel="air speed [m/s]", ylabel=ylabel, title=title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_cda(legs, curves, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    m = (legs["kind"] == "cruise") & (legs["airspeed"] > 2.5)
    for col, c, lab in (("cda_total", C["meas"], "total 2D/(rho V^2)"),
                        ("cda_parasitic", C["par"], "parasitic (k_lin V removed)")):  # fmt: skip
        ax.errorbar(legs["airspeed"][m], legs[col][m], yerr=legs[f"{col}_U95"][m], fmt="o",
                    ms=4, color=c, capsize=2, label=f"flight, {lab}")  # fmt: skip
    for name, df in curves.items():
        col = C["nom" if name == "nominal" else "ident"]
        d = df[df["airspeed"] > 2.5]
        ax.plot(d["airspeed"], d["cda_total"], color=col, lw=2, label=f"model {name}, total")
        ax.plot(d["airspeed"], d["cda_parasitic"], color=col, lw=1, ls=":",
                label=f"model {name}, CdA_x")  # fmt: skip
    ax.set(xlabel="air speed [m/s]", ylabel="effective drag area [m^2]",
           title="Effective drag area (legs above 2.5 m/s air speed)")  # fmt: skip
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_profile(prof, energy, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [3, 1]})
    for kind, c in KIND_C.items():
        p = prof["power"].where(prof["kind"] == kind)
        if p.notna().any():
            ax.plot(prof["t"], p, color=c, lw=1, label=kind)
    ax.set(xlabel="time [s]", ylabel="electrical power [W]", title="Power over the flight")
    ax.legend(fontsize=7, ncol=3)
    kinds = [k for k in KIND_C if k in energy]
    bars = bx.barh(kinds, [energy[k] for k in kinds], color=[KIND_C[k] for k in kinds])
    bx.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    bx.set(xlabel="energy [Wh]", title=f"Energy per phase (total {energy['total']:.2f} Wh)")
    bx.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = MapConfig(mass_kg=args.mass, mass_halfwidth_kg=args.mass_halfwidth,
                    altitude_m=args.altitude, delta_t=args.delta_t,
                    transient_s=args.transient, n_boot=args.boot,
                    airspeed_from_tilt=args.tilt_airspeed)  # fmt: skip
    if args.synthetic_demo:
        df, truth, sc = synthetic_sweep()
        cfg = dataclasses.replace(cfg, altitude_m=float(sc["initial"]["height"]))
        models = {"nominal": load_params(), "truth": truth}
    elif args.log:
        from mini2sim.validation.io import load_flight_log

        df = load_flight_log(args.log)
        models = load_models(args)
    else:
        print("error: need a LOG or --synthetic-demo (see --help)", file=sys.stderr)
        return 2
    print(f"air density {cfg.rho:.4f} kg/m^3 (ISA {cfg.altitude_m:.0f} m, dT {cfg.delta_t:+.1f} K,"
          f" +-{100 * cfg.rho_halfwidth_rel:.0f} % in the CdA budget)")  # fmt: skip
    fm = flight_map(df, cfg)
    fm.data_check.to_csv(out / "data_check.csv", index=False)
    print(fm.data_check.to_string(index=False))
    legs = leg_table(fm)
    map_table(fm).to_csv(out / "map.csv", index=False)
    legs.to_csv(out / "legs.csv", index=False)
    vmax = max(float(legs["airspeed"].max()) * 1.05, 4.0) if len(legs) else 16.0
    grid = np.linspace(0.5, vmax, 80)
    curves = {n: model_curves(p, cfg, grid) for n, p in models.items()}
    optima = {n: model_optimum_speeds(p, cfg, vmax) for n, p in models.items()}
    summ = summary(fm)
    summ["model_optima"] = {n: {"v_be": a, "v_br": b} for n, (a, b) in optima.items()}
    summ["selection"] = fm.selection
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    if fm.has_power:
        fig_power(fm, curves, legs, optima, out)
        prof, energy = power_profile(df, fm.segments)
        fig_profile(prof, energy, out / "power_profile.png")
    fig_simple(legs, curves, "tilt_deg", "trim tilt [deg]", "Trim tilt", out / "tilt.png")
    fig_cda(legs, curves, out / "cda.png")
    if fm.fit is not None:
        f = fm.fit
        pm = summ["p_min"]
        print(f"P_min {f.pmin.text('W')}; U95 incl. current gain {pm['U95']:.2f} W" if pm else
              "P_min: not determined")  # fmt: skip
        print(f"V_be  {f.be.text()}\nV_br  {f.br.text()}")
    print("flags:\n  " + "\n  ".join(fm.flags) if fm.flags else "flags: none")
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
