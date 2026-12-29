"""Virtual flight-test design: leg duration for V_be (A) and instrumentation for derivatives (B).

Usage::

    PYTHONPATH=src python scripts/run_test_design.py --out build/test_design
    PYTHONPATH=src python scripts/run_test_design.py --seeds-a 8 --seeds-b 4   # quick look

Writes ``results.json``, ``vbe_vs_leg_duration.csv``, ``derivative_uncertainty.csv`` and the
two figures ``vbe_u95_vs_leg_duration.png`` and ``derivative_uncertainty.png``.
See ``docs/test_design.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process

import matplotlib  # noqa: E402
import matplotlib.patches  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mini2sim.perf import test_design as td  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
SYMBOL = {"X_u": "$X_u$", "M_u": "$M_u$", "M_q": "$M_q$ (/$\\omega_{ref}$)", "M_d": "$M_\\delta$"}


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_vbe(res: dict, path: Path) -> None:
    """U95 (2 sigma spread over seeds) and bias of V_be vs steady-leg duration."""
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    names = {"pair_average": "pair average vs ground speed", "wind_fit": "wind fitted from legs"}
    for color, est in zip(SERIES, ("pair_average", "wind_fit"), strict=False):
        rows = [r for r in res["rows"] if r["estimator"] == est]
        d = [r["duration_s"] for r in rows]
        ax.plot(d, [r["u95_2sigma"] for r in rows], "-o", color=color, lw=2, ms=6,
                label=f"U95 (2σ), {names[est]}")  # fmt: skip
        ax.plot(d, [abs(r["bias"]) for r in rows], "--s", color=color, lw=1.5, ms=5,
                label=f"|bias|, {names[est]}")  # fmt: skip
    ax.set_xlabel("steady-leg duration [s]", color=TEXT)
    ax.set_ylabel("best-endurance speed error [m/s]", color=TEXT)
    v = res["v_be_true"]["exact"]
    ax.set_title(f"$V_{{be}}$ uncertainty vs leg duration (true $V_{{be}}$ = {v:.2f} m/s, "
                 f"{res['n_seeds']} simulated sweeps)", color=TEXT, fontsize=10)  # fmt: skip
    ax.set_ylim(bottom=0)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.text(0.01, 0.01, "Simulated: Monte Carlo of the 6-DoF model, 3 m/s wind, light Dryden "
             "turbulence, DJI-like battery V/I noise.", fontsize=7, color=TEXT2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_derivatives(res: dict, path: Path) -> None:
    """Grouped bars: relative U95 of each derivative per instrumentation, per flight condition."""
    main = ("hover", "level_5ms")
    calm = [c for c in res["conditions"] if c["excitation"]["label"] in main]
    fig, axes = plt.subplots(1, len(calm), figsize=(11.0, 4.9), dpi=150, sharey=True)
    axes = np.atleast_1d(axes)
    configs = td.INSTRUMENTATION
    width = 0.8 / len(configs)
    cap = 10.0  # 1000 %
    for ax, cond in zip(axes, calm, strict=True):
        v = cond["truth"]["airspeed"]
        rows = [r for r in res["rows"] if r["condition"] == cond["excitation"]["label"]]
        for j, (c, color) in enumerate(zip(configs, SERIES, strict=True)):
            for i, name in enumerate(td.DERIVATIVES):
                r = next(x for x in rows if x["instrumentation"] == c and x["derivative"] == name)
                x = i + (j - (len(configs) - 1) / 2) * width
                val = min(r["rel_u95"], cap)
                ni = not r["identifiable"]
                ax.bar(x, val, width * 0.9, color=color, hatch="///" if ni else None,
                       edgecolor="white", lw=0.5)  # fmt: skip
                if ni:
                    ax.text(x, val * 1.15, "n.i.", ha="center", fontsize=6.5, color=TEXT)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 30)
        ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
        ax.set_xticks(range(len(td.DERIVATIVES)), [SYMBOL[n] for n in td.DERIVATIVES])
        ax.set_title("hover" if v == 0 else f"level flight {v:g} m/s", color=TEXT, fontsize=10)
        _style(ax)
    axes[0].set_ylabel("relative U95 = 2·√(σ²+bias²)/|true|", color=TEXT)
    axes[0].yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda y, _: f"{100 * y:g} %")
    )
    handles = [matplotlib.patches.Patch(color=c) for c in SERIES[: len(configs)]]
    handles.append(matplotlib.patches.Patch(facecolor=TEXT2, hatch="///", edgecolor="white"))
    labels = [td.LABELS[c] for c in configs] + ["not identifiable (n.i.)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 0.04))  # fmt: skip
    fig.suptitle(
        "Bare-airframe pitch derivatives: what each instrumentation set can identify "
        "(hatched n.i. = not identifiable; dotted = 50 %)",
        color=TEXT,
        fontsize=10,
    )
    fig.text(0.01, 0.01, f"Simulated virtual flight test, {res['n_seeds']} seeds per condition; "
             "bars capped at 1000 %. M_q is 0 in the model, scaled by ω_ref=(g|M_u|)^(1/3).",
             fontsize=7, color=TEXT2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="build/test_design")
    ap.add_argument("--seeds-a", type=int, default=40, help="Monte Carlo sweeps for (A)")
    ap.add_argument("--seeds-b", type=int, default=12, help="identification flights per condition")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from results.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    timing = results.get("run_time_s", {})
    if args.plot_only:
        plot_vbe(results["vbe"], out / "vbe_u95_vs_leg_duration.png")
        plot_derivatives(results["sysid"], out / "derivative_uncertainty.png")
        return

    if not args.skip_a:
        t = time.time()
        results["vbe"] = td.run_vbe_study(n_seeds=args.seeds_a, workers=args.workers)
        timing["vbe"] = time.time() - t
        write_csv(out / "vbe_vs_leg_duration.csv", results["vbe"]["rows"])
        plot_vbe(results["vbe"], out / "vbe_u95_vs_leg_duration.png")
        print(f"(A) done in {timing['vbe']:.0f} s")

    if not args.skip_b:
        t = time.time()
        conds = td.default_conditions()
        results["sysid"] = td.run_sysid_study(conds, n_seeds=args.seeds_b, workers=args.workers)
        timing["sysid"] = time.time() - t
        write_csv(out / "derivative_uncertainty.csv", results["sysid"]["rows"])
        plot_derivatives(results["sysid"], out / "derivative_uncertainty.png")
        print(f"(B) done in {timing['sysid']:.0f} s")

    results["run_time_s"] = timing
    path.write_text(json.dumps(results, indent=1, default=float))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
