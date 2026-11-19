#!/usr/bin/env python
# ruff: noqa: E501, E702
"""Performance analysis with Monte Carlo: figures and a Markdown summary.

Usage::

    PYTHONPATH=src python scripts/run_performance.py [--params params.yaml]
        [--identification result.yaml] [--uncertainties unc.yaml]
        [--n 1000] [--seed 0] [--workers 2] [--method random|lhs]
        [--altitude 0] [--delta-t 0] [--out build/performance] [--td-n 8] [--quick]

``--params``           vehicle parameter YAML (default: packaged nominal; or an identified set).
``--identification``   saved sysid result (``save_result`` YAML): its ``parameters`` section supplies
                       standard deviations of identified quantities (cda_x, k_lin, capacity, hover power).
``--uncertainties``    YAML ``{path: std | "assumed" | {mean,std,low,high}}`` overriding/adding
                       dispersions (paths as in ``mini2sim.montecarlo.dispersions``).
Without the last two, every parameter in ``ASSUMED`` is dispersed with its assumed uncertainty:
the nominal parameters are estimates until real flights exist.
Outputs (``--out``): PNG figures, ``performance_summary.md``, ``mc_samples.csv``, ``summary.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from mini2sim.montecarlo import (  # noqa: E402
    HoverStationKeeping,
    apply_sample,
    dispersions_from_dict,
    dispersions_from_estimates,
    run_monte_carlo,
)
from mini2sim.perf import (  # noqa: E402
    PerfAnalysis,
    PerfConfig,
    TrimModel,
    analyze_performance,
    endurance_range_curve,
    sensitivity_table,
    wind_penetration,
)
from mini2sim.vehicle.params import load_params  # noqa: E402

# Okabe-Ito colour-blind-safe hues
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#555555"}  # fmt: skip
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 130, "axes.titlesize": 10,
                     "font.size": 9})  # fmt: skip

LABELS = {
    "hover_power_w": "Hover electrical power [W]",
    "v_best_endurance": "Best-endurance speed [m/s]",
    "best_endurance_min": "Maximum endurance [min]",
    "v_best_range": "Best-range speed [m/s]",
    "best_range_km": "Maximum range, no wind [km]",
    "wind_penetration_N": "Wind penetration, Normal mode [m/s]",
}


def curves(mc, params, cfg, speeds):
    """Power / endurance / range of every Monte Carlo sample on ``speeds`` (arrays n x len)."""
    p, e, r = [], [], []
    for _, row in mc.samples.iterrows():
        smp = {k: row[k] for k in mc.inputs}
        c = cfg.replace(**{k[5:]: v for k, v in smp.items() if k.startswith("perf.")})
        df = endurance_range_curve(apply_sample(params, smp), speeds, c)
        p.append(df["p_electrical"].to_numpy())
        e.append(df["endurance_min"].to_numpy())
        r.append(df["range_km"].to_numpy())
    return np.array(p), np.array(e), np.array(r)


def band(ax, x, y, color, label=None):
    lo, hi = np.percentile(y, [2.5, 97.5], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0, label=label)


def md_table(df) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, *body])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--params")
    ap.add_argument("--identification")
    ap.add_argument("--uncertainties")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--method", default="random", choices=["random", "lhs"])
    ap.add_argument("--altitude", type=float, default=0.0)
    ap.add_argument("--delta-t", type=float, default=0.0)
    ap.add_argument("--out", default="build/performance")
    ap.add_argument("--td-n", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="n=100, td-n=2")
    a = ap.parse_args()
    if a.quick:
        a.n, a.td_n = 100, 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    params = load_params(a.params)
    cfg = PerfConfig(altitude_m=a.altitude, delta_t=a.delta_t)
    ident = {}
    if a.identification:
        with open(a.identification, encoding="utf-8") as fh:
            ident = yaml.safe_load(fh)["parameters"]
    disp = dispersions_from_estimates(ident, params, cfg, mass_measured=bool(ident))
    if a.uncertainties:
        with open(a.uncertainties, encoding="utf-8") as fh:
            extra = {d.path: d for d in dispersions_from_dict(yaml.safe_load(fh), params, cfg)}
        disp = [extra.pop(d.path, d) for d in disp] + list(extra.values())
    print(f"{len(disp)} dispersed parameters; n={a.n}, workers={a.workers}")

    nominal = analyze_performance(params, cfg)
    model = TrimModel(params, cfg)
    mc = run_monte_carlo(params, disp, PerfAnalysis(cfg), a.n, a.seed, a.workers, a.method)
    summ = mc.summary(n_boot=1000)
    mc.samples.to_csv(out / "mc_samples.csv", index=False)
    summ.to_csv(out / "summary.csv")
    conv = {k: mc.check_convergence(k) for k in ("v_best_endurance", "v_best_range")}

    # ---------------------------------------------------------------- figures
    v = np.linspace(0.0, 16.0, 33)
    nom = endurance_range_curve(model, v)
    pc, ec, rc = curves(mc, params, cfg, v)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    band(ax[0], v, pc, C["blue"], "95 % Monte Carlo band")
    ax[0].plot(v, nom["p_electrical"], color=C["blue"], lw=2, label="nominal")
    ax[0].plot(v, nom["p_electrical_sim"], color=C["grey"], lw=1.2, ls="--",
               label="simulator power model (no translational lift)")  # fmt: skip
    vb, vr = nominal["v_best_endurance"], nominal["v_best_range"]
    pr = float(np.interp(vr, v, nom["p_electrical"]))
    ax[0].plot(
        [0, vr * 1.25], [0, pr * 1.25], color=C["verm"], lw=1, ls=":", label="tangent from origin"
    )
    ax[0].axvline(vb, color=C["green"], lw=1)
    ax[0].axvline(vr, color=C["verm"], lw=1)
    ax[0].annotate(
        f"best endurance\n{vb:.1f} m/s", (vb, 28), color=C["green"], ha="right", fontsize=8
    )
    ax[0].annotate(f"best range\n{vr:.1f} m/s", (vr, 28), color=C["verm"], ha="left", fontsize=8)
    ax[0].set(xlabel="airspeed [m/s]", ylabel="electrical power [W]", ylim=(25, 70),
              title="Power required"); ax[0].legend(fontsize=7, loc="upper left")  # fmt: skip
    comps = ["p_induced", "p_profile", "p_parasitic", "p_rotor_drag"]
    names = ["induced", "profile", "parasitic", "rotor drag"]
    ax[1].stackplot(v, *[nom[c] for c in comps], labels=names,
                    colors=[C["blue"], C["sky"], C["orange"], C["purple"]], lw=0.5)  # fmt: skip
    ax[1].set(
        xlabel="airspeed [m/s]",
        ylabel="shaft power [W]",
        title="Nominal decomposition (rotor shaft power)",
    )
    ax[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "power_curve.png")
    plt.close(fig)  # noqa: E702

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for axx, y, nm, lab in ((ax[0], ec, nom["endurance_min"], "endurance [min]"),
                            (ax[1], rc, nom["range_km"], "ground range, no wind [km]")):  # fmt: skip
        band(axx, v[1:], y[:, 1:], C["blue"], "95 % Monte Carlo band")
        axx.plot(v[1:], nm[1:], color=C["blue"], lw=2, label="nominal")
        axx.set(xlabel="airspeed [m/s]", ylabel=lab)
        axx.legend(fontsize=7)  # noqa: E702
    ax[0].axvline(vb, color=C["green"], lw=1)
    ax[1].axvline(vr, color=C["verm"], lw=1)  # noqa: E702
    ax[0].set_title("Endurance (to landing reserve)")
    ax[1].set_title("Range")  # noqa: E702
    fig.tight_layout()
    fig.savefig(out / "endurance_range.png")
    plt.close(fig)  # noqa: E702

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    w = np.linspace(0, 24, 97)
    wp = wind_penetration(model)
    for (m, r_), col in zip(wp.items(), (C["green"], C["blue"], C["verm"]), strict=True):
        ax.plot(
            w,
            [r_.ground_speed(x) for x in w],
            color=col,
            lw=2,
            label=f"{m}: limit {r_.v_air_max:.1f} m/s ({r_.limiter})",
        )
        lo, hi = np.percentile(mc.samples[f"wind_penetration_{m}"], [2.5, 97.5])
        ax.axvspan(lo, hi, color=col, alpha=0.12, lw=0)
    ax.set(xlabel="steady headwind [m/s]", ylabel="ground speed at full stick [m/s]",
           title="Wind penetration per mode (band: 95 % interval of the limit)")  # fmt: skip
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "wind_penetration.png")
    plt.close(fig)  # noqa: E702

    keys = list(LABELS)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for axx, k in zip(axs.ravel(), keys, strict=True):
        x = mc.samples[k].dropna()
        axx.hist(x, bins=30, color=C["sky"], edgecolor="white", lw=0.4)
        s = summ.loc[k]
        for q in ("p2.5", "p97.5"):
            axx.axvline(s[q], color=C["verm"], lw=1.2)
        axx.axvline(nominal[k], color="k", lw=1.2, ls="--")
        axx.set(
            title=f"{LABELS[k]}\n{s['mean']:.2f} (95 %: {s['p2.5']:.2f}..{s['p97.5']:.2f})",
            yticks=[],
        )
    fig.tight_layout()
    fig.savefig(out / "mc_histograms.png")
    plt.close(fig)  # noqa: E702

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for axx, k in zip(ax[:2], ("v_best_endurance", "v_best_range"), strict=True):
        c = mc.convergence(k, 12)
        axx.plot(c["n"], c["mean"], color=C["blue"], label="mean")
        axx.plot(c["n"], c["p2.5"], color=C["verm"], label="2.5 %")
        axx.plot(c["n"], c["p97.5"], color=C["verm"], ls="--", label="97.5 %")
        axx.set(xlabel="samples", title=f"Convergence: {k}")
        axx.legend(fontsize=7)  # noqa: E702
    s1 = mc.sensitivity("v_best_endurance").head(6)[::-1]
    ax[2].barh(s1.index, s1.values, color=C["blue"], height=0.6)
    ax[2].set(title="Spearman rank corr. with best-endurance speed")
    fig.tight_layout()
    fig.savefig(out / "convergence.png")
    plt.close(fig)  # noqa: E702

    td = None
    if a.td_n > 0:
        td = run_monte_carlo(
            params,
            dispersions_from_dict({k: "assumed" for k in ("mass_properties.mass", "rotor.kt", "rotor.kq", "aero.cda.0")}, params, cfg),
            HoverStationKeeping(duration=40.0, w20=5.0), a.td_n, a.seed, a.workers,
        )  # fmt: skip
        td.samples.to_csv(out / "td_mc_samples.csv", index=False)

    sens = sensitivity_table(params, cfg)
    sens.to_csv(out / "sensitivity.csv", index=False)

    # ---------------------------------------------------------------- Markdown summary
    def row(k, nm, fmt="{:.2f}"):
        s = summ.loc[k]
        return (f"| {nm} | {fmt.format(nominal[k])} | {fmt.format(s['mean'])} ± {fmt.format(s['std'])} "
                f"| {fmt.format(s['p2.5'])} [{fmt.format(s['p2.5_lo'])}, {fmt.format(s['p2.5_hi'])}] "
                f"| {fmt.format(s['p97.5'])} [{fmt.format(s['p97.5_lo'])}, {fmt.format(s['p97.5_hi'])}] |")  # fmt: skip

    rows = [
        ("hover_power_w", "Hover electrical power [W]"),
        ("hover_endurance_min", "Hover endurance [min]"),
        ("v_best_endurance", "Best-endurance speed [m/s]"),
        ("p_min_w", "Minimum power [W]"),
        ("best_endurance_min", "Maximum endurance [min]"),
        ("v_best_range", "Best-range speed, no wind [m/s]"),
        ("best_range_km", "Maximum range, no wind [km]"),
        ("range_at_mode_n_limit_km", "Range at Normal-mode speed limit [km]"),
        ("v_best_range_hw", "Best-range speed, 5 m/s headwind [m/s]"),
        ("best_range_hw_km", "Range, 5 m/s headwind [km]"),
        ("v_best_range_tw", "Best-range speed, 5 m/s tailwind [m/s]"),
        ("best_range_tw_km", "Range, 5 m/s tailwind [km]"),
        ("wind_penetration_C", "Wind penetration, Cine [m/s]"),
        ("wind_penetration_N", "Wind penetration, Normal [m/s]"),
        ("wind_penetration_S", "Wind penetration, Sport [m/s]"),
        ("wind_penetration_tiltcap_N", "Wind penetration, Normal, tilt cap only [m/s]"),
        ("climb_rate_available", "Climb rate available (thrust/power) [m/s]"),
        ("climb_thrust_margin_S", "Thrust margin at Sport climb limit [-]"),
    ]
    md = [
        "# Performance summary", "",
        f"Parameters: `{a.params or 'packaged nominal'}`; ISA{a.delta_t:+g} K at {a.altitude:g} m "
        f"(rho = {model.rho:.3f} kg/m^3); Monte Carlo n = {mc.n} ({mc.method}, seed {a.seed}, "
        f"{mc.n_failed} failed); power model `{cfg.power_model}`, kappa = {cfg.kappa}.", "",
        "Intervals are the 2.5 / 97.5 % percentiles of the Monte Carlo output with the 95 % "
        "bootstrap CI of the percentile in brackets. **Dispersions** (source `assumed` unless identified):", "",
        "| parameter | mean | std | range | source |", "|---|---|---|---|---|",
        *[f"| `{d.path}` | {d.mean:.4g} | {d.std:.3g} | [{d.low:.3g}, {d.high:.3g}] | {d.source} |" for d in disp],
        "", "| quantity | nominal | MC mean ± std | 2.5 % [CI] | 97.5 % [CI] |", "|---|---|---|---|---|",
        *[row(k, n) for k, n in rows], "",
        "Convergence (bootstrap CI half-width / interval width, drift n/2 -> n): "
        + "; ".join(f"`{k}`: {c['ci_ratio']:.3f} / {c['drift_ratio']:.3f} -> "
                    f"{'converged' if c['converged'] else 'NOT converged'}" for k, c in conv.items()), "",
        "## One-at-a-time sensitivities (nominal parameters)", "",
        md_table(sens.round(2)), "",
    ]  # fmt: skip
    if td is not None:
        t = td.samples
        md += ["## Time-domain Monte Carlo: hover in Dryden turbulence", "",
               f"n = {td.n} runs (parameters + turbulence seeds), 40 s, 20-ft wind 5 m/s:", "",
               "| metric | mean | min | max |", "|---|---|---|---|"]  # fmt: skip
        for k in td.outputs:
            md.append(f"| {k} | {t[k].mean():.3f} | {t[k].min():.3f} | {t[k].max():.3f} |")
        md.append("")
    md += ["Figures: `power_curve.png`, `endurance_range.png`, `wind_penetration.png`, "
           "`mc_histograms.png`, `convergence.png`."]  # fmt: skip
    (out / "performance_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
