"""Validation report: Markdown with PNG figures (matplotlib, Agg backend).

:func:`build_report` writes ``report.md`` and the figures into an output directory (conventionally
``build/validation/``, git-ignored).  It is shared by the synthetic demonstration
(``scripts/run_validation.py --synthetic-demo``) and by the real-flight workflow.

Figures
-------
``trajectory_<id>.png``
    plan view (north-east) and time histories (height, ground speed, yaw) of the log against the
    replay of one window length, with the window starts marked;
``error_vs_horizon.png``
    horizontal position / velocity error against the time since re-initialisation, one curve per
    window length (RMS and 95th percentile);
``window_peaks.png``
    histogram of the per-window peak horizontal position error for the requirement horizon;
``parameters.png``
    identified parameters relative to the nominal file (and to the truth, if known), with their
    95 % intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import (  # noqa: E402
    CHANNELS,
    error_vs_horizon,
    horizon_table,
    summarize,
    window_peaks,
)
from .replay import ReplayResult  # noqa: E402

_DPI = 110


@dataclass
class Verdict:
    """Evaluation of one requirement against the measured value."""

    id: str
    statement: str
    threshold: str
    value: str
    verdict: str  # 'PASS', 'FAIL', 'NOT EVALUATED' or 'INFO'
    note: str = ""


def _label(h) -> str:
    return "full (open loop)" if h is None else f"{h:g} s windows"


# ---------------------------------------------------------------------------- figures
def trajectory_figure(result: ReplayResult, path: str | Path, title: str = "") -> Path:
    """Plan view and time histories of the replay against the log."""
    sim, ref, t = result.sim, result.ref, result.t
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    a = ax[0, 0]
    a.plot(ref["pos_e"], ref["pos_n"], "k-", lw=1.6, label="log")
    a.plot(sim["pos_e"], sim["pos_n"], "C3-", lw=1.0, label="replay")
    ws = result.window_starts
    if result.window_s is not None and len(ws) < 80:
        idx = np.searchsorted(t, ws)
        a.plot(
            ref["pos_e"].to_numpy()[idx], ref["pos_n"].to_numpy()[idx], "b.", ms=5, label="re-init"
        )
    a.set_xlabel("east [m]")
    a.set_ylabel("north [m]")
    a.set_aspect("equal", adjustable="datalim")
    a.legend()
    a.grid(alpha=0.3)
    a.set_title("plan view")
    a = ax[0, 1]
    a.plot(t, -ref["pos_d"], "k-", label="log")
    a.plot(t, -sim["pos_d"], "C3-", lw=1.0, label="replay")
    a.set_xlabel("t [s]")
    a.set_ylabel("height [m]")
    a.grid(alpha=0.3)
    a.set_title("height")
    a = ax[1, 0]
    a.plot(t, np.hypot(ref["vel_n"], ref["vel_e"]), "k-", label="log")
    a.plot(t, np.hypot(sim["vel_n"], sim["vel_e"]), "C3-", lw=1.0, label="replay")
    a.set_xlabel("t [s]")
    a.set_ylabel("ground speed [m/s]")
    a.grid(alpha=0.3)
    a.set_title("horizontal speed")
    a = ax[1, 1]
    e = result.error
    a.plot(t, e["pos_h"], "C0-", lw=1.0, label="position error [m]")
    a.plot(t, e["vel_h"], "C1-", lw=1.0, label="velocity error [m/s]")
    a.set_xlabel("t [s]")
    a.grid(alpha=0.3)
    a.legend()
    a.set_title("horizontal errors")
    fig.suptitle(title or f"Replay, {_label(result.window_s)}")
    out = Path(path)
    fig.savefig(out, dpi=_DPI)
    plt.close(fig)
    return out


def error_growth_figure(results: dict, path: str | Path, bin_s: float = 1.0) -> Path:
    """Horizontal position and velocity error versus horizon, one curve per window length."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for i, (h, res) in enumerate(results.items()):
        ev = error_vs_horizon(res, ("pos_h", "vel_h"), bin_s)
        c = f"C{i}"
        ax[0].plot(ev.index, ev["pos_h_rmse"], c + "-o", ms=3, label=f"{_label(h)} RMS")
        ax[0].plot(ev.index, ev["pos_h_p95"], c + "--", lw=1, label=f"{_label(h)} p95")
        ax[1].plot(ev.index, ev["vel_h_rmse"], c + "-o", ms=3, label=_label(h))
    ax[0].set_xlabel("time since re-initialisation [s]")
    ax[0].set_ylabel("horizontal position error [m]")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)
    ax[1].set_xlabel("time since re-initialisation [s]")
    ax[1].set_ylabel("horizontal velocity error RMS [m/s]")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    fig.suptitle("Error growth with horizon")
    out = Path(path)
    fig.savefig(out, dpi=_DPI)
    plt.close(fig)
    return out


def window_peaks_figure(
    result: ReplayResult, path: str | Path, threshold: float | None = None
) -> Path:
    """Histogram of the peak horizontal position error per window."""
    peaks = window_peaks(result, "pos_h").to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.hist(peaks, bins=max(5, int(np.sqrt(len(peaks)) * 2)), color="C0", alpha=0.8)
    p95 = float(np.percentile(peaks, 95))
    ax.axvline(p95, color="C3", ls="--", label=f"p95 = {p95:.2f} m")
    if threshold is not None:
        ax.axvline(threshold, color="k", ls="-", label=f"threshold {threshold:g} m")
    ax.set_xlabel(f"peak horizontal position error in a {_label(result.window_s)} [m]")
    ax.set_ylabel("windows")
    ax.legend()
    ax.grid(alpha=0.3)
    out = Path(path)
    fig.savefig(out, dpi=_DPI)
    plt.close(fig)
    return out


def parameter_figure(table: pd.DataFrame, path: str | Path) -> Path:
    """Identified value / reference with 95 % bars; ``table`` needs ``name``, ``value``, ``std``,
    ``ref`` (nominal or truth) columns."""
    t = table.dropna(subset=["ref"]).copy()
    t = t[t["ref"] != 0]
    ratio = t["value"] / t["ref"]
    err = 1.96 * t["std"] / t["ref"].abs()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.2), constrained_layout=True)
    y = np.arange(len(t))
    ax.errorbar(ratio, y, xerr=err, fmt="o", ms=4, capsize=2)
    ax.axvline(1.0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t["name"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("identified / reference (95 % interval)")
    ax.grid(alpha=0.3)
    out = Path(path)
    fig.savefig(out, dpi=_DPI)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------- markdown helpers
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}", index: bool = True) -> str:
    """Pipe table of a DataFrame."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float | np.floating):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parameters_frame(
    parameters: dict, reference: dict[str, float] | None = None, units: dict | None = None
) -> pd.DataFrame:
    """Frame of identified scalars (``name -> Estimate`` or the dicts of the result YAML)."""
    rows = []
    for k, v in parameters.items():
        if hasattr(v, "value"):
            val, std, unit = v.value, v.std, v.unit
        else:
            val, std, unit = v["value"], v["std"], v.get("unit", "")
        if val is None:
            continue
        ref = (reference or {}).get(k, np.nan)
        rows.append({"name": k, "value": val, "std": std if std is not None else np.nan,
                     "unit": unit, "ref": ref})  # fmt: skip
    return pd.DataFrame(rows)


def verdict_table(verdicts: Sequence[Verdict]) -> str:
    rows = [
        {"requirement": v.id, "statement": v.statement, "threshold": v.threshold,
         "measured": v.value, "verdict": v.verdict, "note": v.note}
        for v in verdicts
    ]  # fmt: skip
    return md_table(pd.DataFrame(rows), index=False)


def replay_verdicts(
    replays: dict,
    horizon: float = 20.0,
    val001_threshold: float | None = None,
    val003_threshold: float | None = None,
    endurance: dict | None = None,
    endurance_tol: float = 0.10,
) -> list[Verdict]:
    """Requirement verdicts from the replays (and an optional endurance comparison).

    VAL-REQ-001 (real flights) is only evaluated when a numeric threshold is supplied: its value
    in ``requirements.yaml`` is TBD.  VAL-REQ-003 (synthetic study) needs ``val003_threshold``.
    ``endurance`` = ``{'predicted_s': ..., 'measured_s': ...}`` evaluates VAL-REQ-002.
    """
    from .metrics import window_peak_statistic

    out: list[Verdict] = []
    res = replays.get(horizon)
    if res is not None:
        stat = window_peak_statistic(res, "pos_h", 95.0)
        n = res.meta["n_windows"]
        value = f"{stat:.2f} m (p95 of {n} window peaks)"
        for rid, thr, stmt in (
            ("VAL-REQ-001", val001_threshold, "horizontal position error over a 20 s replay"),
            ("VAL-REQ-003", val003_threshold, "synthetic closed-loop replay, 20 s windows"),
        ):
            if thr is None:
                if rid == "VAL-REQ-001":
                    note = "threshold fixed after the first real flight campaign"
                    out.append(Verdict(rid, stmt, "TBD", value, "NOT EVALUATED", note))
                continue
            out.append(Verdict(rid, stmt, f"< {thr:g} m", value, "PASS" if stat < thr else "FAIL"))
    if endurance is not None:
        pred, meas = endurance["predicted_s"], endurance["measured_s"]
        err = (pred - meas) / meas
        unit, div = ("min", 60.0) if meas >= 900.0 else ("s", 1.0)
        out.append(
            Verdict(
                "VAL-REQ-002",
                "predicted hover endurance vs measured",
                f"within {100 * endurance_tol:g} %",
                f"{100 * err:+.1f} % ({pred / div:.1f} vs {meas / div:.1f} {unit})",
                "PASS" if abs(err) <= endurance_tol else "FAIL",
            )
        )
    return out


# ---------------------------------------------------------------------------- report
def build_report(
    out_dir: str | Path,
    title: str,
    replays: dict,
    verdicts: Sequence[Verdict],
    parameters: pd.DataFrame | None = None,
    truth_table: pd.DataFrame | None = None,
    requirement_horizon: float = 20.0,
    requirement_threshold: float | None = None,
    extra_sections: Sequence[tuple[str, str]] = (),
    provenance: dict | None = None,
) -> Path:
    """Write ``report.md`` and figures to ``out_dir``; return the path of the report.

    Parameters
    ----------
    replays
        window length (``None`` = full open-loop) -> :class:`ReplayResult` of the held-out flight.
    verdicts
        requirement evaluations (:class:`Verdict`).
    parameters
        identified parameters (:func:`parameters_frame`; column ``ref`` optional).
    truth_table
        synthetic runs only: :func:`mini2sim.validation.synthetic_study.truth_table`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md: list[str] = [f"# {title}", ""]
    if provenance:
        md += ["## Provenance", ""] + [f"- **{k}**: {v}" for k, v in provenance.items()] + [""]
    md += ["## Requirement verdicts", "", verdict_table(verdicts), ""]

    if parameters is not None and len(parameters):
        md += ["## Identified parameters", "", md_table(parameters, index=False), ""]
        if parameters["ref"].notna().any():
            parameter_figure(parameters, out / "parameters.png")
            md += ["![parameters](parameters.png)", ""]
    if truth_table is not None and len(truth_table):
        cols = ["name", "kind", "truth", "value", "std", "err_pct", "z", "unit"]
        md += ["## Truth versus identified (synthetic data)", "",
               md_table(truth_table[cols], index=False), ""]  # fmt: skip

    md += ["## Replay of the held-out flight", ""]
    tab = horizon_table(replays)
    cols = ["n_windows", "rmse", "p50", "p95", "peak_p50", "peak_p95", "peak_max"]
    md += [
        "Horizontal position error [m] (all samples; peak = per-window maximum):",
        "",
        md_table(tab[cols]),
        "",
    ]
    ref_key = requirement_horizon if requirement_horizon in replays else next(iter(replays))
    md += [
        f"Error statistics for {_label(ref_key)}:",
        "",
        md_table(summarize(replays[ref_key])),
        "",
    ]
    error_growth_figure(replays, out / "error_vs_horizon.png")
    md += ["![error growth](error_vs_horizon.png)", ""]
    window_peaks_figure(replays[ref_key], out / "window_peaks.png", requirement_threshold)
    md += ["![window peaks](window_peaks.png)", ""]
    for h, res in replays.items():
        name = "full" if h is None else f"H{h:g}"
        trajectory_figure(res, out / f"trajectory_{name}.png", f"Replay, {_label(h)}")
        md += [f"![trajectory {_label(h)}](trajectory_{name}.png)", ""]
    for head, body in extra_sections:
        md += [f"## {head}", "", body, ""]
    path = out / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


__all__ = [
    "CHANNELS",
    "Verdict",
    "build_report",
    "replay_verdicts",
    "error_growth_figure",
    "md_table",
    "parameter_figure",
    "parameters_frame",
    "trajectory_figure",
    "verdict_table",
    "window_peaks_figure",
]
