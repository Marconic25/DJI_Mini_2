"""End-to-end demonstration on synthetic data (the stand-in for the real-flight campaign).

:func:`run_demo` executes the complete workflow of ``docs/validation.md``: perturbed truth vehicle
-> identification flight(s) -> identification -> held-out flight -> replay with the *identified*
parameters -> metrics -> requirement verdicts -> Markdown report with figures.  It is what
``scripts/run_validation.py --synthetic-demo`` runs.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd

from mini2sim.sim.scenario import run_scenario
from mini2sim.sim.synthetic import SensorNoise, make_synthetic_log
from mini2sim.vehicle.params import VehicleParams

from .metrics import (
    horizon_table,
    measured_hover_endurance,
    predict_hover_endurance,
    window_peak_statistic,
)
from .replay import replay
from .report import Verdict, build_report, md_table, parameters_frame, replay_verdicts
from .synthetic_study import (
    Study,
    closed_loop_comparison,
    hover_endurance_scenario,
    measured_tau_eq,
    run_study,
    truth_table,
    truth_wind_ned,
)

#: horizontal position error [m] over 20 s windows (95th percentile of the window peaks) that
#: VAL-REQ-003 requires of the synthetic study.  Provisional, set with margin over the measured
#: value (docs/validation.md); VAL-REQ-001 for real flights is NOT derived from it.
VAL_REQ_003_THRESHOLD_M = 3.0
HORIZONS = (5.0, 10.0, 20.0, None)


@functools.lru_cache(maxsize=8)
def _hover_measurement(duration: float, soc_start: float, soc_span: float, seed: int) -> float:
    """Extrapolated time for the synthetic hover log (truth vehicle) to drop by ``soc_span``."""
    res = run_scenario(hover_endurance_scenario(duration, soc_start))
    log = make_synthetic_log(res, 10.0, SensorNoise(), seed=seed)
    return measured_hover_endurance(log, soc_start, soc_start - soc_span)["endurance_s"]


def endurance_comparison(
    params: VehicleParams,
    duration: float = 150.0,
    soc_start: float = 0.6,
    soc_span: float = 0.08,
    seed: int = 21,
) -> dict:
    """Predicted versus 'measured' hover endurance on synthetic hover data (VAL-REQ-002).

    The truth vehicle hovers for ``duration`` s from ``soc_start`` (calm air, 1 % quantised SOC);
    the time to drop by ``soc_span`` is extrapolated from the SOC slope of that log and compared
    with the quasi-steady model prediction for the same SOC interval with ``params``.
    """
    pred = predict_hover_endurance(params, soc_start, soc_start - soc_span)
    return {
        "measured_s": _hover_measurement(duration, soc_start, soc_span, seed),
        "predicted_s": pred["endurance_s"],
        "power_w": pred["power_w"],
        "soc_span": soc_span,
    }


def replay_set(log: pd.DataFrame, params: VehicleParams, wind, horizons=HORIZONS, **kw) -> dict:
    """Replays of ``log`` for the window lengths ``horizons`` (``None`` = open loop)."""
    return {h: replay(log, params, wind, window_s=h, **kw) for h in horizons}


def run_demo(
    out_dir: str | Path = "build/validation",
    plan: str = "full",
    val_duration: float | None = None,
    horizons=HORIZONS,
    threshold_m: float = VAL_REQ_003_THRESHOLD_M,
    endurance_duration: float = 150.0,
) -> dict:
    """Run the synthetic study and write ``report.md`` + figures into ``out_dir``.

    Returns a dict with the study, the replays, the verdicts and the path of the report.
    """
    st: Study = run_study(plan, val_duration, ("clean", "noisy"))
    noisy_log, clean_log = st.val_logs["noisy"], st.val_logs["clean"]
    p_id, w_id = st.params["noisy"], st.wind["noisy"]

    replays = replay_set(noisy_log, p_id, w_id, horizons)
    replays_clean = replay_set(clean_log, p_id, w_id, horizons)
    replays_nominal = replay_set(noisy_log, st.base, None, horizons)
    replays_truth = replay_set(clean_log, st.truth, truth_wind_ned(), horizons)

    endu = endurance_comparison(p_id, endurance_duration)
    verdicts = replay_verdicts(replays, 20.0, None, threshold_m, endu)
    cl = closed_loop_comparison(p_id)
    cl_nom = closed_loop_comparison(st.base)
    tau_rows = []
    for ch in ("pitch", "roll", "throttle"):
        key = f"response.N/{ch}.tau_eq"
        if key in st.ident["noisy"].parameters:
            e = st.ident["noisy"].parameters[key]
            tau_rows.append(
                {"channel": ch, "truth_tau_eq": measured_tau_eq(st.truth, ch),
                 "identified": e.value, "std": e.std}
            )  # fmt: skip
    tau = pd.DataFrame(tau_rows).set_index("channel")

    def peaks(rs):
        return {h: window_peak_statistic(r, "pos_h", 95.0) for h, r in rs.items()}

    cmp_rows = []
    for h in horizons:
        cmp_rows.append(
            {
                "window": "full" if h is None else f"{h:g} s",
                "nominal params, no wind (noisy log)": peaks(replays_nominal)[h],
                "identified params + wind (noisy log)": peaks(replays)[h],
                "identified (noise-free reference)": peaks(replays_clean)[h],
                "truth params + true mean wind (noise-free)": peaks(replays_truth)[h],
            }
        )
    cmp_df = pd.DataFrame(cmp_rows).set_index("window")

    extra = [
        (
            "p95 of the per-window peak horizontal position error [m]",
            md_table(cmp_df)
            + "\n\nThe last column is the floor of the method (unmodelled turbulence only); "
            "the difference between the third and fourth columns is parameter error; the "
            "difference between the second and third is the noise of the reference log.",
        ),
        (
            "Closed-loop reproduction of the truth (identified parameters / nominal)",
            md_table(cl)
            + "\n\nNominal parameters for comparison:\n\n"
            + md_table(cl[[]].join(cl_nom[["err_peak_pct", "err_rms_pct"]])),
        ),
        (
            "Equivalent time constant of the closed loop (effective parameter)",
            md_table(tau)
            + "\n\nTruth: measured on a noise-free small step of the truth simulator.",
        ),
        (
            "Hover endurance (VAL-REQ-002, synthetic)",
            "\n".join(f"- {k}: {v:.4g}" for k, v in endu.items()),
        ),
    ]
    prov = {
        "data": f"synthetic ({plan} identification plan, free_validation_flight held out)",
        "truth": "nominal with CdA +20 %, rotor drag -30 %, mass +5 %, vel_h_wn +20 %, "
        "capacity -5 %",
        "wind": "constant {:.2f} / {:.2f} m/s (N/E) + Dryden".format(*truth_wind_ned()),
        "VAL-REQ-001": "TBD for real flights; the synthetic threshold below is VAL-REQ-003",
    }
    ref = {}
    params_df = parameters_frame(st.ident["noisy"].parameters, ref)
    path = build_report(
        out_dir,
        "Synthetic end-to-end validation report",
        replays,
        verdicts,
        parameters=params_df,
        truth_table=truth_table(st, "noisy"),
        requirement_horizon=20.0,
        requirement_threshold=threshold_m,
        extra_sections=extra,
        provenance=prov,
    )
    return {
        "study": st,
        "replays": replays,
        "replays_clean": replays_clean,
        "replays_nominal": replays_nominal,
        "replays_truth": replays_truth,
        "verdicts": verdicts,
        "horizon_table": horizon_table(replays),
        "comparison": cmp_df,
        "closed_loop": cl,
        "tau_eq": tau,
        "endurance": endu,
        "report": path,
    }


__all__ = ["VAL_REQ_003_THRESHOLD_M", "Verdict", "endurance_comparison", "replay_set", "run_demo"]
