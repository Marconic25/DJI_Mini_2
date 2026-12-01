"""Error metrics for log replays: RMSE / max / percentiles, error versus horizon, endurance.

All errors are ``simulation - log``.  Reporting units: metres, m/s, degrees (attitude),
percentage points (state of charge) and volts.

Definitions used by the requirements (``requirements/validation.yaml``)
-----------------------------------------------------------------
``pos_h`` = ``sqrt(dN^2 + dE^2)`` is the horizontal position error.

*Window-peak statistic*: for a windowed replay with window ``H``, the maximum of ``pos_h`` inside
every window is taken and the requested percentile (default 95 %) is evaluated across the windows.
VAL-REQ-001 / VAL-REQ-003 are statements about this statistic for ``H = 20 s``: "the horizontal
position error stays below X m over a 20 s replay horizon in 95 % of the windows".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mini2sim.env.wind import ConstantWind
from mini2sim.sim.battery import BatteryModel
from mini2sim.sim.simulator import Simulator
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import RHO0, VehicleParams

from .replay import ReplayResult

#: error column -> (display name, factor to reporting unit, unit)
CHANNELS: dict[str, tuple[str, float, str]] = {
    "pos_h": ("horizontal position", 1.0, "m"),
    "pos_d": ("vertical position", 1.0, "m"),
    "vel_h": ("horizontal velocity", 1.0, "m/s"),
    "vel_d": ("vertical velocity", 1.0, "m/s"),
    "roll": ("roll", float(np.degrees(1.0)), "deg"),
    "pitch": ("pitch", float(np.degrees(1.0)), "deg"),
    "yaw": ("yaw", float(np.degrees(1.0)), "deg"),
    "batt_soc": ("state of charge", 100.0, "%"),
    "batt_voltage": ("battery voltage", 1.0, "V"),
}


def error_stats(x) -> dict[str, float]:
    """RMS, mean, max of ``|x|``, median and 95th percentile of ``|x|`` (NaNs ignored)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {**dict.fromkeys(("rmse", "mean", "max", "p50", "p95"), float("nan")), "n": 0}
    a = np.abs(x)
    return {
        "rmse": float(np.sqrt(np.mean(x**2))),
        "mean": float(np.mean(x)),
        "max": float(a.max()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "n": int(x.size),
    }


def summarize(result: ReplayResult) -> pd.DataFrame:
    """One row per channel with RMSE / mean / max / p50 / p95 over all compared samples."""
    err = result.error
    rows = []
    for col, (name, scale, unit) in CHANNELS.items():
        st = error_stats(err[col].to_numpy() * scale)
        rows.append({"channel": col, "name": name, "unit": unit, **st})
    return pd.DataFrame(rows).set_index("channel")


def window_peaks(result: ReplayResult, column: str = "pos_h", upto: float | None = None):
    """Maximum of ``|error|`` of ``column`` inside every replay window (Series by window index).

    ``upto`` restricts the samples to a horizon ``<= upto`` seconds.
    """
    err = result.error
    if upto is not None:
        err = err[err["horizon"] <= upto + 1e-9]
    return err.groupby("window")[column].apply(lambda s: float(np.abs(s).max()))


def window_peak_statistic(
    result: ReplayResult, column: str = "pos_h", q: float = 95.0, upto: float | None = None
) -> float:
    """``q``-th percentile across windows of the window-peak error (see module docstring)."""
    peaks = window_peaks(result, column, upto)
    return float(np.percentile(peaks.to_numpy(), q)) if len(peaks) else float("nan")


def error_vs_horizon(
    result: ReplayResult, columns=("pos_h", "vel_h", "pos_d"), bin_s: float = 1.0
) -> pd.DataFrame:
    """Error statistics versus the time since the last re-initialisation.

    Returns a frame indexed by the bin centre (``horizon``) with, for each column, ``<col>_rmse``,
    ``<col>_p50``, ``<col>_p95`` and ``<col>_max`` (reporting units of :data:`CHANNELS`) and the
    number of samples ``n``.
    """
    err = result.error
    edges = np.arange(0.0, err["horizon"].max() + bin_s, bin_s)
    idx = np.clip(np.digitize(err["horizon"].to_numpy(), edges) - 1, 0, len(edges) - 1)
    rows = []
    for b in np.unique(idx):
        sel = idx == b
        row = {"horizon": float(edges[b] + 0.5 * bin_s) if bin_s > 0 else 0.0, "n": int(sel.sum())}
        for c in columns:
            st = error_stats(err[c].to_numpy()[sel] * CHANNELS[c][1])
            row |= {f"{c}_rmse": st["rmse"], f"{c}_p50": st["p50"], f"{c}_p95": st["p95"]}
            row[f"{c}_max"] = st["max"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("horizon")


def horizon_table(results: dict, column: str = "pos_h", q: float = 95.0) -> pd.DataFrame:
    """Summary over window lengths: ``results`` maps window length (``None`` = full) to a replay.

    Columns: RMSE and median over all samples, window-peak ``q``-th percentile and worst peak.
    """
    rows = []
    for h, res in results.items():
        e = np.abs(res.error[column].to_numpy())
        peaks = window_peaks(res, column).to_numpy()
        rows.append(
            {
                "window_s": np.nan if h is None else float(h),
                "label": "full (open loop)" if h is None else f"{h:g} s",
                "n_windows": res.meta["n_windows"],
                "rmse": float(np.sqrt(np.mean(e**2))),
                "p50": float(np.percentile(e, 50)),
                "p95": float(np.percentile(e, 95)),
                "peak_p50": float(np.percentile(peaks, 50)),
                "peak_p95": float(np.percentile(peaks, q)),
                "peak_max": float(peaks.max()),
            }
        )
    return pd.DataFrame(rows).set_index("label")


# ------------------------------------------------------------------------------ endurance
def hover_power(params: VehicleParams, rho: float = RHO0, wind=None) -> float:
    """Electrical hover power [W]: quasi-steady trim (calm) or a 20 s position-hold run in ``wind``.

    ``wind=(north, east)`` [m/s] makes the vehicle hover tilted into the wind (higher power).
    """
    veh = Mini2Vehicle(params)
    if wind is None:
        w_h, _ = veh.hover_trim(rho)
        return float(veh.electrical_power(np.full(4, w_h), rho))
    w = np.asarray(wind, dtype=float).ravel()
    sim = Simulator(veh, wind=ConstantWind([w[0], w[1], 0.0]))
    res = sim.run(20.0, None, record_rate_hz=50.0)
    tr = res.truth
    return float(tr["p_el"][tr["t"] > 10.0].mean())


def predict_hover_endurance(
    params: VehicleParams,
    soc_start: float = 1.0,
    soc_reserve: float = 0.2,
    rho: float = RHO0,
    wind=None,
) -> dict[str, float]:
    """Hover time from ``soc_start`` to ``soc_reserve`` with the model's battery.

    Quasi-steady: constant electrical power ``P`` (rotor speeds grow slightly as the pack
    sags, ignored) and ``d soc / dt = -I(soc, P) / (3600 Q)`` integrated over ``soc``.
    Returns ``endurance_s``, ``power_w`` and the mean ``soc_rate`` [1/s].
    """
    p = hover_power(params, rho, wind)
    bat = BatteryModel(params.battery)
    soc = np.linspace(soc_reserve, soc_start, 2001)
    rate = bat.current(soc, p) / bat.capacity_as  # 1/s (capacity in A s)
    t = float(np.trapezoid(1.0 / rate, soc))
    return {"endurance_s": t, "power_w": p, "soc_rate": (soc_start - soc_reserve) / t}


def measured_hover_endurance(
    log: pd.DataFrame, soc_start: float = 1.0, soc_reserve: float = 0.2
) -> dict[str, float]:
    """Endurance extrapolated from the SOC slope of a hover log (OLS over the airborne samples).

    The 1 % SOC resolution makes the slope error ``~0.15 q / T`` for a hover of length ``T``;
    use hovers of at least a few minutes.  Returns ``endurance_s``, ``soc_rate`` and the slope
    standard error.
    """
    fly = log["is_flying"].to_numpy(dtype=bool)
    t = log["t"].to_numpy(dtype=float)[fly]
    s = log["batt_soc"].to_numpy(dtype=float)[fly]
    ok = np.isfinite(s)
    t, s = t[ok], s[ok]
    a = np.vstack([t - t.mean(), np.ones_like(t)]).T
    coef, res, *_ = np.linalg.lstsq(a, s, rcond=None)
    slope = float(coef[0])
    dof = max(len(t) - 2, 1)
    se = float(np.sqrt((res[0] if len(res) else 0.0) / dof / np.sum((t - t.mean()) ** 2)))
    rate = -slope
    return {
        "endurance_s": (soc_start - soc_reserve) / rate if rate > 0 else float("inf"),
        "soc_rate": rate,
        "soc_rate_se": se,
    }
