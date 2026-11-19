"""Summary statistics, bootstrap confidence intervals and convergence of Monte Carlo outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERCENTILES = (2.5, 97.5)


def bootstrap_percentile_ci(
    x: np.ndarray,
    q: float,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile-bootstrap ``ci`` interval of the ``q``-th percentile of ``x``."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    chunk = max(1, int(2e6 // max(x.size, 1)))
    for i in range(0, n_boot, chunk):
        m = min(chunk, n_boot - i)
        est[i : i + m] = np.percentile(x[rng.integers(0, x.size, (m, x.size))], q, axis=1)
    a = 100.0 * (1.0 - ci) / 2.0
    lo, hi = np.percentile(est, [a, 100.0 - a])
    return float(lo), float(hi)


def summarize(
    outputs: pd.DataFrame,
    percentiles: tuple[float, float] = PERCENTILES,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean, std and percentiles (with bootstrap CIs) of every output column.

    Columns: ``n`` (finite samples), ``mean``, ``mean_lo/hi`` (normal CI of the mean), ``std``,
    ``median`` and for each percentile ``p<q>``, ``p<q>_lo``, ``p<q>_hi`` (bootstrap CI of the
    percentile estimate; the samples are treated as independent).
    """
    rows = {}
    for col in outputs.columns:
        x = outputs[col].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size < 2:
            rows[col] = {"n": x.size}
            continue
        mean, std = float(x.mean()), float(x.std(ddof=1))
        half = 1.959964 * std / np.sqrt(x.size)
        r = {
            "n": x.size,
            "mean": mean,
            "mean_lo": mean - half,
            "mean_hi": mean + half,
            "std": std,
            "median": float(np.median(x)),
        }
        for q in percentiles:
            lo, hi = bootstrap_percentile_ci(x, q, n_boot, ci, seed)
            r[f"p{q:g}"] = float(np.percentile(x, q))
            r[f"p{q:g}_lo"], r[f"p{q:g}_hi"] = lo, hi
        rows[col] = r
    return pd.DataFrame(rows).T


def convergence(
    values: np.ndarray, n_points: int = 10, percentiles: tuple[float, float] = PERCENTILES
) -> pd.DataFrame:
    """Running statistics over nested prefixes ``x[:n]`` (``n`` from ``N/n_points`` to ``N``)."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    ns = np.unique(np.linspace(max(10, x.size // n_points), x.size, n_points).astype(int))
    rows = []
    for n in ns:
        s = x[:n]
        rows.append(
            {
                "n": int(n),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)),
                **{f"p{q:g}": float(np.percentile(s, q)) for q in percentiles},
            }
        )
    return pd.DataFrame(rows)


def converged(
    values: np.ndarray,
    tol: float = 0.10,
    percentiles: tuple[float, float] = PERCENTILES,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, float | bool]:
    """Convergence check of the interval estimate.

    The sample is *converged* if (i) the half-width of the bootstrap 95 % CI of each percentile
    is below ``tol`` times the central interval width and (ii) the percentiles of the first half
    differ from those of the full sample by less than ``tol`` times the width.  Returns the
    two worst-case ratios and the verdict.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    lo_q, hi_q = percentiles
    width = float(np.percentile(x, hi_q) - np.percentile(x, lo_q))
    if width <= 0.0:
        return {"width": 0.0, "ci_ratio": 0.0, "drift_ratio": 0.0, "converged": True}
    ci_ratio = 0.0
    drift = 0.0
    for q in percentiles:
        lo, hi = bootstrap_percentile_ci(x, q, n_boot, 0.95, seed)
        ci_ratio = max(ci_ratio, 0.5 * (hi - lo) / width)
        drift = max(drift, abs(np.percentile(x[: x.size // 2], q) - np.percentile(x, q)) / width)
    return {
        "width": width,
        "ci_ratio": float(ci_ratio),
        "drift_ratio": float(drift),
        "converged": bool(ci_ratio <= tol and drift <= tol),
    }
