"""Monte Carlo driver: sample the dispersions, run an analysis function, collect a DataFrame.

``analysis_fn(params, sample, seed) -> Mapping[str, float]`` receives the parameter set with the
vehicle-parameter dispersions applied, the raw ``sample`` (``path -> value``, including
``perf.*`` entries) and a per-run integer ``seed`` for stochastic analyses (turbulence).  It
must be a picklable (module-level) callable when ``workers > 1``.

Reproducibility: all random numbers are drawn in the parent process from
``SeedSequence(seed)`` before any work is distributed (samples from stream 0, per-run seeds
from stream 1), so the result is identical for any ``workers`` and prefix-consistent for plain
random sampling (the first ``n/2`` rows of a run with ``n`` samples equal a run with ``n/2``).
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

from mini2sim.vehicle.params import VehicleParams

from . import stats
from .dispersions import Dispersion, set_param

AnalysisFn = Callable[[VehicleParams, Mapping[str, float], int], Mapping[str, float]]

_CTX: dict = {}


def apply_sample(
    base_params: VehicleParams, sample: Mapping[str, float], tie_cda: bool = True
) -> VehicleParams:
    """Apply the vehicle-parameter entries of ``sample`` (``perf.*`` entries are ignored).

    With ``tie_cda`` the lateral drag area ``aero.cda.1`` follows ``aero.cda.0`` (same
    scale factor) unless it is itself in the sample.
    """
    p = base_params
    for path, v in sample.items():
        if path.startswith("perf."):
            continue
        if tie_cda and path == "aero.cda.0" and "aero.cda.1" not in sample:
            ratio = v / base_params.aero.cda[0]
            p = set_param(p, "aero.cda.1", base_params.aero.cda[1] * ratio)
        p = set_param(p, path, v)
    return p


def _init_worker(fn, base_params, tie_cda):
    _CTX["fn"], _CTX["base"], _CTX["tie"] = fn, base_params, tie_cda


def _run_one(task):
    sample, seed = task
    try:
        params = apply_sample(_CTX["base"], sample, _CTX["tie"])
        out = dict(_CTX["fn"](params, sample, seed))
        return out, ""
    except Exception as exc:  # noqa: BLE001 - recorded per sample, summary excludes failures
        return {}, f"{type(exc).__name__}: {exc}"


@dataclass
class MonteCarloResult:
    """Samples and outputs of a Monte Carlo run."""

    samples: pd.DataFrame  # one row per run: inputs, outputs, ``seed``, ``error``
    inputs: list[str]
    outputs: list[str]
    seed: int
    method: str
    dispersions: list[Dispersion]

    @property
    def n(self) -> int:
        return len(self.samples)

    @property
    def n_failed(self) -> int:
        return int((self.samples["error"] != "").sum())

    def summary(
        self,
        n_boot: int = 1000,
        ci: float = 0.95,
        seed: int = 0,
        outputs: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Mean, std, 2.5/97.5 percentiles with bootstrap CIs (see :func:`stats.summarize`)."""
        cols = list(outputs) if outputs is not None else self.outputs
        return stats.summarize(self.samples[cols], n_boot=n_boot, ci=ci, seed=seed)

    def convergence(self, output: str, n_points: int = 10) -> pd.DataFrame:
        """Running mean / std / percentiles of ``output`` over growing prefixes."""
        return stats.convergence(self.samples[output].to_numpy(), n_points)

    def check_convergence(self, output: str, tol: float = 0.10) -> dict:
        """Bootstrap-precision and half-sample drift check (:func:`stats.converged`)."""
        return stats.converged(self.samples[output].to_numpy(), tol)

    def sensitivity(self, output: str) -> pd.Series:
        """Spearman rank correlation of ``output`` with each dispersed input (sorted by |rho|)."""
        ok = self.samples["error"] == ""
        y = self.samples.loc[ok, output].to_numpy()
        r = {}
        for c in self.inputs:
            x = self.samples.loc[ok, c].to_numpy()
            r[c] = 0.0 if np.ptp(x) == 0 or np.ptp(y) == 0 else float(spearmanr(x, y)[0])
        s = pd.Series(r, name=output)
        return s.reindex(s.abs().sort_values(ascending=False).index)


def draw_samples(
    dispersions: Sequence[Dispersion], n: int, seed: int, method: str = "random"
) -> np.ndarray:
    """``(n, d)`` array of samples (columns in the order of ``dispersions``)."""
    d = len(dispersions)
    ss0 = np.random.SeedSequence(seed, spawn_key=(0,))
    if method == "random":
        u = np.random.default_rng(ss0).random((n, d))
    elif method == "lhs":
        u = qmc.LatinHypercube(d=d, seed=np.random.default_rng(ss0)).random(n)
    else:
        raise ValueError("method must be 'random' or 'lhs'")
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    return np.column_stack([disp.ppf(u[:, j]) for j, disp in enumerate(dispersions)])


def run_monte_carlo(
    base_params: VehicleParams,
    dispersions: Sequence[Dispersion],
    analysis_fn: AnalysisFn,
    n: int,
    seed: int = 0,
    workers: int = 1,
    method: str = "random",
    tie_cda: bool = True,
) -> MonteCarloResult:
    """Run ``analysis_fn`` on ``n`` dispersed parameter sets.

    Parameters
    ----------
    base_params : nominal (or identified) parameters the dispersions are applied to.
    dispersions : list of :class:`~mini2sim.montecarlo.dispersions.Dispersion`.
    analysis_fn : ``(params, sample, seed) -> dict[str, float]`` (see module docstring).
    n, seed : number of runs and master seed (reproducible, independent of ``workers``).
    workers : processes (>= 1; keep <= 2 on the shared development machine).
    method : ``"random"`` or ``"lhs"`` (Latin hypercube; samples are then stratified, not
        nested, and bootstrap intervals are conservative).
    """
    disp = list(dispersions)
    paths = [d.path for d in disp]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate dispersion paths")
    x = draw_samples(disp, n, seed, method)
    run_seeds = np.random.SeedSequence(seed, spawn_key=(1,)).generate_state(n, dtype=np.uint32)
    tasks = [
        ({p: float(x[i, j]) for j, p in enumerate(paths)}, int(run_seeds[i])) for i in range(n)
    ]
    if workers <= 1:
        _init_worker(analysis_fn, base_params, tie_cda)
        results = [_run_one(t) for t in tasks]
    else:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(
            workers, initializer=_init_worker, initargs=(analysis_fn, base_params, tie_cda)
        ) as pool:
            results = pool.map(_run_one, tasks, chunksize=max(1, n // (workers * 8)))
    out_cols: list[str] = []
    for out, _ in results:
        for k in out:
            if k not in out_cols:
                out_cols.append(k)
    df = pd.DataFrame(x, columns=paths)
    for k in out_cols:
        df[k] = [out.get(k, np.nan) for out, _ in results]
    df["seed"] = run_seeds.astype(np.int64)
    df["error"] = [err for _, err in results]
    return MonteCarloResult(df, paths, out_cols, seed, method, disp)
