"""Power-required curve ``P(V)`` from steady legs, optimum speeds and their intervals.

The curve is a weighted polynomial in the air speed, used only inside the flown speed range.
``V_be = argmin P`` (best endurance), ``V_br = argmin P / V`` (best range, no wind) and
``P_min = min P`` (the robust headline number: the curve is flat near its minimum, so ``P_min``
is known much better than where it is).

Intervals come from a *cluster* bootstrap: the two legs of an opposite-heading pair share the
wind estimate and fly at ``V - w`` and ``V + w``, so they are one unit.  Two schemes:

``pairs`` (default)
    draw whole pairs with replacement and refit.  A resample can contain too few distinct
    speeds to fix the curve; such draws are skipped (conditioning), which narrows the
    interval.  The fraction kept is reported.
``wild``
    keep the design (every leg at its own speed) and multiply each pair's residuals by one
    common random weight (Webb six-point weights, suited to fewer than ~12 clusters), around the
    fitted curve.  No replicate is degenerate.  Residuals are inflated by ``sqrt(n / (n - p))``
    (the fit absorbs part of the scatter).

Two widenings follow (both from the coverage study in docs/performance_map.md): a small-sample
factor for having only ~8 clusters, and a model-form term, the change of each optimum when one
more power of ``V`` is added to the polynomial, combined in quadrature with the bootstrap
half-widths.

Optionally the common wind is perturbed in every replicate (its estimate is shared by all legs
of the flight and moves every air speed).  Optima on the edge of the flown range are not minima
of the data: the point estimate is then NaN with an ``edge`` label; in the bootstrap they count
as beyond the range, which opens the interval on that side when they exceed 2.5 %.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm, t

#: powers of V in the default power-curve polynomial (choice: docs/performance_map.md)
POWER_BASIS = (0, 1, 2, 3)
_WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


@dataclass
class Optimum:
    """An optimum (speed or power) with its bootstrap interval (``None`` bound = open)."""

    value: float  # NaN when the optimum lies on an edge of the flown range
    edge: str  # '' (interior), 'lower' or 'upper'
    ci95: tuple[float | None, float | None]
    edge_fraction: float  # fraction of bootstrap replicates with the optimum on an edge
    form_delta: float = 0.0  # change of the optimum with one more power of V (model form)

    def text(self, unit: str = "m/s") -> str:
        """Human-readable value and interval; no interval for a NaN point estimate."""
        if not np.isfinite(self.value):
            return f"at the {self.edge} edge of the flown range (no interval)"
        lo, hi = self.ci95
        a = "open" if lo is None else f"{lo:.2f}"
        b = "open" if hi is None else f"{hi:.2f}"
        return f"{self.value:.2f} {unit}, 95 % [{a}, {b}]"

    def to_dict(self) -> dict:
        ok = np.isfinite(self.value)
        return {
            "value": float(self.value) if ok else None,
            "edge": self.edge or None,
            "ci95": list(self.ci95) if ok else None,
            "edge_fraction": self.edge_fraction,
            "form_delta": float(self.form_delta) if np.isfinite(self.form_delta) else None,
        }


@dataclass
class PowerFit:
    """Polynomial ``P(V)`` and its optima with cluster-bootstrap intervals."""

    coef: np.ndarray
    basis: tuple[int, ...]
    be: Optimum
    br: Optimum
    pmin: Optimum
    chi2_red: float  # scatter of the legs about the curve / stated u, squared Birge ratio
    n_points: int
    n_units: int
    n_boot: int
    kept_fraction: float
    method: str
    v_range: tuple[float, float]
    grid: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    band: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((2, 0)))

    @property
    def v_be(self) -> float:
        return self.be.value

    @property
    def v_br(self) -> float:
        return self.br.value

    @property
    def p_min(self) -> float:
        return self.pmin.value

    def predict(self, v) -> np.ndarray:
        return poly(self.coef, v, self.basis)


def poly(coef: np.ndarray, v, basis=POWER_BASIS) -> np.ndarray:
    """Evaluate ``sum_k c_k V^k`` over the powers ``basis``."""
    v = np.asarray(v, dtype=float)
    return sum(c * v**k for c, k in zip(coef, basis, strict=True))


def wls(v: np.ndarray, p: np.ndarray, u: np.ndarray, basis=POWER_BASIS) -> np.ndarray:
    """Weighted least squares of the polynomial basis (weights ``1/u^2``)."""
    x = np.stack([v**k for k in basis], -1) / u[:, None]
    return np.linalg.lstsq(x, p / u, rcond=None)[0]


def _argmin_edge(y: np.ndarray, v: np.ndarray) -> tuple[float, str]:
    """Interior minimum of ``y(v)`` refined by a parabola, or NaN with the edge it sits on."""
    i = int(np.argmin(y))
    if i == 0:
        return float("nan"), "lower"
    if i == len(v) - 1:
        return float("nan"), "upper"
    x0, x1, x2 = v[i - 1 : i + 2]
    y0, y1, y2 = y[i - 1 : i + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
    return float(-b / (2 * a) if a > 0 else x1), ""


def optimum_speeds(coef, basis=POWER_BASIS, v_range=(0.0, 16.0)):
    """``(V_be, edge), (V_br, edge)`` inside ``v_range``; NaN and the edge label on a boundary."""
    v = np.linspace(max(v_range[0], 0.3), v_range[1], 1201)
    p = poly(coef, v, basis)
    return _argmin_edge(p, v), _argmin_edge(p / v, v)


def _boot_value(opt: tuple[float, str]) -> float:
    """Bootstrap value of an optimum: beyond-range optima become -inf / +inf."""
    val, edge = opt
    return {"lower": -np.inf, "upper": np.inf}.get(edge, val)


def interval(samples: np.ndarray, estimate: float, bias_correct: bool = True):
    """95 % interval from replicates (``+-inf`` = beyond the flown range -> open bound).

    With ``bias_correct`` the percentile levels are shifted by ``z0 = Phi^-1(P(sample <
    estimate))`` (Efron's bias-corrected percentile), which removes the median bias of the
    replicates relative to the estimate.
    """
    s = np.sort(samples[~np.isnan(samples)])
    if len(s) < 20 or not np.isfinite(estimate):
        return (None, None)
    a = np.array([0.025, 0.975])
    if bias_correct:
        frac = np.clip(np.mean(s < estimate) + 0.5 * np.mean(s == estimate), 1e-3, 1 - 1e-3)
        a = norm.cdf(2 * norm.ppf(frac) + norm.ppf(a))
    lo, hi = s[np.clip(np.round(a * (len(s) - 1)).astype(int), 0, len(s) - 1)]
    return (float(lo) if np.isfinite(lo) else None, float(hi) if np.isfinite(hi) else None)


@dataclass
class _Boot:
    """Everything a bootstrap replicate needs."""

    v: np.ndarray
    p: np.ndarray
    u: np.ndarray
    units: np.ndarray
    basis: tuple
    vr: tuple
    grid: np.ndarray
    coef: np.ndarray
    va_vec: np.ndarray | None = None
    wind_cov: np.ndarray | None = None


def fit_power_curve(
    v, p, u, units, n_boot: int = 2000, seed: int = 0, basis=POWER_BASIS,
    method: str = "pairs", va_vec=None, wind_cov=None, small_sample: bool = True,
    form_check: bool = True,
) -> PowerFit:  # fmt: skip
    """Fit ``P(V)``; bootstrap ``V_be``, ``V_br``, ``P_min`` over clusters (``units`` = pairs).

    ``u`` is the leg-to-leg (independent) uncertainty, used as weight: the common current-gain
    term scales every point and moves no minimum, so it is not in the bootstrap.  With
    ``va_vec`` (per-leg mean air velocity, NED) and ``wind_cov`` (2x2 covariance of the flight's
    wind) each replicate also draws a wind error and shifts every air speed with it.
    ``small_sample`` widens the intervals for the small number of pairs
    (:func:`small_sample_factor`); ``form_check`` adds the model-form term (:func:`_form_deltas`).
    """
    v, p, u = (np.asarray(a, dtype=float) for a in (v, p, u))
    u = np.maximum(u, 1e-3 * np.abs(p).clip(1e-9))
    vr = (float(v.min()), float(v.max()))
    ctx = _Boot(v, p, u, np.asarray(units), tuple(basis), vr, np.linspace(*vr, 200),
                wls(v, p, u, basis), va_vec, wind_cov)  # fmt: skip
    be, br = optimum_speeds(ctx.coef, basis, vr)
    pm = (float(np.min(poly(ctx.coef, ctx.grid, basis))), be[1])  # lowest power flown
    boot, curves, kept = _bootstrap(ctx, n_boot, seed, method)
    f = small_sample_factor(len(np.unique(ctx.units))) if small_sample else 1.0
    d = _form_deltas(ctx, (be, br, pm)) if form_check else (0.0, 0.0, 0.0)
    opts = [
        _optimum(e, boot[:, k] if len(boot) else np.zeros(0), f, d[k])
        for k, e in enumerate((be, br, pm))
    ]
    band = (
        np.nanpercentile(curves, [2.5, 97.5], axis=0) if len(curves) else np.full((2, 200), np.nan)
    )
    res = (p - poly(ctx.coef, v, basis)) / u
    return PowerFit(
        coef=ctx.coef, basis=tuple(basis), be=opts[0], br=opts[1], pmin=opts[2],
        chi2_red=float(res @ res / max(len(v) - len(basis), 1)), n_points=len(v),
        n_units=len(np.unique(ctx.units)), n_boot=len(boot), kept_fraction=kept, method=method,
        v_range=vr, grid=ctx.grid, band=band,
    )  # fmt: skip


def small_sample_factor(n_units: int) -> float:
    """Widening of a bootstrap interval built from only ``G`` clusters.

    A bootstrap over ``G`` units estimates the spread with ``G - 1`` degrees of freedom and
    with the plug-in variance (divisor ``G``): ``f = t_{0.975, G-1} / z_{0.975} sqrt(G/(G-1))``
    (1.29 for 8 pairs, 1.15 for 15).
    """
    g = max(int(n_units), 3)
    return float(t.ppf(0.975, g - 1) / norm.ppf(0.975) * np.sqrt(g / (g - 1)))


def _form_deltas(ctx: _Boot, est) -> tuple[float, float, float]:
    """Model-form term: change of ``V_be``, ``V_br``, ``P_min`` with one more power of ``V``.

    A polynomial is not the physical curve; with low scatter its shape error dominates (the
    cubic misplaces ``V_br`` when the legs reach ~17 m/s air speed).  When the extra power cannot
    be fitted (too few distinct speeds) or its optimum leaves the range, the term is 0.
    """
    basis = (*ctx.basis, max(ctx.basis) + 1)
    if len(np.unique(np.round(2.0 * ctx.v))) < len(basis) + 1:
        return (0.0, 0.0, 0.0)
    c = wls(ctx.v, ctx.p, ctx.u, basis)
    be, br = optimum_speeds(c, basis, ctx.vr)
    alt = (be[0], br[0], float(np.min(poly(c, ctx.grid, basis))))
    out = [abs(a - e[0]) for a, e in zip(alt, est, strict=True)]
    return tuple(float(x) if np.isfinite(x) else 0.0 for x in out)


def _optimum(
    est: tuple[float, str], samples: np.ndarray, factor: float = 1.0, form: float = 0.0
) -> Optimum:
    """Point estimate, interval and edge fraction.

    Each bootstrap half-width is scaled by ``factor`` and combined in quadrature with the
    model-form term ``form``.
    """
    frac = float(np.mean(~np.isfinite(samples))) if len(samples) else float("nan")
    lo, hi = interval(samples, est[0])
    x = est[0]
    if np.isfinite(x):
        lo = None if lo is None else x - float(np.hypot(factor * (x - lo), form))
        hi = None if hi is None else x + float(np.hypot(factor * (hi - x), form))
    return Optimum(x, est[1], (lo, hi), frac, form)


def _bootstrap(ctx: _Boot, n_boot: int, seed: int, method: str):
    """Replicates of ``(V_be, V_br, P_min)`` (edges +-inf), curves on the grid, kept fraction."""
    rng = np.random.default_rng(seed)
    keys, inv = np.unique(ctx.units, return_inverse=True)
    n, k = len(ctx.v), len(ctx.basis)
    fit0 = poly(ctx.coef, ctx.v, ctx.basis)
    res = (ctx.p - fit0) * np.sqrt(n / max(n - k, 1))
    out, curves = [], []
    for _ in range(int(n_boot)):
        v = _wind_draw(ctx, rng)
        if method == "wild":
            pick, p = np.arange(n), fit0 + res * rng.choice(_WEBB, len(keys))[inv]
        else:
            draw = rng.integers(0, len(keys), len(keys))
            pick, p = np.concatenate([np.flatnonzero(inv == j) for j in draw]), ctx.p
            if len(np.unique(np.round(2.0 * v[pick]))) < k + 1:
                continue  # too few distinct speeds to fix the curve (conditioning)
        c = wls(v[pick], p[pick], ctx.u[pick], ctx.basis)
        be, br = optimum_speeds(c, ctx.basis, ctx.vr)
        curve = poly(c, ctx.grid, ctx.basis)
        out.append([_boot_value(be), _boot_value(br), float(curve.min())])
        curves.append(curve)
    return np.array(out).reshape(-1, 3), np.array(curves), len(out) / max(int(n_boot), 1)


def _wind_draw(ctx: _Boot, rng) -> np.ndarray:
    """Air speeds of the legs with one draw of the flight's wind error (or unchanged)."""
    if ctx.va_vec is None or ctx.wind_cov is None or not np.all(np.isfinite(ctx.wind_cov)):
        return ctx.v
    dw = rng.multivariate_normal(np.zeros(2), ctx.wind_cov)
    return np.hypot(ctx.va_vec[:, 0] - dw[0], ctx.va_vec[:, 1] - dw[1])
