"""Time integration: fixed-step RK4 and an adaptive SciPy wrapper.

Classical 4th-order Runge-Kutta for ``x_dot = f(t, x)``::

    k1 = f(t,        x)
    k2 = f(t + h/2,  x + h/2 k1)
    k3 = f(t + h/2,  x + h/2 k2)
    k4 = f(t + h,    x + h   k3)
    x+ = x + h/6 (k1 + 2 k2 + 2 k3 + k4)

Global error is O(h^4) (verified by SIM-REQ-002). Unit-quaternion norm is not
preserved exactly by any explicit scheme, so :func:`integrate_fixed` accepts a
``post_step`` hook; :func:`normalize_quaternion_hook` renormalises a
quaternion stored in ``x[6:10]``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp

from mini2sim.core.state import QUAT

Derivative = Callable[[float, np.ndarray], np.ndarray]
PostStep = Callable[[float, np.ndarray], np.ndarray]


def rk4_step(f: Derivative, t: float, x: np.ndarray, dt: float) -> np.ndarray:
    """One classical RK4 step of size ``dt``; returns the new state."""
    k1 = np.asarray(f(t, x), dtype=float)
    k2 = np.asarray(f(t + 0.5 * dt, x + 0.5 * dt * k1), dtype=float)
    k3 = np.asarray(f(t + 0.5 * dt, x + 0.5 * dt * k2), dtype=float)
    k4 = np.asarray(f(t + dt, x + dt * k3), dtype=float)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def normalize_quaternion_hook(index: slice = QUAT) -> PostStep:
    """Build a ``post_step`` hook renormalising ``x[index]`` (default ``x[6:10]``)."""

    def hook(t: float, x: np.ndarray) -> np.ndarray:  # noqa: ARG001
        x = x.copy()
        x[index] = x[index] / np.linalg.norm(x[index])
        return x

    return hook


def integrate_fixed(
    f: Derivative,
    x0: np.ndarray,
    t0: float,
    t_end: float,
    dt: float,
    post_step: PostStep | None = None,
    store_every: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate with fixed-step RK4 from ``t0`` to ``t_end``.

    The number of steps is ``round((t_end - t0) / dt)`` (``dt`` must divide the
    span to within 1e-9 relative); the step is then exactly
    ``(t_end - t0) / n`` so the end time is hit without a short last step.

    Parameters
    ----------
    f : ``f(t, x) -> x_dot``.
    post_step : optional ``g(t, x) -> x`` applied after every step
        (e.g. :func:`normalize_quaternion_hook`).
    store_every : keep every ``store_every``-th sample (the first and last
        samples are always kept).

    Returns
    -------
    t : (N,) sample times, x : (N, n) states.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    span = t_end - t0
    n = int(round(span / dt))
    if n < 0 or abs(n * dt - span) > 1e-9 * max(1.0, abs(span)):
        raise ValueError("dt must divide (t_end - t0)")
    h = span / n if n else dt
    x = np.asarray(x0, dtype=float).copy()
    ts = [t0]
    xs = [x.copy()]
    for k in range(n):
        t = t0 + k * h
        x = rk4_step(f, t, x, h)
        if post_step is not None:
            x = post_step(t + h, x)
        if (k + 1) % store_every == 0 or k + 1 == n:
            ts.append(t0 + (k + 1) * h)
            xs.append(x.copy())
    return np.array(ts), np.array(xs)


def integrate_adaptive(
    f: Derivative,
    x0: np.ndarray,
    t_span: tuple[float, float],
    t_eval: np.ndarray | None = None,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    **kwargs,
):
    """Thin wrapper over :func:`scipy.integrate.solve_ivp` with tight defaults.

    Returns ``(t, x)`` with ``x`` of shape ``(N, n)`` (note: transposed relative
    to SciPy). Raises ``RuntimeError`` if the solver fails.
    """
    sol = solve_ivp(
        f,
        t_span,
        np.asarray(x0, dtype=float),
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        **kwargs,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.t, sol.y.T
