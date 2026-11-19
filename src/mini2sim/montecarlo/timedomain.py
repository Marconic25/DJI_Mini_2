"""Time-domain Monte Carlo analysis: hover station keeping in Dryden turbulence.

:class:`HoverStationKeeping` is an ``analysis_fn`` for :func:`run_monte_carlo`: each run builds a
simulator from the dispersed parameters, flies a hover at ``height`` m with the autopilot's
position hold in MIL-F-8785C low-altitude Dryden turbulence (20-ft wind ``w20``) whose seed is
the per-run seed, and returns position-hold errors and the mean electrical power.  It shows
that the harness handles stochastic closed-loop simulations (parameter and turbulence
dispersions together); the run length is short so that small ``n`` is affordable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from mini2sim.env.wind import DrydenTurbulence
from mini2sim.sim.simulator import Simulator
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import VehicleParams


@dataclass(frozen=True)
class HoverStationKeeping:
    """Hover in turbulence: ``(params, sample, seed) -> metrics``."""

    duration: float = 30.0
    height: float = 30.0
    w20: float = 3.0
    settle: float = 5.0  # initial seconds excluded from the statistics

    def __call__(
        self, params: VehicleParams, sample: Mapping[str, float], seed: int = 0
    ) -> dict[str, float]:
        gust = DrydenTurbulence.low_altitude(
            self.height, self.w20, airspeed=5.0, dt=0.01, seed=int(seed)
        )
        sim = Simulator(Mini2Vehicle(params), wind=gust)
        x0 = sim.initial_state(height=self.height)
        res = sim.run(self.duration, x0=x0, record_rate_hz=50.0)
        tr = res.truth
        tr = tr[tr["t"] >= self.settle]
        err_h = np.hypot(tr["pos_n"], tr["pos_e"])
        err_v = tr["pos_d"] + self.height
        t = tr["t"].to_numpy()
        return {
            "rms_horizontal_error_m": float(np.sqrt(np.mean(err_h**2))),
            "max_horizontal_error_m": float(err_h.max()),
            "rms_vertical_error_m": float(np.sqrt(np.mean(err_v**2))),
            "max_tilt_deg": float(np.degrees(np.max(np.hypot(tr["roll"], tr["pitch"])))),
            "mean_power_w": float(np.trapezoid(tr["p_el"], t) / (t[-1] - t[0])),
        }
