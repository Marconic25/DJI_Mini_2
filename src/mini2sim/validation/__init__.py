"""Replay validation of an identified model against held-out flights (work package 6a).

* :mod:`.replay` -- drive the simulator with the recorded sticks and modes of a log
  (open-loop full horizon or windowed re-initialisation);
* :mod:`.metrics` -- RMSE / max / percentile errors, error versus horizon, window-peak statistic,
  hover endurance prediction;
* :mod:`.report` -- Markdown report with figures and requirement verdicts;
* :mod:`.synthetic_study`, :mod:`.demo` -- the synthetic stand-in for the real-flight campaign;
* :mod:`.io` -- log loading and identification result files for the command-line scripts.

Methodology, results and the real-flight procedure: ``docs/validation.md``.
"""

from .metrics import (
    error_vs_horizon,
    horizon_table,
    measured_hover_endurance,
    predict_hover_endurance,
    summarize,
    window_peak_statistic,
)
from .replay import ReplayResult, WarmStartAutopilot, replay, replay_horizons

__all__ = [
    "ReplayResult",
    "WarmStartAutopilot",
    "error_vs_horizon",
    "horizon_table",
    "measured_hover_endurance",
    "predict_hover_endurance",
    "replay",
    "replay_horizons",
    "summarize",
    "window_peak_statistic",
]
