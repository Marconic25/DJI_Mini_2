"""Performance analysis: steady trim, power required, endurance/range, wind and climb limits."""

from .analysis import (
    PerfAnalysis,
    analyze_performance,
    endurance_range_curve,
    sensitivity_table,
)
from .battery import endurance_s, usable_energy_wh
from .config import PerfConfig, isa_density
from .limits import climb_capability, wind_penetration
from .power import best_endurance_speed, best_range_speed, power_curve
from .trim import TrimModel, TrimResult, trim_flight, trim_residual

__all__ = [
    "PerfAnalysis",
    "PerfConfig",
    "TrimModel",
    "TrimResult",
    "analyze_performance",
    "best_endurance_speed",
    "best_range_speed",
    "climb_capability",
    "endurance_range_curve",
    "endurance_s",
    "isa_density",
    "power_curve",
    "sensitivity_table",
    "trim_flight",
    "trim_residual",
    "usable_energy_wh",
    "wind_penetration",
]
