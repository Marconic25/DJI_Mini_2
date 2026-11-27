"""Configuration of the performance analysis (environment and battery).

The rotor power model is not configured here: it is the single model of
:mod:`mini2sim.vehicle.rotor_power`, shared with the simulator, whose ``kappa`` and ``k_mu``
are vehicle parameters (``VehicleParams.rotor``), identified from the power curve and
dispersed in the Monte Carlo like any other parameter.  Only environment and battery
temperature options live here.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import lru_cache

from mini2sim.env.atmosphere import atmosphere


@lru_cache(maxsize=256)
def isa_density(altitude_m: float = 0.0, delta_t: float = 0.0) -> float:
    """ISA + dT density [kg/m^3] at geometric altitude ``altitude_m`` above MSL."""
    return float(atmosphere(altitude_m, delta_t).rho)


@dataclass(frozen=True)
class PerfConfig:
    """Environment and model options of the performance analysis (SI units)."""

    #: density altitude source: ISA + ``delta_t`` at ``altitude_m`` (geometric, MSL)
    altitude_m: float = 0.0
    delta_t: float = 0.0
    #: pack temperature [C] and its reference at which the battery parameters are valid
    battery_temp_c: float = 25.0
    battery_ref_temp_c: float = 25.0
    #: relative capacity loss per K below the reference temperature (assumption)
    capacity_temp_coeff: float = 0.004
    #: relative resistance growth per K below the reference (e^(coeff dT), assumption)
    resistance_temp_coeff: float = 0.025
    #: upper end of the speed search [m/s] (default: Sport-mode speed limit)
    v_max: float = 16.0

    @property
    def rho(self) -> float:
        """Air density [kg/m^3]."""
        return isa_density(float(self.altitude_m), float(self.delta_t))

    def replace(self, **kw) -> PerfConfig:
        return dataclasses.replace(self, **kw)
