"""Configuration of the performance analysis (environment, rotor-power model, battery).

The vehicle model (``mini2sim.vehicle``) gives rotor thrust as ``T = kT sigma w^2`` with
no dependence on airspeed and a shaft power ``sum kQ sigma w^3``.  That is adequate for the
dynamics but has no translational lift, so its power-required curve has its minimum at
hover.  The performance analysis therefore offers two rotor-power models:

``"momentum"`` (default)
    Thrust and rotor speeds come from the force model; shaft power is decomposed into
    induced (momentum theory with forward-flight inflow, ``kappa`` correction), profile
    (calibrated on the model's hover power, ``1 + k_mu mu^2`` growth), parasitic and
    rotor-drag work, and climb work.  See ``docs/performance.md``.
``"simulator"``
    Exactly the simulator's electrical power ``sum kQ sigma w^3 / eta + P_avionics``
    (used to cross-check the trim solver against the time-domain simulation).

``kappa``, ``profile_mu_coeff`` and the battery-temperature coefficients are analysis
assumptions, not identified parameters; they are dispersed in the Monte Carlo.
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
    #: rotor power model, ``"momentum"`` or ``"simulator"`` (see module docstring)
    power_model: str = "momentum"
    #: induced-power factor (non-uniform inflow, tip losses), ideal = 1; small rotors 1.1-1.3
    kappa: float = 1.15
    #: profile power growth ``P0 (1 + k mu^2)``; 4.65 (Leishman, Principles of Helicopter
    #: Aerodynamics, ch. 5, forward-flight profile power) vs 3 (simple blade-element theory)
    profile_mu_coeff: float = 4.65
    #: pack temperature [C] and its reference at which the battery parameters are valid
    battery_temp_c: float = 25.0
    battery_ref_temp_c: float = 25.0
    #: relative capacity loss per K below the reference temperature (assumption)
    capacity_temp_coeff: float = 0.004
    #: relative resistance growth per K below the reference (e^(coeff dT), assumption)
    resistance_temp_coeff: float = 0.025
    #: upper end of the speed search [m/s] (default: Sport-mode speed limit)
    v_max: float = 16.0

    def __post_init__(self):
        if self.power_model not in ("momentum", "simulator"):
            raise ValueError("power_model must be 'momentum' or 'simulator'")

    @property
    def rho(self) -> float:
        """Air density [kg/m^3]."""
        return isa_density(float(self.altitude_m), float(self.delta_t))

    def replace(self, **kw) -> PerfConfig:
        return dataclasses.replace(self, **kw)
