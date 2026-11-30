"""Usable energy, endurance and range from a constant electrical power.

Uses the simulator's battery model (:class:`mini2sim.sim.battery.BatteryModel`: OCV(soc)
curve and internal resistance).  For a constant terminal power ``P`` the state of charge
falls at ``d soc/dt = -I(soc, P) / (3600 Q_Ah)`` with ``I = (OCV - sqrt(OCV^2 - 4 R P))/(2 R)``,
so the time to discharge from ``soc = 1`` to ``soc_end = 1 - usable_fraction`` is::

    t(P) = integral_{soc_end}^{1} 3600 Q_Ah / I(soc, P)  d soc

(the ``I^2 R`` loss is therefore included).  The usable fraction of
``BatteryParams.usable_fraction`` is interpreted as the state-of-charge swing before the
landing reserve.

Temperature (assumption, no data yet): capacity ``Q(T) = Q_ref (1 - c_Q max(T_ref - T, 0))`` and
resistance ``R(T) = R_ref exp(c_R (T_ref - T))`` for ``T < T_ref`` (``R`` is not reduced above
the reference).  Defaults ``c_Q = 0.4 %/K`` and ``c_R = 2.5 %/K`` are typical of Li-ion cells
between 0 and 25 C; they should be replaced by identified values.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from mini2sim.sim.battery import BatteryModel
from mini2sim.vehicle.params import BatteryParams

from .config import PerfConfig


def battery_at_temperature(bat: BatteryParams, config: PerfConfig) -> BatteryParams:
    """Battery parameters at ``config.battery_temp_c`` (capacity and resistance derated)."""
    d_t = max(config.battery_ref_temp_c - config.battery_temp_c, 0.0)
    cap = max(1.0 - config.capacity_temp_coeff * d_t, 0.1)
    res = math.exp(config.resistance_temp_coeff * d_t)
    return dataclasses.replace(
        bat,
        capacity_mah=bat.capacity_mah * cap,
        internal_resistance=bat.internal_resistance * res,
    )


def endurance_s(
    bat: BatteryParams, power_w: float, config: PerfConfig | None = None, n: int = 64
) -> float:
    """Time [s] to discharge from full to the landing reserve at constant power ``power_w``."""
    config = config or PerfConfig()
    model = BatteryModel(battery_at_temperature(bat, config))
    soc = np.linspace(1.0 - bat.usable_fraction, 1.0, n)
    cur = np.maximum(model.current(soc, power_w), 1e-9)
    f = 1.0 / cur  # dt/dsoc / (3600 Q_Ah)  [1/A]
    integral = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(soc)))
    return model.capacity_as * integral


def usable_energy_wh(bat: BatteryParams, power_w: float, config: PerfConfig | None = None) -> float:
    """Terminal energy [Wh] delivered at constant power ``power_w`` until the reserve."""
    return power_w * endurance_s(bat, power_w, config) / 3600.0


def max_power_w(bat: BatteryParams, soc: float, config: PerfConfig | None = None) -> float:
    """Maximum transferable terminal power ``OCV^2 / (4 R)`` at ``soc`` [W]."""
    config = config or PerfConfig()
    model = BatteryModel(battery_at_temperature(bat, config))
    ocv = float(model.ocv(soc))
    return ocv * ocv / (4.0 * model.resistance)
