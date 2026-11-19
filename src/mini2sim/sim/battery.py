"""Minimal battery model: open-circuit-voltage curve plus internal resistance.

The pack is a series string of ``n`` cells with open-circuit voltage
``OCV(soc) = n * f(soc)`` (piecewise-linear ``f`` from
:class:`~mini2sim.vehicle.params.BatteryParams`) behind a lumped resistance ``R``::

    V = OCV - I R,        P_el = V I          (P_el = electrical power drawn, from
                                               :meth:`Mini2Vehicle.electrical_power`)

Solving the quadratic ``R I^2 - OCV I + P_el = 0`` for the physical (smaller) root::

    I = (OCV - sqrt(OCV^2 - 4 R P_el)) / (2 R)

If ``P_el`` exceeds the maximum transferable power ``OCV^2 / (4 R)`` the current is
limited to ``OCV / (2 R)`` (the pack cannot deliver more; in the simulation this
is a brown-out and the delivered power is then below the demand).  State of charge
(coulomb counting)::

    d soc / dt = - I / (3600 Q_Ah)

Energy bookkeeping (verified by SIM-REQ-032)::

    chemical power = OCV I = P_el + I^2 R

    E_chem(soc) = 3600 Q_Ah n integral_0^soc f(s) ds

so ``E_chem(soc_0) - E_chem(soc_1) = integral (P_el + I^2 R) dt``.

Assumptions: no temperature, rate (Peukert) or hysteresis effects; the OCV curve
and ``R`` are generic values to be identified from FT-01 / FT-08 flights.
"""

from __future__ import annotations

import math
from bisect import bisect_right

import numpy as np

from mini2sim.vehicle.params import BatteryParams


class BatteryModel:
    """OCV(soc) + internal resistance pack model (see module docstring)."""

    def __init__(self, params: BatteryParams):
        self.params = params
        soc = np.asarray(params.ocv_soc, dtype=float)
        ocv = np.asarray(params.ocv_cell, dtype=float)
        if soc.shape != ocv.shape or soc.size < 2 or np.any(np.diff(soc) <= 0):
            raise ValueError("ocv_soc must be strictly increasing and match ocv_cell")
        if soc[0] > 0.0 or soc[-1] < 1.0:
            raise ValueError("ocv_soc must span [0, 1]")
        self.cells = int(params.cells)
        self.resistance = float(params.internal_resistance)
        self.capacity_as = float(params.capacity_mah) * 3.6  # A s
        self._soc = soc
        self._ocv_pack = ocv * self.cells
        # lists + slopes for the scalar hot path
        self._soc_list = soc.tolist()
        self._v_list = self._ocv_pack.tolist()
        self._slope = (np.diff(self._ocv_pack) / np.diff(soc)).tolist()
        # cumulative integral of the pack OCV over soc (trapezoid is exact: piecewise linear)
        seg = 0.5 * (self._ocv_pack[1:] + self._ocv_pack[:-1]) * np.diff(soc)
        self._cum = np.r_[0.0, np.cumsum(seg)]

    # ------------------------------------------------------------------ vectorised
    def ocv(self, soc):
        """Pack open-circuit voltage [V] (soc clipped to [0, 1])."""
        return np.interp(np.clip(soc, 0.0, 1.0), self._soc, self._ocv_pack)

    def current(self, soc, power):
        """Discharge current [A] drawing electrical power ``power`` [W] at ``soc``."""
        ocv = self.ocv(soc)
        disc = np.maximum(ocv * ocv - 4.0 * self.resistance * np.asarray(power, dtype=float), 0.0)
        return (ocv - np.sqrt(disc)) / (2.0 * self.resistance)

    def terminal_voltage(self, soc, power):
        """``V = OCV - I R`` [V]."""
        return self.ocv(soc) - self.current(soc, power) * self.resistance

    def chemical_energy(self, soc):
        """``E_chem(soc)`` [J]; the energy released between two states is the difference."""
        s = np.clip(soc, 0.0, 1.0)
        i = np.clip(np.searchsorted(self._soc, s, side="right") - 1, 0, self._soc.size - 2)
        v0 = np.interp(self._soc[i], self._soc, self._ocv_pack)
        v1 = np.interp(s, self._soc, self._ocv_pack)
        integral = self._cum[i] + 0.5 * (v0 + v1) * (s - self._soc[i])
        return self.capacity_as * integral

    @property
    def nominal_energy_wh(self) -> float:
        """Full-to-empty energy of the OCV curve [Wh] (compare ``BatteryParams.energy_wh``)."""
        return float(self.capacity_as * self._cum[-1] / 3600.0)

    # ------------------------------------------------------------------ scalar (hot path)
    def ocv_scalar(self, soc: float) -> float:
        if soc <= 0.0:
            return self._v_list[0]
        if soc >= 1.0:
            return self._v_list[-1]
        i = bisect_right(self._soc_list, soc) - 1
        return self._v_list[i] + self._slope[i] * (soc - self._soc_list[i])

    def soc_rate_scalar(self, soc: float, power: float) -> float:
        """``d soc / dt`` [1/s] for electrical power ``power`` [W] (scalar fast path)."""
        ocv = self.ocv_scalar(soc)
        disc = ocv * ocv - 4.0 * self.resistance * power
        if disc < 0.0:
            disc = 0.0
        return -(ocv - math.sqrt(disc)) / (2.0 * self.resistance * self.capacity_as)
