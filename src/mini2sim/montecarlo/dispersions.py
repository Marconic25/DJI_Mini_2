"""Parameter dispersions: truncated Gaussians from identification results or an explicit dict.

A dispersion addresses one scalar by a dotted *path*:

* vehicle parameters: ``"mass_properties.mass"``, ``"rotor.kt"``, ``"aero.cda.0"`` (tuple index),
  ``"autopilot.modes.N.max_tilt_deg"`` ...  (see :mod:`mini2sim.vehicle.params`);
* performance-analysis environment/battery options: ``"perf.battery_temp_c"`` ...
  (fields of :class:`mini2sim.perf.config.PerfConfig`); the rotor power factors
  ``"rotor.kappa"`` and ``"rotor.k_mu"`` are ordinary vehicle parameters.

Each is a Gaussian ``N(mean, std)`` truncated to ``[low, high]`` (physical range), sampled
through the inverse CDF so that Latin-hypercube and plain random sampling share the code.

Identified quantities (:func:`identified_dispersions`) take mean and standard deviation from the
:class:`~mini2sim.sysid.pipeline.IdentificationResult`; parameters that no flight manoeuvre
identifies (``kT``, ``kQ``, ``kappa``...) fall back to explicit *assumed* uncertainties
(:data:`ASSUMED`), labelled as such in the ``source`` field, because the nominal values are
estimates until real flights exist.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm

from mini2sim.perf.config import PerfConfig
from mini2sim.vehicle.params import G0, RHO0, VehicleParams

INF = math.inf


# --------------------------------------------------------------------------- path access
def _walk(obj, parts: list[str], value=None, setting: bool = False):
    head = parts[0]
    last = len(parts) == 1
    if isinstance(obj, dict):
        cur = obj[head]
        if setting:
            new = value if last else _walk(cur, parts[1:], value, True)
            out = dict(obj)
            out[head] = new
            return out
        return cur if last else _walk(cur, parts[1:])
    if isinstance(obj, tuple | list):
        i = int(head)
        if setting:
            new = value if last else _walk(obj[i], parts[1:], value, True)
            lst = list(obj)
            lst[i] = new
            return tuple(lst)
        return obj[i] if last else _walk(obj[i], parts[1:])
    cur = getattr(obj, head)
    if setting:
        new = value if last else _walk(cur, parts[1:], value, True)
        return dataclasses.replace(obj, **{head: new})
    return cur if last else _walk(cur, parts[1:])


def get_param(params: VehicleParams, path: str) -> float:
    """Value at dotted ``path`` of the vehicle parameters."""
    return float(_walk(params, path.split(".")))


def set_param(params: VehicleParams, path: str, value: float) -> VehicleParams:
    """Copy of ``params`` with the scalar at dotted ``path`` replaced (immutable update)."""
    return _walk(params, path.split("."), float(value), True)


# --------------------------------------------------------------------------- dispersions
@dataclass(frozen=True)
class Dispersion:
    """Truncated Gaussian dispersion of the scalar at ``path``."""

    path: str
    mean: float
    std: float
    low: float = -INF
    high: float = INF
    source: str = "assumed"

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Quantile function (``u`` uniform in (0, 1)) of the truncated Gaussian."""
        if self.std <= 0.0:
            return np.full_like(np.asarray(u, dtype=float), self.mean)
        a = (self.low - self.mean) / self.std
        b = (self.high - self.mean) / self.std
        return truncnorm.ppf(u, a, b, loc=self.mean, scale=self.std)


#: assumed 1-sigma uncertainty (relative to the mean unless ``abs``) and physical range for
#: parameters the flight-test plan does not (yet) identify; ranges are ``(low, high)`` as
#: multiples of the mean (``rel``) or absolute (``abs``)
ASSUMED: dict[str, dict] = {
    "mass_properties.mass": {"rel": 0.015, "range_rel": (0.8, 1.2)},
    "rotor.kt": {"rel": 0.08, "range_rel": (0.5, 1.5)},
    "rotor.kq": {"rel": 0.12, "range_rel": (0.4, 1.8)},
    "aero.cda.0": {"rel": 0.20, "range_rel": (0.3, 3.0)},
    "aero.cda.2": {"rel": 0.25, "range_rel": (0.3, 3.0)},
    "aero.rotor_drag_k": {"rel": 0.30, "range_rel": (0.1, 4.0)},
    "battery.drive_efficiency": {"abs": 0.04, "range": (0.4, 0.95)},
    "battery.avionics_power": {"abs": 0.5, "range": (0.5, 6.0)},
    "rotor.kappa": {"abs": 0.05, "range": (1.0, 1.5)},
    "rotor.k_mu": {"rel": 0.20, "range": (1.0, 8.0)},
}


def _assumed(path: str, mean: float, source: str = "assumed") -> Dispersion:
    spec = ASSUMED[path]
    std = spec["abs"] if "abs" in spec else spec["rel"] * abs(mean)
    if "range" in spec:
        lo, hi = spec["range"]
    else:
        lo, hi = (mean * spec["range_rel"][0], mean * spec["range_rel"][1])
    return Dispersion(path, mean, std, lo, hi, source)


def _mean_of(path: str, params: VehicleParams, config: PerfConfig) -> float:
    if path.startswith("perf."):
        return float(getattr(config, path[5:]))
    return get_param(params, path)


def dispersions_from_dict(
    spec: Mapping[str, object],
    base_params: VehicleParams,
    base_config: PerfConfig | None = None,
) -> list[Dispersion]:
    """Dispersions from an explicit mapping ``path -> spec``.

    ``spec`` may be a number (1-sigma, absolute), a tuple ``(std,)`` / ``(std, low, high)``,
    a mapping with ``mean``/``std``/``low``/``high``, an object with ``value`` and ``std``
    (a sysid :class:`~mini2sim.sysid._common.Estimate`), or the string ``"assumed"`` to use
    :data:`ASSUMED`.  The mean defaults to the base value.
    """
    cfg = base_config or PerfConfig()
    out = []
    for path, s in spec.items():
        mean = _mean_of(path, base_params, cfg)
        if isinstance(s, str):
            if s != "assumed":
                raise ValueError(f"unknown dispersion spec {s!r} for {path}")
            out.append(_assumed(path, mean))
        elif isinstance(s, Mapping):
            out.append(
                Dispersion(
                    path,
                    float(s.get("mean", mean)),
                    float(s["std"]),
                    float(s.get("low", -INF)),
                    float(s.get("high", INF)),
                    str(s.get("source", "explicit")),
                )
            )
        elif hasattr(s, "std") and hasattr(s, "value"):
            out.append(Dispersion(path, float(s.value), float(s.std), source="identified"))
        elif isinstance(s, tuple | list):
            lo, hi = (float(s[1]), float(s[2])) if len(s) == 3 else (-INF, INF)
            out.append(Dispersion(path, mean, float(s[0]), lo, hi, "explicit"))
        else:
            out.append(Dispersion(path, mean, float(s), source="explicit"))
    return out


def _value_std(e) -> tuple[float, float]:
    """``(value, std)`` of a sysid ``Estimate`` or of its dict form (``{"value", "std"}``)."""
    if isinstance(e, Mapping):
        return float(e["value"]), float(e["std"])
    return float(e.value), float(e.std)


def dispersions_from_estimates(
    estimates: Mapping[str, object],
    params: VehicleParams,
    config: PerfConfig | None = None,
    rho: float = RHO0,
    assume_rest: bool = True,
    mass_measured: bool = True,
    max_rel_std: float = 0.5,
) -> list[Dispersion]:
    """Dispersions of ``params`` from identification estimates (name -> value/std).

    ``estimates`` is ``IdentificationResult.parameters`` (or the ``parameters`` section of a saved
    result YAML).  The mean is the value in ``params`` (the identified parameter set); the standard
    deviations are:

    ============================ ======================================================
    parameter                    standard deviation
    ============================ ======================================================
    ``aero.cda.0`` (``cda.1``)   ``drag.cda_x.std`` (``cda.1`` follows by the assumed ratio)
    ``aero.rotor_drag_k``        ``drag.k_lin.std / sum(omega_hover)``
    ``battery.capacity_mah``     ``battery.capacity_ah.std * 1000``
    ``battery.drive_efficiency`` first-order propagation of ``hover.power.std``
    ============================ ======================================================

    An estimate with a relative standard deviation above ``max_rel_std`` counts as not
    identified.  With ``assume_rest`` every other performance-relevant parameter of
    :data:`ASSUMED` is dispersed with its assumed uncertainty (``source = "assumed"``), since the
    nominal values are only estimates until real flights; mass is exact (``mass_measured``,
    an input of the identification) and then not dispersed.
    """
    cfg = config or PerfConfig()
    sigma = rho / RHO0
    w_h = math.sqrt(params.mass * G0 / (4.0 * params.rotor.kt * sigma))
    disp: list[Dispersion] = []
    done: set[str] = set()

    def usable(name: str):
        e = estimates.get(name)
        if e is None:
            return None
        v, sd = _value_std(e)
        return (v, sd) if np.isfinite(sd) and v != 0 and sd <= max_rel_std * abs(v) else None

    def add(path: str, mean: float, std: float, lo: float, hi: float):
        disp.append(Dispersion(path, mean, std, lo, hi, "identified"))
        done.add(path)

    if (e := usable("drag.cda_x")) is not None:
        m = params.aero.cda[0]
        add("aero.cda.0", m, e[1], 0.3 * m, 3.0 * m)
    if (e := usable("drag.k_lin")) is not None:
        m = params.aero.rotor_drag_k
        add("aero.rotor_drag_k", m, e[1] / (4.0 * w_h), 0.1 * m, 4.0 * m)
    if (e := usable("battery.capacity_ah")) is not None:
        m = params.battery.capacity_mah
        add("battery.capacity_mah", m, 1000.0 * e[1], 0.5 * m, 1.5 * m)
    if (e := usable("hover.power")) is not None:
        eta = params.battery.drive_efficiency
        p_shaft_el = max(e[0] - params.battery.avionics_power, 1e-6)
        add("battery.drive_efficiency", eta, eta * e[1] / p_shaft_el, 0.4, 0.98)
    if assume_rest:
        for path in ASSUMED:
            if path in done or (mass_measured and path == "mass_properties.mass"):
                continue
            disp.append(_assumed(path, _mean_of(path, params, cfg)))
    return disp


def identified_dispersions(
    result,
    base_params: VehicleParams,
    base_config: PerfConfig | None = None,
    assume_rest: bool = True,
    max_rel_std: float = 0.5,
) -> tuple[VehicleParams, list[Dispersion]]:
    """Mean parameters and dispersions from a sysid ``IdentificationResult``.

    Returns ``(params, dispersions)``: ``params`` is ``base_params`` updated with the identified
    values (``sysid.pipeline.to_vehicle_params``) and the dispersions come from
    :func:`dispersions_from_estimates` applied to ``result.parameters``.
    """
    from mini2sim.sysid.pipeline import to_vehicle_params  # local: keep montecarlo import-light

    params = to_vehicle_params(result, base_params, max_rel_std)
    disp = dispersions_from_estimates(
        result.parameters,
        params,
        base_config,
        rho=result.config.rho,
        assume_rest=assume_rest,
        max_rel_std=max_rel_std,
    )
    return params, disp
