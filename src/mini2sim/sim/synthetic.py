"""Synthetic flight logs: simulator truth + sensor noise + DJI-style quantisation.

:func:`make_synthetic_log` turns a :class:`~mini2sim.sim.simulator.SimResult` into a
canonical flight log (``mini2sim.logs.schema``) that looks like a parsed DJI flight
record: ~10 Hz, fused-GNSS position/velocity noise and drift, attitude noise, the
resolutions of the raw OSD record, 11-bit-like RC stick counts, slowly updating
battery fields.  The truth parameters are stored in ``df.attrs['truth_params']``.

Measurement model for a truth quantity ``x`` sampled at output time ``t_k``::

    y = Q( x(t_k - latency) + b(t_k) + n_k )

with white Gaussian noise ``n``, an optional exact-discretisation Gauss-Markov bias
``b`` (``b_{k+1} = e^{-T/tau} b_k + sqrt(1 - e^{-2T/tau}) sigma_b w_k``, stationary
variance ``sigma_b^2``; models the slowly wandering GNSS fix) and quantiser
``Q(y) = LSB round(y / LSB)``.

Defaults (:class:`SensorNoise`) and their justification (``docs/simulator.md``):

* velocity 0.05 m/s white + 0.1 m/s LSB: GNSS Doppler velocity noise of a few cm/s,
  LSB from ``osd.xSpeed`` i16/10 (docs/data_pipeline.md).
* horizontal position 0.25 m white + 0.3 m / 120 s Gauss-Markov bias: the
  controller's fused position; hover scatter of consumer GNSS is decimetres, the
  common-mode drift over minutes is ~metre-level without RTK.
* height 0.10 m white, 0.1 m LSB (``osd.height`` i16/10; barometer + downward vision).
* attitude 0.002 rad roll/pitch, 0.006 rad yaw white, 0.1 deg LSB
  (``osd.pitch/roll/yaw`` i16/10 deg; magnetometer-fused yaw is noisier).
* sticks: raw counts ``1024 +- 660`` (u16 range 364..1684), rounded to integer counts.
* battery: voltage 1 mV, current 1 mA, charge level integer percent, temperature
  0.1 K; fields refreshed at 2 Hz and held between updates (sample-and-hold, see
  docs/data_pipeline.md section 2.2).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from mini2sim.core.quaternion import wrap_angle
from mini2sim.logs.schema import validate_flight_log

from .simulator import SimResult

STICK_CENTRE = 1024.0
STICK_HALF_RANGE = 660.0
STICK_MIN_RAW, STICK_MAX_RAW = 364.0, 1684.0


@dataclass(frozen=True)
class SensorNoise:
    """Noise, bias, quantisation and latency settings (SI units; 0 disables an item)."""

    # --- position (fused GNSS / baro-vision)
    pos_sigma_h: float = 0.25
    pos_sigma_v: float = 0.10
    pos_bias_sigma_h: float = 0.3
    pos_bias_sigma_v: float = 0.0
    pos_bias_tau: float = 120.0
    # --- velocity
    vel_sigma: float = 0.05
    vel_lsb: float = 0.1
    height_lsb: float = 0.1
    # --- attitude
    att_sigma_rp: float = 0.002
    att_sigma_yaw: float = 0.006
    att_lsb: float = math.radians(0.1)
    # --- sticks
    stick_sigma: float = 0.0
    stick_raw_quantise: bool = True
    # --- battery
    batt_update_hz: float = 2.0
    batt_voltage_sigma: float = 0.01
    batt_current_sigma: float = 0.1
    batt_voltage_lsb: float = 0.001
    batt_current_lsb: float = 0.001
    batt_soc_lsb: float = 0.01
    batt_temp: float = 298.15
    batt_temp_lsb: float = 0.1
    # --- timing
    latency_s: float = 0.0
    stick_latency_s: float = 0.0
    # --- misc
    gps_sats: int = 14
    include_wind: bool = False

    @classmethod
    def none(cls) -> SensorNoise:
        """Noise-free and unquantised (still sampled and optionally delayed)."""
        return cls(
            pos_sigma_h=0.0, pos_sigma_v=0.0, pos_bias_sigma_h=0.0, pos_bias_sigma_v=0.0,
            vel_sigma=0.0, vel_lsb=0.0, height_lsb=0.0,
            att_sigma_rp=0.0, att_sigma_yaw=0.0, att_lsb=0.0,
            stick_sigma=0.0, stick_raw_quantise=False,
            batt_voltage_sigma=0.0, batt_current_sigma=0.0, batt_voltage_lsb=0.0,
            batt_current_lsb=0.0, batt_soc_lsb=0.0, batt_temp_lsb=0.0, batt_update_hz=0.0,
        )  # fmt: skip

    def replace(self, **kw) -> SensorNoise:
        return replace(self, **kw)


def _quantise(x: np.ndarray, lsb: float) -> np.ndarray:
    return x if lsb <= 0 else np.round(x / lsb) * lsb


def _gauss_markov(rng: np.random.Generator, n: int, dt: float, sigma: float, tau: float):
    """Stationary first-order Gauss-Markov sequence with std ``sigma`` and time constant ``tau``."""
    out = np.zeros(n)
    if sigma <= 0:
        return out
    a = math.exp(-dt / tau)
    q = sigma * math.sqrt(1.0 - a * a)
    w = rng.standard_normal(n)
    out[0] = sigma * rng.standard_normal()
    for i in range(1, n):
        out[i] = a * out[i - 1] + q * w[i]
    return out


def make_synthetic_log(
    result: SimResult,
    rate_hz: float = 10.0,
    noise: SensorNoise | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic DJI-like flight log from a simulation (see module docstring).

    Parameters
    ----------
    result : simulation truth.
    rate_hz : output sample rate (DJI OSD: 10 Hz). Samples at ``t = k / rate_hz``.
    noise : :class:`SensorNoise` (default: nominal values); ``SensorNoise.none()`` gives
        the noise-free log.
    seed : seed of ``numpy.random.default_rng``; identical inputs and seed give an
        identical log (SIM-REQ-033).

    Returns
    -------
    A DataFrame that passes :func:`mini2sim.logs.schema.validate_flight_log`, with
    ``attrs['source'] = 'synthetic'`` and ``attrs['truth_params']`` (vehicle parameters,
    simulation settings, noise settings, seed).
    """
    nz = noise or SensorNoise()
    rng = np.random.default_rng(seed)
    n = int(math.floor(result.duration * rate_hz + 1e-9)) + 1
    t = np.arange(n) / rate_hz
    dt = 1.0 / rate_hz
    tt = np.maximum(t - nz.latency_s, 0.0)
    s = result.sample(tt)
    s_stk = result.sample(np.maximum(t - nz.stick_latency_s, 0.0))

    # ---- position / velocity
    bias_h = [_gauss_markov(rng, n, dt, nz.pos_bias_sigma_h, nz.pos_bias_tau) for _ in range(2)]
    bias_v = _gauss_markov(rng, n, dt, nz.pos_bias_sigma_v, nz.pos_bias_tau)
    pos_n = s["pos_n"].to_numpy() + bias_h[0] + nz.pos_sigma_h * rng.standard_normal(n)
    pos_e = s["pos_e"].to_numpy() + bias_h[1] + nz.pos_sigma_h * rng.standard_normal(n)
    pos_d = s["pos_d"].to_numpy() + bias_v + nz.pos_sigma_v * rng.standard_normal(n)
    pos_d = -_quantise(-pos_d, nz.height_lsb)  # height = -pos_d is the quantised OSD field
    vel = {
        c: _quantise(s[c].to_numpy() + nz.vel_sigma * rng.standard_normal(n), nz.vel_lsb)
        for c in ("vel_n", "vel_e", "vel_d")
    }
    # ---- attitude
    att = {
        "roll": s["roll"].to_numpy() + nz.att_sigma_rp * rng.standard_normal(n),
        "pitch": s["pitch"].to_numpy() + nz.att_sigma_rp * rng.standard_normal(n),
        "yaw": s["yaw"].to_numpy() + nz.att_sigma_yaw * rng.standard_normal(n),
    }
    att = {k: _quantise(v, nz.att_lsb) for k, v in att.items()}
    att["yaw"] = wrap_angle(att["yaw"])
    # ---- sticks
    stk = {}
    for c in ("rc_roll", "rc_pitch", "rc_throttle", "rc_yaw"):
        v = s_stk[c].to_numpy() + nz.stick_sigma * rng.standard_normal(n)
        if nz.stick_raw_quantise:
            raw = np.clip(
                np.round(STICK_CENTRE + STICK_HALF_RANGE * v), STICK_MIN_RAW, STICK_MAX_RAW
            )
            v = (raw - STICK_CENTRE) / STICK_HALF_RANGE
        stk[c] = np.clip(v, -1.0, 1.0)
    # ---- battery: sample-and-hold at batt_update_hz
    if nz.batt_update_hz > 0:
        ratio = max(int(round(rate_hz / nz.batt_update_hz)), 1)
        hold = (np.arange(n) // ratio) * ratio
    else:
        hold = np.arange(n)
    volt = (
        s["batt_voltage"].to_numpy()[hold] + (nz.batt_voltage_sigma * rng.standard_normal(n))[hold]
    )
    cur = (
        s["batt_current"].to_numpy()[hold] + (nz.batt_current_sigma * rng.standard_normal(n))[hold]
    )
    soc = s["batt_soc"].to_numpy()[hold]
    df = pd.DataFrame(
        {
            "t": t,
            "pos_n": pos_n,
            "pos_e": pos_e,
            "pos_d": pos_d,
            **vel,
            **att,
            **stk,
            "batt_voltage": _quantise(volt, nz.batt_voltage_lsb),
            "batt_current": np.maximum(_quantise(cur, nz.batt_current_lsb), 0.0),
            "batt_soc": np.clip(_quantise(soc, nz.batt_soc_lsb), 0.0, 1.0),
            "batt_temp": _quantise(np.full(n, nz.batt_temp), nz.batt_temp_lsb),
            "flight_mode": s["flight_mode"].to_numpy().astype(object),
            "is_flying": ~s["on_ground"].to_numpy(dtype=bool),
            "gps_sats": np.full(n, float(nz.gps_sats)),
        }
    )
    if nz.include_wind:
        df["wind_n"] = s["wind_n"].to_numpy()
        df["wind_e"] = s["wind_e"].to_numpy()
    attrs = result.log_attrs(rate_hz)
    attrs["truth_params"] = {
        **attrs["truth_params"],
        "noise": asdict(nz),
        "noise_seed": int(seed),
    }
    df.attrs.update(attrs)
    return validate_flight_log(df)
