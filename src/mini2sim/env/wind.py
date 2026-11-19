"""Wind models: constant, power-law shear, Dryden turbulence.

All models return the **air-mass velocity w.r.t. the ground in NED** [m/s]
(wind blowing *towards* the direction given). Air-relative velocity of a
vehicle is ``v_ground - wind``.

Common interface: ``model.velocity_ned(t, pos_ned) -> (3,)``. Models can be
added with :class:`CompositeWind`.

Dryden turbulence (MIL-HDBK-1797 / MIL-F-8785C)
-----------------------------------------------
Spectral shaping filters for the three gust components in *turbulence axes*
(x along the reference flight/mean-wind direction, y to the right, z down),
driven by white noise (normalisation: see *Discretisation*), airspeed ``V``,
scale lengths ``L`` and intensities ``sigma``::

    H_u(s) = sigma_u sqrt(2 L_u / (pi V))        1 / (1 + (L_u/V) s)
    H_v(s) = sigma_v sqrt(  L_v / (pi V))  (1 + sqrt(3) (L_v/V) s) / (1 + (L_v/V) s)^2
    H_w(s) = sigma_w sqrt(  L_w / (pi V))  (1 + sqrt(3) (L_w/V) s) / (1 + (L_w/V) s)^2

Optional turbulence angular rates (wing span ``b``)::

    H_p(s) = sigma_w sqrt(0.8 / V) (pi / (4 b))^(1/6) / (L_w^(1/3) (1 + (4 b / (pi V)) s))
    H_q(s) = (s / V) / (1 + (4 b / (pi V)) s)  H_w(s)
    H_r(s) = (s / V) / (1 + (3 b / (pi V)) s)  H_v(s)

Low-altitude (h < 1000 ft AGL) parameters (MIL-F-8785C, h in feet, W20 = mean
wind speed at 20 ft)::

    L_w = h,   L_u = L_v = h / (0.177 + 0.000823 h)^1.2
    sigma_w = 0.1 W20,  sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4

The model is intended for ``h`` between ~10 ft and 1000 ft; outside that range
``h`` is clamped (documented limitation). The Mini 2 ceiling (500 m) exceeds
1000 ft, where the military model prescribes a different, altitude-dependent
form; the clamp is the conservative simplification here.

Discretisation
--------------
Each filter is written as a continuous state-space system
``x' = A x + B n, y = C x`` with unit white noise ``n``. The MIL
spectra are one-sided in spatial frequency (``int_0^inf Phi dOmega = sigma^2``),
which in the time domain is equivalent to white noise of intensity ``pi``;
``B`` therefore carries a factor ``sqrt(pi)``. For sample time
``dt`` the **exact** discrete-time equivalent is used::

    x_{k+1} = Ad x_k + w_k,  Ad = expm(A dt),  w_k ~ N(0, Qd),  Qd = P - Ad P Ad^T

where ``P`` solves the Lyapunov equation ``A P + P A^T + B B^T = 0``. The state
is initialised from ``N(0, P)``, so the process is stationary from ``k = 0``
with exactly the target variance and the Dryden autocorrelation at the sample
instants, independent of ``dt``. Output is held constant between samples
(zero-order hold) when queried through ``velocity_ned``.

Mean airspeed ``V`` is a fixed parameter (turbulence is frozen in time with
respect to the filter); it is floored at ``V_MIN`` to avoid ``L/V`` blowing up
for a hovering vehicle, where the mean wind speed or a nominal speed should be
passed instead.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

FT = 0.3048
V_MIN = 1.0  # m/s, airspeed floor for the Dryden filters


# --------------------------------------------------------------------------- simple models
class ConstantWind:
    """Uniform, steady wind ``wind_ned`` [m/s]."""

    def __init__(self, wind_ned: Sequence[float] = (0.0, 0.0, 0.0)):
        self.wind_ned = np.asarray(wind_ned, dtype=float).reshape(3)

    @classmethod
    def from_speed_direction(cls, speed: float, from_deg: float) -> ConstantWind:
        """Horizontal wind of ``speed`` [m/s] blowing **from** compass bearing ``from_deg``."""
        to = np.radians(from_deg + 180.0)
        return cls([speed * np.cos(to), speed * np.sin(to), 0.0])

    def velocity_ned(self, t: float = 0.0, pos_ned: Sequence[float] | None = None) -> np.ndarray:  # noqa: ARG002
        return self.wind_ned.copy()


class PowerLawShear:
    """Horizontal wind speed profile ``u(h) = u_ref (h / h_ref)^alpha``.

    Direction is constant. ``h = -pos_ned[2]`` is height above the NED origin
    (ground at take-off). Below ``h_min`` the profile is frozen at ``u(h_min)``
    (avoids the singularity/zero at the ground).
    """

    def __init__(
        self,
        wind_ref_ned: Sequence[float],
        h_ref: float = 10.0,
        alpha: float = 1.0 / 7.0,
        h_min: float = 1.0,
    ):
        self.wind_ref = np.asarray(wind_ref_ned, dtype=float).reshape(3)
        self.h_ref = float(h_ref)
        self.alpha = float(alpha)
        self.h_min = float(h_min)

    def velocity_ned(self, t: float = 0.0, pos_ned: Sequence[float] | None = None) -> np.ndarray:  # noqa: ARG002
        h = self.h_ref if pos_ned is None else -float(pos_ned[2])
        h = max(h, self.h_min)
        return self.wind_ref * (h / self.h_ref) ** self.alpha


class CompositeWind:
    """Sum of several wind models (e.g. mean + shear + turbulence)."""

    def __init__(self, *models):
        self.models = list(models)

    def velocity_ned(self, t: float = 0.0, pos_ned: Sequence[float] | None = None) -> np.ndarray:
        return sum((m.velocity_ned(t, pos_ned) for m in self.models), np.zeros(3))


# --------------------------------------------------------------------------- Dryden
def dryden_low_altitude_params(altitude_m: float, w20_ms: float) -> dict[str, float]:
    """MIL-F-8785C low-altitude scale lengths [m] and intensities [m/s].

    Parameters
    ----------
    altitude_m : height above ground [m] (clamped to 10..1000 ft).
    w20_ms : mean wind speed at 20 ft [m/s] (``sigma_w = 0.1 W20``).
    """
    h_ft = float(np.clip(altitude_m / FT, 10.0, 1000.0))
    f = 0.177 + 0.000823 * h_ft
    l_w = h_ft
    l_u = h_ft / f**1.2
    sigma_w = 0.1 * w20_ms
    sigma_u = sigma_w / f**0.4
    return {
        "sigma_u": sigma_u,
        "sigma_v": sigma_u,
        "sigma_w": sigma_w,
        "L_u": l_u * FT,
        "L_v": l_u * FT,
        "L_w": l_w * FT,
    }


def _second_order(tau: float, gain: float):
    """State space of ``gain (1 + sqrt3 tau s) / (1 + tau s)^2`` with unit-noise input B=[0,1]."""
    a = np.array([[0.0, 1.0], [-1.0 / tau**2, -2.0 / tau]])
    b = np.array([[0.0], [1.0]])
    c = gain * np.array([[1.0 / tau**2, np.sqrt(3.0) / tau]])
    return a, b, c


def _build_dryden_system(sigma, length, airspeed, span):
    """Continuous state space ``(A, B, C)`` of all Dryden channels.

    Outputs: ``[u, v, w]`` (+ ``[p, q, r]`` if ``span`` is not None). Noise
    inputs: 4 independent unit white noises (u, v, w, p).
    """
    v = max(float(airspeed), V_MIN)
    su, sv, sw = sigma
    lu, lv, lw = length

    blocks = []
    # u: first order
    tu = lu / v
    a_u = np.array([[-1.0 / tu]])
    b_u = np.array([[1.0]])
    c_u = np.array([[su * np.sqrt(2.0 * lu / (np.pi * v)) / tu]])
    blocks.append((a_u, b_u, c_u))
    tv = lv / v
    blocks.append(_second_order(tv, sv * np.sqrt(lv / (np.pi * v))))
    tw = lw / v
    blocks.append(_second_order(tw, sw * np.sqrt(lw / (np.pi * v))))

    n_states = [blk[0].shape[0] for blk in blocks]
    extra = 0 if span is None else 3
    n = sum(n_states) + extra
    n_noise = 4 if span is not None else 3
    a = np.zeros((n, n))
    b = np.zeros((n, n_noise))
    c = np.zeros((6 if span is not None else 3, n))
    off = 0
    offsets = []
    for k, (ai, bi, ci) in enumerate(blocks):
        m = ai.shape[0]
        a[off : off + m, off : off + m] = ai
        b[off : off + m, k : k + 1] = bi
        c[k, off : off + m] = ci[0]
        offsets.append(off)
        off += m

    if span is not None:
        bs = float(span)
        # p: first order driven by its own noise.
        tp = 4.0 * bs / (np.pi * v)
        gain_p = sw * np.sqrt(0.8 / v) * (np.pi / (4.0 * bs)) ** (1.0 / 6.0) / lw ** (1.0 / 3.0)
        ip = off
        a[ip, ip] = -1.0 / tp
        b[ip, 3] = 1.0
        c[3, ip] = gain_p / tp
        # q = (s/V)/(1 + tp s) w  = (1/(V tp)) (w - xf),  xf' = (w - xf)/tp
        iq = off + 1
        c_w = c[2].copy()
        a[iq] = c_w / tp
        a[iq, iq] -= 1.0 / tp
        c[4] = (c_w - np.eye(n)[iq]) / (v * tp)
        # r = (s/V)/(1 + tr s) v with tr = 3 b /(pi V)
        tr = 3.0 * bs / (np.pi * v)
        ir = off + 2
        c_v = c[1].copy()
        a[ir] = c_v / tr
        a[ir, ir] -= 1.0 / tr
        c[5] = (c_v - np.eye(n)[ir]) / (v * tr)
    # The MIL spectra are one-sided in spatial frequency (integral of Phi over 0..inf
    # equals sigma^2); in time domain this is equivalent to driving the filters with
    # white noise of intensity pi, i.e. B -> sqrt(pi) B (verified by the Lyapunov variance).
    return a, np.sqrt(np.pi) * b, c


class DrydenTurbulence:
    """Seeded Dryden gust generator (see module docstring).

    Parameters
    ----------
    sigma : (sigma_u, sigma_v, sigma_w) turbulence intensities [m/s].
    length : (L_u, L_v, L_w) scale lengths [m].
    airspeed : reference airspeed ``V`` [m/s] (floored at ``V_MIN``).
    dt : sample time [s].
    seed : seed for ``numpy.random.default_rng``; identical seed -> identical
        sequence.
    span : if given, vehicle characteristic span ``b`` [m] and the turbulence
        angular rates (p, q, r) are also produced.
    heading_rad : yaw of the turbulence x-axis w.r.t. North (e.g. mean-wind /
        flight direction); used by :meth:`velocity_ned`.
    """

    def __init__(
        self,
        sigma: Sequence[float],
        length: Sequence[float],
        airspeed: float,
        dt: float,
        seed: int | None = None,
        span: float | None = None,
        heading_rad: float = 0.0,
    ):
        self.sigma = tuple(float(s) for s in sigma)
        self.length = tuple(float(s) for s in length)
        self.airspeed = max(float(airspeed), V_MIN)
        self.dt = float(dt)
        self.span = span
        self.heading_rad = float(heading_rad)
        a, b, c = _build_dryden_system(self.sigma, self.length, self.airspeed, span)
        self._c = c
        p = solve_continuous_lyapunov(a, -b @ b.T)
        p = 0.5 * (p + p.T)
        self.state_covariance = p
        self._ad = expm(a * self.dt)
        qd = p - self._ad @ p @ self._ad.T
        qd = 0.5 * (qd + qd.T)
        evals, evecs = np.linalg.eigh(qd)
        self._noise_factor = evecs * np.sqrt(np.clip(evals, 0.0, None))
        evals_p, evecs_p = np.linalg.eigh(p)
        self._init_factor = evecs_p * np.sqrt(np.clip(evals_p, 0.0, None))
        self._n = a.shape[0]
        self.reset(seed)

    @classmethod
    def low_altitude(
        cls,
        altitude_m: float,
        w20_ms: float,
        airspeed: float,
        dt: float,
        seed: int | None = None,
        span: float | None = None,
        heading_rad: float = 0.0,
    ) -> DrydenTurbulence:
        """MIL-F-8785C low-altitude parameters for height ``altitude_m``, 20-ft wind ``w20_ms``."""
        p = dryden_low_altitude_params(altitude_m, w20_ms)
        return cls(
            (p["sigma_u"], p["sigma_v"], p["sigma_w"]),
            (p["L_u"], p["L_v"], p["L_w"]),
            airspeed,
            dt,
            seed,
            span,
            heading_rad,
        )

    # -- sampling ---------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        """Restart the sequence (new ``seed`` if given, else repeat the original seed)."""
        if seed is not None:
            self._seed = seed
        elif not hasattr(self, "_seed"):
            self._seed = None
        self._rng = np.random.default_rng(self._seed)
        self._x = self._init_factor @ self._rng.standard_normal(self._n)
        self._index = 0
        self._current = self._c @ self._x

    def _advance(self) -> None:
        self._x = self._ad @ self._x + self._noise_factor @ self._rng.standard_normal(self._n)
        self._index += 1
        self._current = self._c @ self._x

    def step(self) -> np.ndarray:
        """Advance one sample and return ``[u, v, w]`` (and ``[p, q, r]``) in turbulence axes."""
        self._advance()
        return self._current.copy()

    @property
    def current(self) -> np.ndarray:
        """Most recent sample (the initial one before any :meth:`step`)."""
        return self._current.copy()

    def generate(self, n: int) -> np.ndarray:
        """Return an ``(n, 3)`` (or ``(n, 6)``) array: the current sample then ``n - 1`` more."""
        out = np.empty((n, self._c.shape[0]))
        out[0] = self._current
        for k in range(1, n):
            self._advance()
            out[k] = self._current
        return out

    # -- wind-model interface ---------------------------------------------
    def to_ned(self, gust_xyz: np.ndarray) -> np.ndarray:
        """Rotate turbulence-axes ``[u, v, w]`` to NED about the down axis by ``heading_rad``."""
        c, s = np.cos(self.heading_rad), np.sin(self.heading_rad)
        u, v, w = gust_xyz[0], gust_xyz[1], gust_xyz[2]
        return np.array([c * u - s * v, s * u + c * v, w])

    def velocity_ned(self, t: float, pos_ned: Sequence[float] | None = None) -> np.ndarray:  # noqa: ARG002
        """Gust velocity in NED at time ``t`` (zero-order hold between samples).

        ``t`` must be non-decreasing across calls (sub-steps inside an integrator
        step are fine). Time zero corresponds to the first sample.
        """
        k = int(np.floor(t / self.dt + 1e-9))
        if k < self._index:
            raise ValueError("DrydenTurbulence.velocity_ned requires non-decreasing time")
        while self._index < k:
            self._advance()
        return self.to_ned(self._current[:3])
