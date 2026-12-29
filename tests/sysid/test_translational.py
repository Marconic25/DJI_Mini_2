"""Translational derivatives X_u, Y_v by instrumental variables (ID-REQ-011).

Truth: the full closed-loop 6-DoF simulator flies the *one-battery identification flight* of the
test campaign (hover at 4 headings x 15 s, N-mode steps, out-and-back speed pairs with 20 s legs
at 6 (N), 12, 2 (C), 10, 4 (C), 14, 8 (S) and 6 (N) m/s) plus the extra doublets recommended in
``docs/translational_derivatives.md`` (56 s), in a constant
wind with Dryden turbulence, logged with the DJI-like sensor model at 10 Hz.  The true derivative
of a bin is the least-squares slope of the vehicle's effective drag law over the bin's samples::

    D_x(u)/m = (1/2 rho CdA_x cos(theta0) |u| u + k_d sum(omega0) u) / m      (X_u = -slope)

with the trim pitch ``theta0`` and rotor speed sum ``omega0`` (``perf.trim``) at the bin's mean
air speed; it equals ``-(1/m) dD/dV`` at the mean speed up to the skewness of the speeds.  This is
the partial derivative at fixed attitude the equation ``du/dt = X_u u + X_theta tan(theta)``
contains (the body-z drag cancels exactly from the tilt model, see the doc).
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from mini2sim.env.atmosphere import atmosphere
from mini2sim.env.wind import CompositeWind, ConstantWind, DrydenTurbulence
from mini2sim.logs.segment import segment_flight
from mini2sim.perf.config import PerfConfig
from mini2sim.perf.trim import TrimModel
from mini2sim.sim import inputs as inp
from mini2sim.sim.simulator import Simulator
from mini2sim.sim.synthetic import SensorNoise, make_synthetic_log
from mini2sim.sysid._common import G
from mini2sim.sysid.drag import extract_legs, fit_drag
from mini2sim.sysid.translational import (
    TranslationalConfig,
    identify_translational,
    iv_2sls,
    prepare_signals,
    steady_xu,
    xu_line,
)
from mini2sim.vehicle import Mini2Vehicle
from mini2sim.vehicle.params import load_params

HEIGHT = 30.0
WIND_NE = (-0.7, -1.9)  # 2 m/s from ~250 deg
#: speed pairs [m/s] in flight order and their mode (full stick: C 6, N 10, S 16 m/s)
SWEEP = ((6, "N"), (12, "S"), (2, "C"), (10, "S"), (4, "C"), (14, "S"), (8, "S"), (6, "N"))


# ------------------------------------------------------------------------------ flight
def _leg(amp, mode, extra: bool) -> list:
    """20 s leg; with ``extra`` a pitch doublet (+-0.1 stick, 2 + 2 s) and a roll doublet (+-0.2,
    2 + 2 s) about the trim stick follow, then the stick is released (that is the decel)."""
    acts = [inp.cruise(amp, 20.0, mode)]
    if extra:
        for d in (0.1, -0.1):
            acts.append(inp.multi({"rc_pitch": (amp + d, amp + d)}, 2.0, mode, "doublet"))
        for d in (0.2, -0.2):
            acts.append(
                inp.multi({"rc_pitch": (amp, amp), "rc_roll": (d, d)}, 2.0, mode, "doublet")
            )
    return acts


def flight_actions(params, extra: bool = True) -> list:
    """One-battery identification flight (see module docstring); ``extra`` adds the doublets."""
    acts = []
    for i in range(4):  # hover at 4 headings, 90 deg apart
        acts.append(inp.hold(15.0, "N", "hover"))
        if i < 3:
            acts += inp.turn(90.0, "N", params, rest=4.0)
    for axis, dur in (("rc_pitch", 4.0), ("rc_roll", 4.0), ("rc_throttle", 3.0), ("rc_yaw", 3.0)):
        for amp in (0.5, -0.5, 1.0, -1.0):
            acts += inp.step(axis, amp, dur, "N", rest=6.0)
    vmax = {m: params.autopilot.modes[m].max_speed_h for m in ("C", "N", "S")}
    for k, (v, mode) in enumerate(SWEEP):
        amp = min(v / vmax[mode], 1.0)
        dbl = extra and k < len(SWEEP) - 1  # not on the repeated 6 m/s pair
        for out in (True, False):  # out and back; doublets on the outbound leg only
            acts += _leg(amp, mode, dbl and out)
            acts.append(inp.hold(8.0, mode))
            acts += inp.turn(180.0, mode, params, rest=6.0)
    return acts


@functools.lru_cache(maxsize=4)
def flight(turbulence: float = 4.0, seed: int = 3, extra: bool = True, noisy: bool = True):
    """Simulated flight -> (DJI-like 10 Hz log, truth params, duration)."""
    params = load_params()
    sched = inp.Schedule.from_actions(flight_actions(params, extra))
    wind = ConstantWind([*WIND_NE, 0.0])
    if turbulence > 0:
        gust = DrydenTurbulence.low_altitude(HEIGHT, turbulence, 5.0, 0.01, seed=seed)
        wind = CompositeWind(wind, gust)
    sim = Simulator(Mini2Vehicle(params), wind=wind)
    t_end = np.ceil(sched.duration / 0.008) * 0.008
    res = sim.run(t_end, sched, x0=sim.initial_state(height=HEIGHT), record_rate_hz=50.0)
    noise = SensorNoise() if noisy else SensorNoise.none()
    return make_synthetic_log(res, 10.0, noise, seed=seed), params, sched.duration


# ------------------------------------------------------------------------------ truth
def truth_slope(params, speeds, sectors, axis: str, v_trim: float) -> float:
    """``X_u`` (``Y_v``) truth: LS slope of the effective drag law over the bin's speeds, within
    heading sectors (the estimator has one intercept per sector, so only the variation inside a
    sector carries information: out and back legs differ in air speed by twice the wind)."""
    rho = float(atmosphere(HEIGHT).rho)
    tr = TrimModel(params, PerfConfig(altitude_m=HEIGHT)).solve(abs(v_trim))
    a = params.aero
    k = a.rotor_drag_k * float(np.sum(tr.omega))
    cda = a.cda[0] * np.cos(tr.pitch) if axis == "forward" else a.cda[1]
    d = (0.5 * rho * cda * np.abs(speeds) * speeds + k * speeds) / params.mass
    x, y = speeds.copy(), d.copy()
    for s in np.unique(sectors):
        m = sectors == s
        x[m] -= x[m].mean()
        y[m] -= y[m].mean()
    return -float(x @ y / (x @ x))


def truth_table(res, log, params, axis="forward"):
    """Rows (bin speed, truth, IV est, IV std, OLS est, OLS std) for ``res[axis]``."""
    sig = prepare_signals(log, TranslationalConfig(), WIND_NE).set_index("t")
    rows = []
    for iv, ols in res[axis].bins:
        u = sig.loc[iv.t_used, "u" if axis == "forward" else "v"].to_numpy()
        sec = sig.loc[iv.t_used, "sector"].to_numpy()
        tru = truth_slope(params, u, sec, axis, iv.speed_mean)
        rows.append((iv.speed_mean, tru, iv.x_u.value, iv.x_u.std, ols.x_u.value, ols.x_u.std,
                     iv.weak))  # fmt: skip
    return np.array(rows, dtype=float)


def _identify(log):
    return identify_translational([log], wind_ne=[WIND_NE])


def vertical_flight(seed: int = 0):
    """Flat-earth toy flight along north, g exact: the aircraft sinks while the tilt builds up
    (collective lag) and climbs back, so ``du/dt = (g + a_up) tan(theta) - 0.3 u``."""
    rng = np.random.default_rng(seed)
    dt, sub = 0.1, 20
    stick = np.repeat(rng.uniform(-0.9, 0.9, 300), 50)  # a new stick position every 5 s
    n = len(stick)
    h = dt / sub
    th, ref, u, vd = 0.0, 0.0, 0.0, 0.0
    rows = []
    for i in range(n):
        rows.append((i * dt, u, 0.0, vd, 0.0, -th, 0.0, stick[i], 0.0))
        for _ in range(sub):
            th += h * (0.5 * stick[i] - th) / 0.5
            ref += h * (abs(np.tan(th)) - ref) / 1.0
            a_up = -2.0 * (abs(np.tan(th)) - ref)
            u += h * ((G + a_up) * np.tan(th) - 0.3 * u)
            vd += h * (-a_up)
    cols = ["t", "vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw", "rc_pitch", "rc_roll"]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------------------ tests
@pytest.mark.req("ID-REQ-011")
def test_vertical_acceleration_does_not_bias_the_tilt_gain():
    """Thrust balance ``T cos(theta) = m (g + a_up)``: X_theta must come back as -g in every
    speed bin when the aircraft sinks and climbs while tilting (fails with ``g - a_up``)."""
    log = vertical_flight()
    assert log["vel_d"].abs().max() < TranslationalConfig().max_climb
    res = identify_translational([log], wind_ne=[(0.0, 0.0)])["forward"]
    gains = [-iv.x_theta.value for iv, _ in res.bins if iv.identified and not iv.weak]
    assert len(gains) >= 4, res.table()
    assert np.all(np.abs(np.array(gains) / G - 1.0) < 0.01), res.table()


@pytest.mark.req("ID-REQ-011")
def test_iv_removes_feedback_bias_on_toy_closed_loop():
    """Fast: a first-order closed loop ``du/dt = X_u u - g th + d`` whose controller tilts against
    the disturbance ``d`` (AR(1) gust): OLS is biased, 2SLS with the reference as instrument is
    not, and its std is honest."""
    rng = np.random.default_rng(0)
    n, dt, xu = 20_000, 0.1, -0.3
    ref = np.repeat(rng.uniform(-3, 3, n // 100), 100)
    u = np.zeros(n)
    th = np.zeros(n)
    d = np.zeros(n)
    for i in range(1, n):
        d[i] = 0.98 * d[i - 1] + 0.1 * rng.standard_normal()
        th[i] = -(1.2 * (ref[i] - u[i - 1]) + 0.8 * d[i - 1]) / G  # feedback on the disturbance
        u[i] = u[i - 1] + dt * (xu * u[i - 1] - G * th[i] + d[i])
    y = np.diff(u) / dt
    x = np.column_stack([u[:-1], th[1:], np.ones(n - 1)])
    z = np.column_stack([ref[1:], np.roll(ref, 20)[1:], np.ones(n - 1)])
    runs = np.zeros(n - 1, dtype=int)
    b_iv, s_iv, _ = iv_2sls(y, x, z, runs, 30)
    b_ols, _, _ = iv_2sls(y, x, x, runs, 30)
    assert abs(b_iv[0] - xu) <= 2 * s_iv[0]
    assert abs(b_iv[1] + G) <= 2 * s_iv[1]
    assert abs(b_ols[1] + G) > 5 * abs(b_iv[1] + G)


@pytest.mark.slow
@pytest.mark.req("ID-REQ-011")
def test_xu_recovered_within_2_sigma_under_turbulence():
    """Full simulator, one-battery flight, Dryden turbulence (W20 = 4 m/s), DJI-like noise:
    the IV X_u of the non-weak bins is calibrated (>= 75 % within 2 sigma, rms normalised error
    <= 1.6, the ID-REQ-003 spirit for 8 bins of one flight) and X_theta is within 3 sigma and
    2.5 % of -g.  Over 4 turbulence seeds 94 % of the bins are within 2 sigma (rms z 1.01).
    X_theta is not exactly -g in this model (docs/translational_derivatives.md): about -1 % at low
    speed (the collective does not follow 1/cos(tilt) instantly) and up to +9 % at 12-14 m/s
    (body-axis drag falls with the tilt); pooled over bins: -9.78 (4-seed mean, std 0.05)."""
    log, params, _ = flight()
    res = _identify(log)
    tab = truth_table(res, log, params)
    ok = ~tab[:, 6].astype(bool)
    z = (tab[ok, 2] - tab[ok, 1]) / tab[ok, 3]
    assert ok.sum() >= 6, tab
    assert np.mean(np.abs(z) <= 2.0) >= 0.75, tab
    assert np.sqrt(np.mean(z**2)) <= 1.6, tab
    xt = res["forward"].pooled_iv["X_theta"]
    assert xt.contains(-G, 3.0), xt
    assert abs(xt.value + G) / G < 0.025


@pytest.mark.slow
@pytest.mark.req("ID-REQ-011")
def test_ols_feedback_bias_larger_than_iv():
    """Feedback bias: OLS pulls the tilt gains towards zero (the autopilot tilts against the
    gusts), IV does not (4 seeds: X_theta OLS -9.69, IV -9.78; Y_phi OLS 9.45, IV 9.75).  For X_u
    the feedback bias is below the scatter of one flight (mean error OLS -0.014, IV -0.036 1/s;
    OLS has the smaller rms error, 0.08 vs 0.11 1/s), so only the tilt gains are asserted."""
    log, _, _ = flight()
    res = _identify(log)
    for axis, g in (("forward", -G), ("lateral", G)):
        name = res[axis].names[1]
        e_iv = abs(res[axis].pooled_iv[name].value - g)
        e_ols = abs(res[axis].pooled_ols[name].value - g)
        assert e_ols > e_iv, (axis, e_ols, e_iv)


@pytest.mark.slow
@pytest.mark.req("ID-REQ-011")
def test_lateral_yv_and_yphi():
    """Lateral axis from the roll steps and doublets: Y_phi within 2 sigma of +g; Y_v within
    3 sigma of the truth in every non-weak bin."""
    log, params, _ = flight()
    res = _identify(log)
    yp = res["lateral"].pooled_iv["Y_phi"]
    assert yp.contains(G), yp
    tab = truth_table(res, log, params, "lateral")
    ok = ~tab[:, 6].astype(bool)
    assert ok.sum() >= 3, tab
    assert np.all(np.abs(tab[ok, 2] - tab[ok, 1]) <= 3 * tab[ok, 3]), tab


@pytest.mark.slow
@pytest.mark.req("ID-REQ-011")
def test_steady_route_agrees_with_dynamic_route():
    """The slope of the steady-leg drag fit and the IV line X_u(V) give the same drag slope."""
    log, params, _ = flight()
    rho = float(atmosphere(HEIGHT).rho)
    legs = extract_legs(log, segment_flight(log), body_axes=True)
    drag = fit_drag(legs, params.mass, rho=rho)
    res = _identify(log)
    for iv, _ in res["forward"].bins:
        if iv.weak or iv.speed_mean < 3:
            continue
        tr = TrimModel(params, PerfConfig(altitude_m=HEIGHT)).solve(iv.speed_mean)
        st = steady_xu(drag, iv.speed_mean, np.cos(tr.pitch))
        assert abs(st.value - iv.x_u.value) <= 3 * np.hypot(st.std, iv.x_u.std)
    line = xu_line(res["forward"], rho)
    k_true = params.aero.rotor_drag_k * 4 * 976.0 / params.mass
    assert line["k_lin_per_mass"].contains(k_true, 3.0), line


@pytest.mark.req("ID-REQ-011")
def test_csv_log_headwind_hover_and_unexcited_bins(tmp_path):
    """Real-file path (CSV write -> ``load_flight_log``).  Roll steps flown in a hover with a
    3 m/s wind from behind (air speed -3 m/s, below the old lowest bin edge) are identified; a leg
    without roll input is reported NOT IDENTIFIABLE with NaN, not as 0 +- 0, and no NaN
    standard deviations or RuntimeWarnings come out of the 2SLS."""
    import warnings

    from mini2sim.validation.io import load_flight_log, write_csv_log

    params = load_params()
    acts = [inp.hold(10.0, "N", "hover")]
    for amp in (0.5, -0.5, 1.0, -1.0):
        acts += inp.step("rc_roll", amp, 4.0, "N", rest=6.0)
    acts += [inp.cruise(0.6, 25.0, "N"), inp.hold(8.0, "N")]
    sched = inp.Schedule.from_actions(acts)
    sim = Simulator(Mini2Vehicle(params), wind=ConstantWind([3.0, 0.0, 0.0]))  # towards north
    t_end = np.ceil(sched.duration / 0.008) * 0.008
    res = sim.run(t_end, sched, x0=sim.initial_state(height=HEIGHT), record_rate_hz=50.0)
    path = tmp_path / "flight.csv"
    write_csv_log(make_synthetic_log(res, 10.0, SensorNoise(), seed=1), path)
    log = load_flight_log(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = identify_translational([log], wind_ne=[(3.0, 0.0)])["lateral"]
    tab = out.table()
    hover = tab[tab["speed_ref"] < -1.0]
    assert len(hover) == 1 and bool(hover["identified"].iloc[0]), tab
    yp = out.bins[hover.index[0]][0].x_theta
    assert yp.contains(G, 3.0), yp
    leg = tab[tab["speed_ref"] > 1.0]
    assert len(leg) >= 1 and not leg["identified"].any(), tab
    assert leg["Y_v_iv"].isna().all() and leg["Y_phi_iv"].isna().all(), tab
    assert any("NOT IDENTIFIABLE" in w for w in out.warnings), out.warnings
    assert np.isfinite(tab["Y_v_ols_std"]).all(), tab
