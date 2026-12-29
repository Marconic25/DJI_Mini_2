"""Flight-measured performance map (PERF-REQ-007): uncertainty, flags, robustness, truth recovery.

Truth recovery on two kinds of logs:

* fast -- a quasi-steady log built from the trim model itself (attitude, speed and power follow
  the trim at the instantaneous air speed, DJI-like noise, quantisation and battery
  sample-and-hold), flown like the plan: hover on four headings, interleaved out-and-back legs;
* slow -- the full 6-DoF simulator sweep of :func:`mini2sim.perf.sweep_synth.synthetic_sweep`.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pandas as pd
import pytest

from mini2sim.perf.flight_map import (
    MapConfig,
    Quantity,
    check_log,
    combine,
    fit_power_curve,
    flight_map,
    held_sem,
    leg_table,
    map_table,
    model_curves,
    model_optimum_speeds,
    optimum_speeds,
    power_profile,
    quant_u,
    rect_u,
    repeat_checks,
    sem_neff,
    speed_coverage,
    summary,
)
from mini2sim.perf.leg_measure import window_sem
from mini2sim.perf.power_fit import interval
from mini2sim.perf.trim import TrimModel
from mini2sim.sysid._common import G
from mini2sim.vehicle.params import load_params

REQ = "PERF-REQ-007"
PLAN = (6, 12, 2, 10, 4, 14, 8, 6)


# ------------------------------------------------------------------------------ helpers
def _ar1(rng, n, rho, sigma=1.0):
    x = np.empty(n)
    x[0] = rng.standard_normal() * sigma
    q = sigma * np.sqrt(1 - rho**2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + q * rng.standard_normal()
    return x


@functools.lru_cache(maxsize=2)
def _trim_tables(altitude_m: float = 30.0):
    params = load_params()
    cfg = MapConfig(altitude_m=altitude_m)
    model = TrimModel(params, cfg.perf_config, mass=cfg.mass_kg)
    v = np.arange(0.0, 22.0, 0.05)
    res = [model.solve(x) for x in v]
    return params, v, np.array([r.tilt for r in res]), np.array([r.p_electrical for r in res])


def _plan_rows(speeds, leg_s, hover_headings, wind_of):
    """(ground speed, heading, rc_pitch, rc_yaw, wind_n, wind_e) per 0.1 s sample."""
    dt, rows, heading = 0.1, [], 0.0
    for _ in range(hover_headings):  # 15 s hover per heading, 90 deg yaw in 4 s after each
        rows += [(0.0, heading, 0.0, 0.0, *wind_of(-1))] * 150
        if hover_headings > 1:
            rows += [(0.0, heading + np.pi / 2 * (j + 1) / 40, 0.0, 0.5, *wind_of(-1))
                     for j in range(40)]  # fmt: skip
            heading = (heading + np.pi / 2) % (2 * np.pi)
    rows += [(0.0, heading, 0.0, 0.0, *wind_of(-1))] * 30
    for i, v in enumerate(speeds):
        amp = 0.03 + v / 15.4 * 0.97
        for _ in range(2):
            n = int(leg_s / dt)
            sp = v * (1 - np.exp(-np.arange(n) * dt / 1.0))
            rows += [(s, heading, amp, 0.0, *wind_of(i)) for s in sp]
            rows += [(v * np.exp(-k * dt / 0.7), heading, 0.0, 0.0, *wind_of(i)) for k in range(60)]
            rows += [
                (0.0, heading + np.pi * (k + 1) / 40, 0.0, 0.5, *wind_of(i)) for k in range(40)
            ]
            heading = (heading + np.pi) % (2 * np.pi)
            rows += [(0.0, heading, 0.0, 0.0, *wind_of(i))] * 30
    return [np.array(c) for c in zip(*rows, strict=True)]


def trim_sweep_log(
    speeds=PLAN, wind=(3.0, 0.0), seed=0, temp_c=25.0, leg_s=20.0, hover_headings=4,
    offset_deg=(0.0, 0.0), pair_wind: dict | None = None,
) -> pd.DataFrame:  # fmt: skip
    """Quasi-steady sweep log whose truth is the nominal trim model (see the module docstring).

    ``offset_deg = (roll, pitch)`` is added to the logged attitude; ``pair_wind`` maps a pair
    index (order of ``speeds``) to a different wind for that pair only.
    """
    _, vt, tilt_t, p_t = _trim_tables()
    rng = np.random.default_rng(seed)
    pw = pair_wind or {}

    def wind_of(i):
        return tuple(pw.get(i, wind))

    g_speed, psi, rc_p, rc_y, wn, we = _plan_rows(speeds, leg_s, hover_headings, wind_of)
    vg = np.stack([g_speed * np.cos(psi), g_speed * np.sin(psi)], -1)
    va = vg - np.stack([wn, we], -1)
    vam = np.hypot(va[:, 0], va[:, 1])
    tau = np.interp(vam, vt, tilt_t)
    a_h = G * np.tan(tau)[:, None] * va / np.maximum(vam, 1e-9)[:, None]
    a_f = np.cos(psi) * a_h[:, 0] + np.sin(psi) * a_h[:, 1]
    a_r = -np.sin(psi) * a_h[:, 0] + np.cos(psi) * a_h[:, 1]
    pitch = -np.arctan(a_f / G) + np.radians(offset_deg[1])
    roll = np.arctan(a_r * np.cos(pitch) / G) + np.radians(offset_deg[0])
    n = len(g_speed)
    q_att, q_v = np.radians(0.1), 0.1

    def att(x):
        return np.round((x + 0.002 * rng.standard_normal(n)) / q_att) * q_att

    def vel(x):
        return np.round((x + 0.05 * rng.standard_normal(n)) / q_v) * q_v

    hold = (np.arange(n) // 5) * 5
    p_true = np.interp(vam, vt, p_t)
    volt = (7.6 + 0.01 * rng.standard_normal(n))[hold]
    cur = (p_true / 7.6 + 0.1 * rng.standard_normal(n))[hold]
    return pd.DataFrame({
        "t": np.arange(n) * 0.1, "pos_n": np.cumsum(vg[:, 0]) * 0.1,
        "pos_e": np.cumsum(vg[:, 1]) * 0.1, "pos_d": np.full(n, -30.0), "vel_n": vel(vg[:, 0]),
        "vel_e": vel(vg[:, 1]), "vel_d": vel(np.zeros(n)), "roll": att(roll), "pitch": att(pitch),
        "yaw": np.angle(np.exp(1j * att(psi))), "rc_pitch": rc_p, "rc_roll": np.zeros(n),
        "rc_throttle": np.zeros(n), "rc_yaw": rc_y, "batt_voltage": volt, "batt_current": cur,
        "batt_soc": np.linspace(0.95, 0.7, n), "batt_temp": np.full(n, temp_c + 273.15),
        "flight_mode": np.array(["N"] * n, dtype=object), "is_flying": np.ones(n, bool),
        "p_true": p_true,
    })  # fmt: skip


FAST = MapConfig(altitude_m=30.0, n_boot=0)


@functools.lru_cache(maxsize=1)
def _fast_map():
    df = trim_sweep_log()
    return df, flight_map(df, MapConfig(altitude_m=30.0, n_boot=600))


def _flag_names(fm) -> list[str]:
    return [f.split(":")[0] for f in fm.flags]


# ------------------------------------------------------------------------------ uncertainty
@pytest.mark.req(REQ)
def test_type_b_terms_are_rectangular_and_combine_in_quadrature():
    assert rect_u(0.03) == pytest.approx(0.03 / np.sqrt(3))
    assert quant_u(0.1) == pytest.approx(0.1 / np.sqrt(12))
    q = Quantity(10.0, 0.3, 0.4, 1.2)
    assert q.u_c == pytest.approx(combine(0.3, 0.4, 1.2)) == pytest.approx(1.3)
    assert q.u95 == pytest.approx(2.6)
    assert q.u_indep == pytest.approx(0.5)
    assert q.inflate_a(2.0).u_a == pytest.approx(0.6)
    _, fm = _fast_map()
    leg = next(lg for lg in fm.legs if lg.kind == "cruise" and lg.airspeed.value > 8)
    # power: the current accuracy (+-3 % of reading) is the fully correlated term
    assert leg.power.u_corr == pytest.approx(leg.power.value * 0.03 / np.sqrt(3))
    # drag: mass (+-0.002 kg) and the attitude offset are common, the 0.1 deg resolution per leg
    mass_term = abs(leg.drag.value) * rect_u(0.002) / 0.242
    assert leg.drag.u_corr > mass_term
    assert leg.tilt_deg.u_b == pytest.approx(quant_u(0.1))
    # drag area: the density (+-1 %, rectangular) is in the common part
    assert leg.cda_total.u_corr >= abs(leg.cda_total.value) * rect_u(0.01)


@pytest.mark.req(REQ)
def test_neff_on_held_series_is_not_underestimated():
    """Battery fields held for 5 samples: the SEM must use the decimated series."""
    rng = np.random.default_rng(1)
    n_blocks, hold, rho = 120, 5, 0.8  # load wandering slowly between 2 Hz updates
    means, raw, dec = [], [], []
    for _ in range(400):
        x = np.repeat(_ar1(rng, n_blocks, rho), hold)
        means.append(x.mean())
        raw.append(sem_neff(x))
        dec.append(held_sem(x))
    true = np.std(means)
    assert np.mean(dec) / true == pytest.approx(1.0, abs=0.25)
    assert np.mean(raw) / true < 0.85  # AR(1) on the raw 10 Hz series underestimates
    x = np.repeat(rng.standard_normal(200), hold)
    assert held_sem(x) == pytest.approx(np.std(x[::hold], ddof=1) / np.sqrt(200), rel=0.3)


@pytest.mark.req(REQ)
def test_type_a_on_a_realistic_leg_covers():
    """32 battery updates per leg (16 s at 2 Hz), strongly correlated load (rho 0.8 / 0.9).

    The bias-corrected AR(1) SEM must stay median-unbiased and its 2-sigma interval must cover
    the true mean far better than the plain ``N_eff`` estimator, which clips rho at 0.9.
    """
    rng = np.random.default_rng(3)
    for rho, min_cov in ((0.8, 0.85), (0.9, 0.80)):
        m, w, plain = [], [], []
        for _ in range(1500):
            x = np.repeat(_ar1(rng, 32, rho), 5)
            m.append(x.mean())
            w.append(window_sem(x, 30, 5))
            plain.append(sem_neff(x[::5]))
        m, w, plain = np.array(m), np.array(w), np.array(plain)
        assert np.median(w) / np.std(m) == pytest.approx(1.0, abs=0.25)
        cov = np.mean(np.abs(m) < 2 * w)
        assert cov > min_cov
        assert cov > np.mean(np.abs(m) < 2 * plain) + 0.05


# ------------------------------------------------------------------------------ power curve
@pytest.mark.req(REQ)
def test_power_fit_and_pair_bootstrap():
    rng = np.random.default_rng(2)
    _, vt, _, pt = _trim_tables()
    speeds = np.array(PLAN, dtype=float)
    v = np.concatenate([[3.0], np.abs(speeds - 3.0), speeds + 3.0])  # legs in a 3 m/s wind
    units = np.concatenate([[-1], np.arange(8), np.arange(8)])
    p_true = np.interp(v, vt, pt)
    vbe_t, vbr_t = model_optimum_speeds(load_params(), MapConfig(altitude_m=30.0))
    exact = fit_power_curve(v, p_true, np.full(len(v), 0.1), units, n_boot=300)
    assert exact.v_be == pytest.approx(vbe_t, abs=0.1)
    assert exact.v_br == pytest.approx(vbr_t, abs=0.25)
    assert exact.be.form_delta >= 0 and exact.kept_fraction > 0.8
    shift = 0.3 * rng.standard_normal(9)
    noisy = p_true + shift[units + 1] + 0.1 * rng.standard_normal(len(v))
    fit = fit_power_curve(v, noisy, np.full(len(v), 0.15), units, n_boot=800)
    lo, hi = fit.be.ci95
    assert lo < vbe_t < hi
    assert fit.pmin.ci95[0] < fit.p_min < fit.pmin.ci95[1]
    assert hi - lo > exact.be.ci95[1] - exact.be.ci95[0]
    # bias-corrected percentile: a median-shifted bootstrap moves the interval with it
    s = np.random.default_rng(0).normal(1.0, 1.0, 4000)
    assert interval(s, 1.0)[0] == pytest.approx(-0.96, abs=0.1)
    assert interval(s, 0.5)[0] < interval(s, 1.0)[0]


@pytest.mark.req(REQ)
def test_optima_on_the_edge_are_not_reported():
    """V_br beyond the fastest leg: NaN, labelled, no interval, flagged (not extrapolated)."""
    (be, e_be), (br, e_br) = optimum_speeds(np.array([30.0, -2.0, 0.2, 0.0]), (0, 1, 2, 3),
                                            v_range=(1.0, 10.0))  # fmt: skip
    assert be == pytest.approx(5.0, abs=0.01) and e_be == ""
    assert np.isnan(br) and e_br == "upper"
    v = np.array([0.5, 1, 2, 3, 4, 5, 6, 7.0])
    p = 30 - 2 * v + 0.2 * v**2
    fit = fit_power_curve(v, p, np.full(8, 0.05), np.arange(8), n_boot=200)
    assert np.isnan(fit.v_br) and fit.br.edge == "upper"
    assert fit.br.to_dict()["ci95"] is None and "no interval" in fit.br.text()
    assert fit.br.edge_fraction > 0.5
    df = trim_sweep_log(speeds=(2, 4, 6))
    fm = flight_map(df, MapConfig(altitude_m=30.0, n_boot=200))
    assert "v_br_at_upper_edge" in _flag_names(fm)
    assert summary(fm)["v_br"]["value"] is None


# ------------------------------------------------------------------------------ flags, robustness
@pytest.mark.req(REQ)
def test_check_log_and_missing_current_degrades_to_tilt_and_drag():
    df = trim_sweep_log(speeds=(4, 8, 12))
    df["batt_current"] = np.nan
    chk = check_log(df).set_index("column")
    assert chk.loc["batt_current", "valid"] == 0.0 and not chk.loc["batt_current", "ok"]
    assert chk.loc["batt_voltage", "hold"] == 5
    fm = flight_map(df, FAST)
    assert not fm.has_power and fm.fit is None
    assert "no_battery_current" in _flag_names(fm)
    assert all(lg.power is None for lg in fm.legs)
    legs = leg_table(fm)
    fast = legs["airspeed"] >= FAST.cda_min_speed
    assert np.isfinite(legs["cda_total"][fast]).all() and legs["cda_total"][~fast].isna().all()
    assert np.isfinite(map_table(fm)["cda_total"]).sum() >= 3


@pytest.mark.req(REQ)
def test_sanity_flags():
    df = trim_sweep_log(speeds=(4, 8, 12), temp_c=12.0)
    fm = flight_map(df, FAST)
    assert "cold_pack" in _flag_names(fm)
    assert "cold_pack" in map_table(fm)["flags"].iloc[1]
    fm2 = flight_map(df, dataclasses.replace(FAST, cda_variation_limit=0.0))
    assert "cda_parasitic_varies" in _flag_names(fm2)
    # power rising monotonically with air speed: lowest at the slowest point, no V_be
    df3 = df.copy()
    df3["batt_current"] = 2.0 + 0.3 * np.hypot(df["vel_n"] - 3.0, df["vel_e"]) ** 2 / 7.6
    fm3 = flight_map(df3, FAST)
    assert "v_be_at_edge" in _flag_names(fm3) and "no_power_minimum" not in _flag_names(fm3)
    assert "wind_residual" not in _flag_names(fm)
    # power out of the plausible range
    df4 = df.copy()
    df4["batt_current"] *= 10.0
    assert "power_implausible" in _flag_names(flight_map(df4, FAST))


@pytest.mark.req(REQ)
def test_wind_residual_flags_a_pair_with_its_own_wind_and_nothing_on_perfect_data():
    df = trim_sweep_log(speeds=(4, 8, 12, 6), pair_wind={1: (4.5, 0.0)})
    fm = flight_map(df, FAST)
    hits = [p for p in fm.pairs if p["kind"] == "cruise" and "wind_residual" in
            map_table(fm).set_index("pair").loc[p["pair"], "flags"]]  # fmt: skip
    assert [round(p["v_ground"]) for p in hits] == [8]
    for wind in ((6.0, 0.0), (0.0, 0.0)):  # no false positives in a strong, constant wind
        assert "wind_residual" not in _flag_names(flight_map(trim_sweep_log(wind=wind), FAST))


@pytest.mark.req(REQ)
def test_attitude_offset_is_estimated_from_the_four_heading_hover():
    """+-0.5 deg roll/pitch offset: recovered from the hovers, the map is unchanged."""
    base = flight_map(trim_sweep_log(), FAST)
    off = flight_map(trim_sweep_log(offset_deg=(0.5, -0.5)), FAST)
    o = off.offset
    assert o.calibrated and o.n_hovers == 4
    assert np.degrees(o.roll) == pytest.approx(0.5, abs=max(0.05, 3 * np.degrees(o.u_roll)))
    assert np.degrees(o.pitch) == pytest.approx(-0.5, abs=max(0.05, 3 * np.degrees(o.u_pitch)))
    b, c = map_table(base), map_table(off)
    assert np.allclose(b["cda_parasitic"], c["cda_parasitic"], rtol=0.03, equal_nan=True)
    assert off.drag.cda_x.value == pytest.approx(base.drag.cda_x.value, rel=0.02)
    # one hover heading only: zero offset with the prior, flagged
    one = flight_map(trim_sweep_log(hover_headings=1), FAST)
    assert not one.offset.calibrated
    assert one.offset.u_pitch == pytest.approx(np.radians(FAST.offset_prior_deg))
    assert "attitude_offset_uncalibrated" in _flag_names(one)
    # uncalibrated offset: the drag areas at low speed carry the large common term
    low = [lg for lg in one.legs if lg.kind == "cruise" and 2.5 < lg.airspeed.value < 6]
    hi = [lg for lg in one.legs if lg.kind == "cruise" and lg.airspeed.value > 12]
    rel = [lg.cda_total.u_corr / lg.cda_total.value for lg in (low[0], hi[0])]
    assert rel[0] > 2 * rel[1]


@pytest.mark.req(REQ)
def test_log_cleaning_negative_current_celsius_nan_rows():
    df = trim_sweep_log(speeds=(4, 8, 12))
    ref = flight_map(df, FAST)
    bad = df.copy()
    bad["batt_current"] = -bad["batt_current"]
    bad["batt_temp"] = bad["batt_temp"] - 273.15
    rows = np.random.default_rng(0).choice(len(df), 60, replace=False)
    bad.loc[rows, ["vel_n", "roll", "yaw"]] = np.nan  # isolated dropouts
    bad.loc[1500:1504, ["pitch", "vel_e"]] = np.nan  # a 0.5 s gap
    fm = flight_map(bad, FAST)
    names = _flag_names(fm)
    assert "current_sign_flipped" in names and "temp_celsius_assumed" in names
    assert fm.prep_info["kin_filled"] > 0
    assert len(fm.legs) == len(ref.legs)
    a, b = map_table(ref), map_table(fm)
    assert np.allclose(a["power"], b["power"], rtol=1e-3)
    assert np.allclose(a["tilt_deg"], b["tilt_deg"], atol=0.05)
    assert all(abs(lg.temp_c - 25.0) < 0.01 for lg in fm.legs)
    # a 3 s dropout inside a leg is not interpolated: the segmenter splits the leg there, the
    # partner is left without a pair and that is reported
    gap = df.copy()
    i0 = int((ref.selection[0]["t_start"] + 8.0) / 0.1)
    gap.loc[i0 : i0 + 30, ["vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw"]] = np.nan
    g = flight_map(gap, FAST)
    assert len(g.legs) == len(ref.legs) - 1 and "unpaired_legs" in _flag_names(g)


@pytest.mark.req(REQ)
def test_power_sem_floor_crosswind_and_unpaired_leg():
    df = trim_sweep_log(speeds=(4, 8, 12))
    flat = df.copy()
    flat["batt_current"], flat["batt_voltage"] = 4.4, 7.6  # constant: SEM 0 -> floor
    fm = flight_map(flat, FAST)
    assert "power_sem_floor" in _flag_names(fm)
    assert all(lg.power.u_a == pytest.approx(0.02 * lg.power.value) for lg in fm.legs)
    cross = flight_map(trim_sweep_log(speeds=(4, 8, 12), wind=(0.0, 3.0)), FAST)
    assert "crosswind" in _flag_names(cross)
    # cut the log in the middle of the last leg's reverse: one unpaired leg
    t_cut = flight_map(df, FAST).selection[-1]["t_start"] - 5.0
    fm2 = flight_map(df[df["t"] < t_cut].reset_index(drop=True), FAST)
    assert "unpaired_legs" in _flag_names(fm2)
    assert "unpaired" in ";".join(map_table(fm2)["flags"])


@pytest.mark.req(REQ)
def test_speed_coverage_and_repeat_drift():
    df = trim_sweep_log()
    fm = flight_map(df, FAST)
    cov = speed_coverage(fm, PLAN).set_index("speed")
    assert cov["ok"].all() and cov.loc[6.0, "pairs"] == 2 and cov.loc[2.0, "legs"] == 2
    assert speed_coverage(fm, (16.0,))["ok"].tolist() == [False]
    (rep,) = repeat_checks(fm.pairs)
    assert rep["speed"] == pytest.approx(6.0, abs=0.2) and rep["ok"]
    drift = df.copy()  # +1.5 W on the last pair: battery or wind drift
    t_last = max(p["t_start"] for p in fm.pairs if p["kind"] == "cruise")
    last = drift["t"] >= t_last - 1.0
    drift.loc[last, "batt_current"] += 1.5 / 7.6
    fm2 = flight_map(drift, FAST)
    assert "repeat_drift" in _flag_names(fm2)


@pytest.mark.req(REQ)
def test_end_of_leg_pitch_doublet_is_cut_from_the_window():
    """Plan: +-0.10 pitch doublet (2 s + 2 s) at the end of outbound legs, cruise stick held.

    The pitch stick never returns to centre, so the segmenter keeps the doublet inside the
    cruise; the window must end before it.  (With a speed response above ~0.5 m/s the
    segmenter's own steadiness test drops the whole leg instead.)
    """
    df = trim_sweep_log(speeds=(4, 8, 12))
    ref = flight_map(df, FAST)
    dbl = df.copy()
    rec = ref.selection[0]
    t1 = rec["t_start"] + 20.0  # end of the first leg's hold
    u, t = dbl["rc_pitch"].to_numpy(), dbl["t"].to_numpy()
    k1, k2 = (t >= t1 - 4.0) & (t < t1 - 2.0), (t >= t1 - 2.0) & (t < t1)
    u = u + 0.10 * k1 - 0.10 * k2
    dbl["rc_pitch"] = u
    sp = 0.2 * (k1 * (t - (t1 - 4.0)) - k2 * (t - (t1 - 2.0)))  # speed response to the doublet
    dbl["vel_n"] = dbl["vel_n"] + sp * np.cos(0.0)
    fm = flight_map(dbl, FAST)
    r0 = fm.selection[0]
    assert r0["kept"] and r0["cut_end_s"] == pytest.approx(4.5, abs=0.15)
    a, b = map_table(ref), map_table(fm)
    assert np.allclose(a["tilt_deg"], b["tilt_deg"], atol=0.05)


# ------------------------------------------------------------------------------ truth recovery
@pytest.mark.req(REQ)
def test_fast_truth_recovery_on_trim_model_log():
    """Every quantity of the map within its U95 of the trim-model truth (exact truth)."""
    df, fm = _fast_map()
    params, *_ = _trim_tables()
    cfg = fm.config
    assert fm.flags == []
    assert len([p for p in fm.pairs if p["kind"] == "cruise" and p["n_legs"] == 2]) == 8
    legs = leg_table(fm)
    truth = model_curves(params, cfg, legs["airspeed"].to_numpy())
    cr = (legs["kind"] == "cruise") & (legs["airspeed"] >= cfg.cda_min_speed)
    for col in ("power", "tilt_deg", "cda_total"):
        err = (legs[col] - truth[col]).abs()
        assert (err[cr] <= legs[f"{col}_U95"][cr]).all(), col
    w = fm.drag.wind[0]
    assert w[0].value == pytest.approx(3.0, abs=0.05) and w[1].value == pytest.approx(0, abs=0.05)
    vbe, vbr = model_optimum_speeds(params, cfg)
    lo, hi = fm.fit.be.ci95
    assert lo <= vbe <= hi
    assert fm.fit.v_br == pytest.approx(vbr, abs=0.3)
    s = summary(fm)
    assert s["n_pairs"] == 8 and s["v_be"]["value"] == pytest.approx(fm.fit.v_be)
    assert s["p_min"]["U95"] > s["p_min"]["U95_fit"] > 0
    assert s["drag_fit"]["wind_towards_ne"]["north"][0] == pytest.approx(3.0, abs=0.05)
    assert s["attitude_offset_deg"]["calibrated"]
    prof, energy = power_profile(df, fm.segments)
    assert energy["total"] == pytest.approx(sum(v for k, v in energy.items() if k != "total"))


@functools.lru_cache(maxsize=1)
def _sim_sweep():
    from mini2sim.perf.sweep_synth import synthetic_sweep

    df, truth, sc = synthetic_sweep(offset_deg=(0.5, -0.5))
    return df, truth, MapConfig(altitude_m=float(sc["initial"]["height"]), n_boot=1000)


@pytest.mark.slow
@pytest.mark.req(REQ)
def test_truth_recovery_on_simulated_speed_sweep():
    """Full 6-DoF simulator flown like the plan, 3 m/s wind, +-0.5 deg attitude offset (~40 s).

    The offset is recovered from the hover; every leg's power, tilt and drag area is within its
    U95 of the trim model of the truth vehicle at the leg's air speed; V_be within its interval.
    Known sideslip: the heading drifts over the flight, so one leg sees a crosswind (flagged).
    """
    df, truth, cfg = _sim_sweep()
    fm = flight_map(df, cfg)
    assert set(_flag_names(fm)) <= {"crosswind"}
    assert np.degrees(fm.offset.roll) == pytest.approx(0.5, abs=0.1)
    assert np.degrees(fm.offset.pitch) == pytest.approx(-0.5, abs=0.1)
    legs = leg_table(fm)
    model = model_curves(truth, cfg, legs["airspeed"].to_numpy())
    use = (legs["kind"] == "cruise") & (legs["airspeed"] >= cfg.cda_min_speed)
    for col in ("power", "tilt_deg", "cda_total"):
        err = (legs[col] - model[col]).abs()
        assert (err[use] <= legs[f"{col}_U95"][use]).all(), col
    vbe, vbr = model_optimum_speeds(truth, cfg)
    lo, hi = fm.fit.be.ci95
    assert lo <= vbe <= hi
    assert fm.fit.v_br == pytest.approx(vbr, abs=0.3)
    assert fm.drag.cda_x.value == pytest.approx(truth.aero.cda[0], rel=0.05)


def test_window_sem_of_a_short_correlated_series_never_exceeds_its_deviation():
    """A trend over 12 samples leaves about one independent sample: SEM <= sd, not above it."""
    x = np.linspace(0.0, 1.0, 12) + 0.001 * np.random.default_rng(0).standard_normal(12)
    assert window_sem(x, 30, 1) <= np.std(x, ddof=1) + 1e-12


def test_window_sem_of_a_long_white_series_is_the_usual_one():
    """Independent samples: SEM = sd / sqrt(n)."""
    x = np.random.default_rng(1).standard_normal(20000)
    assert window_sem(x, 30, 1) == pytest.approx(np.std(x, ddof=1) / np.sqrt(len(x)), rel=0.15)
