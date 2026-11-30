import numpy as np
import pandas as pd
import pytest

from mini2sim.sysid.stick_curve import expo, fit_stick_curve, steady_samples


def _synthetic_log(channel, gains, e, noise, seed=0, dt=0.1):
    """Piecewise-constant stick levels per mode with the steady response K f(s) (+ noise)."""
    rng = np.random.default_rng(seed)
    levels = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0, -0.3, -0.6, -1.0]
    rows, t, yaw = [], 0.0, 0.0
    for mode, k in gains.items():
        for s in levels:
            for _ in range(int(6.0 / dt)):
                r = {c: 0.0 for c in ("rc_pitch", "rc_roll", "rc_throttle", "rc_yaw")}
                r.update(t=t, flight_mode=mode, is_flying=True, vel_n=0.0, vel_e=0.0, vel_d=0.0)
                y = k * expo(s, e)
                if channel == "yaw":
                    r["rc_yaw"] = s
                    yaw += np.radians(y + rng.normal(0, noise)) * dt
                elif channel == "h":
                    r["rc_pitch"] = s
                    r["vel_n"] = y + rng.normal(0, noise)  # heading north
                else:
                    r["rc_throttle"] = s
                    r["vel_d"] = -y + rng.normal(0, noise)
                r["yaw"] = yaw
                rows.append(r)
                t += dt
    return pd.DataFrame(rows)


@pytest.mark.req("ID-REQ-010")
@pytest.mark.parametrize(("channel", "noise", "gains"), [
    ("yaw", 0.5, {"C": 24.0, "N": 48.0, "S": 104.0}),
    ("h", 0.1, {"C": 6.0, "N": 7.5, "S": 15.0}),
])  # fmt: skip
def test_stick_curve_recovers_truth(channel, noise, gains):
    e_true = 0.5 if channel == "yaw" else 0.2
    log = _synthetic_log(channel, gains, e_true, noise)
    fit = fit_stick_curve([log], channel, deadband=0.0)
    assert abs(fit.expo - e_true) < 0.02
    for m, k in gains.items():
        assert fit.gain[m] == pytest.approx(k, rel=0.02)
    assert not fit.warnings


@pytest.mark.req("ID-REQ-010")
def test_throttle_groups_climb_and_descent_separately():
    log = _synthetic_log("v", {"N": 3.0}, 0.3, 0.05)
    fit = fit_stick_curve([log], "v", deadband=0.0)
    assert set(fit.gain) == {"N+", "N-"}
    assert abs(fit.expo - 0.3) < 0.02


@pytest.mark.req("ID-REQ-010")
def test_full_stick_only_warns_and_fixes_expo():
    log = _synthetic_log("yaw", {"N": 48.0}, 0.5, 0.5)
    log = log[np.abs(log["rc_yaw"]) > 0.95].reset_index(drop=True)
    log["t"] = np.arange(len(log)) * 0.1
    fit = fit_stick_curve([log], "yaw", deadband=0.0)
    assert fit.expo == 0.0
    assert any("not identifiable" in w for w in fit.warnings)


def test_steady_samples_skip_transients():
    log = _synthetic_log("yaw", {"N": 48.0}, 0.5, 0.0)
    d = steady_samples(log, "yaw", deadband=0.0)
    # 6 s per level, 1.5 s hold: at most 75 % of the samples of a level are steady
    assert len(d) < 0.8 * len(log)
