import dataclasses

import numpy as np
import pytest

from mini2sim.vehicle.autopilot import _expo
from mini2sim.vehicle.params import load_params


@pytest.mark.req("VEH-REQ-020")
@pytest.mark.parametrize("e", [0.0, 0.3, 0.5, 1.0])
def test_expo_shape(e):
    s = np.linspace(-1, 1, 201)
    y = np.array([_expo(float(x), e) for x in s])
    assert _expo(1.0, e) == pytest.approx(1.0) and _expo(-1.0, e) == pytest.approx(-1.0)
    assert _expo(0.5, e) == pytest.approx((1 - 0.75 * e) / 2)
    assert np.all(np.diff(y) >= 0)  # monotonic
    assert np.allclose(y, -y[::-1])  # odd


@pytest.mark.req("VEH-REQ-020")
def test_expo_zero_is_linear_and_shapes_yaw_rate_command():
    from mini2sim.sim.simulator import Simulator
    from mini2sim.vehicle import Mini2Vehicle

    base = load_params()
    shaped = base.replace(autopilot=dataclasses.replace(base.autopilot, stick_expo_yaw=0.5))
    rates = {}
    for name, p in (("lin", base), ("expo", shaped)):
        sim = Simulator(Mini2Vehicle(p))
        res = sim.run(4.0, lambda t: (0.0, 0.0, 0.0, 0.5), modes="N", record_rate_hz=50.0)
        yaw = np.unwrap(res.sample(np.array([2.0, 4.0]))["yaw"].to_numpy())
        rates[name] = np.degrees(yaw[1] - yaw[0]) / 2.0
    k = base.autopilot.modes["N"].max_yaw_rate_deg_s
    db = base.autopilot.stick_deadband
    s = (0.5 - db) / (1 - db)
    assert rates["lin"] == pytest.approx(k * s, rel=0.03)
    assert rates["expo"] == pytest.approx(k * _expo(s, 0.5), rel=0.03)
