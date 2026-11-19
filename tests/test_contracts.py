"""Tests for the binding Wave-0 contracts (state layout, log schema, V&V tooling)."""

import numpy as np
import pandas as pd
import pytest

from mini2sim.core.state import STATE_SIZE, RigidBodyState
from mini2sim.logs.schema import (
    REQUIRED_COLUMNS,
    FlightLogError,
    empty_flight_log,
    validate_flight_log,
)
from mini2sim.vv.requirements import load_requirements
from mini2sim.vv.traceability import build_matrix


def test_state_roundtrip():
    x = np.arange(STATE_SIZE, dtype=float)
    s = RigidBodyState.from_vector(x)
    np.testing.assert_array_equal(s.to_vector(), x)
    assert s.quat.shape == (4,)


def test_default_state_is_identity_attitude():
    np.testing.assert_array_equal(RigidBodyState().quat, [1, 0, 0, 0])


def _valid_log(n=5) -> pd.DataFrame:
    df = empty_flight_log(n)
    for c in REQUIRED_COLUMNS:
        if df[c].dtype == float:
            df[c] = 0.0
    df["t"] = np.arange(n) * 0.1
    df["flight_mode"] = "N"
    return df


@pytest.mark.req("LOG-REQ-003")
def test_schema_accepts_valid_log():
    validate_flight_log(_valid_log())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.drop(columns=["vel_n"]),
        lambda d: d.assign(t=d["t"][::-1].to_numpy()),
        lambda d: d.assign(rc_pitch=2.0),
        lambda d: d.assign(flight_mode="X"),
        lambda d: d.assign(foo=1.0),
    ],
)
def test_schema_rejects_invalid_log(mutate):
    with pytest.raises(FlightLogError):
        validate_flight_log(mutate(_valid_log()))


def test_requirements_load_and_unique():
    reqs = load_requirements()
    assert "SIM-REQ-001" in reqs
    assert all(
        r.method in {"test", "analysis", "inspection", "demonstration"} for r in reqs.values()
    )


def test_traceability_statuses():
    results = {
        "a": {"reqs": ["SIM-REQ-001"], "outcome": "passed"},
        "b": {"reqs": ["SIM-REQ-002"], "outcome": "failed"},
    }
    rows = {r["req"].id: r["status"] for r in build_matrix(results)}
    assert rows["SIM-REQ-001"] == "PASS"
    assert rows["SIM-REQ-002"] == "FAIL"
    assert rows["SIM-REQ-003"] == "NOT COVERED"
