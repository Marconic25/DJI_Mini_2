"""Pytest plugin linking tests to requirements.

Usage in tests::

    @pytest.mark.req("SIM-REQ-001")
    def test_quaternion_norm(): ...

Unknown requirement IDs fail at collection time. At the end of the session the
results are written to ``build/vv/test_results.json`` for
:mod:`mini2sim.vv.traceability`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mini2sim.vv.requirements import load_requirements

RESULTS_PATH = Path("build/vv/test_results.json")

_results: dict[str, dict] = {}


def pytest_collection_modifyitems(session, config, items):
    known = set(load_requirements())
    for item in items:
        for mark in item.iter_markers(name="req"):
            for rid in mark.args:
                if rid not in known:
                    raise pytest.UsageError(
                        f"{item.nodeid}: unknown requirement id {rid!r} "
                        "(add it to requirements/requirements.yaml)"
                    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    reqs = [rid for m in item.iter_markers(name="req") for rid in m.args]
    if not reqs:
        return
    entry = _results.setdefault(item.nodeid, {"reqs": reqs, "outcome": "passed"})
    if report.when == "call" or report.failed or report.skipped:
        if report.failed:
            entry["outcome"] = "failed"
        elif report.skipped and entry["outcome"] != "failed":
            entry["outcome"] = "skipped"


def pytest_sessionfinish(session, exitstatus):
    if not _results:
        return
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(_results, indent=2, sort_keys=True))
