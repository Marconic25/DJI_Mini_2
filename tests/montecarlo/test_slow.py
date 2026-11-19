"""Heavier Monte Carlo checks (slow): converged intervals at n = 1000 and the report script."""

import subprocess
import sys
from pathlib import Path

import pytest

from mini2sim.montecarlo import ASSUMED, dispersions_from_dict, run_monte_carlo
from mini2sim.perf import PerfAnalysis
from mini2sim.vehicle import Mini2Vehicle

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
@pytest.mark.req("PERF-REQ-001", "PERF-REQ-003")
def test_reported_speeds_are_converged_at_n_1000():
    p = Mini2Vehicle().params
    disp = dispersions_from_dict({k: "assumed" for k in ASSUMED}, p)
    r = run_monte_carlo(p, disp, PerfAnalysis(), 1000, seed=0, workers=2)
    for k in ("v_best_endurance", "v_best_range"):
        c = r.check_convergence(k)
        assert c["converged"], (k, c)
    s = r.summary(n_boot=500)
    assert s.loc["v_best_endurance", "p2.5"] < 6.45 < s.loc["v_best_endurance", "p97.5"]


@pytest.mark.slow
@pytest.mark.req("PERF-REQ-001")
def test_run_performance_script_writes_figures_and_summary(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_performance.py"), "--n", "60", "--td-n", "2",
         "--out", str(tmp_path)],
        check=True, env=env, cwd=ROOT, capture_output=True,
    )  # fmt: skip
    for f in ("power_curve.png", "endurance_range.png", "wind_penetration.png",
              "mc_histograms.png", "convergence.png", "performance_summary.md"):  # fmt: skip
        assert (tmp_path / f).stat().st_size > 1000
    assert "Best-endurance speed" in (tmp_path / "performance_summary.md").read_text()
