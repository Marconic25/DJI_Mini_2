"""Report generation, log I/O and the two command-line scripts."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from mini2sim.validation.io import (
    load_flight_log,
    load_identification,
    save_identification,
    write_csv_log,
)
from mini2sim.validation.report import (
    Verdict,
    build_report,
    md_table,
    parameters_frame,
    replay_verdicts,
)

ROOT = Path(__file__).resolve().parents[2]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.req("VAL-REQ-005")
def test_verdicts_keep_val_req_001_tbd(ident_replays):
    v = {x.id: x for x in replay_verdicts(ident_replays, 20.0, None, 50.0)}
    assert v["VAL-REQ-001"].verdict == "NOT EVALUATED" and v["VAL-REQ-001"].threshold == "TBD"
    assert v["VAL-REQ-003"].verdict == "PASS"
    v2 = {x.id: x for x in replay_verdicts(ident_replays, 20.0, 1e-6, None)}
    assert v2["VAL-REQ-001"].verdict == "FAIL"
    e = replay_verdicts(
        ident_replays, 20.0, None, None, {"predicted_s": 108.0, "measured_s": 100.0}
    )
    assert e[-1].id == "VAL-REQ-002" and e[-1].verdict == "PASS"
    e = replay_verdicts(
        ident_replays, 20.0, None, None, {"predicted_s": 120.0, "measured_s": 100.0}
    )
    assert e[-1].verdict == "FAIL"


@pytest.mark.req("VAL-REQ-005")
def test_report_files_and_content(fast_study, ident_replays, tmp_path):
    from mini2sim.validation.synthetic_study import truth_table

    verdicts = replay_verdicts(ident_replays, 20.0, None, 50.0)
    path = build_report(
        tmp_path,
        "Test report",
        ident_replays,
        verdicts,
        parameters=parameters_frame(fast_study.ident["noisy"].parameters),
        truth_table=truth_table(fast_study, "noisy"),
        requirement_threshold=50.0,
        provenance={"data": "synthetic"},
    )
    text = path.read_text()
    heads = (
        "## Requirement verdicts",
        "## Identified parameters",
        "## Truth versus identified",
        "## Replay of the held-out flight",
    )
    for head in heads:
        assert head in text
    assert "VAL-REQ-001" in text and "NOT EVALUATED" in text
    for png in (
        "error_vs_horizon.png",
        "window_peaks.png",
        "trajectory_H10.png",
        "trajectory_H20.png",
    ):
        assert (tmp_path / png).stat().st_size > 5000, png
        assert png in text


def test_md_table_formats_numbers():
    import pandas as pd

    t = md_table(pd.DataFrame({"a": [1.23456, float("nan")], "b": ["x", "y"]}), index=False)
    assert t.splitlines()[0] == "| a | b |" and "1.23" in t and "| nan" not in t
    assert Verdict("X", "s", "t", "v", "PASS").note == ""


def test_identification_yaml_roundtrip_and_csv(fast_study, tmp_path):
    out = tmp_path / "identified.yaml"
    save_identification(fast_study.ident["noisy"], fast_study.base, out)
    d = yaml.safe_load(out.read_text())
    assert {"parameters", "provenance", "vehicle_params", "mapping", "wind_ned"} <= set(d)
    params, wind, table = load_identification(out)
    assert params.aero.cda[0] == pytest.approx(fast_study.params["noisy"].aero.cda[0])
    assert wind[0] == pytest.approx(fast_study.wind["noisy"])
    assert "drag.cda_x" in table
    # CSV round trip of a canonical log
    csv = tmp_path / "log.csv"
    write_csv_log(fast_study.val_logs["noisy"], csv)
    back = load_flight_log(csv, 10.0, trim=False)
    assert len(back) == len(fast_study.val_logs["noisy"])
    assert back["flight_mode"].iloc[0] in ("C", "N", "S") and back["is_flying"].dtype == bool
    with pytest.raises(ValueError, match="unsupported"):
        load_flight_log(tmp_path / "x.txt")


@pytest.mark.req("VAL-REQ-005")
def test_cli_validation_on_identified_yaml(fast_study, tmp_path, capsys):
    ident = tmp_path / "identified.yaml"
    save_identification(fast_study.ident["noisy"], fast_study.base, ident)
    log = tmp_path / "held_out.csv"
    write_csv_log(fast_study.val_logs["noisy"], log)
    val = _script("run_validation")
    code = val.main([str(ident), str(log), "--out", str(tmp_path / "rep"), "--windows", "20",
                     "--no-full", "--threshold", "50"])  # fmt: skip
    assert code == 0
    assert (tmp_path / "rep" / "report.md").exists()
    out = capsys.readouterr().out
    assert "VAL-REQ-001: PASS" in out
    assert val.main([]) == 2


def test_cli_identification_argument_errors(capsys):
    ident = _script("run_identification")
    assert ident.main([]) == 2
    assert ident.main(["some.csv"]) == 2  # no --mass
    assert "mass" in capsys.readouterr().err


@pytest.mark.slow
@pytest.mark.req("VAL-REQ-005")
def test_cli_end_to_end_on_demo_logs(tmp_path, capsys):
    """make-demo-logs -> run_identification -> run_validation, as a user would run them."""
    ident, val = _script("run_identification"), _script("run_validation")
    demo = tmp_path / "demo"
    assert ident.main(["--make-demo-logs", str(demo), "--plan", "reduced"]) == 0
    truth = yaml.safe_load((demo / "truth_params.yaml").read_text())
    yml = tmp_path / "id.yaml"
    assert ident.main([str(demo / "identification_flight.csv"), "--mass",
                       str(truth["mass_properties"]["mass"]), "--deadband", "0.03",
                       "--out", str(yml)]) == 0  # fmt: skip
    assert val.main([str(yml), str(demo / "validation_flight.csv"), "--out", str(tmp_path / "r"),
                     "--windows", "10", "20", "--threshold", "10"]) == 0  # fmt: skip
    assert "VAL-REQ-001: PASS" in capsys.readouterr().out
    assert (tmp_path / "r" / "report.md").exists()
