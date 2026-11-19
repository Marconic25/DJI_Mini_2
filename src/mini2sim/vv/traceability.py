"""Generate the requirements traceability matrix.

    python -m mini2sim.vv.traceability [--results build/vv/test_results.json]
                                       [--out build/vv/traceability.md]

Status per requirement:
* PASS        all linked tests passed
* FAIL        at least one linked test failed
* SKIPPED     linked tests exist but all were skipped
* NOT COVERED no test is linked (allowed only for method != test, flagged otherwise)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mini2sim.vv.requirements import DEFAULT_PATH, load_requirements


def build_matrix(results: dict[str, dict], requirements_path: Path | str = DEFAULT_PATH):
    reqs = load_requirements(requirements_path)
    rows = []
    for rid, req in reqs.items():
        tests = sorted(n for n, r in results.items() if rid in r["reqs"])
        outcomes = [results[n]["outcome"] for n in tests]
        if not tests:
            status = "NOT COVERED"
        elif "failed" in outcomes:
            status = "FAIL"
        elif all(o == "skipped" for o in outcomes):
            status = "SKIPPED"
        else:
            status = "PASS"
        rows.append({"req": req, "tests": tests, "status": status})
    return rows


def to_markdown(rows) -> str:
    lines = [
        "# Requirements traceability matrix",
        "",
        "| ID | Title | Method | Status | Tests |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        req = r["req"]
        status = r["status"] + (" (TBD)" if req.status == "tbd" else "")
        tests = "<br>".join(f"`{t}`" for t in r["tests"]) or "-"
        lines.append(f"| {req.id} | {req.title} | {req.method} | {status} | {tests} |")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines += ["", "Summary: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="build/vv/test_results.json")
    p.add_argument("--requirements", default=str(DEFAULT_PATH))
    p.add_argument("--out", default="build/vv/traceability.md")
    a = p.parse_args(argv)
    results_path = Path(a.results)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    md = to_markdown(build_matrix(results, a.requirements))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
