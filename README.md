# DJI Mini 2 — identified & validated 6-DoF simulator

A 6-DoF flight simulator of the DJI Mini 2 whose parameters are **identified
from real flight logs** and whose credibility is established through
**requirements-driven verification & validation** (NASA NESC check-cases,
synthetic-truth recovery, replay against held-out flights, Monte Carlo
performance envelopes).

Work in progress — see [`docs/PLAN.md`](docs/PLAN.md) and
[`docs/CONVENTIONS.md`](docs/CONVENTIONS.md).

```bash
pip install -e ".[dev]"
pytest
python -m mini2sim.vv.traceability   # requirements traceability matrix
```
