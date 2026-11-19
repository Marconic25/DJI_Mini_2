# Instructions for agents working on this repo

- Read `docs/PLAN.md` (what to build, work packages) and `docs/CONVENTIONS.md`
  (frames, units, state layout, log schema) before writing code. Conventions are binding.
- Do not modify the binding contracts (`src/mini2sim/core/state.py`,
  `src/mini2sim/logs/schema.py`, `src/mini2sim/vv/*`) unless your task says so;
  if you think one is wrong, say so in your final report instead.
- Only touch the directories owned by your work package, plus new test files
  and new requirements in your own file `requirements/<wp>.yaml` (e.g. `requirements/wp1.yaml`, same format); never edit another WP's file.
- Every test that verifies a requirement gets `@pytest.mark.req("ID")`.
- Before finishing: `pip install -e ".[dev]"`, `ruff check . && ruff format --check .`,
  `pytest -m "not slow"` must all pass.
- Commit with clear messages (`feat(core): ...`, `test(logs): ...`, `docs: ...`).
- Never commit real flight logs, DJI API keys or keychains.
- Code, docstrings and docs in English.
