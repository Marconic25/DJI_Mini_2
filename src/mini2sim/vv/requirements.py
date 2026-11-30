"""Requirements baseline loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "requirements"


@dataclass(frozen=True)
class Requirement:
    id: str
    title: str
    text: str
    method: str
    category: str
    status: str
    rationale: str = ""


def load_requirements(path: Path | str = DEFAULT_PATH) -> dict[str, Requirement]:
    """Load requirements and return a dict keyed by ID (file order preserved).

    ``path`` may be a single YAML file or a directory; for a directory,
    ``requirements.yaml`` is read first, then every other ``*.yaml`` in sorted
    order (one extra file per work package avoids merge conflicts).
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.yaml"), key=lambda f: (f.name != "requirements.yaml", f.name))
    else:
        files = [path]
    items = []
    for f in files:
        items += (yaml.safe_load(f.read_text()) or {}).get("requirements", [])
    out: dict[str, Requirement] = {}
    for item in items:
        req = Requirement(**item)
        if req.id in out:
            raise ValueError(f"duplicate requirement id {req.id}")
        out[req.id] = req
    return out
