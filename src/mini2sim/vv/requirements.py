"""Requirements baseline loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "requirements" / "requirements.yaml"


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
    """Load the requirements file and return a dict keyed by ID (file order preserved)."""
    raw = yaml.safe_load(Path(path).read_text())
    out: dict[str, Requirement] = {}
    for item in raw["requirements"]:
        req = Requirement(**item)
        if req.id in out:
            raise ValueError(f"duplicate requirement id {req.id}")
        out[req.id] = req
    return out
