"""System identification from flight logs (work package 5).

Estimators: :mod:`.hover`, :mod:`.drag`, :mod:`.response`, :mod:`.battery`; end-to-end
:func:`identify` / :func:`to_vehicle_params` / :func:`save_result` in :mod:`.pipeline`.
Equations, assumptions and identifiability are documented in ``docs/sysid.md``.
"""

from ._common import Estimate
from .pipeline import (
    IdentificationConfig,
    IdentificationResult,
    identify,
    save_result,
    to_vehicle_params,
)

__all__ = [
    "Estimate",
    "IdentificationConfig",
    "IdentificationResult",
    "identify",
    "save_result",
    "to_vehicle_params",
]
