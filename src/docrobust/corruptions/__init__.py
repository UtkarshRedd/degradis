"""Corruption registry. Importing this package registers the full taxonomy
(and the control conditions of control.py, which are not part of it)."""

from docrobust.corruptions.base import (
    CONTROL_FAMILY,
    FAMILIES,
    N_SEVERITIES,
    Corruption,
    CorruptionSpec,
    apply_corruption,
    by_family,
    control_names,
    core_names,
    derive_seed,
    get,
    names,
    pixel_checksum,
)

# Importing the family modules registers their corruptions.
from docrobust.corruptions import (  # noqa: E402, F401
    blur,
    compression,
    control,
    geometric,
    photometric,
    physical,
)

__all__ = [
    "CONTROL_FAMILY",
    "FAMILIES",
    "N_SEVERITIES",
    "Corruption",
    "CorruptionSpec",
    "apply_corruption",
    "by_family",
    "control_names",
    "core_names",
    "derive_seed",
    "get",
    "names",
    "pixel_checksum",
]
