"""Deterministic corruption loader for loader-tier subsets.

NO network access here: callers supply decoded images (HF streaming/caching is
the caller's concern). Checksums are SHA-256 over DECODED PIXEL ARRAYS, never
encoded files, so verification survives encoder/platform differences.
Seed scheme: base.derive_seed(dataset|image_id|corruption|severity) — the
released-benchmark scheme, never changed without a taxonomy version bump.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable

import numpy as np
from PIL import Image

import docrobust.corruptions  # noqa: F401 — import registers the full taxonomy
from docrobust.corruptions import base
from docrobust.data.paths import check_safe_name
from docrobust.data.registry import get_subset

ImageLike = np.ndarray | Image.Image


@dataclass(frozen=True)
class ManifestEntry:
    """One (page, corruption, severity) cell: everything needed to reproduce + verify it."""

    dataset: str
    image_id: str
    corruption: str
    severity: int
    seed: int
    checksum: str  # base.pixel_checksum of the corrupted (decoded) array

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ManifestEntry:
        # dataset and image_id become file-name parts: refuse anything but a safe name
        return cls(
            dataset=check_safe_name(d["dataset"], "dataset"),
            image_id=check_safe_name(d["image_id"], "image_id"),
            corruption=d["corruption"],
            severity=int(d["severity"]),
            seed=int(d["seed"]),
            checksum=d["checksum"],
        )


@dataclass(frozen=True)
class ChecksumMismatch:
    entry: ManifestEntry
    recomputed_seed: int
    recomputed_checksum: str


def as_array(image: ImageLike) -> np.ndarray:
    """Coerce PIL or ndarray input to the contract format (RGB uint8 HxWx3)."""
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"), dtype=np.uint8)
    base.validate_image(image)
    return image


def corrupt_page(
    subset_key: str,
    image_id: str,
    image: ImageLike,
    corruption: str,
    severity: int,
) -> tuple[np.ndarray, ManifestEntry]:
    """Deterministically corrupt one page; returns (corrupted array, manifest entry).

    Same (subset_key, image_id, corruption, severity, pixels) -> bit-identical
    output on every call within a platform class (same OpenCV/NumPy build and CPU
    vector paths); across classes bad_photocopy, defocus_blur, motion_blur and
    shadow_lighting may differ by <= 1 gray level on some pages (docs/DATASHEET.md
    4.4). subset_key must exist in the registry.
    """
    get_subset(subset_key)  # fail fast on typo'd subset keys
    arr = as_array(image)
    seed = base.derive_seed(subset_key, image_id, corruption, severity)
    out = base.apply_corruption(arr, corruption, severity, seed=seed)
    entry = ManifestEntry(
        dataset=subset_key,
        image_id=image_id,
        corruption=corruption,
        severity=severity,
        seed=seed,
        checksum=base.pixel_checksum(out),
    )
    return out, entry


def verify_entries(
    entries: Iterable[ManifestEntry],
    image_provider: Callable[[str, str], ImageLike],
) -> list[ChecksumMismatch]:
    """Regenerate every entry from clean images and return checksum/seed mismatches.

    ``image_provider(dataset, image_id)`` supplies the CLEAN page (caller handles
    I/O — keeps this module network-free). Empty list == everything verified.
    Provider errors propagate: a missing clean image is a hard failure, not a mismatch.
    """
    mismatches: list[ChecksumMismatch] = []
    for entry in entries:
        clean = image_provider(entry.dataset, entry.image_id)
        _, regen = corrupt_page(entry.dataset, entry.image_id, clean, entry.corruption, entry.severity)
        if regen.checksum != entry.checksum or regen.seed != entry.seed:
            mismatches.append(ChecksumMismatch(entry, regen.seed, regen.checksum))
    return mismatches
