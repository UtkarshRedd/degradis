"""Core corruption API: registry, severity protocol, deterministic seeding, geometry policy.

Image contract (applies to every corruption in the registry):
- input:  RGB uint8 numpy array of shape (H, W, 3)
- output: RGB uint8 numpy array of the SAME shape (geometry policy: corruptions
  that change canvas size must restore the original dimensions before returning)
- severity: integer in 1..N_SEVERITIES (clean = no corruption applied, never severity 0)
- randomness: only through the passed numpy Generator, or through the global
  ``random``/``np.random`` state which ``apply_corruption`` seeds deterministically
  per image before each call (required for Augraphy, which uses global state).

Severity parameters are LOCKED as of 2026-07-02 by the W2-3 calibration gate
(docs/calibration/CALIBRATION_REPORT.md: 13/13 monotone delta-CER ladders,
Holm-adjusted p<0.001); any change to them requires a taxonomy version bump.
The published calibration table (covariates: held-out-engine CER, SSIM) is the
descriptive evidence, never a tuner.
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

N_SEVERITIES = 4

FAMILIES = (
    "photometric",
    "geometric",
    "compression",
    "blur",
    "physical",
    "compound",  # dim_scan; reported separately from the 12 core types
)

#: Family of CONTROL conditions (control.py). A control is not a corruption:
#: it is outside the taxonomy (configs/taxonomy.yaml), never listed by names(),
#: core_names() or by_family(), and has no calibration. It exists so that a
#: shard cell can hold a page that went through the shard path WITHOUT a
#: corruption (build_shard -> JPEG encode -> manifest -> decode on read).
CONTROL_FAMILY = "control"


@dataclass(frozen=True)
class CorruptionSpec:
    name: str
    family: str
    description: str = ""
    # False for every v1.0 taxonomy type (severity params locked 2026-07-02 per
    # docs/calibration/CALIBRATION_REPORT.md); the True default applies only to
    # future additions whose params have not yet passed a calibration gate.
    provisional: bool = True

    def __post_init__(self) -> None:
        if self.family not in FAMILIES and self.family != CONTROL_FAMILY:
            raise ValueError(
                f"unknown family {self.family!r}; expected one of {FAMILIES} or {CONTROL_FAMILY!r}"
            )


class Corruption(ABC):
    """A single corruption type with N_SEVERITIES graded intensity levels."""

    spec: CorruptionSpec

    @abstractmethod
    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        """Return the corrupted image. Must honor the module-level image contract."""


_REGISTRY: dict[str, Corruption] = {}
_CONTROLS: dict[str, Corruption] = {}


def register(corruption: Corruption) -> Corruption:
    name = corruption.spec.name
    if corruption.spec.family == CONTROL_FAMILY:
        raise ValueError(f"{name!r} is a control: use register_control(), not register()")
    if name in _REGISTRY or name in _CONTROLS:
        raise ValueError(f"corruption {name!r} already registered")
    _REGISTRY[name] = corruption
    return corruption


def register_control(control: Corruption) -> Corruption:
    """Register a CONTROL condition (see CONTROL_FAMILY): reachable through
    get()/apply_corruption() like a corruption, so the shard builder and its
    regeneration check handle it unchanged, but never part of the taxonomy."""
    name = control.spec.name
    if control.spec.family != CONTROL_FAMILY:
        raise ValueError(f"control {name!r} must have family {CONTROL_FAMILY!r}")
    if name in _REGISTRY or name in _CONTROLS:
        raise ValueError(f"corruption {name!r} already registered")
    _CONTROLS[name] = control
    return control


def get(name: str) -> Corruption:
    """A registered corruption, or a registered control."""
    try:
        return _REGISTRY[name]
    except KeyError:
        pass
    try:
        return _CONTROLS[name]
    except KeyError:
        raise KeyError(
            f"unknown corruption {name!r}; known: {sorted(_REGISTRY)}; controls: {sorted(_CONTROLS)}"
        ) from None


def names() -> list[str]:
    """The taxonomy's registered corruption names (controls excluded)."""
    return sorted(_REGISTRY)


def control_names() -> list[str]:
    """Registered control conditions (not corruptions; see CONTROL_FAMILY)."""
    return sorted(_CONTROLS)


def by_family(family: str) -> list[Corruption]:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    return [c for c in _REGISTRY.values() if c.spec.family == family]


def core_names() -> list[str]:
    """The 12 core corruption types (excludes the compound family)."""
    return sorted(n for n, c in _REGISTRY.items() if c.spec.family != "compound")


def derive_seed(dataset: str, image_id: str, corruption: str, severity: int) -> int:
    """Deterministic 64-bit per-image seed: SHA-256(dataset|image_id|corruption|severity).

    This is the released-benchmark seeding scheme; it must never change across
    versions without a taxonomy version bump.
    """
    payload = f"{dataset}|{image_id}|{corruption}|{severity}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"expected numpy array, got {type(image)}")
    if image.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB image, got shape {image.shape}")


def apply_corruption(
    image: np.ndarray,
    name: str,
    severity: int,
    *,
    seed: int | None = None,
    dataset: str | None = None,
    image_id: str | None = None,
) -> np.ndarray:
    """Apply a registered corruption deterministically.

    Provide either an explicit ``seed`` or (``dataset``, ``image_id``) for the
    canonical derive_seed scheme. Seeds the global random/np.random state as
    well as constructing a local Generator, because Augraphy draws from global
    state. NOT thread-safe; process-parallel generation only.
    """
    validate_image(image)
    if not 1 <= severity <= N_SEVERITIES:
        raise ValueError(f"severity must be in 1..{N_SEVERITIES}, got {severity}")
    corruption = get(name)

    if seed is None:
        if dataset is None or image_id is None:
            raise ValueError("provide either seed= or both dataset= and image_id=")
        seed = derive_seed(dataset, image_id, name, severity)

    rng = np.random.default_rng(seed)
    random.seed(seed)
    # Seed the legacy global MT19937 with the FULL 64 bits (init_by_array via a
    # 2-word array): a plain int seed truncates to 32 bits, which at benchmark
    # scale (~3e5 grid cells) yields birthday-bound np.random stream collisions
    # between unrelated cells. Canonicalize first so explicit negative/oversized
    # seeds cannot crash np.random.seed.
    u64 = seed & 0xFFFFFFFFFFFFFFFF
    np.random.seed([u64 & 0xFFFFFFFF, u64 >> 32])

    out = corruption.apply(image, severity, rng)

    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    if out.shape != image.shape:
        raise AssertionError(
            f"{name} violated geometry policy: {image.shape} -> {out.shape}; "
            "corruptions must restore original dimensions"
        )
    return out


def restore_shape(image: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize back to the original (H, W) — the geometry policy for corruptions
    whose native output changes canvas size (rotation, BookBinding, etc.)."""
    h, w = target_hw
    if image.shape[:2] == (h, w):
        return image
    interp = cv2.INTER_AREA if image.shape[0] > h else cv2.INTER_LINEAR
    out = cv2.resize(image, (w, h), interpolation=interp)
    return out


def expand_canvas(image: np.ndarray, pad_fraction: float, fill: int = 255) -> np.ndarray:
    """Pad on all sides with white (the fixed canvas policy for geometric
    corruptions: transform inside an expanded canvas so content is never
    clipped, then restore_shape back to original dims)."""
    h, w = image.shape[:2]
    ph, pw = int(round(h * pad_fraction)), int(round(w * pad_fraction))
    return cv2.copyMakeBorder(image, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=(fill, fill, fill))


def pixel_checksum(image: np.ndarray) -> str:
    """SHA-256 over decoded pixels (shape/dtype header + raw bytes), so
    verification survives encoder/platform differences in the released files."""
    validate_image(image)
    header = f"{image.shape[0]}x{image.shape[1]}x{image.shape[2]}:{image.dtype}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(image).tobytes()).hexdigest()
