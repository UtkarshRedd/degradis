"""Augraphy-backed scan/physical corruption family: ink_bleed, shadow_lighting,
bad_photocopy.

Augraphy contract notes (apply to all three):
- Augraphy expects BGR uint8 (cv2 convention); we convert RGB->BGR before the
  augmentation and back after.
- Augraphy draws from the GLOBAL random/np.random state. Determinism relies on
  base.apply_corruption seeding both per call; calling .apply() directly is
  only deterministic if the caller seeds global state first.
- Augraphy output may drift in dtype/channels/dims; _run_augraphy restores the
  image contract (RGB uint8 HxWx3, input dims) before returning.
- bad_photocopy noise_type is PINNED (never -1/random): noise_type=4 (Worley)
  crashes 100% deterministically under numba 0.65.1 + numpy 2.4.6 and must be
  unreachable.
- bad_photocopy noise_side is PINNED per page (checksum-derived single side,
  severity-invariant): "random" would be re-drawn per severity (derive_seed
  hashes severity) and the side — especially "none"/"all" coverage jumps —
  dominates the effect size, breaking per-image severity monotonicity.
- shadow_lighting light_position/direction are PINNED per page (checksum-
  derived, severity-invariant, mirroring the bad_photocopy side pin): None
  would be re-drawn from the seeded global stream per (page, severity),
  entangling gradient placement with the severity axis.

Severity tables below are LOCKED 2026-07-02 per
docs/calibration/CALIBRATION_REPORT.md; changes require a taxonomy version bump.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from augraphy import BadPhotoCopy, InkBleed, LightingGradient

from docrobust.corruptions.base import (
    Corruption,
    CorruptionSpec,
    pixel_checksum,
    register,
    restore_shape,
)

# Pinned noise pattern for bad_photocopy across ALL severities. Must stay in
# {1, 2, 3, 5}; 4 (Worley) is deterministically broken under numba 0.65.1.
BAD_PHOTOCOPY_NOISE_TYPE = 3  # perlin: blotchy toner-starvation look

# Fixed pool of single-side noise placements for bad_photocopy. "none"/"all"
# are excluded: augraphy skips the sparsity confinement for them, so the noise
# coverage jumps ~5-10x vs a single side — a coverage axis that must not be
# entangled with the per-image side draw. "random" is forbidden: augraphy
# would re-draw the side from the seeded global stream per (image, severity),
# breaking per-image severity monotonicity (side dominates effect size).
BAD_PHOTOCOPY_SIDES: tuple[str, ...] = (
    "left", "top", "right", "bottom",
    "top_left", "top_right", "bottom_left", "bottom_right",
)

# Severity-scaled BadPhotoCopy noise params (noise_value lower = darker). LOCKED 2026-07-02.
BAD_PHOTOCOPY_PARAMS: dict[int, dict[str, Any]] = {
    1: dict(noise_value=(96, 144), noise_sparsity=(0.2, 0.35), noise_concentration=(0.1, 0.2),
            noise_iteration=(1, 1), noise_size=(1, 2)),
    2: dict(noise_value=(64, 112), noise_sparsity=(0.3, 0.5), noise_concentration=(0.2, 0.35),
            noise_iteration=(1, 2), noise_size=(1, 2)),
    3: dict(noise_value=(32, 96), noise_sparsity=(0.4, 0.6), noise_concentration=(0.3, 0.5),
            noise_iteration=(1, 2), noise_size=(1, 3)),
    4: dict(noise_value=(16, 64), noise_sparsity=(0.5, 0.8), noise_concentration=(0.5, 0.7),
            noise_iteration=(2, 3), noise_size=(2, 4)),
}

# Severity-scaled InkBleed params (augraphy's own `severity` = edge-noise
# concentration in 0..1, distinct from the benchmark severity level). LOCKED 2026-07-02.
# Re-spaced after the W2-3 visual QA gate (docs/calibration/VISUAL_QA.md): the
# original s1 (intensity 0.2-0.3, kernel 3x3) was invisible on all three QA
# pages (a null condition), so the ladder now starts at roughly the old s2 and
# interpolates evenly up to the unchanged s4.
INK_BLEED_PARAMS: dict[int, dict[str, Any]] = {
    1: dict(intensity_range=(0.3, 0.45), kernel_size=(5, 5), severity=(0.25, 0.35)),
    2: dict(intensity_range=(0.5, 0.6), kernel_size=(5, 5), severity=(0.35, 0.45)),
    3: dict(intensity_range=(0.65, 0.75), kernel_size=(7, 7), severity=(0.45, 0.6)),
    4: dict(intensity_range=(0.8, 0.95), kernel_size=(9, 9), severity=(0.6, 0.8)),
}

# Severity-scaled LightingGradient params (lower transparency = stronger blend
# with the light mask; lower min_brightness = darker shadow side). LOCKED 2026-07-02.
SHADOW_LIGHTING_PARAMS: dict[int, dict[str, Any]] = {
    1: dict(max_brightness=255, min_brightness=96, transparency=0.80),
    2: dict(max_brightness=255, min_brightness=64, transparency=0.70),
    3: dict(max_brightness=255, min_brightness=32, transparency=0.60),
    4: dict(max_brightness=255, min_brightness=0, transparency=0.45),
}


def bad_photocopy_noise_side(image: np.ndarray) -> str:
    """Severity-invariant per-page noise side, derived from the pixel checksum
    (deterministic, identical at every severity for the same page). A
    per-(image, severity) draw would re-randomize the side across the severity
    ladder and swamp the graded-intensity contract."""
    return BAD_PHOTOCOPY_SIDES[int(pixel_checksum(image)[:8], 16) % len(BAD_PHOTOCOPY_SIDES)]


def shadow_lighting_placement(image: np.ndarray) -> tuple[tuple[int, int], int]:
    """Severity-invariant per-page light placement ((x, y) position, direction
    in degrees), derived from the pixel checksum — deterministic, identical at
    every severity for the same page, mirroring bad_photocopy_noise_side.

    Leaving light_position/direction as None would make augraphy re-draw them
    from the seeded global stream per (page, severity) (derive_seed hashes
    severity), entangling gradient placement with the severity axis — the same
    structural confound as the pre-pin bad_photocopy noise side. Ranges mirror
    augraphy's own inclusive draws: randint(0, w), randint(0, h), randint(0, 360)."""
    digest = pixel_checksum(image)
    h, w = image.shape[:2]
    light_position = (int(digest[:8], 16) % (w + 1), int(digest[8:16], 16) % (h + 1))
    direction = int(digest[16:24], 16) % 361
    return light_position, direction


def build_bad_photocopy(severity: int, noise_side: str) -> BadPhotoCopy:
    """Configured BadPhotoCopy for a severity level; noise_type pinned, p=1.
    wave_pattern/edge_effect disabled (kept out of the severity axis).
    noise_side must come from BAD_PHOTOCOPY_SIDES (never "random"/"none"/"all")."""
    if noise_side not in BAD_PHOTOCOPY_SIDES:
        raise ValueError(f"noise_side must be one of {BAD_PHOTOCOPY_SIDES}, got {noise_side!r}")
    return BadPhotoCopy(
        noise_type=BAD_PHOTOCOPY_NOISE_TYPE,
        noise_side=noise_side,
        blur_noise=1,
        blur_noise_kernel=(5, 5),
        wave_pattern=0,
        edge_effect=0,
        p=1,
        **BAD_PHOTOCOPY_PARAMS[severity],
    )


def build_ink_bleed(severity: int) -> InkBleed:
    """Configured InkBleed for a severity level; p=1."""
    return InkBleed(p=1, **INK_BLEED_PARAMS[severity])


def build_shadow_lighting(
    severity: int, light_position: tuple[int, int], direction: int
) -> LightingGradient:
    """Configured LightingGradient for a severity level; p=1. light_position/
    direction must be pinned by the caller (checksum-derived per page via
    shadow_lighting_placement, severity-invariant); None is forbidden because
    augraphy would re-draw them from the seeded global stream per
    (page, severity). Only min_brightness/transparency stay on the severity axis."""
    if light_position is None or direction is None:
        raise ValueError("light_position/direction must be pinned (use shadow_lighting_placement)")
    return LightingGradient(
        light_position=light_position,
        direction=direction,
        mode="gaussian",
        p=1,
        **SHADOW_LIGHTING_PARAMS[severity],
    )


def _run_augraphy(aug: Any, image: np.ndarray) -> np.ndarray:
    """Run an augraphy augmentation on an RGB uint8 image and restore the
    image contract: RGB->BGR in, then force uint8 / 3 channels / input dims
    (BookBinding-style canvas growth must never leak), then BGR->RGB out."""
    h, w = image.shape[:2]
    bgr = np.ascontiguousarray(image[:, :, ::-1])
    out = aug(bgr)
    if out is None:  # p<1 skip path; unreachable with p=1, kept as a guard
        out = bgr
    out = np.asarray(out)
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.shape[2] == 4:
        out = np.ascontiguousarray(out[:, :, :3])
    out = restore_shape(out, (h, w))
    return np.ascontiguousarray(out[:, :, ::-1])


class InkBleedCorruption(Corruption):
    """Fuzzy ink edges (augraphy InkBleed); intensity/kernel/concentration
    scaled by severity. Deterministic only via apply_corruption's global-state
    seeding (augraphy uses global random)."""

    spec = CorruptionSpec(
        name="ink_bleed",
        family="physical",
        description="augraphy InkBleed edge fuzzing",
        provisional=False,  # locked 2026-07-02
    )

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        return _run_augraphy(build_ink_bleed(severity), image)


#: Oversized-page fallback (w14 incident 2026-07-10): augraphy's
#: LightingGradient builds an internal warp canvas that breaches OpenCV's
#: cv::remap SHRT_MAX (32767) limit for very large pages (docvqa
#: fmvj0223_pg22, 7035x9660; three infovqa infographics up to 2921x24978 -
#: 4 of 6,729 corpus pages). The fallback renders the gradient MASK on a
#: proportionally downscaled white canvas (deterministic: same seeded stream,
#: placement scaled by the same factor) and applies it multiplicatively at
#: full resolution - source detail is preserved, only the (smooth, low-
#: frequency) lighting field is computed small. Gated by try/except so every
#: page the normal path can render keeps its EXACT locked-taxonomy pixels.
#: augraphy's internal canvas is ~3x the mask's MAX dimension (padding +
#: rotation head-room); 8000 keeps it comfortably under SHRT_MAX.
_SHADOW_FALLBACK_MAX_DIM = 8000


def _shadow_lighting_fallback(
    image: np.ndarray, severity: int, light_position: tuple[int, int], direction: int
) -> np.ndarray:
    h, w = image.shape[:2]
    scale = _SHADOW_FALLBACK_MAX_DIM / float(max(w, h))
    sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    small_pos = (
        min(int(round(light_position[0] * scale)), sw),
        min(int(round(light_position[1] * scale)), sh),
    )
    white = np.full((sh, sw, 3), 255, dtype=np.uint8)
    shaded = _run_augraphy(
        build_shadow_lighting(severity, small_pos, direction), white
    )
    mask_small = shaded.astype(np.float32) / 255.0
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


class ShadowLightingCorruption(Corruption):
    """Uneven page illumination gradient (augraphy LightingGradient);
    min_brightness/transparency scaled by severity, light position/direction
    fixed per page (checksum-derived, severity-invariant). Deterministic only
    via apply_corruption's global-state seeding. Pages too large for
    augraphy's internal warp canvas (OpenCV SHRT_MAX limit) take the
    documented mask-downscale fallback - see _shadow_lighting_fallback."""

    spec = CorruptionSpec(
        name="shadow_lighting",
        family="physical",
        description="augraphy LightingGradient page-illumination gradient (per-page pinned placement)",
        provisional=False,  # locked 2026-07-02
    )

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        light_position, direction = shadow_lighting_placement(image)
        try:
            return _run_augraphy(build_shadow_lighting(severity, light_position, direction), image)
        except cv2.error:
            # OpenCV cv::remap SHRT_MAX breach on oversized pages (w14
            # incident): defined deterministic fallback rendering.
            return _shadow_lighting_fallback(image, severity, light_position, direction)


class BadPhotocopyCorruption(Corruption):
    """Dirty-copier noise (augraphy BadPhotoCopy); noise value/sparsity/
    concentration scaled by severity, noise_type pinned to a non-crashing
    pattern, noise side fixed per page (checksum-derived, severity-invariant).
    First call pays a ~30-60s numba JIT compile (normal). Deterministic only
    via apply_corruption's global-state seeding."""

    spec = CorruptionSpec(
        name="bad_photocopy",
        family="physical",
        description="augraphy BadPhotoCopy toner noise (noise_type pinned, per-page side)",
        provisional=False,  # locked 2026-07-02
    )

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        return _run_augraphy(build_bad_photocopy(severity, bad_photocopy_noise_side(image)), image)


register(InkBleedCorruption())
register(ShadowLightingCorruption())
register(BadPhotocopyCorruption())
