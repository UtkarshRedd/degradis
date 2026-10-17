"""Blur family: defocus_blur, motion_blur.

Severity mappings are LOCKED 2026-07-02 per docs/calibration/CALIBRATION_REPORT.md;
changes require a taxonomy version bump. Both honor
the base.py image contract (filter2D preserves canvas size). defocus_blur is
deterministic; motion_blur draws its direction from the passed rng only
(the vendored original's global-np.random path is not used).
"""

from __future__ import annotations

import numpy as np

from docrobust.corruptions import base
from docrobust.corruptions import vendored_ic as ic

# Our severities 1..4 -> original ImageNet-C levels 1..5 (LOCKED 2026-07-02).
# defocus_blur: original (disk radius, alias_blur) [(3,.1),(4,.5),(6,.5),
# (8,.5),(10,.5)]; levels [1,2,3,5] = radii [3,4,6,10].
DEFOCUS_LEVELS = (1, 2, 3, 5)
# motion_blur: original (radius, sigma) [(10,3),(15,5),(15,8),(15,12),
# (20,15)]; levels [1,2,3,5] = [(10,3),(15,5),(15,8),(20,15)].
MOTION_LEVELS = (1, 2, 3, 5)


class DefocusBlur(base.Corruption):
    """Disk-kernel (out-of-focus) blur of increasing radius. Deterministic."""

    spec = base.CorruptionSpec(
        "defocus_blur", "blur", "vendored imagenet-c defocus_blur",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = ic.defocus_blur(image, DEFOCUS_LEVELS[severity - 1])
        return np.clip(out, 0, 255).astype(np.uint8)


class MotionBlur(base.Corruption):
    """Linear motion blur; direction uniform in [-45, 45] deg from the passed
    rng. Uses the parity-tested fast reimplementation."""

    spec = base.CorruptionSpec(
        "motion_blur", "blur",
        "vendored imagenet-c motion_blur (fast cv2 reimplementation)",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = ic.motion_blur_fast(image, MOTION_LEVELS[severity - 1], rng=rng)
        return np.clip(out, 0, 255).astype(np.uint8)


base.register(DefocusBlur())
base.register(MotionBlur())
