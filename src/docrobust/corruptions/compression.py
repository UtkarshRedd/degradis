"""Compression family: jpeg_compression, pixelate.

Severity mappings are LOCKED 2026-07-02 per docs/calibration/CALIBRATION_REPORT.md;
changes require a taxonomy version bump. Both types
are deterministic (rng unused) and honor the base.py image contract; the
PIL round-trips preserve canvas size, so the geometry policy holds natively.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from docrobust.corruptions import base
from docrobust.corruptions import vendored_ic as ic

# Our severities 1..4 -> original ImageNet-C levels 1..5 (LOCKED 2026-07-02).
# jpeg_compression: original qualities [25,18,15,10,7]; levels [1,3,4,5] =
# qualities [25,15,10,7] (drop 18: q18 vs q15 was visually a duplicated level
# on every W2-3 QA page — docs/calibration/VISUAL_QA.md — so the dropped level
# swaps from q10 to q18 for four distinct steps down to blocking artifacts).
JPEG_LEVELS = (1, 3, 4, 5)
# pixelate: original downscale factors [.6,.5,.4,.3,.25]; levels [1,2,3,5] =
# factors [.6,.5,.4,.25].
PIXELATE_LEVELS = (1, 2, 3, 5)


class JpegCompression(base.Corruption):
    """JPEG encode/decode round-trip at decreasing quality. Deterministic."""

    spec = base.CorruptionSpec(
        "jpeg_compression", "compression", "vendored imagenet-c jpeg_compression",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = ic.jpeg_compression(Image.fromarray(image), JPEG_LEVELS[severity - 1])
        return np.array(out, dtype=np.uint8)


class Pixelate(base.Corruption):
    """BOX downscale then NEAREST upscale to the original size. Deterministic."""

    spec = base.CorruptionSpec(
        "pixelate", "compression", "vendored imagenet-c pixelate",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = ic.pixelate(Image.fromarray(image), PIXELATE_LEVELS[severity - 1])
        return np.array(out, dtype=np.uint8)


base.register(JpegCompression())
base.register(Pixelate())
