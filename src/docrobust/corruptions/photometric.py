"""Photometric family: brightness, contrast — plus the dim_scan compound.

Severity mappings/parameters are LOCKED 2026-07-02 per
docs/calibration/CALIBRATION_REPORT.md; changes require a taxonomy version bump.
All three types honor the base.py image contract (RGB uint8 HxWx3 in/out,
same shape). brightness/contrast are deterministic (rng unused); dim_scan
draws ONLY from the passed rng (never global np.random).
"""

from __future__ import annotations

import numpy as np

from docrobust.corruptions import base
from docrobust.corruptions import vendored_ic as ic

# Our severities 1..4 -> original ImageNet-C levels 1..5 (LOCKED 2026-07-02).
# brightness: original V-deltas [.1,.2,.3,.4,.5]; level 1 is imperceptible on
# already-bright document pages, so we map to levels [2,3,4,5] = deltas
# [.2,.3,.4,.5].
BRIGHTNESS_LEVELS = (2, 3, 4, 5)
# contrast: original factors [.4,.3,.2,.1,.05] (lower = stronger reduction);
# levels [1,2,3,4] = factors [.4,.3,.2,.1] — an evenly spaced ladder. The
# earlier level-5 top end (.05) left a near-ghost page and made s3->s4 the
# grid's most disproportionate step (W2-3 visual QA, docs/calibration/VISUAL_QA.md).
CONTRAST_LEVELS = (1, 2, 3, 4)

# dim_scan compound (LOCKED 2026-07-02): severity-matched (V-darkening delta,
# gaussian-noise sigma on the 0..1 scale). Deltas mirror BRIGHTNESS_LEVELS
# with inverted sign; sigmas are original gaussian_noise levels [1,2,3,4].
DIM_SCAN_PARAMS = ((0.2, 0.08), (0.3, 0.12), (0.4, 0.18), (0.5, 0.26))


class Brightness(base.Corruption):
    """Global brightening; severity increases the HSV V-shift. Uses the
    parity-tested fast reimplementation. Deterministic."""

    spec = base.CorruptionSpec(
        "brightness", "photometric",
        "vendored imagenet-c brightness (fast numpy reimplementation)",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = ic.brightness_fast(image, BRIGHTNESS_LEVELS[severity - 1])
        return np.clip(out, 0, 255).astype(np.uint8)


class Contrast(base.Corruption):
    """Contrast reduction toward the per-channel mean; severity increases the
    reduction. Deterministic."""

    spec = base.CorruptionSpec(
        "contrast", "photometric", "vendored imagenet-c contrast",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        out = ic.contrast(image, CONTRAST_LEVELS[severity - 1])
        return np.clip(out, 0, 255).astype(np.uint8)


class DimScan(base.Corruption):
    """Compound scanned-in-dim-light condition: V-channel darkening (inverse
    brightness) + additive gaussian sensor noise, severity-matched. Reported
    separately from the 12 core types. Stochastic via the passed rng only."""

    spec = base.CorruptionSpec(
        "dim_scan", "compound",
        "docrobust compound: brightness-down + gaussian noise, severity-matched",
        provisional=False)  # locked 2026-07-02

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        delta, sigma = DIM_SCAN_PARAMS[severity - 1]
        x = ic._hsv_value_shift(image, -delta) / 255.
        x = np.clip(x + rng.normal(size=x.shape, scale=sigma), 0, 1) * 255
        return x.astype(np.uint8)


base.register(Brightness())
base.register(Contrast())
base.register(DimScan())
