"""Geometric corruption family: rotation, perspective, resolution_loss.

Canvas policy (FIXED, per amendments v1.1): rotation/perspective warp inside an
expanded white canvas (base.expand_canvas) sized so page content is never
clipped, then base.restore_shape resizes back to the input dims. Content is
therefore slightly shrunk with a white margin rather than cropped.

Severity tables below are LOCKED 2026-07-02 per
docs/calibration/CALIBRATION_REPORT.md; changes require a taxonomy version bump.
"""

from __future__ import annotations

import cv2
import numpy as np

from docrobust.corruptions.base import (
    Corruption,
    CorruptionSpec,
    expand_canvas,
    register,
    restore_shape,
)

_WHITE = (255, 255, 255)

# Skew angle magnitude in degrees per severity 1..4 (sign drawn per image). LOCKED 2026-07-02.
ROTATION_ANGLES: tuple[float, ...] = (1.5, 3.5, 7.0, 12.0)

# Four-corner jitter as a fraction of page width/height per severity 1..4. LOCKED 2026-07-02.
PERSPECTIVE_JITTER: tuple[float, ...] = (0.02, 0.045, 0.08, 0.13)

# Downscale factor per severity 1..4 (INTER_AREA down, INTER_LINEAR back up). LOCKED 2026-07-02.
RESOLUTION_FACTORS: tuple[float, ...] = (0.7, 0.5, 0.35, 0.25)

# Safety margin added to the computed pad fraction (guards rounding/interpolation).
_PAD_MARGIN = 0.02


class RotationCorruption(Corruption):
    """Page skew: rotate by +/- ROTATION_ANGLES[severity-1] degrees.

    Canvas policy: pad with white by exactly the fraction the rotated content
    bbox needs (angle- and aspect-dependent), rotate about the expanded center
    with white fill, restore_shape back to input dims. Sign of the angle is the
    only rng draw.
    """

    spec = CorruptionSpec(
        name="rotation",
        family="geometric",
        description="document skew; expanded-canvas white-fill policy, resized back",
        provisional=False,  # locked 2026-07-02
    )

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        angle = ROTATION_ANGLES[severity - 1] * (1.0 if rng.random() < 0.5 else -1.0)
        h, w = image.shape[:2]
        theta = np.deg2rad(abs(angle))
        c, s = float(np.cos(theta)), float(np.sin(theta))
        # Extra pixels the rotated (w x h) content bbox needs on each side.
        pad_x = (w * (c - 1.0) + h * s) / 2.0
        pad_y = (h * (c - 1.0) + w * s) / 2.0
        pad_fraction = max(pad_x / w, pad_y / h, 0.0) + _PAD_MARGIN
        expanded = expand_canvas(image, pad_fraction)
        eh, ew = expanded.shape[:2]
        m = cv2.getRotationMatrix2D((ew / 2.0, eh / 2.0), angle, 1.0)
        try:
            rotated = cv2.warpAffine(
                expanded,
                m,
                (ew, eh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=_WHITE,
            )
        except cv2.error:
            # OpenCV warpAffine SHRT_MAX canvas limit (w14 incident
            # 2026-07-10): extreme-aspect pages (infovqa infographics up to
            # 2921x24978) explode the pad fraction and breach 32767. Same
            # geometry via PIL (no such limit): rotate about the expanded
            # center, bilinear, white fill. Gated by try/except so every
            # page the cv2 path can render keeps its EXACT locked pixels.
            from PIL import Image as _PILImage  # lazy: cv2 path never needs it

            rotated = np.asarray(
                _PILImage.fromarray(expanded).rotate(
                    angle,
                    resample=_PILImage.BILINEAR,
                    expand=False,
                    center=(ew / 2.0, eh / 2.0),
                    fillcolor=(255, 255, 255),
                )
            )
        return restore_shape(rotated, (h, w))


class PerspectiveCorruption(Corruption):
    """Camera-angle distortion: jitter the four page corners independently by
    up to PERSPECTIVE_JITTER[severity-1] * (page w, h).

    Canvas policy: pad with white by the jitter fraction (so outward corner
    moves never clip content), warpPerspective with white border, restore_shape
    back to input dims. 8 rng draws (dx, dy per corner).
    """

    spec = CorruptionSpec(
        name="perspective",
        family="geometric",
        description="four-corner perspective jitter; expanded-canvas white-fill policy",
        provisional=False,  # locked 2026-07-02
    )

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        jitter = PERSPECTIVE_JITTER[severity - 1]
        h, w = image.shape[:2]
        expanded = expand_canvas(image, jitter + _PAD_MARGIN)
        eh, ew = expanded.shape[:2]
        src = np.array([[0, 0], [ew - 1, 0], [ew - 1, eh - 1], [0, eh - 1]], dtype=np.float32)
        # Jitter magnitude scales with ORIGINAL page dims (severity is defined
        # on the page, not the padded canvas).
        offsets = rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
        offsets[:, 0] *= w
        offsets[:, 1] *= h
        dst = src + offsets
        m = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            expanded,
            m,
            (ew, eh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_WHITE,
        )
        return restore_shape(warped, (h, w))


class ResolutionLossCorruption(Corruption):
    """Low-DPI scan: downscale by RESOLUTION_FACTORS[severity-1] with
    INTER_AREA, upscale back with INTER_LINEAR. Deterministic (no rng use);
    output shape natively equals input shape.
    """

    spec = CorruptionSpec(
        name="resolution_loss",
        family="geometric",
        description="downscale-then-upscale detail loss",
        provisional=False,  # locked 2026-07-02
    )

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        factor = RESOLUTION_FACTORS[severity - 1]
        h, w = image.shape[:2]
        dw, dh = max(1, round(w * factor)), max(1, round(h * factor))
        down = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA)
        return cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)


register(RotationCorruption())
register(PerspectiveCorruption())
register(ResolutionLossCorruption())
