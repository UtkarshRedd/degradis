"""QA contact sheets: labeled corruption x severity grids for the visual-QA gate.

Layout: header row of severity labels, then one row per corruption plus a clean
reference row; left gutter carries row labels. Cells that raise are painted as
FAILED tiles (fault tolerance per amendments v1.1 section 7.3) so one broken
corruption never blocks the sheet.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.corruptions.base import N_SEVERITIES, apply_corruption, derive_seed, validate_image

THUMB_WIDTH_DEFAULT = 300
QA_SEED_DEFAULT = 12345  # fixed so sheets are reproducible across runs/machines

_PAD = 8
_HEADER_H = 28
_LABEL_W = 170


def _font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow without size kwarg
        return ImageFont.load_default()


def synthetic_text_page(width: int = 1024, height: int = 768, seed: int = 0) -> np.ndarray:
    """Deterministic text-dense fake document page: white bg, black pseudo-text
    lines, and a table-ish grid. RGB uint8 (height, width, 3)."""
    rng = np.random.default_rng(seed)
    vocab = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "invoice",
        "total", "amount", "date", "reference", "quantity", "document", "retrieval",
        "corruption", "severity", "benchmark", "page", "table", "figure", "section",
    ]
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _font(max(10, height // 48))
    line_h = max(14, height // 36)
    margin = max(10, width // 40)

    # Title + body text lines over the top ~55% of the page.
    draw.text((margin, margin), "DocRobust Synthetic Page", fill=(0, 0, 0), font=_font(max(12, height // 32)))
    y = margin + 2 * line_h
    text_bottom = int(height * 0.55)
    while y < text_bottom:
        n_words = int(rng.integers(6, 12))
        line = " ".join(str(rng.choice(vocab)) for _ in range(n_words))
        draw.text((margin, y), line, fill=(0, 0, 0), font=font)
        y += line_h
    # Table-ish grid with numeric cells over the bottom region.
    top, bottom = text_bottom + line_h, height - margin
    left, right = margin, width - margin
    n_rows, n_cols = 6, 4
    for r in range(n_rows + 1):
        gy = top + r * (bottom - top) // n_rows
        draw.line([(left, gy), (right, gy)], fill=(0, 0, 0), width=1)
    for c in range(n_cols + 1):
        gx = left + c * (right - left) // n_cols
        draw.line([(gx, top), (gx, bottom)], fill=(0, 0, 0), width=1)
    for r in range(n_rows):
        for c in range(n_cols):
            cx = left + c * (right - left) // n_cols + 6
            cy = top + r * (bottom - top) // n_rows + 4
            draw.text((cx, cy), f"{int(rng.integers(0, 10000)):04d}", fill=(0, 0, 0), font=font)
    return np.asarray(img, dtype=np.uint8)


def _thumb_hw(page_hw: tuple[int, int], thumb_width: int) -> tuple[int, int]:
    h, w = page_hw
    return max(1, int(round(h * thumb_width / w))), thumb_width


def grid_dimensions(
    page_hw: tuple[int, int],
    n_corruptions: int,
    n_severities: int,
    thumb_width: int = THUMB_WIDTH_DEFAULT,
) -> tuple[int, int]:
    """Exact (width, height) in pixels of the sheet qa_contact_sheet will save.
    Rows = n_corruptions + 1 (clean reference row)."""
    th, tw = _thumb_hw(page_hw, thumb_width)
    width = _LABEL_W + n_severities * (tw + _PAD) + _PAD
    height = _HEADER_H + (n_corruptions + 1) * (th + _PAD) + _PAD
    return width, height


def _paste_thumb(sheet: Image.Image, image: np.ndarray, box_xy: tuple[int, int], thumb_hw: tuple[int, int]) -> None:
    th, tw = thumb_hw
    interp = cv2.INTER_AREA if image.shape[1] > tw else cv2.INTER_LINEAR
    thumb = cv2.resize(image, (tw, th), interpolation=interp)
    sheet.paste(Image.fromarray(thumb), box_xy)
    draw = ImageDraw.Draw(sheet)
    x, y = box_xy
    draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=(160, 160, 160), width=1)


def _paste_failed(sheet: Image.Image, exc: Exception, box_xy: tuple[int, int], thumb_hw: tuple[int, int]) -> None:
    th, tw = thumb_hw
    x, y = box_xy
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([x, y, x + tw - 1, y + th - 1], fill=(255, 220, 220), outline=(200, 0, 0), width=2)
    draw.text((x + 6, y + 6), "FAILED", fill=(160, 0, 0), font=_font(14))
    draw.text((x + 6, y + 26), type(exc).__name__[: tw // 7], fill=(160, 0, 0), font=_font(11))


def qa_contact_sheet(
    page: np.ndarray,
    out_path: str | Path,
    corruptions: Sequence[str] | None = None,
    severities: Sequence[int] | None = None,
    thumb_width: int = THUMB_WIDTH_DEFAULT,
    seed: int = QA_SEED_DEFAULT,
) -> Path:
    """Render and save the labeled QA grid; returns the saved path.

    Corruptions default to the full registry; severities to 1..N_SEVERITIES.
    Every cell goes through base.apply_corruption with a seed derived from the
    fixed ``seed`` via the canonical scheme, so sheets are reproducible.
    """
    validate_image(page)
    names = list(corruptions) if corruptions is not None else corruptions_pkg.names()
    sevs = list(severities) if severities is not None else list(range(1, N_SEVERITIES + 1))
    if not sevs:
        raise ValueError("severities must be non-empty")

    thumb_hw = _thumb_hw(page.shape[:2], thumb_width)
    th, tw = thumb_hw
    width, height = grid_dimensions(page.shape[:2], len(names), len(sevs), thumb_width)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _font(14)

    for c, sev in enumerate(sevs):
        x = _LABEL_W + _PAD + c * (tw + _PAD)
        draw.text((x, 6), f"sev {sev}", fill=(0, 0, 0), font=font)

    # Row 0: clean reference (thumb in first column only).
    y0 = _HEADER_H + _PAD
    draw.text((6, y0 + 4), "clean", fill=(0, 0, 0), font=font)
    _paste_thumb(sheet, page, (_LABEL_W + _PAD, y0), thumb_hw)

    for r, name in enumerate(names, start=1):
        y = _HEADER_H + _PAD + r * (th + _PAD)
        draw.text((6, y + 4), name[:22], fill=(0, 0, 0), font=font)
        for c, sev in enumerate(sevs):
            x = _LABEL_W + _PAD + c * (tw + _PAD)
            cell_seed = derive_seed("qa_sheet", str(seed), name, sev)
            try:
                corrupted = apply_corruption(page, name, sev, seed=cell_seed)
            except Exception as exc:  # noqa: BLE001 - QA sheet must survive broken cells
                _paste_failed(sheet, exc, (x, y), thumb_hw)
                continue
            _paste_thumb(sheet, corrupted, (x, y), thumb_hw)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
