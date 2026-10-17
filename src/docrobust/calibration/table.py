"""Calibration table: per (corruption, severity) descriptive covariates.

Rows report mean/std SSIM-vs-clean and mean held-out-engine delta-CER (None when
no OCR backend is supplied). Severity parameters are LOCKED 2026-07-02 by the
W2-3 calibration gate (docs/calibration/CALIBRATION_REPORT.md); this table is
the published evidence, not the tuner.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.corruptions.base import N_SEVERITIES, apply_corruption
from docrobust.calibration.covariates import OCRBackend, delta_cer, ssim_to_clean

TABLE_FIELDS = ("corruption", "severity", "n", "ssim_mean", "ssim_std", "delta_cer_mean", "ocr_engine")

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


def load_page(path: str | Path) -> np.ndarray:
    """Load one page as RGB uint8 (H, W, 3)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_pages(pages_dir: str | Path) -> list[tuple[str, np.ndarray]]:
    """Load every image in a directory as (image_id, RGB uint8) sorted by filename.

    image_id = filename stem; must be unique within the directory."""
    root = Path(pages_dir)
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no images ({'/'.join(_IMAGE_SUFFIXES)}) in {root}")
    pages = [(p.stem, load_page(p)) for p in paths]
    ids = [pid for pid, _ in pages]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate image ids (filename stems) in {root}")
    return pages


def build_calibration_table(
    pages: Sequence[tuple[str, np.ndarray]],
    corruptions: Sequence[str] | None = None,
    severities: Sequence[int] | None = None,
    backend: OCRBackend | None = None,
    *,
    dataset: str = "calibration",
) -> list[dict]:
    """One row dict per (corruption, severity); see TABLE_FIELDS for keys.

    Corruptions default to the full registry; severities to 1..N_SEVERITIES.
    Seeding uses the canonical derive_seed scheme with ``dataset`` and each
    page's image_id, so the table is reproducible bit-for-bit.
    """
    if not pages:
        raise ValueError("pages must be non-empty")
    corruption_names = list(corruptions) if corruptions is not None else corruptions_pkg.names()
    severity_levels = list(severities) if severities is not None else list(range(1, N_SEVERITIES + 1))

    clean_images = [img for _, img in pages]
    # OCR each clean page exactly once across the whole sweep.
    clean_texts = [backend.read_text(img) for img in clean_images] if backend is not None else None

    rows: list[dict] = []
    for name in corruption_names:
        for sev in severity_levels:
            corrupted = [
                apply_corruption(img, name, sev, dataset=dataset, image_id=pid) for pid, img in pages
            ]
            ssims = [ssim_to_clean(c, k) for c, k in zip(clean_images, corrupted)]
            row: dict = {
                "corruption": name,
                "severity": sev,
                "n": len(pages),
                "ssim_mean": float(np.mean(ssims)),
                "ssim_std": float(np.std(ssims)),  # population std (descriptive)
                "delta_cer_mean": None,
                "ocr_engine": None,
            }
            if backend is not None:
                result = delta_cer(backend, clean_images, corrupted, clean_texts=clean_texts)
                row["delta_cer_mean"] = result.mean
                row["ocr_engine"] = backend.name
            rows.append(row)
    return rows


def write_csv(rows: Sequence[dict], path: str | Path) -> Path:
    """Write table rows as CSV (None -> empty cell). Returns the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in TABLE_FIELDS})
    return out


def write_json(rows: Sequence[dict], path: str | Path) -> Path:
    """Write table rows as JSON with a schema tag. Returns the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "docrobust.calibration_table.v0", "rows": list(rows)}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
