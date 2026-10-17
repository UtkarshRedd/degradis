"""Calibration covariates (SSIM, held-out-engine delta-CER) and the calibration table."""

from docrobust.calibration.covariates import (
    DeltaCERResult,
    OCRBackend,
    OCRUnavailable,
    StubOCRBackend,
    TesseractBackend,
    delta_cer,
    ssim_to_clean,
)
from docrobust.calibration.table import (
    TABLE_FIELDS,
    build_calibration_table,
    load_page,
    load_pages,
    write_csv,
    write_json,
)

__all__ = [
    "DeltaCERResult",
    "OCRBackend",
    "OCRUnavailable",
    "StubOCRBackend",
    "TesseractBackend",
    "delta_cer",
    "ssim_to_clean",
    "TABLE_FIELDS",
    "build_calibration_table",
    "load_page",
    "load_pages",
    "write_csv",
    "write_json",
]
