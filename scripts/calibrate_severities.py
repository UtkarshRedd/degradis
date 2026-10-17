"""Build the descriptive calibration table (W2-3 gate artifact).

Covariates per (corruption, severity): mean/std SSIM-vs-clean and, when an OCR
backend is selected, corpus-mean delta-CER from a HELD-OUT engine (never a
baseline engine; see docrobust.calibration.covariates).

Usage:
  python scripts/calibrate_severities.py --synthetic 5 --ocr none --out calibration_table.csv
  python scripts/calibrate_severities.py --pages-dir pages/ --ocr tesseract
"""

from __future__ import annotations

import argparse
from pathlib import Path

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.calibration.covariates import OCRUnavailable, TesseractBackend
from docrobust.calibration.table import build_calibration_table, load_pages, write_csv, write_json
from docrobust.viz.qa_grid import synthetic_text_page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pages-dir", type=Path, help="directory of page images")
    source.add_argument("--synthetic", type=int, metavar="N", help="use N generated fake pages")
    parser.add_argument("--ocr", choices=["none", "tesseract"], default="none")
    parser.add_argument("--out", type=Path, default=Path("calibration_table.csv"))
    parser.add_argument("--json", action="store_true", help="also write <out>.json next to the CSV")
    parser.add_argument("--corruptions", nargs="*", default=None, help="default: all registered")
    parser.add_argument("--severities", nargs="*", type=int, default=None, help="default: 1..4")
    args = parser.parse_args(argv)

    if args.synthetic is not None:
        pages = [(f"synthetic_{i:03d}", synthetic_text_page(seed=i)) for i in range(args.synthetic)]
    else:
        pages = load_pages(args.pages_dir)

    backend = None
    if args.ocr == "tesseract":
        try:
            backend = TesseractBackend()
        except OCRUnavailable as exc:
            print(f"error: {exc}")
            return 2

    if not corruptions_pkg.names() and args.corruptions is None:
        print("error: corruption registry is empty; nothing to calibrate")
        return 2

    rows = build_calibration_table(pages, corruptions=args.corruptions, severities=args.severities, backend=backend)
    write_csv(rows, args.out)
    print(f"wrote {args.out} ({len(rows)} rows, {len(pages)} pages, ocr={args.ocr})")
    if args.json:
        json_path = args.out.with_suffix(".json")
        write_json(rows, json_path)
        print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
