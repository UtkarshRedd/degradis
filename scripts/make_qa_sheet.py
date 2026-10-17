"""Render a corruption QA contact sheet for one page (W2-3 visual-QA gate).

Usage:
  python scripts/make_qa_sheet.py --synthetic --out qa_sheet.png
  python scripts/make_qa_sheet.py --image page.png --out qa_sheet.png --corruptions defocus_blur rotation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.calibration.table import load_page
from docrobust.viz.qa_grid import QA_SEED_DEFAULT, THUMB_WIDTH_DEFAULT, qa_contact_sheet, synthetic_text_page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="path to a page image")
    source.add_argument("--synthetic", action="store_true", help="use a generated text-dense fake page")
    parser.add_argument("--out", type=Path, default=Path("qa_sheet.png"), help="output image path")
    parser.add_argument("--corruptions", nargs="*", default=None, help="default: all registered")
    parser.add_argument("--severities", nargs="*", type=int, default=None, help="default: 1..4")
    parser.add_argument("--thumb-width", type=int, default=THUMB_WIDTH_DEFAULT)
    parser.add_argument("--seed", type=int, default=QA_SEED_DEFAULT)
    args = parser.parse_args(argv)

    page = synthetic_text_page() if args.synthetic else load_page(args.image)
    registered = corruptions_pkg.names()
    if not registered and args.corruptions is None:
        print("warning: corruption registry is empty; sheet will contain only the clean row")
    out = qa_contact_sheet(
        page,
        args.out,
        corruptions=args.corruptions,
        severities=args.severities,
        thumb_width=args.thumb_width,
        seed=args.seed,
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
