"""Pre-W4 storage pilot: JPEG bytes per corruption x severity x quality.

Encodes every corruption x severity (plus clean) in memory at JPEG q85 and q90
(the adopted encode policy band) and writes per-condition byte counts plus a
mean/max summary per corruption. No files besides the CSVs are written.

Usage:
  python scripts/pilot_size_survey.py --synthetic 2 --out pilot_sizes.csv
  python scripts/pilot_size_survey.py --pages-dir pages/ --out pilot_sizes.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.corruptions.base import N_SEVERITIES, apply_corruption
from docrobust.calibration.table import load_pages
from docrobust.viz.qa_grid import synthetic_text_page

DATASET_KEY = "pilot"


def jpeg_bytes(image: np.ndarray, quality: int) -> int:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return int(buf.size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pages-dir", type=Path, help="directory of page images")
    source.add_argument("--synthetic", type=int, metavar="N", help="use N generated fake pages")
    parser.add_argument("--out", type=Path, default=Path("pilot_sizes.csv"))
    parser.add_argument("--qualities", nargs="*", type=int, default=[85, 90])
    parser.add_argument("--corruptions", nargs="*", default=None, help="default: all registered")
    parser.add_argument("--severities", nargs="*", type=int, default=None, help="default: 1..4")
    args = parser.parse_args(argv)

    if args.synthetic is not None:
        pages = [(f"synthetic_{i:03d}", synthetic_text_page(seed=i)) for i in range(args.synthetic)]
    else:
        pages = load_pages(args.pages_dir)
    corruption_names = args.corruptions if args.corruptions is not None else corruptions_pkg.names()
    severities = args.severities if args.severities is not None else list(range(1, N_SEVERITIES + 1))

    rows: list[dict] = []
    for pid, page in pages:
        for q in args.qualities:
            rows.append({"page_id": pid, "corruption": "clean", "severity": 0, "quality": q, "bytes": jpeg_bytes(page, q)})
        for name in corruption_names:
            for sev in severities:
                corrupted = apply_corruption(page, name, sev, dataset=DATASET_KEY, image_id=pid)
                for q in args.qualities:
                    rows.append({"page_id": pid, "corruption": name, "severity": sev, "quality": q, "bytes": jpeg_bytes(corrupted, q)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["page_id", "corruption", "severity", "quality", "bytes"])
        writer.writeheader()
        writer.writerows(rows)

    # Summary: mean/max bytes per (corruption, quality), pooled over severities/pages.
    grouped: dict[tuple[str, int], list[int]] = defaultdict(list)
    for row in rows:
        grouped[(row["corruption"], row["quality"])].append(row["bytes"])
    summary_path = args.out.with_name(args.out.stem + "_summary.csv")
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["corruption", "quality", "n", "mean_bytes", "max_bytes"])
        for (name, q), sizes in sorted(grouped.items()):
            writer.writerow([name, q, len(sizes), int(round(float(np.mean(sizes)))), max(sizes)])
            print(f"{name:>20s} q{q}: mean {np.mean(sizes) / 1024:8.1f} KB  max {max(sizes) / 1024:8.1f} KB  (n={len(sizes)})")

    print(f"wrote {args.out} and {summary_path} ({len(rows)} rows, {len(pages)} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
