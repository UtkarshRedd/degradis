"""Thin CLI over docrobust.data.build.build_shard for a local directory of pages.

Phase 1 scope: local images only; HF subset download/wiring is Phase 2. The
subset key seeds the canonical derive_seed scheme, so shard contents are
reproducible bit-for-bit.

Usage:
  python scripts/build_shards.py --pages-dir pages/ --subset docvqa --out-dir shards/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import docrobust.corruptions as corruptions_pkg  # registers the taxonomy
from docrobust.corruptions.base import N_SEVERITIES
from docrobust.calibration.table import load_pages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-dir", type=Path, required=True, help="directory of page images")
    parser.add_argument("--subset", required=True, help="subset key (dataset component of the per-image seed)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--corruptions", nargs="*", default=None, help="default: the 12 core types")
    parser.add_argument("--severities", nargs="*", type=int, default=None, help="default: 1..4")
    parser.add_argument("--jpeg-quality", type=int, default=90, help="encode quality (policy band: 85-90)")
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args(argv)

    try:
        from docrobust.data.build import build_shard
    except ImportError as exc:
        print(f"error: docrobust.data.build is not available yet ({exc}); shard building requires the data module")
        return 2

    pages = load_pages(args.pages_dir)
    corruption_names = args.corruptions if args.corruptions is not None else corruptions_pkg.core_names()
    severities = args.severities if args.severities is not None else list(range(1, N_SEVERITIES + 1))

    try:
        result = build_shard(
            subset_key=args.subset,
            images=pages,
            corruptions=corruption_names,
            severities=severities,
            out_dir=args.out_dir,
            jpeg_quality=args.jpeg_quality,
            max_workers=args.max_workers,
        )
    except TypeError as exc:
        # Signature drift against the data module; surface it loudly rather than guessing.
        import inspect

        print(f"error: build_shard call failed: {exc}")
        print(f"actual signature: build_shard{inspect.signature(build_shard)}")
        return 2

    print(f"built shard for subset {args.subset!r} -> {args.out_dir} ({len(pages)} pages, {len(corruption_names)} corruptions x {len(severities)} severities)")
    if result is not None:
        print(f"build_shard returned: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
