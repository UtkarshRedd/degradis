"""Installed console entry points for the DocRobust / Degradis package.

``docrobust-verify`` (alias ``degradis-verify``; both declared under
``[project.scripts]`` in pyproject.toml and pointing at :func:`main`) is the
installed form of the ``docrobust verify`` CLI: it verifies a Degradis manifest
by deterministic regeneration. Every sampled manifest row is regenerated from
its CLEAN source page through the deterministic loader
(``docrobust.data.loader.verify_entries``) and the recomputed decoded-pixel
SHA-256 checksum + derived seed are compared against the manifest values. This
verifies the corruption pipeline end to end without touching the released
JPEGs: checksums are over decoded pixel arrays, so verification survives
encoder/platform differences by design.

Usage (identical for all three spellings)::

    docrobust-verify --manifest out/shiftproject/manifest.jsonl
        --images-dir clean_pages [--sample 256] [--seed 0]
    degradis-verify  ...same arguments...
    python scripts/verify.py ...same arguments...   # from a source checkout

``--images-dir`` must hold one clean source image per manifest ``image_id``,
named ``<image_id>.png``. ``--sample N`` verifies a deterministic random subset
of N rows (drawn with ``random.Random(--seed)``, default seed 0; N >= the row
count means verify everything); omit it for a full re-verification.

Exit codes: 0 = all sampled rows regenerated bit-identically; 1 = at least one
checksum/seed mismatch; 2 = usage or I/O error (unparseable manifest row,
missing clean image -- a missing clean page is a hard failure, not a mismatch).

This module owns the logic; ``scripts/verify.py`` is a thin shim over
:func:`verify_main` so the historical ``python scripts/verify.py`` invocation
keeps working from a checkout that is not pip-installed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Callable

from PIL import Image

from docrobust.data import loader
from docrobust.data.paths import safe_join

EXIT_OK = 0
EXIT_MISMATCH = 1
EXIT_ERROR = 2

DEFAULT_PROG = "docrobust-verify"
_DESCRIPTION = "Verify a Degradis/DocRobust manifest by deterministic regeneration."


def _read_manifest(path: Path) -> list[loader.ManifestEntry]:
    entries: list[loader.ManifestEntry] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(loader.ManifestEntry.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: unparseable manifest row: {exc!r}") from exc
    return entries


def build_verify_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or DEFAULT_PROG, description=_DESCRIPTION, allow_abbrev=False
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="manifest.jsonl written by data.build.build_shard",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="directory of clean source images, one <image_id>.png per manifest image_id",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="verify a deterministic random sample of N rows (default: all rows)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        metavar="S",
        help="RNG seed for --sample selection (default: 0)",
    )
    return parser


def _make_provider(images_dir: Path) -> Callable[[str, str], Image.Image]:
    def provider(dataset: str, image_id: str) -> Image.Image:
        path = safe_join(images_dir, f"{image_id}.png")  # never outside --images-dir
        if not path.is_file():
            raise FileNotFoundError(f"clean source image missing: {path}")
        with Image.open(path) as im:
            return im.convert("RGB")  # loader.as_array coerces to the contract format

    return provider


def verify_main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    """Run the verify command; returns the process exit code (0 / 1 / 2).

    Usage errors go through ``argparse`` (``SystemExit(2)``), exactly as the
    historical ``scripts/verify.py`` behaved.
    """
    parser = build_verify_parser(prog)
    args = parser.parse_args(argv)

    if not args.manifest.is_file():
        parser.error(f"--manifest {args.manifest} is not a file")
    if not args.images_dir.is_dir():
        parser.error(f"--images-dir {args.images_dir} is not a directory")
    if args.sample is not None and args.sample < 1:
        parser.error(f"--sample must be >= 1, got {args.sample}")

    try:
        entries = _read_manifest(args.manifest)
    except ValueError as exc:
        print(f"FAIL: {exc}")
        return EXIT_ERROR
    if not entries:
        print(f"FAIL: no manifest rows found in {args.manifest}")
        return EXIT_ERROR

    total = len(entries)
    if args.sample is not None and args.sample < total:
        picked = sorted(random.Random(args.seed).sample(range(total), args.sample))
        entries = [entries[i] for i in picked]  # manifest order kept for stable output

    try:
        mismatches = loader.verify_entries(entries, _make_provider(args.images_dir))
    except Exception as exc:  # provider/regeneration errors are hard failures
        print(f"FAIL: verification aborted: {exc!r}")
        return EXIT_ERROR

    if mismatches:
        for m in mismatches:
            e = m.entry
            print(
                f"MISMATCH {e.dataset}/{e.corruption}/s{e.severity}/{e.image_id}: "
                f"manifest(checksum={e.checksum}, seed={e.seed}) != "
                f"recomputed(checksum={m.recomputed_checksum}, seed={m.recomputed_seed})"
            )
        platform_types = {"bad_photocopy", "defocus_blur", "motion_blur", "shadow_lighting"}
        if all(
            m.entry.corruption in platform_types and m.recomputed_seed == m.entry.seed
            for m in mismatches
        ):
            print(
                "NOTE: every mismatch is a pixel-checksum difference in bad_photocopy / "
                "defocus_blur / motion_blur / shadow_lighting with matching seeds. On a CPU, OS or "
                "OpenCV build of a different class than the reference machine these four types can differ by "
                "<= 1 gray level (documented platform-class effect, docs/DATASHEET.md 4.4); "
                "this pattern is consistent with that, not with tampering."
            )
        print(
            f"FAIL: {len(mismatches)} of {len(entries)} verified rows mismatched "
            f"({total} rows in manifest)."
        )
        return EXIT_MISMATCH

    print(
        f"PASS: {len(entries)} of {total} manifest rows regenerated bit-identically "
        f"(pixel checksums + seeds match)."
    )
    return EXIT_OK


def _prog_from_argv0() -> str:
    """Console-script name as invoked (``docrobust-verify`` / ``degradis-verify``)."""
    stem = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else ""
    return stem if stem.endswith("-verify") else DEFAULT_PROG


def main(argv: list[str] | None = None) -> int:
    """``[project.scripts]`` target for ``docrobust-verify`` and ``degradis-verify``."""
    return verify_main(argv, prog=_prog_from_argv0())


if __name__ == "__main__":
    raise SystemExit(verify_main(prog="python -m docrobust.cli"))
