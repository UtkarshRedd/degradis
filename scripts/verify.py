"""Verify a DocRobust manifest by deterministic regeneration (W4 `docrobust verify` CLI).

Every sampled manifest row is regenerated from its CLEAN source page through the
deterministic loader (``docrobust.data.loader.verify_entries``) and the
recomputed decoded-pixel SHA-256 checksum + derived seed are compared against
the manifest values. This verifies the corruption pipeline end to end without
touching the released JPEGs: checksums are over decoded pixel arrays, so
verification survives encoder/platform differences by design.

Usage::

    python scripts/verify.py --manifest out/shiftproject/manifest.jsonl \
        --images-dir clean_pages [--sample 256] [--seed 0]

The same command is installed as the console scripts ``docrobust-verify`` and
``degradis-verify`` (pyproject.toml ``[project.scripts]`` -> ``docrobust.cli:main``);
this file is a thin shim over ``docrobust.cli.verify_main`` kept so the
script-run form works from a checkout that is not pip-installed.

``--images-dir`` must hold one clean source image per manifest ``image_id``,
named ``<image_id>.png``. ``--sample N`` verifies a deterministic random subset
of N rows (drawn with ``random.Random(--seed)``, default seed 0; N >= the row
count means verify everything); omit it for a full re-verification.

Exit codes: 0 = all sampled rows regenerated bit-identically; 1 = at least one
checksum/seed mismatch; 2 = usage or I/O error (unparseable manifest row,
missing clean image — a missing clean page is a hard failure, not a mismatch).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when it is not pip-installed (script-run pattern
# shared with scripts/license_audit.py).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from docrobust.cli import _read_manifest, verify_main  # noqa: E402,F401  (re-exported)


def main(argv: list[str] | None = None) -> int:
    return verify_main(argv, prog="verify.py")


if __name__ == "__main__":
    sys.exit(main())
