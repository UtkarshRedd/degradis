"""Re-derive the per-condition checksums of rebuilt images and compare them with a result store.

Every result row records ``shard.seed_checksum_sha256``: one SHA-256 over the (image_id, seed, checksum,
file_sha256) of all the images of its condition (``docrobust.retrieval.corpus.shard_lineage``). The financial
subsets and the look-alike pages ship no per-image manifest, so this digest is their check: rebuild the images,
which writes a local manifest, and compare it with the store.

Usage::

    python scripts/build_shards.py --pages-dir data_cache/corpora/vidore_v3_finance_en \
        --subset vidore_v3_finance_en --out-dir data_cache/shards_local --jpeg-quality 85 \
        [--corruptions brightness --severities 1]
    python scripts/verify_condition_digests.py \
        --manifest data_cache/shards_local/vidore_v3_finance_en/manifest.jsonl \
        --store results/v1_1/results.jsonl

The manifest may cover only some conditions, but each of them must be complete. Exit codes: 0 = every condition in
the manifest matches the store; 1 = a mismatch or a condition the store does not hold; 2 = usage or file error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from docrobust.retrieval.corpus import ShardPage, shard_lineage  # noqa: E402

#: Types that can differ by at most one gray level between machine classes (docs/DATASHEET.md 4.4).
PLATFORM_TYPES = {"bad_photocopy", "defocus_blur", "motion_blur", "shadow_lighting"}


def condition_digests(rows: list[dict]) -> dict[tuple[str, int], tuple[str, int]]:
    """(corruption, severity) -> (digest, number of pages), in the pods' page order: POSIX file-name order."""
    by_condition: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_condition[(row["corruption"], int(row["severity"]))][row["image_id"]] = row
    out = {}
    for condition, by_id in by_condition.items():
        ids = sorted(by_id, key=lambda image_id: f"{image_id}.png")
        pages = [ShardPage(i, Path(by_id[i].get("path", "")), by_id[i]["seed"], by_id[i]["checksum"],
                           by_id[i].get("file_sha256")) for i in ids]
        out[condition] = (shard_lineage("", pages)["seed_checksum_sha256"], len(pages))
    return out


def store_digests(store: Path, subset: str) -> dict[str, set[str]]:
    """Condition label -> the digests the store records for this subset."""
    out: dict[str, set[str]] = defaultdict(set)
    for line in store.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            shard = row.get("shard")
            if row.get("subset") == subset and isinstance(shard, dict) and shard.get("seed_checksum_sha256"):
                out[row["condition"]].add(shard["seed_checksum_sha256"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.jsonl written by scripts/build_shards.py")
    parser.add_argument("--store", type=Path, required=True, help="result store, e.g. results/v1_1/results.jsonl")
    args = parser.parse_args(argv)
    if not args.manifest.is_file() or not args.store.is_file():
        print(f"error: missing file: {args.manifest if not args.manifest.is_file() else args.store}", file=sys.stderr)
        return 2
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    subsets = {row["dataset"] for row in rows}
    if len(subsets) != 1:
        print(f"error: expected one subset in the manifest, found {sorted(subsets)}", file=sys.stderr)
        return 2
    subset = subsets.pop()
    recorded = store_digests(args.store, subset)
    failed = []
    computed = condition_digests(rows)
    for (corruption, severity), (digest, n_pages) in sorted(computed.items()):
        label = f"{corruption}:{severity}"
        if digest in recorded.get(label, ()):
            print(f"OK        {subset} {label} ({n_pages} pages)")
        else:
            failed.append(corruption)
            why = "not in the store" if label not in recorded else "differs from the store"
            print(f"MISMATCH  {subset} {label} ({n_pages} pages): {why}")
    if failed and all(corruption in PLATFORM_TYPES for corruption in failed):
        print("NOTE: every mismatch is in bad_photocopy / defocus_blur / motion_blur / shadow_lighting. These types can "
              "differ by at most one gray level on a machine of a different class than the one that built the images "
              "(docs/DATASHEET.md 4.4).")
    print(f"{'FAIL' if failed else 'PASS'}: {len(computed) - len(failed)} of {len(computed)} conditions match the store.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
