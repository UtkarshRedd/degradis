"""Live license audit for DocRobust registry subsets (W1 gate; re-runnable drift check).

For every registry subset with an ``hf_repo``, fetches from the Hugging Face Hub:
- live license tag(s) from the dataset card metadata,
- the full raw dataset card markdown (YAML frontmatter + body),
- the current revision SHA and lastModified timestamp,
- gated status and download count.

Evidence is written per repo to ``<out-dir>/<repo_sanitized>.json`` (structured
metadata) and ``<out-dir>/<repo_sanitized>.card.md`` (raw card snapshot), plus a
machine-readable ``<out-dir>/audit_summary.json``. A comparison table
(registry-expected license_tag vs live tag, MATCH/MISMATCH per subset) is printed
to stdout. Exit code is nonzero if any subset mismatches or errors.

Re-run for drift checks with a fresh dated out-dir, e.g.::

    python scripts/license_audit.py --out-dir audit/2026-08-01
    python scripts/license_audit.py --out-dir audit/2026-09-25 --subsets vidore_v3_finance_en realmmrag_finslides

``--subsets`` restricts the run to the named registry keys (default: every
HF-backed subset); the summary file then covers only those keys.

Match rule: the live tag set must equal exactly {registry license_tag}. Extra or
different live tags count as MISMATCH (drift worth a human look). This audits the
HF *tag* only; tag-vs-upstream-rights analysis lives in AUDIT.md / LICENSING.md.

Revision SHAs recorded here are candidates for the W4 pinning gate; this script
never writes to the registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import DatasetCard, HfApi
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

# Make the registry importable when the package is not pip-installed.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from docrobust.data.registry import SUBSETS, SubsetSpec  # noqa: E402


def sanitize_repo_id(repo_id: str) -> str:
    """vidore/docvqa_test_subsampled -> vidore__docvqa_test_subsampled"""
    return repo_id.replace("/", "__")


def normalize_license_tags(raw: object) -> list[str]:
    """Card 'license' metadata may be a string, a list, or absent."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw.strip().lower()]
    if isinstance(raw, (list, tuple)):
        return sorted({str(t).strip().lower() for t in raw})
    return [str(raw).strip().lower()]


def audit_one(api: HfApi, spec: SubsetSpec, out_dir: Path) -> dict:
    """Fetch live metadata + card for one subset, write evidence files, return summary row."""
    assert spec.hf_repo is not None
    repo_id = spec.hf_repo
    sanitized = sanitize_repo_id(repo_id)
    audited_at = datetime.now(timezone.utc).isoformat()

    row: dict = {
        "subset_key": spec.key,
        "hf_repo": repo_id,
        "tier": spec.tier,
        "registry_expected_license_tag": spec.license_tag,
        "audited_at": audited_at,
        "status": "error",
        "live_license_tags": None,
        "revision_sha": None,
        "last_modified": None,
        "gated": None,
        "downloads": None,
        "verdict": "ERROR",
        "error": None,
    }

    try:
        info = api.dataset_info(repo_id)
    except (RepositoryNotFoundError, HfHubHTTPError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    # --- license tags: prefer card_data['license']; fall back to 'license:*' repo tags
    card_data_dict: dict = {}
    if info.card_data is not None:
        try:
            card_data_dict = info.card_data.to_dict()
        except Exception:  # pragma: no cover - defensive
            card_data_dict = {}
    live_tags = normalize_license_tags(card_data_dict.get("license"))
    tag_derived = sorted(
        {t.split(":", 1)[1].lower() for t in (info.tags or []) if t.startswith("license:")}
    )
    if not live_tags:
        live_tags = tag_derived

    # --- full raw card (frontmatter + body)
    card_markdown: str | None = None
    card_error: str | None = None
    try:
        card = DatasetCard.load(repo_id)
        card_markdown = str(card)
    except Exception as exc:  # card missing README is possible, keep metadata evidence
        card_error = f"{type(exc).__name__}: {exc}"

    expected = spec.license_tag.strip().lower()
    match = live_tags == [expected]
    verdict = "MATCH" if match else "MISMATCH"

    row.update(
        status="ok",
        live_license_tags=live_tags,
        license_tags_from_repo_tags=tag_derived,
        revision_sha=info.sha,
        last_modified=info.last_modified.isoformat() if info.last_modified else None,
        gated=info.gated,
        downloads=info.downloads,
        likes=info.likes,
        verdict=verdict,
        error=card_error,
    )

    evidence = {
        **row,
        "private": info.private,
        "repo_tags": info.tags,
        "card_yaml": card_data_dict,
        "card_sha256": (
            hashlib.sha256(card_markdown.encode("utf-8")).hexdigest() if card_markdown else None
        ),
        "registry_upstream_note": spec.upstream_note,
        "registry_hf_revision_pinned": spec.hf_revision,
        "note": (
            "revision_sha is a candidate for the W4 pinning gate; "
            "this audit never edits the registry"
        ),
    }
    (out_dir / f"{sanitized}.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    if card_markdown is not None:
        (out_dir / f"{sanitized}.card.md").write_text(card_markdown, encoding="utf-8")

    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "audit" / datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        help="Directory for evidence files (default: <repo>/audit/<today-UTC>)",
    )
    parser.add_argument(
        "--subsets", nargs="+", default=None, metavar="KEY",
        help="registry subset keys to audit (default: every HF-backed subset)",
    )
    args = parser.parse_args(argv)

    keys = sorted(SUBSETS) if args.subsets is None else list(args.subsets)
    unknown = [k for k in keys if k not in SUBSETS]
    if unknown:
        parser.error(f"unknown --subsets entries {unknown}; known: {sorted(SUBSETS)}")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    rows: list[dict] = []
    skipped: list[str] = []
    for key in keys:
        spec = SUBSETS[key]
        if spec.hf_repo is None:
            why = "generated by Degradis, no upstream repo" if spec.generated is not None else "no hf_repo"
            skipped.append(f"{key} (tier={spec.tier}, {why})")
            continue
        rows.append(audit_one(api, spec, out_dir))

    summary = {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "rows": rows,
        "skipped_no_hf_repo": skipped,
    }
    (out_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    # --- comparison table
    headers = ["subset", "hf_repo", "expected", "live", "verdict", "sha[:12]", "last_modified", "gated", "downloads"]
    table_rows = []
    for r in rows:
        table_rows.append(
            [
                r["subset_key"],
                r["hf_repo"],
                r["registry_expected_license_tag"],
                ",".join(r["live_license_tags"]) if r["live_license_tags"] else "-",
                r["verdict"],
                (r["revision_sha"] or "-")[:12],
                (r["last_modified"] or "-")[:19],
                str(r["gated"]),
                str(r["downloads"]),
            ]
        )
    widths = [max(len(h), *(len(tr[i]) for tr in table_rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for tr in table_rows:
        print(fmt.format(*tr))
    if skipped:
        print("\nskipped (no hf_repo):", "; ".join(skipped))

    bad = [r for r in rows if r["verdict"] != "MATCH"]
    if bad:
        print(f"\nFAIL: {len(bad)} subset(s) not MATCH:", ", ".join(r["subset_key"] for r in bad))
        for r in bad:
            if r["error"]:
                print(f"  {r['subset_key']}: {r['error']}")
        return 1
    print(f"\nOK: all {len(rows)} audited subsets MATCH the registry license tags.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
