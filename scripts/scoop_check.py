"""Pre-registered arXiv scoop monitor for DocRobust.

Runs the six pre-registered queries Q1-Q6 from docs/outreach/scoop_monitor.md
against the arXiv API (https://export.arxiv.org/api/query), restricted to the
categories of interest (cs.IR, cs.CV, cs.CL), windowed to the last
--since-days days of submissions (default 14, matching the spec's 2-week
overlap), deduped by arXiv id, and filtered against the known-priors
allowlist in docs/outreach/known_papers.json. Anything that survives is a NEW
candidate and is printed as a table (id, date, title, matched queries) for
human classification per the pre-committed decision rules (scoop_monitor.md
section 5). Classifications are logged in docs/outreach/scoop_log.md.

Usage:
    python scripts/scoop_check.py
    python scripts/scoop_check.py --since-days 30
    python scripts/scoop_check.py --json-out docs/outreach/scoop_runs/2026-07-08.json
    python scripts/scoop_check.py --add-known 2607.12345 "adjacent: OCR-only robustness, no retrieval"

Stdlib-only by design (urllib + xml.etree) so it runs in any Python without
touching the project's pinned scientific stack. Politeness contract: exactly
one request per query, 3 s delay between requests, max 100 results each.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KNOWN_PAPERS_PATH = REPO_ROOT / "docs" / "outreach" / "known_papers.json"

API_URL = "https://export.arxiv.org/api/query"
# scoop_monitor.md section 1: "Categories of interest: cs.IR, cs.CV, cs.CL."
CATEGORY_FILTER = "(cat:cs.IR OR cat:cs.CV OR cat:cs.CL)"
MAX_RESULTS = 100
REQUEST_DELAY_S = 3.0
USER_AGENT = (
    "docrobust-scoop-check/1.0 (pre-registered weekly arXiv monitor; "
    "single request per query, 3s spacing)"
)

ATOM_NS = "{http://www.w3.org/2005/Atom}"

# The six pre-registered queries, wording verbatim from
# docs/outreach/scoop_monitor.md section 1 (registered 2026-07-01).
# Q1-Q3 are the kill-shot queries; Q4-Q6 catch adjacent framings.
QUERIES = [
    {
        "id": "Q1",
        "coverage": "Visual document retrieval robustness",
        "query": (
            'all:"visual document retrieval" AND (all:robustness OR '
            "all:corruption OR all:degradation OR all:perturbation)"
        ),
    },
    {
        "id": "Q2",
        "coverage": "ColPali/ColQwen family robustness",
        "query": (
            '(all:ColPali OR all:ColQwen OR all:ColSmol OR all:"late '
            'interaction retrieval") AND (all:robustness OR all:corruption '
            "OR all:degraded OR all:noise)"
        ),
    },
    {
        "id": "Q3",
        "coverage": "ViDoRe under degradation",
        "query": (
            "all:ViDoRe AND (all:corruption OR all:degradation OR "
            "all:robustness OR all:perturbed OR all:noisy)"
        ),
    },
    {
        "id": "Q4",
        "coverage": "Document image retrieval benchmarks",
        "query": (
            'all:"document image" AND all:retrieval AND all:benchmark AND '
            "(all:robust OR all:corrupted OR all:degraded OR all:scanned)"
        ),
    },
    {
        "id": "Q5",
        "coverage": "Corruption benchmarks for document AI",
        "query": (
            '(all:"document understanding" OR all:"document AI") AND '
            '(all:"corruption benchmark" OR all:"robustness benchmark" OR '
            'all:"severity level")'
        ),
    },
    {
        "id": "Q6",
        "coverage": "OCR-vs-visual RAG degradation",
        "query": (
            '(all:"retrieval-augmented generation" OR all:RAG) AND all:OCR '
            'AND (all:degradation OR all:"scan quality" OR '
            'all:"document quality")'
        ),
    },
]


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without network)
# ---------------------------------------------------------------------------

def strip_version(raw_id: str) -> str:
    """'http://arxiv.org/abs/2505.05666v2' or '2505.05666v2' -> '2505.05666'."""
    tail = raw_id.rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"v\d+$", "", tail)


def build_query_url(query: str, max_results: int = MAX_RESULTS, start: int = 0) -> str:
    """arXiv API URL for one pre-registered query + the category filter."""
    search_query = f"({query}) AND {CATEGORY_FILTER}"
    params = urllib.parse.urlencode(
        {
            "search_query": search_query,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "start": start,
            "max_results": max_results,
        },
        quote_via=urllib.parse.quote,
    )
    return f"{API_URL}?{params}"


def _text(elem: ET.Element | None) -> str:
    if elem is None or elem.text is None:
        return ""
    return " ".join(elem.text.split())  # collapse Atom's hard-wrapped whitespace


def _parse_ts(value: str) -> datetime:
    """Atom timestamp '2026-07-03T17:59:04Z' -> aware UTC datetime."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_feed(xml_data: bytes | str) -> list[dict]:
    """Parse an arXiv API Atom feed into entry dicts.

    Keys: id (versionless), version_id, title, summary, published (datetime,
    UTC), updated (datetime, UTC), categories (list[str]), authors (list[str]).
    """
    root = ET.fromstring(xml_data)
    entries = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        raw_id = _text(entry.find(f"{ATOM_NS}id"))
        if not raw_id:
            continue  # arXiv returns an id-less 'entry' for malformed queries
        published = _text(entry.find(f"{ATOM_NS}published"))
        updated = _text(entry.find(f"{ATOM_NS}updated"))
        entries.append(
            {
                "id": strip_version(raw_id),
                "version_id": raw_id.rstrip("/").rsplit("/", 1)[-1],
                "title": _text(entry.find(f"{ATOM_NS}title")),
                "summary": _text(entry.find(f"{ATOM_NS}summary")),
                "published": _parse_ts(published) if published else None,
                "updated": _parse_ts(updated) if updated else None,
                "categories": [
                    c.get("term", "")
                    for c in entry.findall(f"{ATOM_NS}category")
                    if c.get("term")
                ],
                "authors": [
                    _text(a.find(f"{ATOM_NS}name"))
                    for a in entry.findall(f"{ATOM_NS}author")
                ],
            }
        )
    return entries


def entries_in_window(
    entries: list[dict], since_days: int, now: datetime | None = None
) -> list[dict]:
    """Keep entries submitted (Atom <published>) within the last since_days."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=since_days)
    return [e for e in entries if e["published"] is not None and e["published"] >= cutoff]


def merge_candidates(per_query: list[tuple[str, list[dict]]]) -> dict[str, dict]:
    """Dedupe entries across queries; record which queries matched each id."""
    merged: dict[str, dict] = {}
    for query_id, entries in per_query:
        for entry in entries:
            slot = merged.setdefault(entry["id"], {**entry, "matched_queries": []})
            if query_id not in slot["matched_queries"]:
                slot["matched_queries"].append(query_id)
    return merged


def load_known(path: Path) -> dict[str, str]:
    """Allowlist as {arxiv_id: one-line reason}. Missing file -> empty."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    papers = data.get("papers", data) if isinstance(data, dict) else {}
    return {strip_version(k): str(v) for k, v in papers.items()}


def filter_known(
    candidates: dict[str, dict], known: dict[str, str]
) -> tuple[dict[str, dict], list[str]]:
    """Split merged candidates into (new, filtered-as-known ids)."""
    new = {k: v for k, v in candidates.items() if k not in known}
    filtered = sorted(k for k in candidates if k in known)
    return new, filtered


def add_known_paper(path: Path, arxiv_id: str, reason: str) -> str:
    """Append one id+reason to the allowlist file; returns the stored id."""
    stored_id = strip_version(arxiv_id)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected allowlist shape in {path}")
        if "papers" not in data:  # tolerate a flat {id: reason} mapping
            data = {"papers": data}
    else:
        data = {"papers": {}}
    data["papers"][stored_id] = reason
    data["updated"] = date.today().isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stored_id


def format_table(candidates: dict[str, dict]) -> str:
    """Fixed-width table of NEW candidates: id, date, matched queries, title."""
    if not candidates:
        return "No new candidates."
    rows = sorted(
        candidates.values(),
        key=lambda e: e["published"] or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    lines = [
        f"{'ARXIV ID':<14} {'SUBMITTED':<10} {'QUERIES':<12} TITLE",
        f"{'-' * 14} {'-' * 10} {'-' * 12} {'-' * 60}",
    ]
    for e in rows:
        published = e["published"].date().isoformat() if e["published"] else "?"
        queries = ",".join(e["matched_queries"])
        title = e["title"] if len(e["title"]) <= 78 else e["title"][:75] + "..."
        lines.append(f"{e['id']:<14} {published:<10} {queries:<12} {title}")
    return "\n".join(lines)


def _serialize_entry(entry: dict) -> dict:
    out = dict(entry)
    for key in ("published", "updated"):
        if isinstance(out.get(key), datetime):
            out[key] = out[key].isoformat()
    return out


# ---------------------------------------------------------------------------
# Network + orchestration
# ---------------------------------------------------------------------------

def fetch_url(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def run_queries(
    since_days: int,
    fetch=fetch_url,
    delay_s: float = REQUEST_DELAY_S,
    now: datetime | None = None,
    max_results: int = MAX_RESULTS,
) -> tuple[dict[str, dict], list[dict]]:
    """Run all six queries. Returns (merged candidates, per-query metadata)."""
    now = now or datetime.now(timezone.utc)
    per_query: list[tuple[str, list[dict]]] = []
    query_meta: list[dict] = []
    for i, q in enumerate(QUERIES):
        if i:
            time.sleep(delay_s)  # politeness: 3 s between the 6 requests
        url = build_query_url(q["query"], max_results=max_results)
        error = None
        entries: list[dict] = []
        try:
            entries = parse_feed(fetch(url))
        except Exception as exc:  # log per-query failure, keep going
            error = f"{type(exc).__name__}: {exc}"
        windowed = entries_in_window(entries, since_days, now=now)
        per_query.append((q["id"], windowed))
        query_meta.append(
            {
                "id": q["id"],
                "coverage": q["coverage"],
                "query": q["query"],
                "url": url,
                "fetched": len(entries),
                "in_window": len(windowed),
                "error": error,
            }
        )
    return merge_candidates(per_query), query_meta


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="DocRobust pre-registered arXiv scoop monitor "
        "(docs/outreach/scoop_monitor.md)."
    )
    parser.add_argument(
        "--since-days",
        type=int,
        default=14,
        help="submission window in days (default 14: 2-week overlap per the spec)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="write the full run record (queries, counts, candidates + abstracts) here",
    )
    parser.add_argument(
        "--add-known",
        nargs=2,
        metavar=("ARXIV_ID", "REASON"),
        help="append an id + one-line reason to the allowlist and exit",
    )
    parser.add_argument(
        "--known-file",
        type=Path,
        default=KNOWN_PAPERS_PATH,
        help="allowlist path (default docs/outreach/known_papers.json)",
    )
    args = parser.parse_args(argv)

    if args.add_known:
        arxiv_id, reason = args.add_known
        stored = add_known_paper(args.known_file, arxiv_id, reason)
        print(f"Added {stored} to {args.known_file}: {reason}")
        return 0

    known = load_known(args.known_file)
    run_started = datetime.now(timezone.utc)
    candidates, query_meta = run_queries(args.since_days, now=run_started)
    new, filtered_ids = filter_known(candidates, known)

    print(f"DocRobust scoop check — {run_started.date().isoformat()} "
          f"(window: last {args.since_days} days)")
    print(f"Allowlist: {len(known)} known ids ({args.known_file})")
    for meta in query_meta:
        status = f"ERROR ({meta['error']})" if meta["error"] else (
            f"{meta['fetched']} fetched, {meta['in_window']} in window"
        )
        print(f"  {meta['id']} [{meta['coverage']}]: {status}")
    print(f"Unique in-window ids: {len(candidates)}; "
          f"filtered as known: {len(filtered_ids)}"
          + (f" ({', '.join(filtered_ids)})" if filtered_ids else ""))
    print()
    print(format_table(new))

    if args.json_out:
        record = {
            "run_date": run_started.isoformat(),
            "since_days": args.since_days,
            "window_start": (run_started - timedelta(days=args.since_days)).isoformat(),
            "queries": query_meta,
            "known_file": str(args.known_file),
            "known_count": len(known),
            "filtered_known_ids": filtered_ids,
            "new_candidates": [
                _serialize_entry(e)
                for e in sorted(
                    new.values(),
                    key=lambda e: e["published"]
                    or datetime.min.replace(tzinfo=timezone.utc),
                    reverse=True,
                )
            ],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\nRun record written to {args.json_out}")

    errors = [m for m in query_meta if m["error"]]
    if errors:
        print(f"\nWARNING: {len(errors)}/6 queries failed — "
              "this run is NOT a valid null result.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
