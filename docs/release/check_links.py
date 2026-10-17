"""Dead-link + stale-placeholder check for release documents (Track C, step 10).

Usage::

    python docs/release/check_links.py README.md LICENSING.md CITATION.cff \
        docs/DATASHEET.md examples/README.md docs/paper/latex/main_long.tex \
        [--placeholder-ok] [--legacy-id-ok] [--timeout 20]

Extracts every http(s) URL and bare DOI (10.xxxx/...) from the given files, issues a
HEAD (falling back to GET) and reports the status. Also flags release placeholders
that must be gone before anything is public (:func:`find_placeholders`, shared with
``trackc_hf_steps.py card`` and ``check_public_tree.py``): ``TODO-RELEASE-LINKS``,
``[[...]]`` tokens, ``[... inserted at release]``, ``[URL]``, ``[PLANNED]``,
``PRIVATE STAGING``, upper-case angle-bracket tokens such as ``<HF_DATASET_ID>``,
``<CODE_REPO_URL>`` and ``<DOI>``, dates like ``2026-XX-XX``, ``NNNN`` (placeholder
DOIs and ids are reported, never skipped), and the private staging id
``docrobust-corrupted-core`` (allowed only with ``--legacy-id-ok``, for the changelog
line that documents the rename).

Exit 0 = every link resolves (2xx/3xx) and no placeholder remains; 1 = at least one
dead link or leftover placeholder; 2 = usage error. Stdlib only; no token needed.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL_RE = re.compile(r"https?://[^\s<>\"'`\\\]\)\}]+")
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>\]\)\}]+)")
PLACEHOLDERS = [
    "TODO-RELEASE-LINKS",
    "[[",
    "inserted at release]",
    "[URL]",
    "[PLANNED]",
    "PRIVATE STAGING",
    "NNNN",
]
PLACEHOLDER_RES = [
    re.compile(r"<[A-Z][A-Z0-9_]{2,}>"),  # <HF_DATASET_ID>, <CODE_REPO_URL>, <DOI>, ...
    re.compile(r"\b\d{4}-XX-XX\b"),        # undated release dates
]
LEGACY_ID = "docrobust-corrupted-core"
TRAILING = ".,;:)]}\\"


def find_placeholders(text: str, *, legacy_id_ok: bool = False) -> list[tuple[int, str]]:
    """``(line number, token)`` for every release placeholder in ``text``."""
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for tok in PLACEHOLDERS:
            if tok in line:
                hits.append((lineno, tok))
        for rx in PLACEHOLDER_RES:
            hits.extend((lineno, m.group(0)) for m in rx.finditer(line))
        if LEGACY_ID in line and not legacy_id_ok:
            hits.append((lineno, LEGACY_ID))
    return hits


def _clean(url: str) -> str:
    # LaTeX \url{...}/\href{...} leave a trailing brace; prose leaves punctuation.
    url = url.rstrip(TRAILING)
    while url.endswith("}"):
        url = url[:-1]
    return url


def probe(url: str, timeout: float) -> tuple[bool, str]:
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "degradis-release-linkcheck/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400, str(resp.status)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 405, 501):  # HEAD refused - try GET
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "degradis-release-linkcheck/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return 200 <= resp.status < 400, f"{resp.status} (GET)"
            except urllib.error.HTTPError as exc2:
                return False, str(exc2.code)
            except Exception as exc2:  # noqa: BLE001
                return False, f"{type(exc2).__name__}"
        return False, str(exc.code)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="check_links.py", description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--placeholder-ok", action="store_true",
                    help="report placeholders as WARN instead of FAIL (pre-release dry runs)")
    ap.add_argument("--legacy-id-ok", action="store_true",
                    help=f"allow the private staging id '{LEGACY_ID}' (changelog/rename note)")
    args = ap.parse_args(argv)

    urls: dict[str, set[str]] = {}
    placeholder_hits: list[str] = []
    for f in args.files:
        if not f.is_file():
            print(f"error: {f} is not a file", file=sys.stderr)
            return 2
        text = f.read_text(encoding="utf-8", errors="replace")
        placeholder_hits.extend(f"{f}:{lineno}: {tok}"
                                for lineno, tok in find_placeholders(text, legacy_id_ok=args.legacy_id_ok))
        for m in URL_RE.finditer(text):
            urls.setdefault(_clean(m.group(0)), set()).add(str(f))
        for m in DOI_RE.finditer(text):
            doi = _clean(m.group(1))
            if "[[" in doi or "NNNN" in doi:
                continue  # already reported by find_placeholders
            urls.setdefault(f"https://doi.org/{doi}", set()).add(str(f))

    dead = 0
    for url in sorted(urls):
        if "[[" in url or "NNNN" in url or "example." in url:
            continue  # placeholders are reported above; example.* hosts are documentation
        ok, status = probe(url, args.timeout)
        print(f"{'OK  ' if ok else 'DEAD'} {status:>10s}  {url}   <- {', '.join(sorted(urls[url]))}")
        if not ok:
            dead += 1

    print(f"\nlinks: {len(urls)} checked, {dead} dead")
    if placeholder_hits:
        level = "WARN" if args.placeholder_ok else "FAIL"
        print(f"placeholders ({level}): {len(placeholder_hits)}")
        for h in placeholder_hits:
            print(f"  {h}")
    bad = dead > 0 or (placeholder_hits and not args.placeholder_ok)
    print("RESULT:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
