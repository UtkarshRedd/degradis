"""Path-scrubbed public copies of text files whose hashes are recorded (release plan, Phase 2 step 9).

Some analysis scripts carry an absolute default path with the Windows user name, and their SHA-256 is
recorded before their results existed (``docs/v1_1/PREREG_HASHES.txt``, the plan's notes). Editing them in
place would break those records. Instead this tool writes a public copy of each file in which only
user-profile path prefixes are replaced, and a manifest with both hashes, in the same schema as the
store pseudonymization (``degradis.pseudonymization_manifest.v1``). ``build_public_tree.py`` swaps the
copies in only when the private file still has the recorded private hash.

Replaced, and nothing else:
  C:\\Users\\<name>\\... and C:/Users/<name>/...   (also with doubled backslashes)  ->  <home>\\...
  /c/Users/<name>/...                                                            ->  <home>/...
  /home/<name>/...  (for example an upstream image path)                         ->  <home>/...
  C--Users-<name>-  (session folder names)                                       ->  C--Users-<user>-
The check: undoing nothing is needed; the copy must equal the private text with these substitutions,
and the copy must not contain the user name as a whole token.

Usage (from the repository root)::

    .venv/Scripts/python.exe docs/release/scrub_paths.py FILE [FILE ...] [--out release_bundle/public_tree]
        [--manifest docs/release/PSEUDONYMIZATION_MANIFEST_PATHS.json] [--force]

Exit codes: 0 written; 1 a check failed (nothing written); 2 refused (outputs exist without --force).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "degradis.pseudonymization_manifest.v1"
RULES = [
    (re.compile(r"[A-Za-z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+[^\\/\"'\s]+"), "<home>"),
    (re.compile(r"/c/Users/[^/\"'\s]+"), "<home>"),
    (re.compile(r"/home/[^/\"'\s<]+"), "<home>"),
    (re.compile(r"C--Users-[^-\s\"']+-"), "C--Users-<user>-"),
]


def scrub(text: str) -> tuple[str, int]:
    n = 0
    for rx, repl in RULES:
        text, k = rx.subn(repl, text)
        n += k
    return text, n


def user_tokens() -> set[str]:
    names = {os.environ.get("USERNAME", ""), Path.home().name}
    return {x for x in names if len(x) >= 3}


def whole_token(term: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scrub_paths.py", description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="release_bundle/public_tree")
    ap.add_argument("--manifest", default="docs/release/PSEUDONYMIZATION_MANIFEST_PATHS.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    out_root = REPO / args.out
    tokens = [whole_token(t) for t in user_tokens()]
    entries, staged, ok_all = {}, {}, True
    for rel in sorted(set(args.files)):
        rel = rel.replace("\\", "/")
        raw = (REPO / rel).read_bytes()
        text = raw.decode("utf-8")
        new, n = scrub(text)
        left = sum(len(t.findall(new)) for t in tokens)
        ok = n > 0 and left == 0
        msg = "ok" if ok else ("nothing to scrub" if n == 0 else f"{left} user-name tokens remain")
        ok_all &= ok
        staged[rel] = new.encode("utf-8")
        entries[rel] = {"private_sha256": sha256(raw), "public_sha256": sha256(staged[rel]), "records": None,
                        "replacements": {"identifier_tokens": 0, "path_prefixes": n}, "verification": msg}
        print(f"{'OK ' if ok else 'FAIL'} {rel}: {n} path prefixes -> {msg}")
    if not ok_all:
        print("FAIL: nothing was written")
        return 1
    manifest = {
        "schema": SCHEMA,
        "rule": {"paths": "user-profile prefixes of absolute paths become '<home>' (C:\\\\Users\\\\<name>, C:/Users/<name>, "
                          "/c/Users/<name>); session folder names C--Users-<name>- become C--Users-<user>-",
                 "everything_else": "byte-identical"},
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "files": entries,
        "verified": True,
    }
    targets = [out_root / rel for rel in staged] + [REPO / args.manifest]
    existing = [t for t in targets if t.exists()]
    if existing and not args.force:
        print(f"refused: {len(existing)} output file(s) exist (pass --force)", file=sys.stderr)
        return 2
    for rel, data in staged.items():
        dest = out_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (REPO / args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"manifest: {args.manifest} ({len(entries)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
