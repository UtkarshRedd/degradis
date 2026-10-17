"""Build the public code repository as ONE commit in a fresh folder (release plan, Phase 2 steps 7, 13, 14).

The public repository must never share an object with the private one: pushing the private history,
a branch of it or a tag on one of its commits would publish everything that was ever committed. So
this script does not create an orphan branch inside the private repository. It builds a brand-new
repository from scratch:

  1. reads the allowlist (``docs/release/public_allowlist.txt``: one repo-relative path per line);
  2. refuses unless every listed path is tracked and unmodified at HEAD (the export is what was reviewed);
  3. exports those paths from HEAD (``git archive``, LF line endings) into ``--out``;
  4. swaps in the pseudonymized copies (``docs/release/PSEUDONYMIZATION_MANIFEST*.json``): a file is
     replaced only when the exported blob has the manifest's private SHA-256 and the staged copy under
     ``--overlay`` has its public SHA-256;
  5. applies the public transforms: comments stripped from the paper sources (``.tex``; the same
     function as the arXiv package) and loader-tier rows removed from ``docs/calibration/ocr_clean.jsonl``
     (only subsets the registry marks redistributable keep their OCR text);
  6. ``git init -b main`` in ``--out`` and one commit with the public identity set on the command line
     ("Utkarsh Lal" <utkarsh.lal.official1@gmail.com>), author and committer dates in UTC (``--date``);
  7. checks the result (one commit, no parent, no remote, file set == allowlist) and, when it exists,
     runs ``docs/release/check_public_tree.py`` on it.

It never adds a remote and never pushes. Publishing is a separate step that needs the author's go.

Usage (from the repository root)::

    .venv/Scripts/python.exe docs/release/build_public_tree.py [--out release_bundle/public_repo]
        [--allowlist docs/release/public_allowlist.txt] [--overlay release_bundle/public_tree]
        [--date 2026-10-17T00:00:00+00:00] [--message "Degradis v1.0.0"] [--force] [--no-scan]

Exit codes: 0 = built and checked; 1 = a check failed (the folder is left for inspection);
2 = refused before building (dirty or untracked allowlisted path, bad overlay, existing --out).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_arxiv_package import strip_comments  # noqa: E402

PUBLIC_NAME = "Utkarsh Lal"
PUBLIC_EMAIL = "utkarsh.lal.official1@gmail.com"
OCR_TEXT = "docs/calibration/ocr_clean.jsonl"


def git(*args: str, cwd: Path = REPO, env: dict | None = None, binary: bool = False):
    proc = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args], cwd=str(cwd),
                          capture_output=True, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:3])} failed: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout if binary else proc.stdout.decode("utf-8")


def read_allowlist(path: Path) -> list[str]:
    lines = path.read_bytes().decode("utf-8").replace("\r", "").split("\n")
    paths = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    if len(set(paths)) != len(paths):
        raise SystemExit("the allowlist lists a path twice")
    return sorted(paths)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pseudonymized_entries() -> dict[str, dict]:
    """rel path -> manifest entry (private_sha256, public_sha256), over every manifest; verified ones only."""
    out: dict[str, dict] = {}
    for man_path in sorted((REPO / "docs" / "release").glob("PSEUDONYMIZATION_MANIFEST*.json")):
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if not man.get("verified"):
            raise SystemExit(f"{man_path.name} is not verified")
        files = dict(man.get("files", {}))
        files.update((man.get("matrix_sidecars") or {}).get("files", {}))
        for rel, entry in files.items():
            if entry.get("verification", "ok") != "ok":
                raise SystemExit(f"{man_path.name}: {rel} did not verify")
            if rel in out and out[rel]["public_sha256"] != entry["public_sha256"]:
                raise SystemExit(f"two manifests disagree about {rel}")
            out[rel] = {**entry, "manifest": man_path.name}
    return out


def redistributable_subsets(tree: Path) -> set[str]:
    """Subset keys the exported registry marks redistributable (run in a subprocess on the exported src/)."""
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); "
            "from docrobust.data import registry; "
            "print(json.dumps(sorted(s.key for s in registry.redistributable_subsets())))")
    # -B: no __pycache__ may be written into the tree being built (it would hold local paths)
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(tree / "src")], capture_output=True, text=True,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"})
    if proc.returncode != 0:
        raise SystemExit(f"cannot read the registry of the exported tree: {proc.stderr.strip()[-400:]}")
    return set(json.loads(proc.stdout))


def filter_ocr_text(data: bytes, keep: set[str]) -> tuple[bytes, int, int]:
    lines = data.decode("utf-8").splitlines(keepends=True)
    kept = [ln for ln in lines if ln.strip() and json.loads(ln)["subset"] in keep]
    return "".join(kept).encode("utf-8"), len([ln for ln in lines if ln.strip()]), len(kept)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="build_public_tree.py", description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="release_bundle/public_repo")
    ap.add_argument("--allowlist", default="docs/release/public_allowlist.txt")
    ap.add_argument("--overlay", default="release_bundle/public_tree")
    ap.add_argument("--date", default="2026-10-17T00:00:00+00:00", help="author and committer date (UTC)")
    ap.add_argument("--message", default="Degradis v1.0.0")
    ap.add_argument("--force", action="store_true", help="delete an existing --out first")
    ap.add_argument("--no-scan", action="store_true", help="skip check_public_tree.py")
    args = ap.parse_args(argv)
    if not args.date.endswith("+00:00"):
        print("refused: --date must be UTC (+00:00)", file=sys.stderr)
        return 2

    out = (REPO / args.out).resolve()
    overlay = (REPO / args.overlay).resolve()
    if out == REPO or out in REPO.parents:
        print(f"refused: --out must be a new folder, not {out}", file=sys.stderr)
        return 2
    if REPO in out.parents:
        rc = subprocess.run(["git", "check-ignore", "-q", str(out.relative_to(REPO)) + "/"], cwd=str(REPO)).returncode
        if rc != 0:
            print(f"refused: {out} is inside the private repo but not git-ignored", file=sys.stderr)
            return 2
    if out.exists():
        if not args.force:
            print(f"refused: {out} exists (pass --force to rebuild it)", file=sys.stderr)
            return 2

        def _writable_then_retry(func, path, _exc):  # git marks its object files read-only on Windows
            os.chmod(path, stat.S_IWRITE)
            func(path)

        shutil.rmtree(out, onexc=_writable_then_retry)

    paths = read_allowlist(REPO / args.allowlist)
    head = git("rev-parse", "HEAD").strip()
    tree = {}  # path -> (mode, blob sha) at HEAD
    for rec in git("ls-tree", "-r", "-z", "HEAD", binary=True).decode("utf-8").split("\0"):
        if rec:
            meta, path = rec.split("\t", 1)
            mode, kind, sha = meta.split()
            tree[path] = (mode, sha)
    untracked = [p for p in paths if p not in tree]
    if untracked:
        print(f"refused: {len(untracked)} allowlisted path(s) not tracked at HEAD, e.g. {untracked[:5]}", file=sys.stderr)
        return 2
    odd = [p for p in paths if tree[p][0] not in ("100644", "100755")]
    if odd:
        print(f"refused: allowlisted paths that are not regular files: {odd[:5]}", file=sys.stderr)
        return 2
    wanted = set(paths)
    # content comparison with HEAD (staged or not); a file whose only change is its timestamp is not dirty
    dirty = [p for p in git("diff", "--name-only", "HEAD").splitlines() if p in wanted]
    if dirty:
        print("refused: allowlisted paths differ from HEAD (commit or revert first):\n" + "\n".join(dirty),
              file=sys.stderr)
        return 2

    # 3. export the HEAD blobs (the committed bytes; no working-tree file is read)
    out.mkdir(parents=True)
    batch = subprocess.run(["git", "cat-file", "--batch"], cwd=str(REPO), capture_output=True,
                           input="".join(tree[p][1] + "\n" for p in paths).encode("ascii"))
    if batch.returncode != 0:
        raise SystemExit("git cat-file --batch failed")
    buf, pos = batch.stdout, 0
    for p in paths:
        nl = buf.index(b"\n", pos)
        sha, kind, size = buf[pos:nl].decode("ascii").split()
        if sha != tree[p][1] or kind != "blob":
            raise SystemExit(f"cat-file returned {kind} {sha} for {p}")
        data = buf[nl + 1:nl + 1 + int(size)]
        pos = nl + 1 + int(size) + 1  # the blob is followed by a newline
        dest = out / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    exported = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    if exported != paths:
        raise SystemExit(f"export differs from the allowlist ({len(exported)} vs {len(paths)} files)")

    # 4. pseudonymized copies
    entries = pseudonymized_entries()
    swapped = []
    for rel in paths:
        if rel not in entries:
            continue
        e = entries[rel]
        blob = (out / rel).read_bytes()
        if sha256(blob) != e["private_sha256"]:
            raise SystemExit(f"{rel}: HEAD blob is not the file {e['manifest']} pseudonymized (re-run step 9)")
        staged = overlay / rel
        if not staged.is_file() or sha256(staged.read_bytes()) != e["public_sha256"]:
            raise SystemExit(f"{rel}: the staged public copy is missing or does not match {e['manifest']}")
        shutil.copyfile(staged, out / rel)
        swapped.append(rel)

    # 5. transforms
    transformed = []
    for rel in paths:
        if rel.endswith(".tex"):
            text = (out / rel).read_text(encoding="utf-8")
            clean = strip_comments(text)
            if clean != text:
                (out / rel).write_text(clean, encoding="utf-8", newline="\n")
                transformed.append(f"{rel} (comments stripped)")
    if OCR_TEXT in paths:
        keep = redistributable_subsets(out)
        data, n_all, n_kept = filter_ocr_text((out / OCR_TEXT).read_bytes(), keep)
        (out / OCR_TEXT).write_bytes(data)
        transformed.append(f"{OCR_TEXT} ({n_kept} of {n_all} rows kept: {', '.join(sorted(keep))})")

    # 6. one commit, public identity, UTC dates, no remote
    env = {**os.environ, "GIT_AUTHOR_NAME": PUBLIC_NAME, "GIT_AUTHOR_EMAIL": PUBLIC_EMAIL,
           "GIT_COMMITTER_NAME": PUBLIC_NAME, "GIT_COMMITTER_EMAIL": PUBLIC_EMAIL,
           "GIT_AUTHOR_DATE": args.date, "GIT_COMMITTER_DATE": args.date}
    git("init", "-q", "-b", "main", cwd=out)
    for key, value in (("user.name", PUBLIC_NAME), ("user.email", PUBLIC_EMAIL), ("core.autocrlf", "false"),
                       ("commit.gpgsign", "false"), ("tag.gpgsign", "false")):
        git("config", key, value, cwd=out)
    git("add", "-A", cwd=out, env=env)
    executables = [p for p in paths if tree[p][0] == "100755"]
    if executables:  # Windows checkouts lose the executable bit; restore the private repo's modes
        git("update-index", "--chmod=+x", "--", *executables, cwd=out)
    git("commit", "-q", "-m", args.message, cwd=out, env=env)

    # 7. checks
    problems = []
    revs = git("rev-list", "--all", cwd=out).split()
    if len(revs) != 1 or git("rev-list", "--parents", "-n", "1", "HEAD", cwd=out).split()[1:]:
        problems.append("the repository must hold exactly one parentless commit")
    ident = git("log", "-1", "--format=%an <%ae>|%cn <%ce>|%ai|%ci", cwd=out).strip().split("|")
    want = f"{PUBLIC_NAME} <{PUBLIC_EMAIL}>"
    if ident[0] != want or ident[1] != want:
        problems.append(f"identity is not the public one: {ident[:2]}")
    if not (ident[2].endswith("+0000") and ident[3].endswith("+0000")):
        problems.append("dates are not UTC")
    if git("remote", cwd=out).strip():
        problems.append("the repository has a remote")
    committed = sorted(git("ls-files", cwd=out).splitlines())
    if committed != paths:
        problems.append(f"committed files differ from the allowlist ({len(committed)} vs {len(paths)})")
    modes = {ln.split("\t", 1)[1]: ln.split()[0] for ln in git("ls-tree", "-r", "HEAD", cwd=out).splitlines()}
    wrong_mode = [p for p in paths if modes.get(p) != tree[p][0]]
    if wrong_mode:
        problems.append(f"file modes differ from the private repo: {wrong_mode[:5]}")
    commit = git("rev-parse", "HEAD", cwd=out).strip()

    print(f"public tree: {out}")
    print(f"from private HEAD {head[:12]}: {len(paths)} files; public commit {commit[:12]} "
          f"({ident[0]}, {ident[2]})")
    print(f"pseudonymized copies swapped in: {len(swapped)}")
    for t in transformed:
        print(f"transformed: {t}")
    scan_rc = 0
    scanner = REPO / "docs" / "release" / "check_public_tree.py"
    if not args.no_scan and scanner.is_file():
        scan_cmd = [sys.executable, "-B", str(scanner), str(out), "--allowlist", str(REPO / args.allowlist)]
        allow_emails = REPO / "docs" / "release" / "scan_allow_emails.txt"  # private: upstream addresses only
        if allow_emails.is_file():
            scan_cmd += ["--allow-emails", str(allow_emails)]
        scan_rc = subprocess.run(scan_cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1",
                                                "PYTHONDONTWRITEBYTECODE": "1"}).returncode
        print(f"check_public_tree.py exit code: {scan_rc}")
    elif not args.no_scan:
        print("WARN: docs/release/check_public_tree.py not found; scan not run")
    for p in problems:
        print(f"FAIL: {p}")
    ok = not problems and scan_rc == 0
    print("RESULT:", "PASS" if ok else "FAIL", "(nothing was pushed; no remote exists)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
