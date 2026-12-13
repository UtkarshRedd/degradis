"""Update the released public repository with one normal commit (no rewrite, no force-push).

The public repository was built as one commit by ``build_public_tree.py`` and published with the tag
v1.0.0. Later changes go out as ordinary commits on top of it:

  1. ``build_public_tree.py`` builds a fresh tree from private HEAD into ``--stage``: the same allowlist,
     pseudonymized copies and transforms as the release, and the same refusals (an allowlisted path that
     is untracked or differs from HEAD stops it);
  2. the public repository must be on main with a clean working tree. Its files are made equal to the
     staged tree: changed and new files are copied, files that left the allowlist are removed, and file
     modes follow the private repository;
  3. one commit with the public identity and a UTC date (now, or ``--date``);
  4. checks: the new commit's tree equals the staged tree (every path, mode and blob id), its only parent
     is the previous HEAD, and ``check_public_tree.py --history`` passes.

It never pushes and never adds a remote. Publishing is a separate step that needs the author's go:
``git -C release_bundle/public_repo push https://github.com/utkarsh-lal/degradis.git main``.

Usage (from the repository root)::

    .venv/Scripts/python.exe docs/release/public_update.py --message "Leaderboard" [--date 2026-12-13T12:00:00+00:00]
        [--repo release_bundle/public_repo] [--stage release_bundle/public_stage]
        [--allowlist docs/release/public_allowlist.txt] [--overlay release_bundle/public_tree]

Exit codes: 0 = committed and checked, or nothing to commit; 1 = a check failed after the commit (the
commit stays for inspection; ``git reset --hard HEAD~1`` in the public repository undoes it before any
push); 2 = refused before committing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PUBLIC_NAME = "Utkarsh Lal"
PUBLIC_EMAIL = "utkarsh.lal.official1@gmail.com"
SCRIPT_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}


def git(repo: Path, *args: str, env: dict | None = None, check: bool = True) -> str:
    proc = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", *args], cwd=str(repo),
                          capture_output=True, env=env)
    if check and proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:3])} failed in {repo}: "
                         f"{proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout.decode("utf-8")


def tree_of(repo: Path) -> dict[str, tuple[str, str]]:
    """path -> (mode, blob id) of HEAD."""
    out = {}
    for rec in git(repo, "ls-tree", "-r", "-z", "HEAD").split("\0"):
        if rec:
            meta, path = rec.split("\t", 1)
            mode, _kind, sha = meta.split()
            out[path] = (mode, sha)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="public_update.py", description=__doc__.splitlines()[0])
    ap.add_argument("--message", required=True, help="the commit message (it is scanned like every file)")
    ap.add_argument("--date", default=None, help="author and committer date, UTC (+00:00); default: now")
    ap.add_argument("--repo", default="release_bundle/public_repo")
    ap.add_argument("--stage", default="release_bundle/public_stage")
    ap.add_argument("--allowlist", default="docs/release/public_allowlist.txt")
    ap.add_argument("--overlay", default="release_bundle/public_tree")
    args = ap.parse_args(argv)

    date = args.date or dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    if not date.endswith("+00:00"):
        print("refused: --date must be UTC (+00:00)", file=sys.stderr)
        return 2
    pub = (REPO / args.repo).resolve()
    stage = (REPO / args.stage).resolve()
    if not (pub / ".git").is_dir():
        print(f"refused: {pub} is not a git repository", file=sys.stderr)
        return 2
    if git(pub, "symbolic-ref", "-q", "HEAD", check=False).strip() != "refs/heads/main":
        print("refused: the public repository is not on main", file=sys.stderr)
        return 2
    if git(pub, "status", "--porcelain", "--untracked-files=all").strip():
        print("refused: the public repository has uncommitted changes", file=sys.stderr)
        return 2
    if git(pub, "remote").strip():
        print("refused: the public repository has a remote configured (push with an explicit URL)", file=sys.stderr)
        return 2
    old_head = git(pub, "rev-parse", "HEAD").strip()

    # 1. a fresh build of the allowlist from private HEAD (same refusals as the release build)
    build = [sys.executable, "-B", str(HERE / "build_public_tree.py"), "--out", args.stage, "--force", "--no-scan",
             "--allowlist", args.allowlist, "--overlay", args.overlay]
    rc = subprocess.run(build, cwd=str(REPO), env=SCRIPT_ENV).returncode
    if rc != 0:
        print(f"refused: build_public_tree.py exited {rc}", file=sys.stderr)
        return 2
    want = tree_of(stage)
    have = tree_of(pub)

    # 2. make the public files equal to the staged ones
    added = sorted(p for p in want if p not in have)
    changed = sorted(p for p in want if p in have and have[p][1] != want[p][1])
    modes = sorted(p for p in want if p in have and have[p][1] == want[p][1] and have[p][0] != want[p][0])
    removed = sorted(p for p in have if p not in want)
    if not (added or changed or modes or removed):
        print(f"nothing to commit: the public repository already equals private HEAD's public tree ({len(want)} files)")
        return 0
    for p in added + changed:
        dest = pub / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stage / p, dest)
    if removed:
        git(pub, "rm", "-q", "--", *removed)
    git(pub, "add", "-A")
    for p in added + changed + modes:
        git(pub, "update-index", "--chmod=" + ("+x" if want[p][0] == "100755" else "-x"), "--", p)

    # 3. one commit, public identity, UTC date
    env = {**os.environ, "GIT_AUTHOR_NAME": PUBLIC_NAME, "GIT_AUTHOR_EMAIL": PUBLIC_EMAIL,
           "GIT_COMMITTER_NAME": PUBLIC_NAME, "GIT_COMMITTER_EMAIL": PUBLIC_EMAIL,
           "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    git(pub, "-c", "commit.gpgsign=false", "commit", "-q", "-m", args.message, env=env)
    new_head = git(pub, "rev-parse", "HEAD").strip()

    # 4. checks
    problems = []
    if tree_of(pub) != want:
        problems.append("the new commit's tree differs from the staged build")
    if git(pub, "rev-list", "--parents", "-n", "1", "HEAD").split()[1:] != [old_head]:
        problems.append("the new commit's only parent is not the previous HEAD")
    print(f"public commit {new_head[:12]} on {old_head[:12]} ({date}): "
          f"{len(added)} added, {len(changed)} changed, {len(modes)} mode changes, {len(removed)} removed")
    for label, paths in (("added", added), ("changed", changed), ("mode", modes), ("removed", removed)):
        for p in paths:
            print(f"  {label:8s} {p}")
    scan = [sys.executable, "-B", str(HERE / "check_public_tree.py"), str(pub), "--allowlist",
            str(REPO / args.allowlist), "--history"]
    allow_emails = HERE / "scan_allow_emails.txt"  # private: upstream addresses only
    if allow_emails.is_file():
        scan += ["--allow-emails", str(allow_emails)]
    scan_rc = subprocess.run(scan, env=SCRIPT_ENV).returncode
    print(f"check_public_tree.py --history exit code: {scan_rc}")
    for p in problems:
        print(f"FAIL: {p}")
    ok = not problems and scan_rc == 0
    print("RESULT:", "PASS" if ok else "FAIL", "(nothing was pushed)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
