"""Track C — Hugging Face steps, one subcommand each, DRY-RUN BY DEFAULT.

Nothing here runs in Track B. Every mutating subcommand requires BOTH
``--execute`` and the environment variable ``DEGRADIS_TRACK_C_GO=1``; without them
the script only prints what it would do and the current state. Token: same contract
as ``scripts/hf_channel.py`` (``HF_TOKEN`` env, else ``.secrets/hf.env``); the value
is never printed.

Order (see docs/release/PUBLIC_RELEASE_PLAN.md, Phase 3):

    python docs/release/trackc_hf_steps.py audit                      # read-only state
    python docs/release/trackc_hf_steps.py archive-evidence           # read-only: commit history + file inventory
    python docs/release/trackc_hf_steps.py rename     [--execute]     # old id -> new id (redirect kept)
    python docs/release/trackc_hf_steps.py purge-ops  [--execute] [--mirror-root DIR]
                                                                      # delete _ops/ (one commit); refuses unless
                                                                      # the local mirror matches the inventory
    python docs/release/trackc_hf_steps.py drop-subset tabfquad [--execute] [--offline]
                                                                      # delete its images (one commit), keep its manifest
    python docs/release/trackc_hf_steps.py card PATH  [--execute]     # upload the final dataset card
    python docs/release/trackc_hf_steps.py squash     [--execute]     # super-squash history (purges _ops from history)
    python docs/release/trackc_hf_steps.py public     [--execute]     # private -> public
    python docs/release/trackc_hf_steps.py verify-public              # anonymous HTTP checks, no token

tabfquad is loader-only since 2026-09-25 (the per-image rights of its table crops could
not be established): ``drop-subset tabfquad`` deletes its 3,360 staged images
(``tabfquad/<corruption>/s<k>/*.jpg``) in one commit and keeps ``tabfquad/manifest.jsonl``
as a loader-tier manifest. Run it after ``purge-ops`` and before ``squash``, so the
squash also makes the deleted images unreachable through old revisions; ``public``
refuses while they are present. ``--offline`` prints the plan from the local build
manifest (``data_cache/shards_v1/tabfquad/manifest.jsonl``) with no token and no network.

Irreversible steps need a record first (risk check 2026-10-17). ``archive-evidence``
writes ``data_cache/_ops_mirror/hub_evidence_<head12>.json``: every commit (id, server
date, title), every ref, and every file (path, size, git blob id, LFS sha256). The hub's
commit dates are the only third-party timestamps of when the plan files and the pod
launch bundles existed; ``squash`` erases them, so ``squash`` and ``purge-ops`` refuse
without a record for the current head, and ``purge-ops`` also refuses unless every
``_ops/`` file of the record is in the local mirror with the same size and hash.
Simpler and safer alternative (recommended in the risk check): leave this staging repo
private and unsquashed as the archive, and publish from a fresh repo instead.

Exit codes: 0 ok / dry-run printed; 1 = hub error or post-condition failed; 2 = usage
or guard refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_channel  # noqa: E402  (load_token only)
from check_links import find_placeholders  # noqa: E402

OLD_ID = "utkarsh-lal/docrobust-corrupted-core"
NEW_ID = os.environ.get("DEGRADIS_HF_ID", "utkarsh-lal/degradis")
REPO_TYPE = "dataset"
REDIST = ("shiftproject", "tatdqa")
EXPECTED_JPG = {"shiftproject": 48_000, "tatdqa": 13_296}
# Staged subsets whose images leave the repo before the flip; <subset>/manifest.jsonl
# stays as a loader-tier manifest (seeds + decoded-pixel checksums). tabfquad:
# loader-only since 2026-09-25 (per-image rights of its table crops not established).
DROP = {"tabfquad": "loader-only since 2026-09-25"}
DROP_EXPECTED_JPG = {"tabfquad": 3_360}
LOCAL_SHARDS = _REPO_ROOT / "data_cache" / "shards_v1"  # the 2026-07-02 build (manifests)
GO_VAR = "DEGRADIS_TRACK_C_GO"
MIRROR_ROOT = _REPO_ROOT / "data_cache" / "_ops_mirror"  # holds _ops/... and the evidence records
EVIDENCE_SCHEMA = "degradis.hub_evidence.v1"
#: Top-level entries a public repo may hold besides the subsets and the card: the loader-tier manifests and the
#: look-alike set of the fresh repository (hf_fresh_repo.py).
PUBLIC_EXTRA_TOP = (".gitattributes", "README.md", "manifests", "lookalike")


def _api():
    from huggingface_hub import HfApi
    return HfApi(token=hf_channel.load_token())


def _guard(args) -> bool:
    """True when the caller may mutate; prints why not otherwise."""
    if not args.execute:
        print("[dry-run] pass --execute to perform this step")
        return False
    if os.environ.get(GO_VAR) != "1":
        print(f"[refused] set {GO_VAR}=1 (the author's explicit Track-C go) to execute", file=sys.stderr)
        return False
    return True


def _current_id(api) -> str:
    """Whichever of NEW_ID / OLD_ID exists (rename may or may not have happened)."""
    if api.repo_exists(NEW_ID, repo_type=REPO_TYPE):
        return NEW_ID
    if api.repo_exists(OLD_ID, repo_type=REPO_TYPE):
        return OLD_ID
    raise SystemExit(f"neither {NEW_ID} nor {OLD_ID} exists")


def _top_level(api, repo_id: str) -> dict[str, str]:
    out = {}
    for e in api.list_repo_tree(repo_id, repo_type=REPO_TYPE, recursive=False):
        out[e.path] = type(e).__name__
    return out


def _image_re(subset: str) -> re.Pattern[str]:
    """``<subset>/<corruption>/s<k>/<image_id>.jpg`` - the image files, never the manifest."""
    return re.compile(rf"{re.escape(subset)}/[^/]+/s\d+/[^/]+\.jpg")


def _has_image_dirs(api, repo_id: str, subset: str) -> bool:
    """True while ``<subset>/`` still holds corruption folders (git keeps no empty folder)."""
    return any(type(e).__name__ == "RepoFolder"
               for e in api.list_repo_tree(repo_id, path_in_repo=subset, repo_type=REPO_TYPE))


def _subset_files(api, repo_id: str, subset: str, revision: str | None = None) -> list[str]:
    return sorted(e.path for e in api.list_repo_tree(repo_id, path_in_repo=subset, recursive=True,
                                                     revision=revision, repo_type=REPO_TYPE)
                  if type(e).__name__ == "RepoFile")


def _local_image_paths(subset: str) -> list[str] | None:
    """Image paths of the local build manifest (``data_cache/shards_v1``); None if absent."""
    manifest = LOCAL_SHARDS / subset / "manifest.jsonl"
    if not manifest.is_file():
        return None
    with open(manifest, encoding="utf-8") as fh:
        return sorted(json.loads(line)["path"] for line in fh if line.strip())


def evidence_path(head: str) -> Path:
    return MIRROR_ROOT / f"hub_evidence_{head[:12]}.json"


def load_evidence(head: str) -> dict | None:
    """The evidence record for this hub head, or None."""
    p = evidence_path(head)
    if not p.is_file():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("schema") != EVIDENCE_SCHEMA or rec.get("head") != head:
        return None
    return rec


def _lfs_sha256(entry) -> str | None:
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    return getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)


def git_blob_id(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mirror_gaps(record: dict, mirror_root: Path, prefix: str = "_ops/") -> list[str]:
    """Every file of the record under ``prefix`` that the local mirror lacks or holds with another
    size or hash (LFS sha256 when the hub stores the file in LFS, else the git blob id)."""
    gaps = []
    for f in record["files"]:
        if not f["path"].startswith(prefix):
            continue
        local = mirror_root / f["path"]
        if not local.is_file():
            gaps.append(f"missing: {f['path']}")
            continue
        if local.stat().st_size != f["size"]:
            gaps.append(f"size differs: {f['path']}")
            continue
        if f.get("lfs_sha256"):
            if sha256_file(local) != f["lfs_sha256"]:
                gaps.append(f"sha256 differs: {f['path']}")
        elif f.get("blob_id") and git_blob_id(local) != f["blob_id"]:
            gaps.append(f"blob id differs: {f['path']}")
    return gaps


def _refs(api, repo_id: str) -> dict[str, list[str]]:
    refs = api.list_repo_refs(repo_id, repo_type=REPO_TYPE, include_pull_requests=True)
    # GitRefInfo: name ("main", "v1.0.0", ...) and ref ("refs/heads/main", "refs/pr/1", ...)
    return {kind: sorted((getattr(r, "name", None) or getattr(r, "ref", None) or str(r))
                         for r in (getattr(refs, kind, None) or []))
            for kind in ("branches", "tags", "converts", "pull_requests")}


def cmd_archive_evidence(args) -> int:
    """Read-only on the hub; writes the evidence record locally (see the module docstring)."""
    api = _api()
    rid = _current_id(api)
    info = api.dataset_info(rid)
    commits = api.list_repo_commits(rid, repo_type=REPO_TYPE)
    files = []
    for e in api.list_repo_tree(rid, repo_type=REPO_TYPE, recursive=True, expand=True):
        if type(e).__name__ != "RepoFile":
            continue
        files.append({"path": e.path, "size": e.size, "blob_id": e.blob_id, "lfs_sha256": _lfs_sha256(e)})
    record = {
        "schema": EVIDENCE_SCHEMA,
        "repo_id": rid,
        "head": info.sha,
        "private": info.private,
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "refs": _refs(api, rid),
        "commits": [{"id": c.commit_id, "created_at": c.created_at.isoformat(), "title": c.title}
                    for c in commits],
        "files": sorted(files, key=lambda f: f["path"]),
    }
    out = evidence_path(info.sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    n_ops = sum(1 for f in files if f["path"].startswith("_ops/"))
    print(f"[evidence] {rid} @ {info.sha[:12]}: {len(commits)} commits, {len(files):,} files "
          f"({n_ops:,} under _ops/) -> {out}")
    print("[evidence] keep this file with the offline mirror; copy both off this machine")
    return 0


def cmd_audit(args) -> int:
    api = _api()
    rid = _current_id(api)
    info = api.dataset_info(rid)
    top = _top_level(api, rid)
    print(f"repo={rid} private={info.private} sha={info.sha} last_modified={info.last_modified}")
    print("top-level:", ", ".join(f"{k} ({v})" for k, v in sorted(top.items())))
    unexpected = [k for k in top if k not in (*REDIST, *DROP, "README.md", ".gitattributes")]
    print("ops channel present:", "_ops" in top)
    for s, why in DROP.items():
        if s not in top:
            continue
        if _has_image_dirs(api, rid, s):
            print(f"{s}/: images to be dropped ({why}; `drop-subset {s}` before the squash); "
                  f"{s}/manifest.jsonl stays as a loader-tier manifest")
        else:
            print(f"{s}/: images dropped ({why}); only the loader-tier manifest remains")
    print("unexpected entries:", unexpected or "none")
    if args.count:
        files = api.list_repo_files(rid, repo_type=REPO_TYPE)
        for s in REDIST:
            n = sum(1 for f in files if f.startswith(s + "/") and f.endswith(".jpg"))
            print(f"  {s}: {n:,} jpg (expected {EXPECTED_JPG[s]:,}) "
                  f"{'OK' if n == EXPECTED_JPG[s] else 'MISMATCH'}")
        for s, why in DROP.items():
            pat = _image_re(s)
            n = sum(1 for f in files if pat.fullmatch(f))
            state = (f"to be dropped ({why}; {DROP_EXPECTED_JPG[s]:,} until `drop-subset {s}`, 0 after)"
                     if n else f"dropped ({why})")
            man = "present" if f"{s}/manifest.jsonl" in files else "MISSING"
            print(f"  {s}: {n:,} jpg - {state}; manifest.jsonl {man}")
        n_ops = sum(1 for f in files if f.startswith("_ops/"))
        print(f"  _ops files: {n_ops:,}")
    return 0


def cmd_rename(args) -> int:
    api = _api()
    if api.repo_exists(NEW_ID, repo_type=REPO_TYPE):
        print(f"[state] {NEW_ID} already exists.")
        if api.repo_exists(OLD_ID, repo_type=REPO_TYPE):
            print(f"[BLOCKED] both {OLD_ID} and {NEW_ID} exist: a B1 placeholder occupies the "
                  f"target name. move_repo cannot overwrite it. Delete the EMPTY placeholder "
                  f"first (verify it is empty!), then re-run.", file=sys.stderr)
            return 2
        print("[state] rename already done; nothing to do")
        return 0
    print(f"[plan] move_repo {OLD_ID} -> {NEW_ID} (repo_type={REPO_TYPE}); HF keeps a redirect from the old id")
    if not _guard(args):
        return 0
    api.move_repo(from_id=OLD_ID, to_id=NEW_ID, repo_type=REPO_TYPE)
    ok = api.repo_exists(NEW_ID, repo_type=REPO_TYPE)
    print("[post] new id exists:", ok)
    try:
        info = api.dataset_info(OLD_ID)  # follows the redirect when it works
        print("[post] old id resolves (redirect) to:", info.id)
    except Exception as exc:  # noqa: BLE001
        print("[post] old id lookup:", type(exc).__name__)
    return 0 if ok else 1


def cmd_purge_ops(args) -> int:
    api = _api()
    rid = _current_id(api)
    top = _top_level(api, rid)
    if "_ops" not in top:
        print(f"[state] {rid} has no _ops/ - nothing to purge")
        return 0
    head = api.dataset_info(rid).sha
    print(f"[plan] delete_folder('_ops') on {rid} in ONE commit. PRECONDITION: an evidence record "
          f"for head {head[:12]} and a local mirror that matches it file by file.")
    record = load_evidence(head)
    if record is None:
        print(f"[refused] no evidence record for head {head[:12]}: run `archive-evidence` first",
              file=sys.stderr)
        return 2
    mirror_root = Path(args.mirror_root) if args.mirror_root else MIRROR_ROOT
    gaps = mirror_gaps(record, mirror_root)
    if gaps:
        print(f"[refused] the mirror at {mirror_root} does not hold every _ops/ file of the record "
              f"({len(gaps):,} gaps; first: {gaps[:5]})", file=sys.stderr)
        return 2
    print(f"[check] mirror matches the record: every _ops/ file present with the same size and hash")
    if not _guard(args):
        return 0
    api.delete_folder("_ops", repo_id=rid, repo_type=REPO_TYPE,
                      commit_message="release: remove private ops channel (_ops/) before public flip")
    top = _top_level(api, rid)
    print("[post] _ops present:", "_ops" in top)
    return 0 if "_ops" not in top else 1


def cmd_drop_subset(args) -> int:
    """Delete one loader-tier subset's staged images in ONE commit; keep its manifest."""
    s = args.subset
    why, expected, pat = DROP[s], DROP_EXPECTED_JPG[s], _image_re(s)
    manifest = f"{s}/manifest.jsonl"
    local = _local_image_paths(s)
    if local is None:
        print(f"[local] {LOCAL_SHARDS / s / 'manifest.jsonl'} not found - no local cross-check")
    else:
        print(f"[local] build manifest lists {len(local):,} image paths (expected {expected:,}); "
              f"all of the form {s}/<corruption>/s<k>/*.jpg: {all(pat.fullmatch(p) for p in local)}")
    if args.offline:
        if args.execute:
            print("[refused] --offline never mutates; drop --offline to execute", file=sys.stderr)
            return 2
        if local is None:
            print("[offline] no local manifest to plan from", file=sys.stderr)
            return 2
        print(f"[plan, offline] delete {len(local):,} image files {s}/<corruption>/s<k>/*.jpg in ONE "
              f"commit ({why}); stays: {manifest} (loader-tier manifest); outside {s}/ nothing "
              f"is touched ({', '.join(REDIST)}, README.md, .gitattributes)")
        print("[offline] no token, no hub access: the live listing is checked without --offline")
        return 0
    api = _api()
    rid = _current_id(api)
    if s not in _top_level(api, rid):
        print(f"[state] {rid} has no {s}/ - no images to drop, but {manifest} is missing too",
              file=sys.stderr)
        return 1
    head = api.dataset_info(rid).sha
    files = _subset_files(api, rid, s, revision=head)
    images = [f for f in files if pat.fullmatch(f)]
    stays = [f for f in files if not pat.fullmatch(f)]
    print(f"[state] {rid} @ {head[:12]}: {s}/ holds {len(files):,} files")
    if not images:
        print(f"[state] no {s} images left - nothing to drop; {manifest} present: {manifest in files}")
        return 0 if manifest in files else 1
    print(f"[plan] delete {len(images):,} image files {s}/<corruption>/s<k>/*.jpg in ONE commit "
          f"(expected {expected:,}; {why})")
    print(f"[plan] stays under {s}/: {', '.join(stays) or 'NOTHING'}; outside {s}/ nothing is touched "
          f"({', '.join(REDIST)}, README.md, .gitattributes)")
    problems = []
    if manifest not in files:
        problems.append(f"{manifest} missing on the hub (it must stay)")
    if len(images) != expected:
        problems.append(f"{len(images):,} images on the hub, expected {expected:,}")
    if local is not None and set(images) != set(local):
        problems.append(f"hub image paths differ from the local build manifest "
                        f"({len(set(images) - set(local))} hub-only, {len(set(local) - set(images))} local-only)")
    if problems:
        print("[refused] " + "; ".join(problems), file=sys.stderr)
        return 2
    if not _guard(args):
        return 0
    from huggingface_hub import CommitOperationDelete

    api.create_commit(rid, repo_type=REPO_TYPE, parent_commit=head,
                      operations=[CommitOperationDelete(path_in_repo=p) for p in images],
                      commit_message=f"release: drop {s} images ({why}); keep {manifest}")
    after = _subset_files(api, rid, s)
    left = sum(1 for f in after if pat.fullmatch(f))
    print(f"[post] {s} images left: {left:,}; {manifest} present: {manifest in after}")
    return 0 if left == 0 and manifest in after else 1


def cmd_card(args) -> int:
    api = _api()
    rid = _current_id(api)
    text = Path(args.path).read_text(encoding="utf-8")
    bad = sorted({tok for _, tok in find_placeholders(text, legacy_id_ok=True)})
    # the changelog line may legitimately name the old id once
    legacy = OLD_ID.split("/")[1]
    if legacy in text and not (text.count(legacy) <= 1 and "Changelog" in text):
        bad.append(legacy)
    if bad and not args.allow_placeholders:
        print(f"[refused] card still contains {bad}; resolve placeholders first", file=sys.stderr)
        return 2
    print(f"[plan] upload {args.path} -> {rid}/README.md ({len(text):,} chars)")
    if not _guard(args):
        return 0
    api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md",
                    repo_id=rid, repo_type=REPO_TYPE,
                    commit_message="release: Degradis v1.0.0 dataset card")
    print("[post] card uploaded")
    return 0


def cmd_squash(args) -> int:
    api = _api()
    rid = _current_id(api)
    top = _top_level(api, rid)
    if "_ops" in top:
        print("[refused] _ops/ still present; purge first (squashing now would bake it into the "
              "single remaining commit)", file=sys.stderr)
        return 2
    n = len(api.list_repo_commits(rid, repo_type=REPO_TYPE))
    print(f"[plan] super_squash_history on {rid} (main): {n} commits -> 1. IRREVERSIBLE. This is "
          f"what makes deleted _ops/ files unreachable via old revisions; it also erases the hub's "
          f"commit dates.")
    head = api.dataset_info(rid).sha
    if load_evidence(head) is None:
        # a record of an earlier head is not enough: purge-ops and drop-subset add commits
        print(f"[refused] no evidence record for head {head[:12]}: run `archive-evidence` first "
              f"(the squash erases the commit history)", file=sys.stderr)
        return 2
    if not _guard(args):
        return 0
    api.super_squash_history(rid, repo_type=REPO_TYPE, branch="main",
                             commit_message="Degradis v1.0.0 — redistributable tier (history squashed at release)")
    n2 = len(api.list_repo_commits(rid, repo_type=REPO_TYPE))
    print("[post] commits now:", n2)
    return 0 if n2 == 1 else 1


def cmd_public(args) -> int:
    api = _api()
    rid = _current_id(api)
    info = api.dataset_info(rid)
    top = _top_level(api, rid)
    blockers = []
    if "_ops" in top:
        blockers.append("_ops/ present")
    if "README.md" not in top:
        blockers.append("no README.md")
    for s in DROP:
        if s in top and _has_image_dirs(api, rid, s):
            blockers.append(f"{s} images present (drop-subset {s}, then squash)")
    # The staging repository's history held _ops/ and the dropped images, so it must be squashed first. The fresh
    # repository only ever received release files that passed hf_fresh_repo.PrivateGuard, so its history may stay.
    if rid == OLD_ID and len(api.list_repo_commits(rid, repo_type=REPO_TYPE)) != 1:
        blockers.append("history not squashed")
    unexpected = sorted(k for k in top if k not in (*REDIST, *DROP, *PUBLIC_EXTRA_TOP))
    if unexpected:
        blockers.append(f"unexpected top-level entries {unexpected}")
    refs = _refs(api, rid)
    if refs["branches"] != ["main"]:
        blockers.append(f"branches other than main: {refs['branches']}")
    for kind in ("tags", "converts", "pull_requests"):
        if refs[kind]:
            blockers.append(f"{kind} keep old objects reachable: {refs[kind]}")
    if "README.md" in top:
        from huggingface_hub import hf_hub_download

        card = Path(hf_hub_download(rid, "README.md", repo_type=REPO_TYPE,
                                    token=getattr(api, "token", None))).read_text(encoding="utf-8")
        legacy = OLD_ID.split("/")[1]
        hits = sorted({tok for _, tok in find_placeholders(card, legacy_id_ok=True)})
        if legacy in card and not (card.count(legacy) <= 1 and "Changelog" in card):
            hits.append(legacy)
        if hits:
            blockers.append(f"README.md still holds {hits}")
    if blockers:
        print("[refused] blockers:", blockers, file=sys.stderr)
        return 2
    if not info.private:
        print(f"[state] {rid} is already public")
        return 0
    print(f"[plan] update_repo_settings({rid}, private=False)  <-- THE PUBLIC FLIP")
    if not _guard(args):
        return 0
    api.update_repo_settings(repo_id=rid, repo_type=REPO_TYPE, private=False)
    info = api.dataset_info(rid)
    print("[post] private:", info.private)
    return 0 if not info.private else 1


def cmd_verify_public(args) -> int:
    """Anonymous checks: no token, plain HTTPS. Run from a network the author trusts."""
    rid = args.repo_id or NEW_ID
    checks = [
        f"https://huggingface.co/datasets/{rid}",
        f"https://huggingface.co/datasets/{rid}/resolve/main/tatdqa/manifest.jsonl",
        f"https://huggingface.co/datasets/{rid}/resolve/main/README.md",
        f"https://huggingface.co/datasets/{rid}/resolve/main/manifests/B1_PROVENANCE.json",
        f"https://huggingface.co/api/datasets/{rid}",
    ]
    rc = 0
    for url in checks:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "degradis-release/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                print(f"OK   {resp.status}  {url}  -> {resp.url}")
        except urllib.error.HTTPError as exc:
            print(f"FAIL {exc.code}  {url}")
            rc = 1
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {type(exc).__name__}  {url}")
            rc = 1
    # _ops must be gone for anonymous users too, and so must the dropped subsets' images
    # (one path per subset from the local build manifest; their manifest.jsonl stays).
    gone = [("_ops", f"https://huggingface.co/datasets/{rid}/resolve/main/_ops/code/pod_bootstrap.sh")]
    if rid != OLD_ID:  # the fresh-repository route keeps the staging repository private as the archive
        gone.append(("staging repository", f"https://huggingface.co/api/datasets/{OLD_ID}"))
    for s in DROP:
        local = _local_image_paths(s)
        if local:
            gone.append((f"{s} image", f"https://huggingface.co/datasets/{rid}/resolve/main/{local[0]}"))
        else:
            print(f"SKIP  no local {s} manifest - dropped-image check not run")
    for what, url in gone:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "degradis-release/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30):
                print(f"FAIL  {what} still reachable: {url}")
                rc = 1
        except urllib.error.HTTPError as exc:
            print(f"OK   {exc.code}  {what} not reachable ({url})")
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trackc_hf_steps.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit"); p.add_argument("--count", action="store_true", help="also count files (slow: ~65k entries)")
    p = sub.add_parser("archive-evidence")
    p = sub.add_parser("rename"); p.add_argument("--execute", action="store_true")
    p = sub.add_parser("purge-ops"); p.add_argument("--execute", action="store_true")
    p.add_argument("--mirror-root", default=None, help=f"local mirror holding _ops/... (default {MIRROR_ROOT})")
    p = sub.add_parser("drop-subset"); p.add_argument("subset", choices=sorted(DROP)); p.add_argument("--execute", action="store_true")
    p.add_argument("--offline", action="store_true", help="plan from the local build manifest only (no token, no network)")
    p = sub.add_parser("card"); p.add_argument("path"); p.add_argument("--execute", action="store_true"); p.add_argument("--allow-placeholders", action="store_true")
    p = sub.add_parser("squash"); p.add_argument("--execute", action="store_true")
    p = sub.add_parser("public"); p.add_argument("--execute", action="store_true")
    p = sub.add_parser("verify-public"); p.add_argument("--repo-id", default=None)
    args = ap.parse_args(argv)
    fn = {
        "audit": cmd_audit, "archive-evidence": cmd_archive_evidence, "rename": cmd_rename,
        "purge-ops": cmd_purge_ops,
        "drop-subset": cmd_drop_subset, "card": cmd_card,
        "squash": cmd_squash, "public": cmd_public, "verify-public": cmd_verify_public,
    }[args.cmd]
    try:
        return fn(args)
    except hf_channel.HfChannelUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
