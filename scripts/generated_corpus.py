"""Generated-subset corpora for pod campaigns (e.g. template_collapse_v1_1): pack, verify, fetch.

A generated subset (registry ``GeneratedSource``, PS-C.a (e)) has no upstream repo,
so a pod cannot export it with ``export_corpus.py``. Instead:

1. HOST, once: ``pack`` verifies the local clean export against the registry's
   decoded-pixel pin (``pixel_manifest_sha256``, the counterpart of an upstream
   commit SHA), then writes a DETERMINISTIC, uncompressed, content-addressed tar
   (sorted members, mtime 0, uid/gid 0, USTAR) and a small descriptor JSON that
   the campaign planner copies into the assignments.
2. LAUNCH: ``fleet.py --launch --assignments-dir`` uploads the tar to the
   private ops channel (``_ops/corpora/<subset>.<sha12>.tar``) with the code,
   under the same explicit go as the pods. The pages are Degradis-authored and
   redistributable (LICENSING.md); loader-tier pages are never uploaded.
3. POD: ``fetch`` downloads the tar, checks its sha256, extracts it with the
   tar 'data' filter into a temporary directory, verifies every page's pixel
   checksum against ``corpus_manifest.csv`` and the whole set against the
   pin, then moves it into place and writes a marker (idempotent, restart-safe).
   Only then does the pod build its shard cells, exactly as for D1/D2.

Usage::

    python scripts/generated_corpus.py pack   --subset template_collapse_v1_1
    python scripts/generated_corpus.py verify --subset template_collapse_v1_1 [--corpus-dir DIR]
    python scripts/generated_corpus.py fetch  --assignment /workspace/assignment.json --corpora /workspace/corpora

Exit codes: 0 ok; 1 verification/fetch failure; 2 usage error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

DESCRIPTOR_SCHEMA = "degradis.generated_corpus.v1"
MARKER = ".generated_verified.json"
OPS_CORPORA_PREFIX = "_ops/corpora"
#: files a pod needs besides the page PNGs (the loader reads queries/qrels/meta;
#: the manifest carries the per-page pixel checksums); small sidecars ride along.
REQUIRED_FILES = ("corpus_manifest.csv", "queries.jsonl", "qrels.jsonl", "meta.json")
OPTIONAL_FILES = ("families.csv", "query_meta.jsonl", "pages.sha256")
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def registry_pin(subset: str) -> tuple[str, int]:
    """(pixel_manifest_sha256, page count) of a generated registry subset."""
    from docrobust.data.registry import get_subset

    spec = get_subset(subset)
    if spec.generated is None:
        raise SystemExit(f"error: {subset!r} is not a generated subset (no GeneratedSource)")
    return spec.generated.pixel_manifest_sha256, int(spec.approx_corpus_pages)


def pack_members(corpus_dir: Path) -> list[Path]:
    pages = sorted(p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    missing = [f for f in REQUIRED_FILES if not (corpus_dir / f).is_file()]
    if missing:
        raise SystemExit(f"error: {corpus_dir} lacks {missing}")
    extras = [corpus_dir / f for f in REQUIRED_FILES] + [corpus_dir / f for f in OPTIONAL_FILES
                                                           if (corpus_dir / f).is_file()]
    return sorted(pages + extras, key=lambda p: p.name)


def verify_dir(corpus_dir: Path, expected_pin: str, expected_pages: int | None = None,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    """Decode every page, compare its pixel checksum with corpus_manifest.csv,
    and the (image_id, checksum) set with the pin. Raises ValueError on any
    mismatch; returns a small report."""
    import numpy as np
    from PIL import Image

    from docrobust.corruptions.base import pixel_checksum
    from docrobust.data.registry import pixel_manifest_digest

    with open(corpus_dir / "corpus_manifest.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if expected_pages is not None and len(rows) != expected_pages:
        raise ValueError(f"{corpus_dir}: {len(rows)} manifest rows != {expected_pages} pages")
    pairs = []
    t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        with Image.open(corpus_dir / f"{row['image_id']}.png") as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        checksum = pixel_checksum(arr)
        if checksum != row["pixel_checksum"]:
            raise ValueError(f"{row['image_id']}: decoded pixels differ from corpus_manifest.csv")
        pairs.append((row["image_id"], checksum))
        if i % 400 == 0:
            log(f"[generated] verified {i}/{len(rows)} pages")
    digest = pixel_manifest_digest(pairs)
    if digest != expected_pin:
        raise ValueError(f"{corpus_dir}: pixel manifest {digest[:16]} != pin {expected_pin[:16]}")
    return {"pages": len(pairs), "pixel_manifest_sha256": digest, "seconds": round(time.perf_counter() - t0, 1)}


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = size, 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.type = tarfile.REGTYPE
    return info


def pack(subset: str, corpus_dir: Path, out_dir: Path, expected_pin: str,
         expected_pages: int | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Verify, then write <out_dir>/<subset>.<sha12>.tar; returns the descriptor."""
    report = verify_dir(corpus_dir, expected_pin, expected_pages, log=log)
    members = pack_members(corpus_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{subset}.partial.tar"
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tf:
        for path in members:
            data = path.read_bytes()
            tf.addfile(_tarinfo(f"{subset}/{path.name}", len(data)), io.BytesIO(data))
    digest = sha256_file(tmp)
    final = out_dir / f"{subset}.{digest[:12]}.tar"
    os.replace(tmp, final)
    descriptor = {
        "schema": DESCRIPTOR_SCHEMA,
        "subset": subset,
        "path_in_repo": f"{OPS_CORPORA_PREFIX}/{final.name}",
        "sha256": digest,
        "bytes": final.stat().st_size,
        "members": len(members),
        "pages": report["pages"],
        "pixel_manifest_sha256": report["pixel_manifest_sha256"],
        "local_tar": final.name,
    }
    log(f"[generated] packed {subset}: {len(members)} members, {descriptor['bytes']:,} bytes, sha256 {digest[:12]}")
    return descriptor


def _hub_download(repo_id: str, path_in_repo: str) -> Path:
    from huggingface_hub import hf_hub_download

    last: Exception | None = None
    for attempt in range(1, 6):
        try:
            return Path(hf_hub_download(repo_id, path_in_repo, repo_type="dataset",
                                        token=os.environ.get("HF_TOKEN")))
        except Exception as exc:  # noqa: BLE001 - hub raises many shapes; retried
            last = exc
            print(f"[generated] download attempt {attempt}/5 failed ({type(exc).__name__}); retrying",
                  flush=True)
            time.sleep(20 * attempt)
    raise RuntimeError(f"could not download {path_in_repo}: {last}")


def fetch_one(subset: str, desc: Mapping[str, Any], corpora: Path,
              download: Callable[[str], Path], expected_pages: int | None = None,
              log: Callable[[str], None] = print) -> str:
    """Idempotent fetch + verify of one generated corpus; returns 'present' or 'fetched'."""
    target = corpora / subset
    marker = target / MARKER
    if marker.is_file():
        try:
            if json.loads(marker.read_text(encoding="utf-8")).get("sha256") == desc["sha256"]:
                log(f"[generated] {subset}: already fetched and verified")
                return "present"
        except ValueError:
            pass
    tar_path = download(desc["path_in_repo"])
    got = sha256_file(tar_path)
    if got != desc["sha256"]:
        raise ValueError(f"{subset}: tar sha256 {got[:12]} != assignment {desc['sha256'][:12]}")
    staging = corpora / f".staging_{subset}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with tarfile.open(tar_path) as tf:
        members = tf.getmembers()
        bad = [m.name for m in members if not m.isfile() or Path(m.name).parts[0] != subset
               or len(Path(m.name).parts) != 2]
        if bad:
            raise ValueError(f"{subset}: unexpected tar members {bad[:3]}")
        tf.extractall(staging, members=members, filter="data")
    report = verify_dir(staging / subset, desc["pixel_manifest_sha256"], expected_pages, log=log)
    if target.exists():
        shutil.rmtree(target)
    os.replace(staging / subset, target)
    shutil.rmtree(staging, ignore_errors=True)
    (target / MARKER).write_text(json.dumps({"sha256": desc["sha256"], **report}) + "\n", encoding="utf-8")
    log(f"[generated] {subset}: fetched and verified ({report['pages']} pages, pin {report['pixel_manifest_sha256'][:12]})")
    return "fetched"


def cmd_pack(args) -> int:
    pin, pages = registry_pin(args.subset)
    desc = pack(args.subset, Path(args.corpora_root) / args.subset, Path(args.out_dir), pin, pages)
    local = (Path(args.out_dir) / desc["local_tar"]).resolve()
    desc["local_tar"] = (local.relative_to(REPO_ROOT).as_posix() if local.is_relative_to(REPO_ROOT)
                         else local.as_posix())
    Path(args.descriptor_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.descriptor_dir) / f"{args.subset}.json"
    out.write_text(json.dumps(desc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"[generated] descriptor -> {out}")
    return 0


def cmd_verify(args) -> int:
    pin, pages = registry_pin(args.subset)
    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else REPO_ROOT / "data_cache" / "corpora" / args.subset
    try:
        report = verify_dir(corpus_dir, pin, pages)
    except ValueError as exc:
        print(f"[generated] FAIL {exc}")
        return 1
    print(f"[generated] OK {args.subset}: {json.dumps(report)}")
    return 0


def cmd_fetch(args) -> int:
    assignment = json.loads(Path(args.assignment).read_text(encoding="utf-8"))
    gens = assignment.get("generated_corpora") or {}
    if not gens:
        print("[generated] assignment names no generated corpus - nothing to fetch")
        return 0
    repo_id = args.repo_id or os.environ.get("DOCROBUST_HF_REPO") or os.environ.get("DEGRADIS_OPS_REPO")
    if not repo_id:
        print("error: no --repo-id and no DOCROBUST_HF_REPO", file=sys.stderr)
        return 2
    corpora = Path(args.corpora)
    corpora.mkdir(parents=True, exist_ok=True)
    for subset, desc in sorted(gens.items()):
        try:
            fetch_one(subset, desc, corpora, lambda p: _hub_download(repo_id, p), desc.get("pages"))
        except (ValueError, RuntimeError, OSError, tarfile.TarError) as exc:
            print(f"[generated] FAIL {subset}: {exc}", file=sys.stderr)
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--subset", required=True)
    p.add_argument("--corpora-root", default=str(REPO_ROOT / "data_cache" / "corpora"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "data_cache" / "v1_1_campaign_a" / "generated"))
    p.add_argument("--descriptor-dir", default=str(REPO_ROOT / "docs" / "v1_1" / "campaign_a" / "generated"))
    v = sub.add_parser("verify")
    v.add_argument("--subset", required=True)
    v.add_argument("--corpus-dir", default=None)
    f = sub.add_parser("fetch")
    f.add_argument("--assignment", required=True)
    f.add_argument("--corpora", required=True)
    f.add_argument("--repo-id", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {"pack": cmd_pack, "verify": cmd_verify, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
