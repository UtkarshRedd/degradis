"""Build + upload the DocRobust Tier-1 release repo (W5: HF staging upload).

Creates (if absent) the PRIVATE HF dataset repo ``utkarsh-lal/docrobust-corrupted-core``,
writes the paper-grade dataset card (README.md, generated from the registry so card
and code cannot drift), and uploads the corrupted Tier-1 shards from
``data_cache/shards_v1/`` (layout ``<subset>/<corruption>/s<severity>/<image_id>.jpg``
plus per-subset ``manifest.jsonl``) via ``HfApi.upload_large_folder`` — resumable
(progress cached under ``data_cache/shards_v1/.cache/``), multi-part, rate-limit
aware. Re-running the same command resumes an interrupted upload.

The repo STAYS PRIVATE until the release. This script never changes visibility: the
public flip is ``docs/release/trackc_hf_steps.py public`` (dry run by default; needs
``--execute`` and ``DEGRADIS_TRACK_C_GO=1``). ``--public`` is refused (risk check
2026-10-17). Every write is also refused when the repo is not private, and the card
upload is refused when the README on the hub is not this script's staging card (so a
final card is never overwritten by the staging one).

Redistributed subsets: shiftproject and tatdqa. tabfquad was uploaded to staging on
2026-07-02 but is loader-only since 2026-09-25 (the per-image rights of its table
crops could not be established): this script no longer uploads, verifies or counts
it, and ``docs/release/trackc_hf_steps.py drop-subset tabfquad`` deletes its staged
images before the public flip (``tabfquad/manifest.jsonl`` stays as a loader-tier
manifest).

Token: ``HF_TOKEN`` from the env file (default ``.secrets/hf.env``; override the
path via the ``DOCROBUST_HF_ENV`` environment variable or ``--env-file``, or set
``HF_TOKEN`` directly in the environment). The token value is never printed.

Usage::

    python scripts/upload_release.py --card-only            # repo + card, no images
    python scripts/upload_release.py --subset tatdqa        # upload one subset
    python scripts/upload_release.py                        # both subsets, serially
    python scripts/upload_release.py --verify [--subset X]  # tree counts + byte spot-checks
    python scripts/upload_release.py --status               # one line per subset: repo vs local
    python scripts/upload_release.py --public               # REFUSED: use trackc_hf_steps.py public

Exit codes: 0 = success / all checks passed; 1 = upload error or verification
mismatch; 2 = usage/preflight error (missing token, incomplete local shard).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
import tempfile
import time
from pathlib import Path

# Script-run import pattern shared with scripts/verify.py / license_audit.py.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from docrobust.data import registry  # noqa: E402

REPO_ID = "utkarsh-lal/docrobust-corrupted-core"
SHARDS_ROOT = _REPO_ROOT / "data_cache" / "shards_v1"
DEFAULT_ENV_FILE = _REPO_ROOT / ".secrets" / "hf.env"
ENV_FILE_OVERRIDE_VAR = "DOCROBUST_HF_ENV"

# 12 core corruption types x 4 severities (taxonomy v1.0, LOCKED 2026-07-02).
# The compound dim_scan condition and clean baselines are NOT in shards_v1.
N_CONDITIONS = 48
TAXONOMY_VERSION = "v1.0"
CODE_VERSION = "0.1.0"  # docrobust package version (corruption-code version)
BUILD_ID = "shards_v1"
BUILD_DATE = "2026-07-02"
JPEG_QUALITY = 85  # verified against the built files' quantization tables
# JPEG payload of the redistributed subsets (sum of manifest ``bytes``): shiftproject
# 19,462,662,178 + tatdqa 4,872,769,596 = 24,335,431,774 B = 22.7 GiB (24.3 GB).
# (Was TOTAL_SIZE_GB = "23.1" for the 2026-07-02 three-subset build, tabfquad included.)
TOTAL_SIZE_GIB = "22.7"
TAKEDOWN_CONTACT = "utkarsh.lal.official1@gmail.com"

# Upload order: tatdqa first (the smaller subset, ~4.9 GB — validates the pipeline
# end to end), then shiftproject (~19.5 GB). The 2026-07-02 staging upload ran
# tabfquad first; tabfquad left both tuples on 2026-09-25 (loader-only).
TIER1_ORDER = ("tatdqa", "shiftproject")
# Card display order (registry order: by tier prominence in the docs).
CARD_ORDER = ("shiftproject", "tatdqa")

# Original-publisher end of the provenance chain, per subset (LICENSING.md / AUDIT.md).
_PROVENANCE_CHAIN = {
    "shiftproject": "The Shift Project (theshiftproject.org; public climate/energy reports)"
    " → ViDoRe `vidore/shiftproject_test` → this repo",
    "tatdqa": "Publicly available real-world financial reports → TAT-DQA (NExT Research"
    " Centre, NUS) → ViDoRe `vidore/tatdqa_test` → this repo",
    # Loader-only since 2026-09-25: the chain is kept for the card's loader-tier
    # note; its images are not redistributed (only its manifest stays in this repo).
    "tabfquad": "Unknown-publisher French table crops → TabFQuAD (ILLUIN) → ViDoRe"
    " `vidore/tabfquad_test_subsampled` → loader tier (not redistributed here)",
}


# --------------------------------------------------------------------------- card


def build_card() -> str:
    """Render the dataset card (README.md). Pure: no network, no token, no fs writes."""
    # The v1.0 card covers the v1.0 grid only; v1.1 redistributable subsets (the generated
    # template-collapse split) ship with resource v1.1 and its own card.
    subs = {s.key: s for s in registry.redistributable_subsets() if s.grid == "v1.0"}
    assert set(subs) == set(CARD_ORDER), "registry Tier-1 drifted from the release script"

    rows = []
    total_images = 0
    for key in CARD_ORDER:
        s = subs[key]
        images = s.approx_corpus_pages * N_CONDITIONS
        total_images += images
        tree_url = f"https://huggingface.co/datasets/{s.hf_repo}/tree/{s.hf_revision}"
        rows.append(
            f"| `{key}` | [`{s.hf_repo}`]({tree_url}) @ `{s.hf_revision}` | `{s.license_tag}` "
            f"| {s.approx_corpus_pages:,} × {N_CONDITIONS} = {images:,} "
            f"| {_PROVENANCE_CHAIN[key]} |"
        )
    assert total_images == 61_296, f"shard arithmetic drifted: {total_images}"
    subset_table = "\n".join(rows)
    total_pages = sum(subs[k].approx_corpus_pages for k in CARD_ORDER)
    queries = {k: subs[k].approx_queries for k in CARD_ORDER}

    yaml_configs = "\n".join(
        f'  - config_name: {key}\n    data_files:\n      - split: test\n        path: "{key}/**/*.jpg"'
        for key in CARD_ORDER
    )

    return f"""---
license:
  - mit
  - cc-by-4.0
pretty_name: "DocRobust Corrupted Core (Tier-1)"
task_categories:
  - visual-document-retrieval
language:
  - en
  - fr
tags:
  - robustness
  - corruption-robustness
  - document-retrieval
  - vidore
  - benchmark
  - synthetic-degradation
size_categories:
  - 10K<n<100K
viewer: false
configs:
{yaml_configs}
---

# DocRobust Corrupted Core — Tier-1 corrupted derivatives ({BUILD_ID})

> **PRIVATE STAGING — NOT YET PUBLISHED.** This repository is the private staging area for
> the DocRobust benchmark release (paper in preparation). Contents, card text, and layout may
> change until the public release; do not cite, mirror, or redistribute in the meantime.

**DocRobust** measures how visual document retrievers (ColPali-family late-interaction models,
OCR+BM25 pipelines, ...) degrade when the *indexed page images* — not the queries — are
corrupted at controlled, graded intensity. This repository hosts the benchmark's
**redistributable core**: severity-controlled corrupted derivatives of the page images of two
ViDoRe V1 evaluation subsets.

- **12 corruption types across 5 families** (photometric, geometric, compression, blur,
  scan-physical), each at **4 graded severities** → {N_CONDITIONS} conditions per page.
- **{total_pages:,} unique clean pages → {total_images:,} corrupted JPEGs (~{TOTAL_SIZE_GIB} GiB)**.
- **Taxonomy {TAXONOMY_VERSION} (LOCKED {BUILD_DATE})**; corruption code **docrobust {CODE_VERSION}**;
  build id **{BUILD_ID}**.
- Every corrupted pixel is **bit-reproducible** from a published per-image seeding scheme and
  **verifiable** against decoded-pixel checksums shipped in the per-subset manifests
  (see [Determinism & verification](#determinism--verification)).
- **Clean pages are not redistributed here.** Originals remain in the upstream ViDoRe repos at
  the pinned revisions below. Retrieval queries/qrels ship with the benchmark code, not in this
  image repository. The compound `dim_scan` condition and clean baselines are not part of this
  shard release (`dim_scan` is reported separately by the benchmark; clean pages live upstream).

## Layout

```
<subset>/<corruption>/s<severity>/<image_id>.jpg   # severity in {{1,2,3,4}}
<subset>/manifest.jsonl                            # one row per image (schema below)
```

Corruption types — photometric: `brightness`, `contrast`; geometric: `rotation`,
`perspective`, `resolution_loss`; compression: `jpeg_compression`, `pixelate`; blur:
`defocus_blur`, `motion_blur`; scan-physical: `ink_bleed`, `shadow_lighting`, `bad_photocopy`.

`manifest.jsonl` row schema: `dataset`, `image_id`, `corruption`, `severity` (1..4), `seed`
(64-bit per-image seed, derivation below), `checksum` (SHA-256 over the decoded corrupted pixel
array, pre-encode), `bytes` (encoded file size), `file_sha256` (SHA-256 of the shipped JPEG —
transfer integrity), `path` (repo-relative).

## Subsets: provenance, licensing, size

| Subset | Upstream repo @ pinned revision | Upstream license tag | Pages × conditions = images | Provenance chain |
|---|---|---|---|---|
{subset_table}

Retrieval queries per subset (shipped with the benchmark harness, not here):
shiftproject {queries["shiftproject"]:,}, tatdqa {queries["tatdqa"]:,}.

## Licensing: what the tags cover

The `license` tags on this repo are inherited **verbatim** from the upstream ViDoRe repos —
`mit` (shiftproject) and `cc-by-4.0` (tatdqa) — scoped per subset directory as in
the table above.

**Tag vs. rights.** The HuggingFace license tags on the upstream `vidore/*` repos cover
ILLUIN's *compilations* (queries, qrels, packaging), not necessarily the underlying page
images; **per-image rights rest with the original publishers.** DocRobust therefore does not
claim blanket redistributability: it redistributes corrupted derivatives **under the same terms
and precedent as the upstream ViDoRe releases**, inherits each upstream license tag verbatim
rather than relicensing, documents the full provenance chain (original publisher → ViDoRe
repo/revision → DocRobust corruption-code version) in this card, and backs the position with
the takedown policy below.

Per-subset notes:

- **`tatdqa` — CC-BY-4.0 modification notice (per §3(a)(1)(B)).** The images under
  `tatdqa/` are **modified**: page renders derived from TAT-DQA (document VQA over real-world
  financial reports; NExT Research Centre, NUS), redistributed via ViDoRe under CC-BY-4.0, to
  which DocRobust applied synthetic corruptions per the taxonomy above. Unmodified originals:
  [`vidore/tatdqa_test`](https://huggingface.co/datasets/vidore/tatdqa_test) at the pinned
  revision. Attribution: TAT-DQA authors and ViDoRe (ILLUIN Technology).
- **`shiftproject` — attribution + non-distortion disclaimer.** Source pages come from
  reports published by **The Shift Project** (theshiftproject.org), collected and released by
  ILLUIN under the MIT tag with The Shift Project named on the card. Per The Shift Project's
  reuse terms (attribution; no distortion of their content): **the pages under `shiftproject/`
  are deliberately degraded copies produced for retrieval-robustness research; the degraded
  renders do not represent The Shift Project's publications** and must never be presented as
  Shift Project originals. Note: report covers may embed third-party stock imagery with
  separate rights.

## Determinism & verification

- **Per-image seed** = first 8 bytes (big-endian) of
  `SHA-256("{{dataset}}|{{image_id}}|{{corruption}}|{{severity}}")`, a 64-bit integer, recorded
  per manifest row (`seed`). Frozen: any change requires a taxonomy version bump.
- **Decoded-pixel checksum** (`checksum`) = SHA-256 over a `"{{H}}x{{W}}x{{C}}:{{dtype}}"`
  header plus the raw bytes of the decoded corrupted pixel array *before* JPEG encoding —
  regeneration is verified on pixels, not encoded bytes, so verification survives JPEG-encoder
  and platform differences. `file_sha256` separately hashes the shipped JPEG file for transfer
  integrity.
- **Encode policy:** JPEG quality **{JPEG_QUALITY}** (documented policy band 85–90).
- **Verify** with the DocRobust CLI, which regenerates sampled rows from clean pages exported
  from upstream at the pinned revisions and compares checksum + seed:

  ```
  python scripts/verify.py --manifest <subset>/manifest.jsonl \\
      --images-dir <clean_pages_dir> [--sample 256]
  ```

  Exit 0 = every sampled row regenerated bit-identically; 1 = mismatch; 2 = usage/I-O error.
  `<clean_pages_dir>` holds one `<image_id>.png` per manifest row (`scripts/export_corpus.py`
  materializes it from the pinned upstream revisions). This build: 0 generation failures;
  verification passed before upload.
- **Version tuple.** Published scores reference `(upstream HF revision, corruption-code
  version, taxonomy version)` = per-subset pinned SHA (table above) × `docrobust
  {CODE_VERSION}` × `taxonomy {TAXONOMY_VERSION}`.

## Takedown / opt-out

Contact: **{TAKEDOWN_CONTACT}**. If an upstream rights holder or data subject
requests removal of specific images: access to the affected images is cut **promptly on receipt
of the request (target: days)** — the affected image IDs are delisted/blocked in the hosted
artifacts immediately, ahead of any re-release. Then, within ~30 days: (a) a versioned
re-release removes the affected image IDs permanently (version bump, changelog entry), (b)
affected aggregate scores are re-reported from cached score matrices, and (c) superseded
numbers are marked rather than silently mutated. Upstream opt-outs are honored on
the same terms.

## Intended use & the rest of the benchmark

Intended use: **research benchmark evaluation** of visual-document-retrieval robustness (index
the corrupted pages, query with clean queries, compare against clean-index scores). This is an
evaluation resource, not a training set.

This repo is the **redistributable tier (2 of 10 subsets)** of DocRobust's three-tier release
design:

| Tier | Subsets | Distribution |
|---|---|---|
| Redistributable (this repo) | shiftproject, tatdqa | corrupted JPEGs + manifests |
| Loader-only | tabfquad, syntheticDocQA ×4 (artificial_intelligence, energy, government_reports, healthcare_industry), docvqa, infovqa, arxivqa | **not redistributed** — reproduced bit-identically via the deterministic loader + corruption code (per-image rights rest with the original publishers: unnamed source documents of the tabfquad table crops, UCSF Industry Documents Library terms for docvqa, unknown web-crawl/arXiv-figure rights for the rest) |
| Eval-only | RVL-CDIP, Tobacco3482 | IDs + scores only |

- **`tabfquad` — loader-only since 2026-09-25.** Provenance: {_PROVENANCE_CHAIN["tabfquad"]}.
  The MIT tag covers the TabFQuAD/ViDoRe compilation; the French table images are crops
  from unnamed source documents, so their per-image rights could not be established — the
  tag-vs-rights caveat above applies with full force, and its corrupted images are not
  redistributed. `tabfquad/manifest.jsonl` (per-image seeds and decoded-pixel checksums of
  the {BUILD_DATE} build) stays in this repo as a loader-tier manifest: regenerate the
  images locally with the loader and verify them against it.

The loader, corruption code, manifest spec, and verify CLI live in the DocRobust code
repository (link will be added at publication). 100% of the benchmark reproduces
bit-identically: 2 subsets by direct download here, 8 via the verified deterministic loader.

## Citation

A citation for the DocRobust paper will be added at publication. When using the underlying
subsets, also credit upstream: ViDoRe / ColPali (Faysse et al., 2024) and TAT-DQA (Zhu et
al., 2022), plus The Shift Project for `shiftproject` source pages.

## Changelog

- **{BUILD_ID} ({BUILD_DATE}).** Initial staging upload: 3 subsets × {N_CONDITIONS}
  conditions, 64,656 images (shiftproject, tatdqa, tabfquad), JPEG q{JPEG_QUALITY},
  taxonomy {TAXONOMY_VERSION}, docrobust {CODE_VERSION}. Private.
- **2026-09-25.** tabfquad moved to the loader-only tier (the per-image rights of its
  table crops could not be established): its 3,360 images leave this repo before
  publication; `tabfquad/manifest.jsonl` stays as a loader-tier manifest. Redistributed:
  2 subsets, {total_images:,} images (~{TOTAL_SIZE_GIB} GiB).
"""


# --------------------------------------------------------------------------- helpers


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def load_token(env_file: str | None) -> str:
    """Resolve the HF token. Never print/log the value."""
    tok = os.environ.get("HF_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    path = Path(env_file) if env_file else Path(
        os.environ.get(ENV_FILE_OVERRIDE_VAR, str(DEFAULT_ENV_FILE))
    )
    if not path.is_file():
        print(f"error: token env file not found: {path} "
              f"(set {ENV_FILE_OVERRIDE_VAR} or pass --env-file)", file=sys.stderr)
        raise SystemExit(2)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("HF_TOKEN="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    print(f"error: no HF_TOKEN=... line in {path}", file=sys.stderr)
    raise SystemExit(2)


def _manifest_rows(subset: str) -> list[dict]:
    import json

    manifest = SHARDS_ROOT / subset / "manifest.jsonl"
    rows = []
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _expected_images(subset: str) -> int:
    return registry.get_subset(subset).approx_corpus_pages * N_CONDITIONS


def preflight(subset: str) -> int:
    """Assert the local shard is complete before uploading. Returns image count."""
    sub_dir = SHARDS_ROOT / subset
    manifest = sub_dir / "manifest.jsonl"
    if not manifest.is_file():
        print(f"error: {manifest} missing", file=sys.stderr)
        raise SystemExit(2)
    rows = _manifest_rows(subset)
    expected = _expected_images(subset)
    if len(rows) != expected:
        print(f"error: {subset} manifest has {len(rows)} rows, expected {expected} "
              f"(pages x {N_CONDITIONS})", file=sys.stderr)
        raise SystemExit(2)
    n_jpg = sum(1 for _ in sub_dir.rglob("*.jpg"))
    if n_jpg != expected:
        print(f"error: {subset} has {n_jpg} .jpg files on disk, expected {expected}",
              file=sys.stderr)
        raise SystemExit(2)
    failures = sub_dir / "failures.jsonl"
    if failures.exists() and failures.stat().st_size > 0:
        print(f"error: {failures} is non-empty; refusing to upload a shard with "
              f"failed cells", file=sys.stderr)
        raise SystemExit(2)
    _log(f"preflight {subset}: OK ({expected:,} images == manifest rows == disk files)")
    return expected


# --------------------------------------------------------------------------- repo ops


def ensure_repo(api, token: str) -> bool:
    """Create the private dataset repo if absent. Returns True if newly created."""
    from huggingface_hub import hf_hub_download

    existed = api.repo_exists(REPO_ID, repo_type="dataset")
    if not existed:
        api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
        _log(f"created PRIVATE dataset repo {REPO_ID}")
    else:
        _log(f"repo {REPO_ID} already exists")

    # shiftproject/manifest.jsonl is ~21 MB — make sure *.jsonl is LFS-tracked so the
    # plain-file size limit can never reject it.
    with tempfile.TemporaryDirectory() as tmp:
        ga_path = hf_hub_download(REPO_ID, ".gitattributes", repo_type="dataset",
                                  token=token, local_dir=tmp)
        ga = Path(ga_path).read_text(encoding="utf-8")
    if "*.jsonl" not in ga:
        ga = ga.rstrip("\n") + "\n*.jsonl filter=lfs diff=lfs merge=lfs -text\n"
        api.upload_file(path_or_fileobj=ga.encode("utf-8"), path_in_repo=".gitattributes",
                        repo_id=REPO_ID, repo_type="dataset",
                        commit_message="track *.jsonl with LFS")
        _log("added *.jsonl LFS rule to .gitattributes")
    return not existed


STAGING_CARD_MARKER = "PRIVATE STAGING"


def staging_write_refusal(api) -> str | None:
    """Why a write must not happen, or None. This script writes only to the PRIVATE staging repo."""
    if not api.repo_exists(REPO_ID, repo_type="dataset"):
        return None  # ensure_repo creates it private
    info = api.dataset_info(REPO_ID)
    if getattr(info, "private", None) is not True:
        return (f"{REPO_ID} is not private (it may have been flipped, or renamed and redirected); "
                "this staging script never writes to a public repo")
    return None


def card_overwrite_refusal(api, token: str, files: list[str]) -> str | None:
    """Why the staging card must not be uploaded, or None: never replace a card that is not the
    staging card (the final card goes up with ``trackc_hf_steps.py card``)."""
    if "README.md" not in files:
        return None
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory() as tmp:
        text = Path(hf_hub_download(REPO_ID, "README.md", repo_type="dataset", token=token,
                                    local_dir=tmp)).read_text(encoding="utf-8")
    if STAGING_CARD_MARKER not in text:
        return ("the README on the hub is not the staging card (no 'PRIVATE STAGING' banner); "
                "refusing to overwrite it with the staging card")
    return None


def upload_card(api) -> None:
    card = build_card()
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message=f"dataset card ({BUILD_ID} staging)",
    )
    _log(f"dataset card uploaded ({len(card):,} chars)")


def upload_subset(api, subset: str, workers: int | None) -> None:
    _log(f"uploading {subset} via upload_large_folder (resumable; re-run to resume) ...")
    kwargs = {}
    if workers is not None:
        kwargs["num_workers"] = workers
    api.upload_large_folder(
        repo_id=REPO_ID,
        folder_path=str(SHARDS_ROOT),
        repo_type="dataset",
        allow_patterns=[f"{subset}/*", f"{subset}/**"],
        **kwargs,
    )
    _log(f"upload_large_folder finished for {subset}")


def _repo_files(api) -> list[str]:
    return api.list_repo_files(REPO_ID, repo_type="dataset")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_subset(api, token: str, subset: str, files: list[str]) -> bool:
    """Repo tree count == local manifest, manifest present, 2-image byte spot-check."""
    from huggingface_hub import hf_hub_download

    rows = _manifest_rows(subset)
    expected = _expected_images(subset)
    repo_jpgs = [f for f in files if f.startswith(f"{subset}/") and f.endswith(".jpg")]
    manifest_in_repo = f"{subset}/manifest.jsonl" in files
    ok = True

    if len(rows) != expected:
        _log(f"VERIFY {subset}: FAIL local manifest rows {len(rows)} != expected {expected}")
        ok = False
    if len(repo_jpgs) != expected:
        _log(f"VERIFY {subset}: FAIL repo has {len(repo_jpgs):,} jpgs, expected {expected:,}")
        ok = False
    else:
        _log(f"VERIFY {subset}: repo jpg count {len(repo_jpgs):,} == expected {expected:,}")
    if not manifest_in_repo:
        _log(f"VERIFY {subset}: FAIL {subset}/manifest.jsonl missing from repo")
        ok = False
    else:
        _log(f"VERIFY {subset}: manifest.jsonl present in repo")

    # Deterministic 2-image spot check: bytes(downloaded) == bytes(local) == manifest sha.
    by_path = {r["path"]: r for r in rows}
    sample = random.Random(0).sample(sorted(by_path), k=min(2, len(by_path)))
    with tempfile.TemporaryDirectory() as tmp:
        for rel in sample:
            local_bytes = (SHARDS_ROOT / rel).read_bytes()
            got = hf_hub_download(REPO_ID, rel, repo_type="dataset", token=token,
                                  local_dir=tmp)
            remote_bytes = Path(got).read_bytes()
            want = by_path[rel]["file_sha256"]
            if _sha256(remote_bytes) == _sha256(local_bytes) == want:
                _log(f"VERIFY {subset}: spot-check OK {rel} "
                     f"({len(remote_bytes):,} bytes, sha256 == manifest)")
            else:
                _log(f"VERIFY {subset}: FAIL byte mismatch on {rel}")
                ok = False
    return ok


def print_status(api) -> None:
    files = _repo_files(api)
    total_repo = 0
    total_expected = 0
    for subset in TIER1_ORDER:
        expected = _expected_images(subset)
        n = sum(1 for f in files if f.startswith(f"{subset}/") and f.endswith(".jpg"))
        man = "manifest OK" if f"{subset}/manifest.jsonl" in files else "manifest MISSING"
        pct = 100.0 * n / expected if expected else 0.0
        total_repo += n
        total_expected += expected
        print(f"{subset}: {n:,}/{expected:,} jpgs in repo ({pct:.1f}%), {man}", flush=True)
    readme = "yes" if "README.md" in files else "NO"
    print(f"TOTAL: {total_repo:,}/{total_expected:,} jpgs "
          f"({100.0 * total_repo / total_expected:.1f}%); card: {readme}", flush=True)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="upload_release.py",
        description=__doc__.splitlines()[0],
        allow_abbrev=False,
    )
    parser.add_argument("--subset", action="append", choices=list(TIER1_ORDER),
                        dest="subsets", help="restrict to one or more subsets (repeatable)")
    parser.add_argument("--card-only", action="store_true",
                        help="create repo + write the dataset card, upload no images")
    parser.add_argument("--verify", action="store_true",
                        help="verify repo tree counts + spot-download byte checks; no upload")
    parser.add_argument("--status", action="store_true",
                        help="print per-subset repo-vs-expected counts and exit")
    parser.add_argument("--public", action="store_true",
                        help="refused: the public flip is docs/release/trackc_hf_steps.py public")
    parser.add_argument("--workers", type=int, default=None,
                        help="num_workers for upload_large_folder (default: library choice)")
    parser.add_argument("--env-file", default=None,
                        help=f"token env file (default: .secrets/hf.env or ${ENV_FILE_OVERRIDE_VAR})")
    args = parser.parse_args(argv)
    if args.public:  # refused before any token or network use
        print("refused: this staging script never changes visibility; the public flip is "
              "`python docs/release/trackc_hf_steps.py public` (dry run by default; needs "
              "--execute and DEGRADIS_TRACK_C_GO=1, and checks the repo first)", file=sys.stderr)
        return 2

    from huggingface_hub import HfApi

    token = load_token(args.env_file)
    api = HfApi(token=token)
    who = api.whoami()
    _log(f"authenticated as: {who.get('name', '?')}")

    if args.status:
        print_status(api)
        return 0

    subsets = tuple(args.subsets) if args.subsets else TIER1_ORDER

    if args.verify:
        files = _repo_files(api)
        all_ok = all(verify_subset(api, token, s, files) for s in subsets)
        _log("VERIFY overall: " + ("PASS" if all_ok else "FAIL"))
        return 0 if all_ok else 1

    refusal = staging_write_refusal(api)
    if refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 2
    created = ensure_repo(api, token)
    files = _repo_files(api)
    if created or args.card_only or "README.md" not in files:
        refusal = card_overwrite_refusal(api, token, files)
        if refusal:
            print(f"refused: {refusal}", file=sys.stderr)
            return 2
        upload_card(api)
    if args.card_only:
        _log(f"card-only run complete: https://huggingface.co/datasets/{REPO_ID}")
        return 0

    for subset in subsets:
        preflight(subset)
        upload_subset(api, subset, args.workers)
        n = sum(1 for f in _repo_files(api)
                if f.startswith(f"{subset}/") and f.endswith(".jpg"))
        _log(f"{subset}: repo now holds {n:,}/{_expected_images(subset):,} jpgs")

    _log(f"done: https://huggingface.co/datasets/{REPO_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
