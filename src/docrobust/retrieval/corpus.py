"""Corpus / query / qrels loading, plus a pinned-revision HF export.

Expected on-disk layout under a corpora root (data_cache/corpora by default),
two accepted dialects:

  A. W5 corpus-export-agent dialect (what data_cache/corpora actually holds):
     <subset_key>/*.png                   # clean pages, flat; image_id = stem
     <subset_key>/queries.jsonl           # {"qid", "text"} per line
     <subset_key>/qrels.jsonl             # {"qid", "image_id", "rel"} per line
     <subset_key>/corpus_manifest.csv     # provenance manifest

  B. this module's export_subset dialect:
     <subset_key>/pages/<image_id>.png
     <subset_key>/queries.json            # [{"qid", "text"}, ...]
     <subset_key>/qrels.json              # {qid: {docid: rel_int}}
     <subset_key>/meta.json               # provenance (repo, revision, counts)

When no meta.json records the upstream revision, the registry pin
(SubsetSpec.hf_revision) is used — both exporters are contract-bound to it.

SHARD SOURCE (pre-built corrupted JPEGs). ``ShardSource`` reads the release
shard tree produced by docrobust.data.build.build_shard
(data_cache/shards_v1 layout):

    <root>/<subset>/<corruption>/s<severity>/<image_id>.jpg
    <root>/<subset>/manifest.jsonl   # seed / pixel-checksum / file sha256 rows

Shard JPEGs (q85) are the RELEASED artifact — the pixels users evaluate on —
so results computed from them are the benchmark-canonical numbers (the W5
gate measured a +63-180% wall-clock tax for corrupting on the fly instead).
Every consumption is manifest-verified: a condition's pages must ALL be
present in the manifest and on disk (fail loudly listing missing ids), and
decoding checks the manifest's file sha256 before trusting the bytes.

``export_subset`` downloads the PINNED upstream revision (registry
hf_revision, METHODS section 3.3 — this is the Phase 2 "HF download wiring")
and materializes that layout. Docids: the basename stem of the upstream
``image_filename`` (matching the W2-3 cache convention, e.g. "page_130"); on a
stem collision across source PDFs every colliding id gets a stable
"_<sha1[:8]>" suffix derived from the full upstream path. Queries: rows with a
non-null, non-empty query; qid = "q%04d" in first-appearance order; a repeated
query text maps to one qid whose qrels accumulate every gold page it appears
with (rel=1, ViDoRe convention).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from docrobust.data.paths import check_safe_name, safe_join
from docrobust.data.registry import get_subset

Qrels = dict[str, dict[str, int]]


@dataclass(frozen=True)
class CorpusPage:
    image_id: str
    path: Path


@dataclass
class RetrievalDataset:
    subset_key: str
    pages: list[CorpusPage]
    queries: dict[str, str]  # qid -> text
    qrels: Qrels
    upstream_revision: str | None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
_PAGE_EXTS = (".png", ".jpg", ".jpeg")


def _find_pages(subset_dir: Path) -> list[CorpusPage]:
    pages_dir = subset_dir / "pages"
    root = pages_dir if pages_dir.is_dir() else subset_dir
    pages = [
        CorpusPage(image_id=p.stem, path=p)
        for p in sorted(root.iterdir())
        if p.suffix.lower() in _PAGE_EXTS
    ]
    ids = [p.image_id for p in pages]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate image ids in {root}")
    return pages


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_queries(subset_dir: Path) -> dict[str, str]:
    json_path, jsonl_path = subset_dir / "queries.json", subset_dir / "queries.jsonl"
    if json_path.exists():
        rows = json.loads(json_path.read_text(encoding="utf-8"))
    elif jsonl_path.exists():
        rows = _read_jsonl(jsonl_path)
    else:
        raise FileNotFoundError(
            f"{subset_dir} lacks queries.json(l) — export the corpus first "
            "(scripts/run_retrieval.py --export-if-missing)"
        )
    queries = {row["qid"]: row["text"] for row in rows}
    if len(queries) != len(rows):
        raise ValueError(f"duplicate qids in {subset_dir}")
    return queries


def _load_qrels(subset_dir: Path) -> Qrels:
    json_path, jsonl_path = subset_dir / "qrels.json", subset_dir / "qrels.jsonl"
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        return {q: {d: int(r) for d, r in docs.items()} for q, docs in raw.items()}
    if jsonl_path.exists():
        qrels: Qrels = {}
        for row in _read_jsonl(jsonl_path):
            qrels.setdefault(row["qid"], {})[row["image_id"]] = int(row.get("rel", 1))
        return qrels
    raise FileNotFoundError(f"{subset_dir} lacks qrels.json(l) — export the corpus first")


def load_dataset_dir(corpora_root: Path | str, subset_key: str) -> RetrievalDataset:
    """Load pages + queries + qrels for one subset from an exported corpus dir."""
    spec = get_subset(subset_key)  # fail fast on unknown keys
    subset_dir = Path(corpora_root) / subset_key
    if not subset_dir.is_dir():
        raise FileNotFoundError(f"corpus dir not found: {subset_dir}")
    pages = _find_pages(subset_dir)
    if not pages:
        raise FileNotFoundError(f"no page images under {subset_dir}")

    queries = _load_queries(subset_dir)
    qrels = _load_qrels(subset_dir)
    missing = {d for docs in qrels.values() for d in docs} - {p.image_id for p in pages}
    if missing:
        raise ValueError(f"qrels reference {len(missing)} docids absent from the corpus, e.g. {sorted(missing)[:3]}")

    revision = None
    meta_path = subset_dir / "meta.json"
    if meta_path.exists():
        revision = json.loads(meta_path.read_text(encoding="utf-8")).get("hf_revision")
    if revision is None:
        revision = spec.hf_revision  # both exporters are contract-bound to the pin
    if revision is None and spec.generated is not None:
        # generated subset (no upstream repo): stamp the generator pin instead
        revision = spec.generated.revision

    return RetrievalDataset(
        subset_key=subset_key, pages=pages, queries=queries, qrels=qrels,
        upstream_revision=revision,
    )


def load_page_array(page: CorpusPage):
    """Decode a corpus page to the RGB uint8 contract array."""
    import numpy as np

    with Image.open(page.path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Shard source (pre-built corrupted JPEGs — the released artifact)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShardPage:
    """One manifest-backed corrupted JPEG: path + build lineage."""

    image_id: str
    path: Path
    seed: int  # derive_seed(subset|image_id|corruption|severity) recorded at build
    checksum: str  # pixel_checksum of the corrupted DECODED array (pre-encode)
    file_sha256: str | None  # sha256 of the encoded JPEG bytes on disk


class ShardSource:
    """Manifest-indexed reader for one subset's pre-built corruption shard.

    Parses ``<root>/<subset>/manifest.jsonl`` once and indexes rows by
    (corruption, severity). ``condition_pages`` returns the verified pages for
    one condition in the caller's docid order, failing loudly when any
    requested id is absent from the manifest or its file is missing on disk.

    COMPOUND EXTENSION TREE (dim_scan, 2026-07-20). The released core shards
    deliberately exclude the compound family (upload_release.py: dim_scan is
    a separate optional artifact), so compound conditions live in a SEPARATE
    shard tree with the same build_shard layout under its own root (pod-side:
    /workspace/shards_compound, built by matrix_pod.sh via build_shards.py
    --corruptions dim_scan at the release encode q85 + canonical derive_seed).
    Pass ``compound_root`` to additionally index that tree; its conditions
    resolve against the compound root while every main-tree condition keeps
    resolving exactly as before. Rules (all loud):

    - with ``compound_root``, at least ONE of the two manifests must exist
      (a compound-only assignment needs no core shard for the subset, a
      core-only phase needs no compound shard; the missing side simply
      contributes no conditions, and a condition found in neither still fails
      loudly in ``condition_pages``);
    - a (corruption, severity) present in BOTH manifests raises ValueError —
      the extension tree may only extend, never shadow, the main tree;
    - without ``compound_root`` behavior is identical to before.
    """

    def __init__(
        self,
        shards_root: Path | str,
        subset_key: str,
        *,
        compound_root: Path | str | None = None,
    ) -> None:
        self.root = Path(shards_root)
        self.subset_key = subset_key
        self.manifest_rel = f"{subset_key}/manifest.jsonl"
        self.manifest_path = self.root / subset_key / "manifest.jsonl"
        self.compound_root = Path(compound_root) if compound_root is not None else None
        self._index: dict[tuple[str, int], dict[str, ShardPage]] = {}
        #: (corruption, severity) -> manifest_rel that supplied the bucket, so
        #: lineage stamps cite the manifest actually consumed (compound
        #: conditions must reference the compound artifact, not the core one).
        self._bucket_manifest: dict[tuple[str, int], str] = {}

        if self.compound_root is None:
            if not self.manifest_path.exists():
                raise FileNotFoundError(
                    f"shard manifest not found: {self.manifest_path} — expected the "
                    "build_shard layout <root>/<subset>/manifest.jsonl"
                )
            self._manifest_desc = str(self.manifest_path)
            self._load_manifest(self.manifest_path, self.root, self.manifest_rel)
            return

        compound_manifest = self.compound_root / subset_key / "manifest.jsonl"
        loaded: list[Path] = []
        if not self.manifest_path.exists() and not compound_manifest.exists():
            raise FileNotFoundError(
                f"no shard manifest for subset {subset_key!r}: neither "
                f"{self.manifest_path} nor {compound_manifest} exists — expected "
                "the build_shard layout <root>/<subset>/manifest.jsonl in at "
                "least one of the two trees"
            )
        if self.manifest_path.exists():
            self._load_manifest(self.manifest_path, self.root, self.manifest_rel)
            loaded.append(self.manifest_path)
        if compound_manifest.exists():
            self._load_manifest(
                compound_manifest, self.compound_root, f"compound/{self.manifest_rel}"
            )
            loaded.append(compound_manifest)
        self._manifest_desc = " + ".join(str(p) for p in loaded)

    def _load_manifest(self, manifest_path: Path, root: Path, manifest_rel: str) -> None:
        """Index one manifest's rows, resolving file paths against ``root``."""
        for row in _read_jsonl(manifest_path):
            if row["dataset"] != self.subset_key:
                raise ValueError(
                    f"{manifest_path} row for dataset {row['dataset']!r} "
                    f"inside the {self.subset_key!r} shard — corrupt manifest"
                )
            corruption, severity = row["corruption"], int(row["severity"])
            key = (corruption, severity)
            owner = self._bucket_manifest.setdefault(key, manifest_rel)
            if owner != manifest_rel:
                raise ValueError(
                    f"condition {corruption}:{severity} appears in BOTH {owner} "
                    f"and {manifest_rel} for subset {self.subset_key!r} — "
                    "ambiguous shard source (the compound extension tree must "
                    "only extend, never shadow, the main tree)"
                )
            image_id = check_safe_name(row["image_id"], "image_id")
            rel = row.get("path") or f"{self.subset_key}/{corruption}/s{severity}/{image_id}.jpg"
            page = ShardPage(
                image_id=image_id,
                path=safe_join(root, rel),  # a crafted manifest cannot point outside the shard root
                seed=int(row["seed"]),
                checksum=row["checksum"],
                file_sha256=row.get("file_sha256"),
            )
            bucket = self._index.setdefault(key, {})
            if page.image_id in bucket:
                raise ValueError(
                    f"{manifest_path}: duplicate manifest row for "
                    f"{corruption}:{severity}/{page.image_id}"
                )
            bucket[page.image_id] = page

    def manifest_rel_for(self, corruption: str, severity: int) -> str:
        """The manifest_rel supplying one condition (lineage stamps cite it).

        Falls back to the main-tree spelling for conditions absent from every
        loaded manifest — ``condition_pages`` fails those loudly before any
        lineage is ever built, so the fallback is never stamped on a result.
        """
        return self._bucket_manifest.get((corruption, int(severity)), self.manifest_rel)

    def condition_pages(
        self, corruption: str, severity: int, image_ids: Sequence[str]
    ) -> list[ShardPage]:
        """Verified shard pages for one (corruption, severity), in ``image_ids`` order.

        Raises ValueError when the manifest lacks any requested id for the
        condition, FileNotFoundError when a manifest-listed file is absent —
        never silently substitutes or drops pages.
        """
        label = f"{corruption}:{severity}"
        bucket = self._index.get((corruption, int(severity)), {})
        missing = [i for i in image_ids if i not in bucket]
        if missing:
            shown = ", ".join(missing[:20]) + ("" if len(missing) <= 20 else f", ... ({len(missing) - 20} more)")
            raise ValueError(
                f"shard manifest {self._manifest_desc} is missing {len(missing)} of "
                f"{len(image_ids)} pages for condition {label}: {shown}"
            )
        pages = [bucket[i] for i in image_ids]
        absent = [p for p in pages if not p.path.exists()]
        if absent:
            shown = ", ".join(p.image_id for p in absent[:20]) + (
                "" if len(absent) <= 20 else f", ... ({len(absent) - 20} more)"
            )
            raise FileNotFoundError(
                f"{len(absent)} manifest-listed shard files missing on disk for "
                f"condition {label} (manifest {self.manifest_rel_for(corruption, severity)}): "
                f"{shown}"
            )
        return pages


def load_shard_page_array(page: ShardPage):
    """Decode a shard JPEG to RGB uint8, verifying the manifest's file sha256 first."""
    import numpy as np

    data = page.path.read_bytes()
    if page.file_sha256 is not None:
        digest = hashlib.sha256(data).hexdigest()
        if digest != page.file_sha256:
            raise ValueError(
                f"shard file sha256 mismatch for {page.path}: manifest "
                f"{page.file_sha256} != on-disk {digest} — shard is corrupt or stale"
            )
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def shard_lineage(manifest_rel: str, pages: Sequence[ShardPage]) -> dict[str, Any]:
    """Compact, recomputable lineage of the shard cells consumed for one condition.

    ``seed_checksum_sha256`` is sha256 over one ``image_id\\tseed\\tchecksum\\t
    file_sha256`` line per page, in the docid order actually embedded — anyone
    holding the released manifest can re-derive it and confirm which exact
    build cells produced a results row / matrix.
    """
    lines = [f"{p.image_id}\t{p.seed}\t{p.checksum}\t{p.file_sha256 or ''}" for p in pages]
    return {
        "manifest": manifest_rel,
        "n_pages": len(pages),
        "seed_checksum_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Export (network I/O lives HERE, never in docrobust.data.loader)
# ---------------------------------------------------------------------------
def _stable_ids(filenames: list[str]) -> dict[str, str]:
    """image_filename -> unique filesystem-safe image_id (stem, hash-suffixed on collision)."""
    stems: dict[str, list[str]] = {}
    for fn in filenames:
        stems.setdefault(Path(fn).stem, []).append(fn)
    out: dict[str, str] = {}
    for stem, fns in stems.items():
        if len(fns) == 1:
            out[fns[0]] = stem
        else:
            for fn in fns:
                out[fn] = f"{stem}_{hashlib.sha1(fn.encode('utf-8')).hexdigest()[:8]}"
    return out


def export_subset(
    subset_key: str,
    corpora_root: Path | str,
    *,
    revision: str | None = None,
    max_rows: int | None = None,
) -> RetrievalDataset:
    """Download one ViDoRe subset at its pinned revision and write the corpus layout.

    ``revision`` defaults to the registry pin (SubsetSpec.hf_revision).
    ``max_rows`` truncates the upstream row iteration (smoke/testing only —
    NOT the released corpus). Existing exports are not overwritten: if the
    subset dir already holds queries.json, the export is refused.
    """
    from datasets import load_dataset  # lazy: heavy import

    spec = get_subset(subset_key)
    if spec.generated is not None:
        raise ValueError(
            f"subset {subset_key!r} is generated ({spec.generated.generator}, {spec.generated.generator_version}); "
            "regenerate it with its generator instead of downloading"
        )
    if spec.hf_repo is None:
        raise ValueError(f"subset {subset_key!r} has no HF repo (eval-only tier)")
    if spec.grid != "v1.0":
        # The v1.1 hard-split repos (ViDoRe V3 corpus/queries/qrels parquet,
        # REAL-MM-RAG) are not the single-split ViDoRe-V1 schema this exporter
        # reads; their adapters live in scripts/export_corpus.py (dialect A).
        raise ValueError(
            f"subset {subset_key!r} (grid {spec.grid}) is not a ViDoRe-V1 schema; export it with "
            "scripts/export_corpus.py --subsets <key> and point --corpus-root at that tree"
        )
    revision = revision or spec.hf_revision

    subset_dir = Path(corpora_root) / subset_key
    if (subset_dir / "queries.json").exists():
        raise FileExistsError(f"{subset_dir} already exported; refusing to overwrite")
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(spec.hf_repo, split="test", revision=revision)
    n_rows = len(ds) if max_rows is None else min(max_rows, len(ds))

    filenames = [ds[i]["image_filename"] for i in range(n_rows)]
    id_by_filename = _stable_ids(sorted(set(filenames)))

    manifest_rows: list[dict[str, object]] = []
    exported: set[str] = set()
    queries: dict[str, str] = {}
    qid_by_text: dict[str, str] = {}
    qrels: Qrels = {}

    for i in range(n_rows):
        row = ds[i]
        filename = row["image_filename"]
        image_id = id_by_filename[filename]
        if image_id not in exported:
            img: Image.Image = row["image"].convert("RGB")
            img.save(pages_dir / f"{image_id}.png", format="PNG")
            manifest_rows.append(
                {
                    "image_id": image_id,
                    "image_filename": filename,
                    "width": img.width,
                    "height": img.height,
                }
            )
            exported.add(image_id)
        text = row.get("query")
        if text is None or not str(text).strip():
            continue
        text = str(text)
        qid = qid_by_text.get(text)
        if qid is None:
            qid = f"q{len(qid_by_text):04d}"
            qid_by_text[text] = qid
            queries[qid] = text
        qrels.setdefault(qid, {})[image_id] = 1

    (subset_dir / "queries.json").write_text(
        json.dumps([{"qid": q, "text": t} for q, t in queries.items()], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (subset_dir / "qrels.json").write_text(
        json.dumps(qrels, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with (subset_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "image_filename", "width", "height"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    (subset_dir / "meta.json").write_text(
        json.dumps(
            {
                "subset_key": subset_key,
                "hf_repo": spec.hf_repo,
                "hf_revision": revision,
                "n_pages": len(exported),
                "n_queries": len(queries),
                "n_rows_read": n_rows,
                "truncated": max_rows is not None,
                "exported_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return load_dataset_dir(corpora_root, subset_key)
