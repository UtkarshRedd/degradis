"""Canonical corpus export: pinned-revision download, dedup, manifest, queries/qrels.

For each HF-backed registry subset key, loads the upstream dataset AT ITS PINNED
revision (``registry.SUBSETS[key].hf_revision`` — the Phase 2 wiring promised in
METHODS §3.3) and materializes the deduplicated page corpus plus the query/qrel
sidecars. Three upstream schemas are handled; the adapter is chosen from the
repository family (``schema_for``):

- ``vidore_v1`` (default; the ten v1.0 subsets): one ``test`` split with
  ``image, image_filename, query[, page]`` columns, loaded through ``datasets``.
- ``vidore_v3`` (``vidore/vidore_v3_*``; v1.1 hard split D1): parquet directories
  ``corpus/`` (corpus_id, image, doc_id, page_number_in_doc, markdown),
  ``queries/`` (query_id, query, language, content_type[list], query_format, ...)
  and ``qrels/`` (query_id, corpus_id, score 1 = critically / 2 = fully relevant,
  content_type). Files are fetched with ``hf_hub_download`` at the pin and read
  with pyarrow.
- ``real_mm_rag`` (``ibm-research/REAL-MM-RAG_*``; v1.1 hard split D2): one
  ``data/test`` parquet with one row per (page, query) plus one row per page
  without a query (``query`` null); ``image_filename`` = ``<deck>_page_<n>.png``
  carries the document id and page number.

Deduplication (all schemas)
---------------------------
Dedup key = ``(image_filename, page)`` when a page coordinate exists, else
``image_filename`` alone. v1: tatdqa's ``image_filename`` is the source PDF
path (277 unique values over 1,663 rows) while ``page`` distinguishes the
rendered pages of multi-page PDFs. v3: ``image_filename`` := ``doc_id`` and
``page`` := ``page_number_in_doc`` (0-based upstream numbering), so the
document-level tooling that groups pages by ``image_filename`` works unchanged.
REAL-MM-RAG: ``image_filename`` := deck id and ``page`` := the page number
parsed from the upstream filename (the upstream filename is kept in
``upstream_id``). Every row landing in the same dedup group must have
BIT-IDENTICAL pixels (``corruptions.base.pixel_checksum`` over the decoded RGB
uint8 array); any mismatch aborts the export — a data-integrity failure is
never silently resolved. Pixel-identical pages under *different* keys are
reported as cross-key duplicates but never merged (the key is the identity).

Duplicate-slide audit (v1.1 adapters; PS-D requirement for D2)
--------------------------------------------------------------
Quarterly earnings decks reuse slides, so a query's single verified gold page
may have unlabelled near-identical siblings. After the page pass the exporter
writes ``duplicate_audit.json`` with (a) exact duplicates = pixel-identical
pages under different keys, (b) near-duplicate candidate pairs from two
thumbnail criteria — a 64-bit DCT perceptual hash (32x32 grey, Hamming
distance <= ``PHASH_HAMMING_MAX``) and the mean squared error between 64x64
grey thumbnails (<= ``GRAY_MSE_MAX``, intensities in [0, 1]) — and (c) for the
most thumbnail-similar candidate pairs (up to ``MAX_FULLRES_PAIRS``; equal or
near-equal page sizes), the full-resolution fraction of pixels whose grey level
changes by more than 32 (``changed_fraction``: ~0 = re-render of the same
slide, small = template sibling with different numbers). Pairs are classified
as within- or cross-document, gold pages with an unjudged near-duplicate are
counted per query and per class, and examples are listed. Nothing is merged
automatically.

image_id scheme (deterministic, filesystem-safe, unique)
---------------------------------------------------------
``<tail>_<h10>`` where ``tail`` is the last <= 60 chars of the dedup key
(``image_filename`` plus ``_pg<page>`` when a page coordinate exists) with every
char outside ``[A-Za-z0-9_-]`` mapped to ``_``, and ``h10`` is the first 10 hex
chars of SHA-256 of ``"<image_filename>|<page>"``. The tail keeps ids
human-readable; the hash fragment guarantees uniqueness (enforced — a
collision aborts). Ids satisfy the ``build.py`` path-component guard (no
``/ \\ .. :``).

qid scheme
----------
v1 and REAL-MM-RAG: ``<subset>_q<row_index:05d>`` — ``row_index`` is the
0-based position in the test split AT THE PINNED REVISION, so qids are stable
across re-exports. Rows with null/empty queries are skipped (shiftproject
carries 900 nulls, FinSlides 1,541); duplicate query *texts* keep their per-row
qids (each row is its own (query, page) relevance assertion).
v3: ``<subset>_q<query_id:05d>`` with the upstream ``query_id`` (the queries
split holds six translations of every query; only ``language == "english"``
rows are exported, and a query with no relevant page is dropped and counted).

Outputs, per subset, under ``<out-root>/<subset>/``
---------------------------------------------------
- ``<image_id>.png``       unique pages, RGB uint8, lossless (each file is
                           reloaded after writing and its pixel checksum
                           verified to round-trip)
- ``corpus_manifest.csv``  subset, image_id, image_filename, width, height,
                           pixel_checksum, row_indices (";"-joined ascending
                           row indices referencing this page), page ("" when
                           there is no page coordinate); the v1.1 adapters add
                           ``upstream_id`` (v3 corpus_id / REAL-MM-RAG filename)
- ``queries.jsonl``        {"qid", "text"} per query; v3 adds "language",
                           "content_type", "query_format", "query_types",
                           "query_generator", "upstream_query_id"; REAL-MM-RAG
                           adds "rephrase_level_1..3", "answer", "upstream_id"
- ``qrels.jsonl``          {"qid", "image_id", "rel"} per relevance assertion.
                           ``rel`` is what ``docrobust.eval.metrics`` uses as the
                           graded gain (linear, trec_eval semantics), so the v3
                           adapter writes the upstream graded score into ``rel``
                           (1 or 2 — PS-D's primary graded nDCG@5) and repeats it
                           as ``grade``; binarise with ``rel > 0`` for the
                           binarised check. v1 / REAL-MM-RAG write ``rel = 1``.
- ``meta.json``            provenance (repo, revision, schema, counts) — v1.1
                           adapters only
- ``duplicate_audit.json`` v1.1 adapters only (see above)

Usage:
  python scripts/export_corpus.py --subsets shiftproject tatdqa tabfquad
  python scripts/export_corpus.py --subsets vidore_v3_finance_en realmmrag_finslides
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
from PIL import Image

from docrobust.corruptions.base import pixel_checksum
from docrobust.data.loader import as_array
from docrobust.data.registry import SubsetSpec, get_subset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = REPO_ROOT / "data_cache" / "corpora"

_SAFE = re.compile(r"[^A-Za-z0-9_-]+")
_TAIL_LEN = 60

MANIFEST_FIELDS = (
    "subset",
    "image_id",
    "image_filename",
    "width",
    "height",
    "pixel_checksum",
    "row_indices",
    "page",
)
# v1.1 adapters keep the upstream page identity next to the dedup key.
MANIFEST_FIELDS_V1_1 = MANIFEST_FIELDS + ("upstream_id",)

Schema = Literal["vidore_v1", "vidore_v3", "real_mm_rag"]
_SCHEMA_BY_REPO_PREFIX: tuple[tuple[str, Schema], ...] = (
    ("vidore/vidore_v3_", "vidore_v3"),
    ("ibm-research/REAL-MM-RAG_", "real_mm_rag"),
)

V3_QUERY_LANGUAGE = "english"  # PS-D.1: English queries only

# REAL-MM-RAG upstream filename: "<deck>_page_<n>.png"
_REAL_MM_RAG_FILENAME = re.compile(r"^(?P<doc>.+)_page_(?P<page>\d+)\.(?P<ext>png|jpe?g)$", re.IGNORECASE)

# Duplicate-slide audit thresholds (documented in duplicate_audit.json).
PHASH_HAMMING_MAX = 6  # of 63 informative bits; <= 6 is a conventional "near-certain match"
GRAY_MSE_MAX = 0.002  # 64x64 grey thumbnails in [0, 1]; RMSE ~0.045 (~11 grey levels)
CHANGED_PIXEL_DELTA = 32  # full-resolution grey-level change that counts as "changed"
MAX_FULLRES_PAIRS = 10_000  # the most thumbnail-similar candidate pairs re-read at full resolution
AUDIT_EXAMPLES = 25


def schema_for(spec: SubsetSpec) -> Schema:
    """Export adapter for a registry entry, from its upstream repository family."""
    repo = spec.hf_repo or ""
    for prefix, schema in _SCHEMA_BY_REPO_PREFIX:
        if repo.startswith(prefix):
            return schema
    return "vidore_v1"


def make_image_id(image_filename: str, page: str | None) -> str:
    """Deterministic filesystem-safe id: sanitized 60-char tail + 10-hex SHA-256 fragment."""
    key_text = image_filename if page is None else f"{image_filename}_pg{page}"
    tail = _SAFE.sub("_", key_text)[-_TAIL_LEN:].strip("_")
    h10 = hashlib.sha256(f"{image_filename}|{'' if page is None else page}".encode("utf-8")).hexdigest()[:10]
    return f"{tail}_{h10}" if tail else h10


def parse_real_mm_rag_filename(filename: str) -> tuple[str, str]:
    """'ibm-1q17-earnings-charts_page_15.png' -> ('ibm-1q17-earnings-charts', '15')."""
    match = _REAL_MM_RAG_FILENAME.match(filename)
    if match is None:
        raise ValueError(f"REAL-MM-RAG image_filename {filename!r} does not match '<deck>_page_<n>.<ext>'")
    return match.group("doc"), match.group("page")


@dataclass
class PageRecord:
    image_id: str
    image_filename: str
    page: str | None
    width: int
    height: int
    checksum: str
    row_indices: list[int] = field(default_factory=list)
    upstream_id: str | None = None


@dataclass
class ExportSummary:
    subset: str
    schema: str
    rows: int
    unique_pages: int
    unique_filenames: int
    cross_key_duplicate_pages: int
    queries: int
    qrels: int
    png_bytes: int
    dropped_queries: int = 0
    near_duplicate_pairs: int | None = None
    image_sizes: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# page writer shared by every adapter
# ---------------------------------------------------------------------------


def _grey_thumbs(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(32x32, 64x64) grey thumbnails in [0, 1] (antialiased) for the near-duplicate audit."""
    grey = Image.fromarray(arr).convert("L")
    t32 = np.asarray(grey.resize((32, 32), Image.LANCZOS), dtype=np.float32) / 255.0
    t64 = np.asarray(grey.resize((64, 64), Image.LANCZOS), dtype=np.float32) / 255.0
    return t32, t64


class _PageWriter:
    """Dedup-by-key page store: writes verified PNGs, keeps manifest records in first-encounter order."""

    def __init__(self, subset_key: str, subset_dir: Path, *, audit: bool) -> None:
        self.subset_key = subset_key
        self.subset_dir = subset_dir
        self.audit = audit
        self.pages: dict[tuple[str, str | None], PageRecord] = {}
        self._id_to_key: dict[str, tuple[str, str | None]] = {}
        self.thumbs32: list[np.ndarray] = []
        self.thumbs64: list[np.ndarray] = []

    def add(
        self,
        image_filename: str,
        page: str | None,
        arr: np.ndarray,
        row_idx: int,
        upstream_id: str | None = None,
    ) -> PageRecord:
        key = (image_filename, page)
        checksum = pixel_checksum(arr)
        record = self.pages.get(key)
        if record is None:
            image_id = make_image_id(image_filename, page)
            if image_id in self._id_to_key:  # hash-fragment collision between distinct keys
                raise RuntimeError(
                    f"{self.subset_key}: image_id collision {image_id!r} between keys "
                    f"{self._id_to_key[image_id]!r} and {key!r}"
                )
            self._id_to_key[image_id] = key
            png_path = self.subset_dir / f"{image_id}.png"
            Image.fromarray(arr).save(png_path)
            with Image.open(png_path) as reloaded:
                if pixel_checksum(as_array(reloaded)) != checksum:
                    raise RuntimeError(f"{self.subset_key}: PNG round-trip mismatch for {png_path}")
            record = PageRecord(
                image_id=image_id,
                image_filename=image_filename,
                page=page,
                width=int(arr.shape[1]),
                height=int(arr.shape[0]),
                checksum=checksum,
                upstream_id=upstream_id,
            )
            self.pages[key] = record
            if self.audit:
                t32, t64 = _grey_thumbs(arr)
                self.thumbs32.append(t32)
                self.thumbs64.append(t64)
        elif record.checksum != checksum:
            raise RuntimeError(
                f"{self.subset_key}: rows {record.row_indices[0]} and {row_idx} share dedup key {key!r} "
                f"but decode to different pixels ({record.checksum[:12]} vs {checksum[:12]})"
            )
        elif upstream_id is not None and record.upstream_id != upstream_id:
            raise RuntimeError(
                f"{self.subset_key}: upstream ids {record.upstream_id!r} and {upstream_id!r} both map to "
                f"dedup key {key!r} (the key parse is not injective)"
            )
        record.row_indices.append(row_idx)
        return record

    def write_manifest(self, fields: tuple[str, ...]) -> Path:
        manifest_path = self.subset_dir / "corpus_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(fields))
            writer.writeheader()
            for record in self.pages.values():
                row = {
                    "subset": self.subset_key,
                    "image_id": record.image_id,
                    "image_filename": record.image_filename,
                    "width": record.width,
                    "height": record.height,
                    "pixel_checksum": record.checksum,
                    "row_indices": ";".join(str(i) for i in record.row_indices),
                    "page": "" if record.page is None else record.page,
                }
                if "upstream_id" in fields:
                    row["upstream_id"] = "" if record.upstream_id is None else record.upstream_id
                writer.writerow(row)
        return manifest_path

    def cross_key_duplicate_groups(self) -> list[list[PageRecord]]:
        by_checksum: dict[str, list[PageRecord]] = defaultdict(list)
        for record in self.pages.values():
            by_checksum[record.checksum].append(record)
        return [group for group in by_checksum.values() if len(group) > 1]

    def cross_key_duplicate_count(self) -> int:
        return sum(len(g) - 1 for g in self.cross_key_duplicate_groups())

    def png_bytes(self) -> int:
        return sum((self.subset_dir / f"{r.image_id}.png").stat().st_size for r in self.pages.values())

    def image_sizes(self) -> dict[str, int]:
        counts = Counter(f"{r.width}x{r.height}" for r in self.pages.values())
        return dict(counts.most_common())

    def report_cross_key_duplicates(self) -> int:
        n = self.cross_key_duplicate_count()
        if n:
            print(
                f"[{self.subset_key}] note: {n} page(s) are pixel-identical to a page under a "
                "different dedup key (kept separate; the key is the identity)",
                flush=True,
            )
        return n


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# near-duplicate audit
# ---------------------------------------------------------------------------


def _phash64(thumb32: np.ndarray) -> int:
    """DCT perceptual hash: 8x8 low-frequency block of the 32x32 grey DCT, DC dropped, median split."""
    from scipy.fft import dctn

    block = dctn(thumb32.astype(np.float64), norm="ortho")[:8, :8].ravel()[1:]  # 63 coefficients
    bits = block > np.median(block)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _popcount64(x: np.ndarray) -> np.ndarray:
    """Bit count of a uint64 array (SWAR)."""
    x = x.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


class _GreyCache:
    """Bounded LRU of full-resolution grey pages (uint8) for the pairwise full-resolution check."""

    def __init__(self, subset_dir: Path, records: list[PageRecord], maxsize: int = 64) -> None:
        self.subset_dir = subset_dir
        self.records = records
        self.maxsize = maxsize
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

    def get(self, i: int) -> np.ndarray:
        arr = self._cache.get(i)
        if arr is None:
            with Image.open(self.subset_dir / f"{self.records[i].image_id}.png") as im:
                arr = np.asarray(im.convert("L"), dtype=np.uint8)
            self._cache[i] = arr
            if len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(i)
        return arr


def _changed_fraction(ga: np.ndarray, gb: np.ndarray) -> tuple[float, bool] | None:
    """(fraction of pixels whose grey level differs by more than CHANGED_PIXEL_DELTA, resized?).

    Equal sizes compare pixel-for-pixel. Nearly equal sizes (the same deck
    template rendered a few pixels apart, e.g. 1080x860 vs 1077x857: aspect
    ratio within 1.5 %, width within 5 %) compare after resampling ``gb`` to
    ``ga``'s size. Genuinely different formats return None.
    """
    resized = False
    if ga.shape != gb.shape:
        (ha, wa), (hb, wb) = ga.shape, gb.shape
        if abs((wa / ha) / (wb / hb) - 1.0) > 0.015 or abs(wa / wb - 1.0) > 0.05:
            return None
        gb = np.asarray(Image.fromarray(gb).resize((wa, ha), Image.BILINEAR), dtype=np.uint8)
        resized = True
    delta = np.abs(ga.astype(np.int16) - gb.astype(np.int16))
    return float(np.mean(delta > CHANGED_PIXEL_DELTA)), resized


def duplicate_audit(
    writer: _PageWriter,
    qrels: list[dict],
    queries: list[dict],
) -> dict:
    """Exact + near-duplicate page audit (see module docstring). Pure reporting; merges nothing."""
    records = list(writer.pages.values())
    n = len(records)
    ids = [r.image_id for r in records]
    docs = [r.image_filename for r in records]
    index = {r.image_id: i for i, r in enumerate(records)}

    # --- exact duplicates (pixel-identical, distinct keys)
    exact_groups = writer.cross_key_duplicate_groups()
    exact_pairs: set[tuple[int, int]] = set()
    for group in exact_groups:
        gi = sorted(index[r.image_id] for r in group)
        for a in range(len(gi)):
            for b in range(a + 1, len(gi)):
                exact_pairs.add((gi[a], gi[b]))

    # --- perceptual hash
    hashes = np.array([_phash64(t) for t in writer.thumbs32], dtype=np.uint64)
    hamming_hist = np.zeros(64, dtype=np.int64)
    phash_pairs: dict[tuple[int, int], int] = {}
    for i in range(n - 1):
        d = _popcount64(hashes[i] ^ hashes[i + 1 :])
        hamming_hist += np.bincount(d, minlength=64)[:64]
        for j in np.nonzero(d <= PHASH_HAMMING_MAX)[0]:
            phash_pairs[(i, i + 1 + int(j))] = int(d[j])

    # --- grey-thumbnail MSE (all pairs via the Gram trick)
    t64 = np.stack(writer.thumbs64).reshape(n, -1).astype(np.float64)
    sq = np.einsum("ij,ij->i", t64, t64)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (t64 @ t64.T)
    mse = np.maximum(d2, 0.0) / t64.shape[1]
    iu = np.triu_indices(n, k=1)
    mse_upper = mse[iu]
    mse_pairs = {
        (int(iu[0][k]), int(iu[1][k])): float(mse_upper[k]) for k in np.nonzero(mse_upper <= GRAY_MSE_MAX)[0]
    }
    mse_quantiles = {
        f"p{q}": float(np.quantile(mse_upper, q / 100.0)) for q in (0, 1, 5, 25, 50)
    } if mse_upper.size else {}

    # --- candidate pairs = union; full-resolution changed-pixel fraction
    candidates = sorted(set(phash_pairs) | set(mse_pairs) | exact_pairs)
    # Full-resolution check on the MAX_FULLRES_PAIRS most thumbnail-similar pairs
    # (exact pairs first, then by grey MSE and Hamming distance), visited in index
    # order so the LRU grey cache keeps each anchor page resident; any remainder
    # is classified "not_measured" and flagged in the method block.
    selected = sorted(
        sorted(
            candidates, key=lambda p: (0 if p in exact_pairs else 1, mse[p[0], p[1]], phash_pairs.get(p, 64))
        )[:MAX_FULLRES_PAIRS]
    )
    changed: dict[tuple[int, int], float | None] = {}
    resized_pairs: set[tuple[int, int]] = set()
    truncated = len(candidates) > len(selected)
    n_fullres = len(selected)
    print(
        f"[{writer.subset_key}] audit: {len(phash_pairs)} phash + {len(mse_pairs)} grey-MSE pairs -> "
        f"{len(candidates)} candidates; full-resolution check on {n_fullres}",
        flush=True,
    )
    grey_cache = _GreyCache(writer.subset_dir, records)
    for k, pair in enumerate(selected, start=1):
        if pair in exact_pairs:
            changed[pair] = 0.0
            continue
        measured = _changed_fraction(grey_cache.get(pair[0]), grey_cache.get(pair[1]))
        if measured is None:
            changed[pair] = None
        else:
            changed[pair] = measured[0]
            if measured[1]:
                resized_pairs.add(pair)
        if k % 1000 == 0:
            print(f"[{writer.subset_key}] audit: {k}/{n_fullres} full-resolution pair checks", flush=True)

    def classify(pair: tuple[int, int]) -> str:
        if pair in exact_pairs:
            return "exact"
        cf = changed.get(pair)
        if cf is None:
            return "different_size" if pair in changed else "not_measured"
        if cf < 0.001:
            return "visually_identical"
        if cf < 0.02:
            return "template_sibling"
        return "similar_layout"

    pair_class = {p: classify(p) for p in candidates}
    classes = Counter(pair_class.values())
    cross_doc = sum(1 for p in candidates if docs[p[0]] != docs[p[1]])

    # --- gold pages with an unjudged near-duplicate (the unlabelled-positive risk), per class:
    # exact / visually_identical neighbours are indistinguishable copies (true unlabelled
    # positives); template_sibling = same layout with a few values changed (distinguishable
    # only through the numbers); similar_layout = same template, different content.
    neighbours: dict[int, set[int]] = defaultdict(set)
    for a, b in candidates:
        neighbours[a].add(b)
        neighbours[b].add(a)
    judged: dict[str, set[str]] = defaultdict(set)
    for row in qrels:
        judged[row["qid"]].add(row["image_id"])
    affected_queries: set[str] = set()
    affected_cross_doc: set[str] = set()
    unjudged_pairs = 0
    affected_gold_pages: set[str] = set()
    per_class: dict[str, dict[str, set | int]] = defaultdict(
        lambda: {"queries": set(), "gold_pages": set(), "pairs": 0, "cross_document_pairs": 0}
    )
    gold_examples: list[dict] = []
    for qid, gold_ids in judged.items():
        for gid in gold_ids:
            gi = index.get(gid)
            if gi is None:
                continue
            for ni in neighbours.get(gi, ()):
                if ids[ni] in gold_ids:
                    continue
                pair = (gi, ni) if gi < ni else (ni, gi)
                cls = pair_class[pair]
                unjudged_pairs += 1
                affected_queries.add(qid)
                affected_gold_pages.add(gid)
                bucket = per_class[cls]
                bucket["queries"].add(qid)  # type: ignore[union-attr]
                bucket["gold_pages"].add(gid)  # type: ignore[union-attr]
                bucket["pairs"] += 1  # type: ignore[operator]
                if docs[ni] != docs[gi]:
                    affected_cross_doc.add(qid)
                    bucket["cross_document_pairs"] += 1  # type: ignore[operator]
                if cls in ("exact", "visually_identical"):
                    gold_examples.append(
                        {
                            "qid": qid,
                            "gold": records[gi].upstream_id or records[gi].image_id,
                            "unjudged_copy": records[ni].upstream_id or records[ni].image_id,
                            "class": cls,
                            "changed_fraction": changed.get(pair),
                            "cross_document": docs[ni] != docs[gi],
                        }
                    )
    indistinguishable_queries: set[str] = set()
    for cls in ("exact", "visually_identical"):
        if cls in per_class:
            indistinguishable_queries |= per_class[cls]["queries"]  # type: ignore[arg-type]
    gold_examples.sort(key=lambda e: (e["changed_fraction"] if e["changed_fraction"] is not None else 9.0, e["qid"]))

    # --- duplicate query texts
    by_text: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        by_text[q["text"].strip()].append(q)
    text_groups = [g for g in by_text.values() if len(g) > 1]
    differing = 0
    text_examples = []
    for group in text_groups:
        golds = [tuple(sorted(judged.get(q["qid"], ()))) for q in group]
        if len(set(golds)) > 1:
            differing += 1
            if len(text_examples) < 10:
                text_examples.append({"text": group[0]["text"], "qids": [q["qid"] for q in group], "gold": golds})

    def describe(i: int) -> dict:
        r = records[i]
        return {"image_id": r.image_id, "image_filename": r.image_filename, "page": r.page, "upstream_id": r.upstream_id}

    def example(pair: tuple[int, int]) -> dict:
        return {
            "a": describe(pair[0]),
            "b": describe(pair[1]),
            "class": pair_class[pair],
            "hamming": phash_pairs.get(pair),
            "gray_mse": round(mse[pair[0], pair[1]], 6),
            "changed_fraction": changed.get(pair),
            "resized_for_comparison": pair in resized_pairs,
            "cross_document": docs[pair[0]] != docs[pair[1]],
        }

    ranked = sorted(candidates, key=lambda p: (changed.get(p) if changed.get(p) is not None else 9.0, mse[p[0], p[1]]))
    examples = [example(p) for p in ranked[:AUDIT_EXAMPLES]]
    cross_examples = [example(p) for p in ranked if docs[p[0]] != docs[p[1]]][:AUDIT_EXAMPLES]
    gold_page_ids = {gid for gold_ids in judged.values() for gid in gold_ids}
    examples_by_class = {
        cls: [
            example(p)
            for p in ranked
            if pair_class[p] == cls and (ids[p[0]] in gold_page_ids or ids[p[1]] in gold_page_ids)
        ][:8]
        for cls in sorted(classes)
    }

    return {
        "subset": writer.subset_key,
        "pages": n,
        "documents": len(set(docs)),
        "method": {
            "exact": "pixel_checksum equality across distinct dedup keys (never merged)",
            "phash": f"64-bit DCT hash of the 32x32 grey thumbnail (DC dropped), Hamming <= {PHASH_HAMMING_MAX}",
            "gray_mse": f"MSE between 64x64 grey thumbnails in [0,1], <= {GRAY_MSE_MAX}",
            "changed_fraction": (
                f"full-resolution fraction of pixels with |grey delta| > {CHANGED_PIXEL_DELTA} on the "
                f"{MAX_FULLRES_PAIRS} most thumbnail-similar pairs (near-equal sizes resampled: aspect "
                "ratio within 1.5 %, width within 5 %); classes: exact, visually_identical (< 0.001), "
                "template_sibling (< 0.02), similar_layout, different_size, not_measured"
            ),
            "fullres_pairs_measured": n_fullres,
            "fullres_pair_cap": MAX_FULLRES_PAIRS,
            "fullres_pairs_truncated": truncated,
        },
        "exact_duplicates": {
            "pages_pixel_identical_to_another_key": writer.cross_key_duplicate_count(),
            "groups": len(exact_groups),
            "cross_document_groups": sum(1 for g in exact_groups if len({r.image_filename for r in g}) > 1),
            "examples": [[describe(index[r.image_id]) for r in g] for g in exact_groups[:AUDIT_EXAMPLES]],
        },
        "near_duplicates": {
            "phash_pairs": len(phash_pairs),
            "gray_mse_pairs": len(mse_pairs),
            "candidate_pairs_union": len(candidates),
            "candidate_pairs_cross_document": cross_doc,
            "candidate_pairs_by_class": dict(classes),
            "pages_with_candidate": len(neighbours),
            "hamming_histogram_0_to_15": hamming_hist[:16].tolist(),
            "gray_mse_quantiles": mse_quantiles,
            "examples": examples,
            "cross_document_examples": cross_examples,
            "examples_by_class_involving_a_gold_page": examples_by_class,
        },
        "gold_pages": {
            "queries_total": len(judged),
            "queries_with_unjudged_near_duplicate_of_a_gold_page": len(affected_queries),
            "queries_with_unjudged_near_duplicate_in_another_document": len(affected_cross_doc),
            "gold_pages_with_unjudged_near_duplicate": len(affected_gold_pages),
            "unjudged_gold_neighbour_pairs": unjudged_pairs,
            "queries_with_indistinguishable_unjudged_copy": len(indistinguishable_queries),
            "by_class": {
                cls: {
                    "queries": len(b["queries"]),  # type: ignore[arg-type]
                    "gold_pages": len(b["gold_pages"]),  # type: ignore[arg-type]
                    "pairs": b["pairs"],
                    "cross_document_pairs": b["cross_document_pairs"],
                }
                for cls, b in sorted(per_class.items())
            },
            "indistinguishable_examples": gold_examples[:AUDIT_EXAMPLES],
        },
        "duplicate_query_texts": {
            "groups": len(text_groups),
            "groups_with_differing_gold_pages": differing,
            "examples": text_examples,
        },
    }


# ---------------------------------------------------------------------------
# HF helpers for the parquet adapters
# ---------------------------------------------------------------------------


def _pinned_parquet_files(spec: SubsetSpec, prefix: str) -> list[Path]:
    """Download (cached) every ``<prefix>*.parquet`` of the repo at the pinned revision; sorted local paths."""
    from huggingface_hub import HfApi, hf_hub_download  # deferred: HF_HOME must be set before import

    assert spec.hf_repo is not None and spec.hf_revision is not None
    names = sorted(
        f
        for f in HfApi().list_repo_files(spec.hf_repo, repo_type="dataset", revision=spec.hf_revision)
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    if not names:
        raise RuntimeError(f"{spec.key}: no parquet files under {prefix!r} in {spec.hf_repo} @ {spec.hf_revision}")
    return [
        Path(hf_hub_download(spec.hf_repo, f, repo_type="dataset", revision=spec.hf_revision)) for f in names
    ]


def _iter_parquet_rows(paths: list[Path], columns: list[str], batch_size: int = 64) -> Iterator[dict]:
    import pyarrow.parquet as pq

    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def _read_parquet_rows(paths: list[Path]) -> list[dict]:
    import pyarrow.parquet as pq

    rows: list[dict] = []
    for path in paths:
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def _decode_image(cell: dict | bytes) -> np.ndarray:
    data = cell["bytes"] if isinstance(cell, dict) else cell
    with Image.open(io.BytesIO(data)) as im:
        return as_array(im)


def _write_meta(subset_dir: Path, spec: SubsetSpec, schema: str, counts: dict) -> None:
    (subset_dir / "meta.json").write_text(
        json.dumps(
            {
                "subset_key": spec.key,
                "hf_repo": spec.hf_repo,
                "hf_revision": spec.hf_revision,
                "schema": schema,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                **counts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _update_meta_with_audit(subset_dir: Path, audit: dict) -> None:
    """Record the duplicate-audit headline numbers in meta.json (which is written before the audit)."""
    meta_path = subset_dir / "meta.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "duplicate_audit_at": datetime.now(timezone.utc).isoformat(),
            "exact_cross_key_duplicate_pages": audit["exact_duplicates"]["pages_pixel_identical_to_another_key"],
            "near_duplicate_candidate_pairs": audit["near_duplicates"]["candidate_pairs_union"],
            "near_duplicate_pairs_by_class": audit["near_duplicates"]["candidate_pairs_by_class"],
            "queries_with_indistinguishable_unjudged_copy": audit["gold_pages"][
                "queries_with_indistinguishable_unjudged_copy"
            ],
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


#: Pod-side exports (v1.1 campaign) skip the duplicate-slide audit: it changes
#: no page, query or qrel, its report already exists from the laptop export,
#: and on D1 its 10,000 full-resolution pair checks cost tens of minutes.
SKIP_AUDIT_ENV = "DOCROBUST_EXPORT_SKIP_AUDIT"


def _run_audit(writer: _PageWriter, qrels: list[dict], queries: list[dict], subset_dir: Path) -> dict:
    """Duplicate audit -> duplicate_audit.json, headline numbers -> meta.json."""
    if os.environ.get(SKIP_AUDIT_ENV) == "1":
        print(f"[{subset_dir.name}] duplicate audit SKIPPED ({SKIP_AUDIT_ENV}=1; pages, queries and "
              "qrels are unaffected)", flush=True)
        return {"skipped": True, "near_duplicates": {"candidate_pairs_union": None}}
    audit = duplicate_audit(writer, qrels, queries)
    (subset_dir / "duplicate_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _update_meta_with_audit(subset_dir, audit)
    return audit


# ---------------------------------------------------------------------------
# adapter: ViDoRe V1 (the ten v1.0 subsets) — unchanged behaviour
# ---------------------------------------------------------------------------


def export_vidore_v1(spec: SubsetSpec, out_root: Path) -> ExportSummary:
    from datasets import load_dataset  # deferred: HF_HOME must be set before import

    subset_key = spec.key
    print(f"[{subset_key}] loading {spec.hf_repo} @ {spec.hf_revision} (test split)...", flush=True)
    ds = load_dataset(spec.hf_repo, revision=spec.hf_revision, split="test")
    has_page = "page" in ds.column_names
    for required in ("image", "image_filename", "query"):
        if required not in ds.column_names:
            raise RuntimeError(f"{subset_key}: expected column {required!r}; got {ds.column_names}")

    subset_dir = out_root / subset_key
    subset_dir.mkdir(parents=True, exist_ok=True)
    writer = _PageWriter(subset_key, subset_dir, audit=False)
    queries: list[dict] = []
    qrels: list[dict] = []

    for idx, row in enumerate(ds):
        filename = row["image_filename"]
        page = str(row["page"]) if has_page else None
        record = writer.add(filename, page, as_array(row["image"]), idx)

        query = row["query"]
        if query is not None and str(query).strip():
            qid = f"{subset_key}_q{idx:05d}"
            queries.append({"qid": qid, "text": query})
            qrels.append({"qid": qid, "image_id": record.image_id, "rel": 1})

        if (idx + 1) % 200 == 0:
            print(f"[{subset_key}] {idx + 1}/{len(ds)} rows, {len(writer.pages)} unique pages", flush=True)

    writer.write_manifest(MANIFEST_FIELDS)
    _write_jsonl(subset_dir / "queries.jsonl", queries)
    _write_jsonl(subset_dir / "qrels.jsonl", qrels)
    cross_key_dupes = writer.report_cross_key_duplicates()

    summary = ExportSummary(
        subset=subset_key,
        schema="vidore_v1",
        rows=len(ds),
        unique_pages=len(writer.pages),
        unique_filenames=len({r.image_filename for r in writer.pages.values()}),
        cross_key_duplicate_pages=cross_key_dupes,
        queries=len(queries),
        qrels=len(qrels),
        png_bytes=writer.png_bytes(),
        image_sizes=writer.image_sizes(),
    )
    _print_done(summary)
    return summary


# ---------------------------------------------------------------------------
# adapter: ViDoRe V3 (corpus / queries / qrels parquet; graded, multi-page qrels)
# ---------------------------------------------------------------------------


def export_vidore_v3(spec: SubsetSpec, out_root: Path) -> ExportSummary:
    subset_key = spec.key
    print(f"[{subset_key}] fetching {spec.hf_repo} @ {spec.hf_revision} (queries, qrels, corpus parquet)...", flush=True)
    query_rows = _read_parquet_rows(_pinned_parquet_files(spec, "queries/"))
    qrel_rows = _read_parquet_rows(_pinned_parquet_files(spec, "qrels/"))
    corpus_files = _pinned_parquet_files(spec, "corpus/")
    try:
        doc_meta = _read_parquet_rows(_pinned_parquet_files(spec, "documents_metadata/"))
    except RuntimeError:
        doc_meta = []

    # --- queries: English rows only, keyed by upstream query_id
    english = [r for r in query_rows if r.get("language") == V3_QUERY_LANGUAGE]
    if not english:
        raise RuntimeError(f"{subset_key}: no queries with language == {V3_QUERY_LANGUAGE!r}")
    if len({r["query_id"] for r in english}) != len(english):
        raise RuntimeError(f"{subset_key}: duplicate query_id among {V3_QUERY_LANGUAGE} queries")
    english_ids = {r["query_id"] for r in english}

    # --- qrels: positive scores only, restricted to the exported queries
    positives: dict[int, list[dict]] = defaultdict(list)
    zero_score = 0
    for r in qrel_rows:
        if r["query_id"] not in english_ids:
            continue
        if int(r["score"]) <= 0:
            zero_score += 1
            continue
        positives[r["query_id"]].append(r)
    dropped = [r for r in english if r["query_id"] not in positives]
    kept = [r for r in english if r["query_id"] in positives]
    print(
        f"[{subset_key}] {len(query_rows)} query rows -> {len(english)} {V3_QUERY_LANGUAGE}; "
        f"{len(dropped)} without a relevant page dropped; {zero_score} score-0 qrels ignored",
        flush=True,
    )

    # --- corpus pass
    subset_dir = out_root / subset_key
    subset_dir.mkdir(parents=True, exist_ok=True)
    writer = _PageWriter(subset_key, subset_dir, audit=True)
    corpus_to_image: dict[int, str] = {}
    n_rows = 0
    for idx, row in enumerate(
        _iter_parquet_rows(corpus_files, ["corpus_id", "image", "doc_id", "page_number_in_doc"])
    ):
        n_rows = idx + 1
        corpus_id = int(row["corpus_id"])
        if corpus_id in corpus_to_image:
            raise RuntimeError(f"{subset_key}: corpus_id {corpus_id} occurs twice")
        record = writer.add(
            str(row["doc_id"]),
            str(row["page_number_in_doc"]),
            _decode_image(row["image"]),
            idx,
            upstream_id=str(corpus_id),
        )
        corpus_to_image[corpus_id] = record.image_id
        if n_rows % 200 == 0:
            print(f"[{subset_key}] {n_rows} corpus rows, {len(writer.pages)} unique pages", flush=True)

    # --- sidecars
    queries: list[dict] = []
    qrels: list[dict] = []
    for r in kept:
        qid = f"{subset_key}_q{int(r['query_id']):05d}"
        queries.append(
            {
                "qid": qid,
                "text": r["query"],
                "language": r["language"],
                "content_type": list(r.get("content_type") or []),
                "query_format": r.get("query_format"),
                "query_types": list(r.get("query_types") or []),
                "query_generator": r.get("query_generator"),
                "upstream_query_id": int(r["query_id"]),
            }
        )
        for qr in positives[r["query_id"]]:
            corpus_id = int(qr["corpus_id"])
            if corpus_id not in corpus_to_image:
                raise RuntimeError(f"{subset_key}: qrel references corpus_id {corpus_id} absent from the corpus")
            score = int(qr["score"])
            qrels.append(
                {
                    "qid": qid,
                    "image_id": corpus_to_image[corpus_id],
                    "rel": score,  # graded gain (metrics.py linear gains); binarise with rel > 0
                    "grade": score,
                    "content_type": list(qr.get("content_type") or []),
                }
            )

    writer.write_manifest(MANIFEST_FIELDS_V1_1)
    _write_jsonl(subset_dir / "queries.jsonl", queries)
    _write_jsonl(subset_dir / "qrels.jsonl", qrels)
    if doc_meta:
        _write_jsonl(subset_dir / "documents_metadata.jsonl", doc_meta)
    cross_key_dupes = writer.report_cross_key_duplicates()

    grade_counts = Counter(q["grade"] for q in qrels)
    counts = {
        "corpus_rows": n_rows,
        "unique_pages": len(writer.pages),
        "documents": len({r.image_filename for r in writer.pages.values()}),
        "query_rows_all_languages": len(query_rows),
        "queries_language": V3_QUERY_LANGUAGE,
        "queries": len(queries),
        "queries_dropped_no_relevant_page": len(dropped),
        "qrels": len(qrels),
        "qrels_by_grade": {str(k): v for k, v in sorted(grade_counts.items())},
        "score_zero_qrels_ignored": zero_score,
        "cross_key_pixel_duplicates": cross_key_dupes,
    }
    # meta.json first: an interrupted audit still leaves a complete, described export
    # (the audit alone can be re-run with --audit-only).
    _write_meta(subset_dir, spec, "vidore_v3", counts)
    audit = _run_audit(writer, qrels, queries, subset_dir)

    summary = ExportSummary(
        subset=subset_key,
        schema="vidore_v3",
        rows=n_rows,
        unique_pages=len(writer.pages),
        unique_filenames=counts["documents"],
        cross_key_duplicate_pages=cross_key_dupes,
        queries=len(queries),
        qrels=len(qrels),
        png_bytes=writer.png_bytes(),
        dropped_queries=len(dropped),
        near_duplicate_pairs=audit["near_duplicates"]["candidate_pairs_union"],
        image_sizes=writer.image_sizes(),
    )
    _print_done(summary)
    return summary


# ---------------------------------------------------------------------------
# adapter: REAL-MM-RAG (one row per (page, query) + null-query page rows)
# ---------------------------------------------------------------------------


def export_real_mm_rag(spec: SubsetSpec, out_root: Path) -> ExportSummary:
    subset_key = spec.key
    print(f"[{subset_key}] fetching {spec.hf_repo} @ {spec.hf_revision} (data/test parquet)...", flush=True)
    files = _pinned_parquet_files(spec, "data/test")

    subset_dir = out_root / subset_key
    subset_dir.mkdir(parents=True, exist_ok=True)
    writer = _PageWriter(subset_key, subset_dir, audit=True)
    queries: list[dict] = []
    qrels: list[dict] = []
    n_rows = 0
    columns = ["id", "image", "image_filename", "query", "rephrase_level_1", "rephrase_level_2", "rephrase_level_3", "answer"]
    for idx, row in enumerate(_iter_parquet_rows(files, columns)):
        n_rows = idx + 1
        filename = str(row["image_filename"])
        deck, page = parse_real_mm_rag_filename(filename)
        record = writer.add(deck, page, _decode_image(row["image"]), idx, upstream_id=filename)

        query = row["query"]
        if query is not None and str(query).strip():
            qid = f"{subset_key}_q{idx:05d}"
            queries.append(
                {
                    "qid": qid,
                    "text": query,
                    "rephrase_level_1": row.get("rephrase_level_1"),
                    "rephrase_level_2": row.get("rephrase_level_2"),
                    "rephrase_level_3": row.get("rephrase_level_3"),
                    "answer": row.get("answer"),
                    "upstream_id": row.get("id"),
                }
            )
            qrels.append({"qid": qid, "image_id": record.image_id, "rel": 1})
        if n_rows % 200 == 0:
            print(f"[{subset_key}] {n_rows} rows, {len(writer.pages)} unique pages", flush=True)

    writer.write_manifest(MANIFEST_FIELDS_V1_1)
    _write_jsonl(subset_dir / "queries.jsonl", queries)
    _write_jsonl(subset_dir / "qrels.jsonl", qrels)
    cross_key_dupes = writer.report_cross_key_duplicates()

    counts = {
        "rows": n_rows,
        "null_query_rows": n_rows - len(queries),
        "unique_pages": len(writer.pages),
        "documents": len({r.image_filename for r in writer.pages.values()}),
        "pages_with_query": len({q["image_id"] for q in qrels}),
        "queries": len(queries),
        "qrels": len(qrels),
        "cross_key_pixel_duplicates": cross_key_dupes,
    }
    _write_meta(subset_dir, spec, "real_mm_rag", counts)  # before the audit (see the v3 adapter)
    audit = _run_audit(writer, qrels, queries, subset_dir)

    summary = ExportSummary(
        subset=subset_key,
        schema="real_mm_rag",
        rows=n_rows,
        unique_pages=len(writer.pages),
        unique_filenames=counts["documents"],
        cross_key_duplicate_pages=cross_key_dupes,
        queries=len(queries),
        qrels=len(qrels),
        png_bytes=writer.png_bytes(),
        near_duplicate_pairs=audit["near_duplicates"]["candidate_pairs_union"],
        image_sizes=writer.image_sizes(),
    )
    _print_done(summary)
    return summary


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------

_ADAPTERS = {
    "vidore_v1": export_vidore_v1,
    "vidore_v3": export_vidore_v3,
    "real_mm_rag": export_real_mm_rag,
}


def _print_done(summary: ExportSummary) -> None:
    print(
        f"[{summary.subset}] done: {summary.rows} rows -> {summary.unique_pages} unique pages "
        f"({summary.unique_filenames} unique filenames), {summary.queries} queries, "
        f"{summary.png_bytes / 1e9:.2f} GB PNG",
        flush=True,
    )


def export_subset(subset_key: str, out_root: Path) -> ExportSummary:
    spec = get_subset(subset_key)
    if spec.hf_repo is None or spec.hf_revision is None:
        raise ValueError(f"subset {subset_key!r} has no HF repo/revision (eval-only) — nothing to export")
    return _ADAPTERS[schema_for(spec)](spec, out_root)


def audit_exported(subset_key: str, out_root: Path) -> dict:
    """Re-run the duplicate audit on an already exported tree (no download; manifest checksums re-verified)."""
    get_subset(subset_key)  # fail fast on unknown keys
    subset_dir = out_root / subset_key
    manifest_path = subset_dir / "corpus_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{subset_dir} holds no corpus_manifest.csv — export the subset first")
    writer = _PageWriter(subset_key, subset_dir, audit=True)
    with manifest_path.open(encoding="utf-8", newline="") as fh:
        for n, row in enumerate(csv.DictReader(fh), start=1):
            page = row["page"] or None
            with Image.open(subset_dir / f"{row['image_id']}.png") as im:
                arr = as_array(im)
            checksum = pixel_checksum(arr)
            if checksum != row["pixel_checksum"]:
                raise RuntimeError(f"{subset_key}: {row['image_id']}.png no longer matches its manifest checksum")
            writer.pages[(row["image_filename"], page)] = PageRecord(
                image_id=row["image_id"],
                image_filename=row["image_filename"],
                page=page,
                width=int(row["width"]),
                height=int(row["height"]),
                checksum=checksum,
                row_indices=[int(i) for i in row["row_indices"].split(";") if i],
                upstream_id=row.get("upstream_id") or None,
            )
            t32, t64 = _grey_thumbs(arr)
            writer.thumbs32.append(t32)
            writer.thumbs64.append(t64)
            if n % 500 == 0:
                print(f"[{subset_key}] audit: {n} pages read", flush=True)
    qrels = [json.loads(l) for l in (subset_dir / "qrels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    queries = [json.loads(l) for l in (subset_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    audit = _run_audit(writer, qrels, queries, subset_dir)
    near, gold = audit["near_duplicates"], audit["gold_pages"]
    print(
        f"[{subset_key}] audit: {audit['pages']} pages, exact cross-key duplicates "
        f"{audit['exact_duplicates']['pages_pixel_identical_to_another_key']}, candidate pairs "
        f"{near['candidate_pairs_union']} {near['candidate_pairs_by_class']}, queries with an "
        f"indistinguishable unjudged copy {gold['queries_with_indistinguishable_unjudged_copy']} "
        f"of {gold['queries_total']}",
        flush=True,
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subsets", nargs="+", required=True, help="registry subset keys (HF-backed)")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--audit-only", action="store_true",
        help="re-run the duplicate-slide audit on already exported trees (no download, no page writes)",
    )
    parser.add_argument(
        "--skip-audit", action="store_true",
        help=f"skip the v1.1 duplicate-slide audit (pod-side exports; same as {SKIP_AUDIT_ENV}=1)",
    )
    args = parser.parse_args(argv)
    if args.skip_audit:
        if args.audit_only:
            parser.error("--skip-audit and --audit-only are mutually exclusive")
        os.environ[SKIP_AUDIT_ENV] = "1"

    if not os.environ.get("HF_HOME"):
        hf_home = REPO_ROOT / "data_cache" / "hf"
        os.environ["HF_HOME"] = str(hf_home)
        print(f"HF_HOME unset; defaulting to {hf_home} (storage protocol: keep the cache off the profile drive)")

    if args.audit_only:
        for key in args.subsets:
            audit_exported(key, args.out_root)
        return 0

    summaries = [export_subset(key, args.out_root) for key in args.subsets]

    print("\n=== export summary ===")
    total_pages = total_queries = total_bytes = 0
    for s in summaries:
        sizes = ", ".join(f"{k}:{v}" for k, v in list(s.image_sizes.items())[:3])
        extra = ""
        if s.schema != "vidore_v1":
            extra = (
                f"  dropped_q={s.dropped_queries:3d}  exact_dup={s.cross_key_duplicate_pages:4d}  "
                f"near_dup_pairs={s.near_duplicate_pairs}"
            )
        print(
            f"{s.subset:>22s} [{s.schema}]: rows={s.rows:5d}  unique_pages={s.unique_pages:5d}  "
            f"unique_filenames={s.unique_filenames:5d}  queries={s.queries:5d}  "
            f"qrels={s.qrels:5d}  png_gb={s.png_bytes / 1e9:6.2f}  sizes=[{sizes}]{extra}"
        )
        total_pages += s.unique_pages
        total_queries += s.queries
        total_bytes += s.png_bytes
    print(f"{'TOTAL':>22s}: unique_pages={total_pages}  queries={total_queries}  png_gb={total_bytes / 1e9:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
