"""Shared constants and helpers for the PS-0.4 fine-glyph covariate (Degradis v1.1, WS-0).

Data are read from the main checkout (git-ignored corpora, the frozen fp16 matrices); small,
committable outputs go next to these scripts; large intermediates (docTR word boxes, per-query
arrays) go to ``<DATA_ROOT>/data_cache/v1_1/ws0_glyph``.  ``DEGRADIS_DATA_ROOT`` overrides the
data root.  Nothing under ``results/merged_v2`` or ``docs/calibration`` is ever written.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT",
                                r"<home>\Downloads\GenAI Research Project\docrobust"))
CORPORA = DATA_ROOT / "data_cache" / "corpora"
STORE = DATA_ROOT / "results" / "merged_v2"
MATRICES = STORE / "matrices"
BIG = DATA_ROOT / "data_cache" / "v1_1" / "ws0_glyph"          # word boxes, per-query arrays
WORD_BOX_DIR = BIG / "word_boxes"
PER_QUERY_DIR = BIG / "per_query"
CALIB_PAGES = DATA_ROOT / "data_cache" / "calibration_pages"   # July panel (engine fingerprint only)
CALIB_OCR_CLEAN = DATA_ROOT / "docs" / "calibration" / "ocr_clean.jsonl"

# Import docrobust from THIS worktree (the shared venv has the main checkout installed editable).
if str(WORKTREE / "src") not in sys.path:
    sys.path.insert(0, str(WORKTREE / "src"))

V10_SUBSETS = [
    "arxivqa", "docvqa", "infovqa", "shiftproject",
    "syntheticdocqa_artificial_intelligence", "syntheticdocqa_energy",
    "syntheticdocqa_government_reports", "syntheticdocqa_healthcare_industry",
    "tabfquad", "tatdqa",
]
VIS10 = [  # docs/paper/build_canonical.py VIS10 (headline fleet)
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "ModernVBERT/colmodernvbert",
    "MrLight/dse-qwen2-2b-mrl-v1", "OpenSearch-AI/Ops-Colqwen3-4B",
    "vidore/colpali-v1.3", "vidore/colqwen2-v1.0", "vidore/colqwen2.5-v0.2",
    "Qwen/Qwen3-VL-Embedding-2B", "jinaai/jina-embeddings-v4#multi",
    "jinaai/jina-embeddings-v4#single",
]
PILOT_ROWS = {"vidore/colSmol-256M"}           # retained pilot row, outside every aggregate
CONDITIONS = ["clean", "defocus_blur:3", "defocus_blur:4"]
TARGET_CONDITIONS = ["defocus_blur:3", "defocus_blur:4"]
SEED = 20260925

# ---- covariate definition (proposed PS-0.4a; fixed before any word box exists) ----
TILE = 1024          # docTR detector input side; tiles are cut at native scale and white-padded to TILE x TILE
OVERLAP = 128        # tile overlap in native pixels; a word is kept by the tile whose core holds its centre
SMALL_PX = 12        # "share of words below 12 px" (PS-0.4)
MIN_WORDS = 5        # a page needs >= 5 kept words for a valid covariate
VERTICAL_MIN_CHARS = 3
VERTICAL_RATIO = 2.0  # a >=3-character word whose box is > 2x taller than wide is vertical text (height != glyph size)


def iter_jsonl(path: Path):
    """Yield parsed rows; a torn tail line from a killed run is skipped (recomputed on resume)."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_sorted_order(subset: str):
    """The sorted-docid rule of scripts/merge_results.py (OrderResolver), via the project loader."""
    from docrobust.retrieval.corpus import load_dataset_dir

    ds = load_dataset_dir(CORPORA, subset)
    docids = sorted(p.image_id for p in ds.pages)
    docset = set(docids)
    qrels = {q: kept for q, docs in ds.qrels.items() if (kept := {d: r for d, r in docs.items() if d in docset})}
    qids = sorted(q for q in ds.queries if q in qrels)
    return qids, docids, qrels, ds


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
