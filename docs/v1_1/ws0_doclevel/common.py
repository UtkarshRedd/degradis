"""Shared helpers for the Degradis v1.1 WS-0 document-level protocol analysis.

Read-only against the repository: manifests, queries, qrels, the frozen
results.jsonl and the fp16 matrices of results/merged_v2. Nothing here writes
anywhere except the scratchpad OUT directory.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"<home>\Downloads\GenAI Research Project\docrobust")
STORE = REPO / "results" / "merged_v2"
MATRICES = STORE / "matrices"
CORPORA = REPO / "data_cache" / "corpora"
OUT = Path(
    r"<home>\AppData\Local\Temp\claude\C--Users-<user>-Downloads-GenAI-Research-Project"
    r"\2899b45c-335c-4544-bbde-416d59846c53\scratchpad\v1_1\ws_0\doclevel"
)

# CPU only; docrobust is imported before anything that could pull torch (Windows rule).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

ALL_SUBSETS = [
    "arxivqa", "docvqa", "infovqa", "shiftproject",
    "syntheticdocqa_artificial_intelligence", "syntheticdocqa_energy",
    "syntheticdocqa_government_reports", "syntheticdocqa_healthcare_industry",
    "tabfquad", "tatdqa",
]
# Subsets the plan expects to carry multi-page documents (checked against the data in doc_structure.py).
PLAN_MULTIPAGE = [
    "shiftproject", "syntheticdocqa_artificial_intelligence", "syntheticdocqa_energy",
    "syntheticdocqa_government_reports", "syntheticdocqa_healthcare_industry", "tabfquad", "tatdqa",
]
SYNTHETIC = [
    "syntheticdocqa_artificial_intelligence", "syntheticdocqa_energy",
    "syntheticdocqa_government_reports", "syntheticdocqa_healthcare_industry",
]

VIS10 = [  # docs/paper/build_canonical.py VIS10 (headline fleet)
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
    "ModernVBERT/colmodernvbert",
    "MrLight/dse-qwen2-2b-mrl-v1",
    "OpenSearch-AI/Ops-Colqwen3-4B",
    "vidore/colpali-v1.3",
    "vidore/colqwen2-v1.0",
    "vidore/colqwen2.5-v0.2",
    "Qwen/Qwen3-VL-Embedding-2B",
    "jinaai/jina-embeddings-v4#multi",
    "jinaai/jina-embeddings-v4#single",
]
DAMAGING = ["defocus_blur", "motion_blur", "ink_bleed", "bad_photocopy"]
SEVERITIES = [1, 2, 3, 4]

_PAGE_SUFFIX = re.compile(r"/page_(\d+)\.jpg$")


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def condition_slug(label: str) -> str:
    if label == "clean":
        return "clean"
    name, _, sev = label.partition(":")
    return f"{name}_s{int(sev)}"


def parse_slug(slug: str) -> tuple[str, str | None, int | None]:
    """'clean' | '<corruption>_s<N>' -> (label, corruption, severity)."""
    if slug == "clean":
        return "clean", None, None
    m = re.match(r"^(?P<name>.+)_s(?P<sev>\d)$", slug)
    if m is None:
        raise ValueError(f"bad condition slug {slug!r}")
    return f"{m.group('name')}:{int(m.group('sev'))}", m.group("name"), int(m.group("sev"))


# ------------------------------------------------------------------ corpus + document structure
def doc_key_of(image_filename: str, page: str) -> str:
    """Source-document key of one manifest row.

    - '<...>/<doc>.pdf/page_N.jpg' (shiftproject, syntheticdocqa_*): the PDF path;
    - a PDF path with a separate page column (tatdqa): the path itself;
    - a bare document id with a page (docvqa): the id;
    - a unique file with an empty page (tabfquad, infovqa, arxivqa): the file name.
    """
    m = _PAGE_SUFFIX.search(image_filename)
    if m is not None:
        return image_filename[: m.start()]
    return image_filename


def load_manifest(subset: str) -> list[dict]:
    rows = []
    with (CORPORA / subset / "corpus_manifest.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            r = dict(r)
            r["doc_key"] = doc_key_of(r["image_filename"], r.get("page") or "")
            rows.append(r)
    return rows


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def resolve_sorted_order(subset: str):
    """The sorted-docid rule of scripts/merge_results.py (OrderResolver), via the project loader."""
    from docrobust.retrieval.corpus import load_dataset_dir

    ds = load_dataset_dir(CORPORA, subset)
    docids = sorted(p.image_id for p in ds.pages)
    docset = set(docids)
    qrels = {q: kept for q, docs in ds.qrels.items() if (kept := {d: r for d, r in docs.items() if d in docset})}
    qids = sorted(q for q in ds.queries if q in qrels)
    return qids, docids, qrels


# ------------------------------------------------------------------ store
def load_store_rows() -> list[dict]:
    return load_jsonl(STORE / "results.jsonl")


def store_index(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    idx: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        k = (r["model_id"], r["subset"], r["condition"])
        if k in idx:
            raise RuntimeError(f"duplicate store row {k}")
        idx[k] = r
    return idx


def slug_to_model_id(rows: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in rows:
        s = model_slug(r["model_id"])
        if out.setdefault(s, r["model_id"]) != r["model_id"]:
            raise RuntimeError(f"ambiguous slug {s}")
    return out


def load_matrix(model_id: str, subset: str, slug: str):
    base = MATRICES / model_slug(model_id) / subset / slug
    with np.load(base.with_suffix(".npz")) as z:
        scores = z["scores"]
    if scores.dtype != np.float16:
        raise RuntimeError(f"{base}: dtype {scores.dtype} != float16")
    side = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    return scores, side["qids"], side["docids"], side.get("metadata", {})


# ------------------------------------------------------------------ exact trec_eval ranking, vectorized
def trec_ranks(S: np.ndarray) -> np.ndarray:
    """1-based trec_eval rank of every column for every row.

    Ordering: score descending, ties broken by id DESCENDING; columns MUST be in
    ascending id order (case-sensitive), so 'id descending' == 'column index
    descending'. Exactly the semantics of docrobust.eval.metrics._ranked.
    """
    nq, nd = S.shape
    cols = np.broadcast_to(np.arange(nd, dtype=np.int64), S.shape)
    order = np.lexsort((-cols, -S), axis=-1)  # primary key: -S ascending; then -col ascending
    ranks = np.empty(S.shape, dtype=np.int64)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, nd + 1, dtype=np.int64), S.shape), axis=-1)
    return ranks


def ndcg_at_k_from_ranks(gold_ranks: list[np.ndarray], gold_rels: list[np.ndarray], k: int) -> np.ndarray:
    """Per-query nDCG@k given, per query, the trec ranks and graded rels of its judged docs.

    Linear gain, discount 1/log2(rank+1), ideal from ALL judged docs cut at k,
    0 when IDCG == 0 (docrobust.eval.metrics.ndcg_at_k).
    """
    out = np.zeros(len(gold_ranks), dtype=np.float64)
    for i, (r, rel) in enumerate(zip(gold_ranks, gold_rels)):
        rel = np.maximum(rel.astype(np.float64), 0.0)
        hit = r <= k
        dcg = float(np.sum(rel[hit] / np.log2(r[hit] + 1.0)))
        ideal = np.sort(rel)[::-1][:k]
        idcg = float(np.sum(ideal / np.log2(np.arange(1, ideal.size + 1) + 1.0)))
        out[i] = dcg / idcg if idcg > 0.0 else 0.0
    return out


def recall_at_k_from_ranks(gold_ranks: list[np.ndarray], gold_rels: list[np.ndarray], k: int) -> np.ndarray:
    out = np.zeros(len(gold_ranks), dtype=np.float64)
    for i, (r, rel) in enumerate(zip(gold_ranks, gold_rels)):
        relevant = rel > 0
        n_rel = int(relevant.sum())
        out[i] = float(np.sum(relevant & (r <= k))) / n_rel if n_rel else 0.0
    return out


def rr_from_ranks(gold_ranks: list[np.ndarray], gold_rels: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(len(gold_ranks), dtype=np.float64)
    for i, (r, rel) in enumerate(zip(gold_ranks, gold_rels)):
        rr = r[rel > 0]
        out[i] = 1.0 / float(rr.min()) if rr.size else 0.0
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not serializable: {type(o)}")
