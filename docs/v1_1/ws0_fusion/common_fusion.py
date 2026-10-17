"""Shared helpers for the Degradis v1.1 WS-0 hybrid-fusion analysis (V1_1_PRESPEC.md PS-0.3).

Read-only against the repository. The per-query pipeline is the one the sibling
analyses built and verified (tatdqa_strata/compute_per_query.py, doclevel/common.py):
  * orderings : sorted-docid rule of scripts/merge_results.py (OrderResolver) via the
                project loader docrobust.retrieval.corpus.load_dataset_dir
  * matrices  : results/merged_v2/matrices/<model_slug>/<subset>/<condition_slug>.npz (+ .json)
  * ranking   : trec_eval semantics of docrobust.eval.metrics._ranked
                (score descending, ties broken by docid DESCENDING)
  * metric    : nDCG@5 as docrobust.eval.metrics.ndcg_at_k (linear gain, 1/log2(rank+1),
                ideal from all judged docs cut at k, 0 when IDCG = 0)
Fusion of two score matrices A (visual) and B (Surya OCR row) at the same (subset, condition):
  * rrf     : 1/(60 + r_A) + 1/(60 + r_B), r = competition ("min") rank, 1-based, so that a
              block of tied scores (BM25 zeros, fp16 ties) shares one rank and the tie order
              cannot leak docid order into the fused ranking   [primary]
  * rrf_trecties : same with the trec_eval tie-broken ranks (docid desc)   [sensitivity]
  * minmax  : per query, (s - min)/(max - min) over all candidate pages for each system
              (a constant row maps to 0 and is counted), then the equal-weight mean
Fused rankings are evaluated with the same trec rule (float64 scores, never re-cast to fp16).
"""
from __future__ import annotations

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
    r"\2899b45c-335c-4544-bbde-416d59846c53\scratchpad\v1_1\ws_0\fusion"
)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
import docrobust  # noqa: E402,F401  (import the package before anything torch-related on Windows)

VIS10 = [  # docs/paper/build_canonical.py VIS10 (headline fleet, full grid)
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
NEMOTRON = "nvidia/llama-nemotron-colembed-vl-3b-v2"
TOMORO = "TomoroAI/tomoro-colqwen3-embed-8b"
REDUCED_ROWS = [NEMOTRON, TOMORO]      # reduced-grid visual rows: reported individually, not in fleet means
VIS12 = VIS10 + REDUCED_ROWS
OCRSYS = ["ocr/bm25-tesseract", "ocr/bm25-surya", "ocr/bge-m3-surya"]
PILOT = {"vidore/colSmol-256M"}
OCR_PRIMARY = "ocr/bm25-surya"
OCR_SECONDARY = "ocr/bge-m3-surya"
OCR_ROWS = [OCR_PRIMARY, OCR_SECONDARY]

SURYA_SUBSETS = [
    "arxivqa", "docvqa", "syntheticdocqa_artificial_intelligence",
    "syntheticdocqa_government_reports", "syntheticdocqa_healthcare_industry", "tatdqa",
]
EXTRA_SUBSETS = ["tabfquad"]  # two Surya cells only (clean + jpeg_compression_s2)
ALL_SUBSETS = SURYA_SUBSETS + EXTRA_SUBSETS

RRF_K = 60
FUSION_VARIANTS = ["rrf", "minmax", "rrf_trecties"]
PRIMARY_VARIANTS = ["rrf", "minmax"]
TYPE_ORDER = [  # blur family first, then the two damaging physical types, then the rest
    "defocus_blur", "motion_blur", "ink_bleed", "bad_photocopy",
    "brightness", "contrast", "jpeg_compression", "perspective",
    "pixelate", "resolution_loss", "rotation", "shadow_lighting",
]
CI_FOCUS = ["defocus_blur_s4", "motion_blur_s4", "ink_bleed_s4"]
BOOT_B = 2000
BOOT_SEED = 20260925

_SLUG_RE = re.compile(r"^(?P<name>.+)_s(?P<sev>\d)$")


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def parse_slug(slug: str) -> tuple[str, str | None, int | None]:
    """'clean' | '<corruption>_s<N>' -> (label, corruption, severity)."""
    if slug == "clean":
        return "clean", None, None
    m = _SLUG_RE.match(slug)
    if m is None:
        raise ValueError(f"bad condition slug {slug!r}")
    return f"{m.group('name')}:{int(m.group('sev'))}", m.group("name"), int(m.group("sev"))


def cond_sort_key(slug: str):
    _, name, sev = parse_slug(slug)
    if name is None:
        return (-1, 0, "")
    return (TYPE_ORDER.index(name) if name in TYPE_ORDER else len(TYPE_ORDER), sev, name)


# ------------------------------------------------------------------ corpus / store
def resolve_sorted_order(subset: str):
    """The sorted-docid rule of scripts/merge_results.py (OrderResolver), via the project loader."""
    from docrobust.retrieval.corpus import load_dataset_dir

    ds = load_dataset_dir(CORPORA, subset)
    docids = sorted(p.image_id for p in ds.pages)
    docset = set(docids)
    qrels = {q: kept for q, docs in ds.qrels.items() if (kept := {d: r for d, r in docs.items() if d in docset})}
    qids = sorted(q for q in ds.queries if q in qrels)
    return qids, docids, qrels


def load_store_rows() -> list[dict]:
    return [json.loads(l) for l in (STORE / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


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


def matrix_slugs(model_id: str, subset: str) -> list[str]:
    d = MATRICES / model_slug(model_id) / subset
    if not d.is_dir():
        return []
    return sorted((p.stem for p in d.glob("*.npz")), key=cond_sort_key)


def load_matrix(model_id: str, subset: str, slug: str):
    base = MATRICES / model_slug(model_id) / subset / slug
    with np.load(base.with_suffix(".npz")) as z:
        scores = z["scores"]
    if scores.dtype != np.float16:
        raise RuntimeError(f"{base}: dtype {scores.dtype} != float16")
    side = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    return scores, side["qids"], side["docids"], side.get("metadata", {})


def canonical_scores(model_id: str, subset: str, slug: str, qids: list[str], docids: list[str]):
    """fp16 matrix -> float64 in the sorted-docid orderings; (scores, provenance string).

    Sidecar orderings equal to the rule are used as is; orderings with the same id SETS
    are reindexed (build_registered._canonical_matrix does the same); anything else refuses.
    """
    s16, sq, sd, meta = load_matrix(model_id, subset, slug)
    if s16.shape != (len(sq), len(sd)):
        raise RuntimeError(f"{model_id} {subset} {slug}: shape {s16.shape} != sidecar ({len(sq)}, {len(sd)})")
    S = s16.astype(np.float64)
    prov = str(meta.get("column_order_provenance", "sidecar"))
    if sq == qids and sd == docids:
        return S, prov
    if set(sq) != set(qids) or set(sd) != set(docids):
        raise RuntimeError(f"{model_id} {subset} {slug}: sidecar id sets differ from the corpus")
    qpos = {q: i for i, q in enumerate(sq)}
    dpos = {d: j for j, d in enumerate(sd)}
    S = S[np.ix_([qpos[q] for q in qids], [dpos[d] for d in docids])]
    return S, prov + "+reindexed_to_sorted_rule"


# ------------------------------------------------------------------ ranks, normalization, fusion
def full_ranks(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(competition ranks, trec ranks), both 1-based, from ONE stable argsort per row.

    Columns MUST be in ascending docid order. trec: score desc, docid (column) desc on ties.
    competition: 1 + #{docs with a strictly greater score} (tied docs share the smallest rank).
    """
    nq, nd = S.shape
    order_rev = np.argsort(-S[:, ::-1], axis=1, kind="stable")   # ties -> ascending reversed pos = desc col
    cols = nd - 1 - order_rev                                       # columns in trec order
    sorted_scores = np.take_along_axis(S, cols, axis=1)
    pos = np.broadcast_to(np.arange(nd, dtype=np.int64), (nq, nd))
    trec = np.empty((nq, nd), dtype=np.int64)
    np.put_along_axis(trec, cols, pos + 1, axis=1)
    is_new = np.ones((nq, nd), dtype=bool)
    is_new[:, 1:] = sorted_scores[:, 1:] != sorted_scores[:, :-1]
    first = np.maximum.accumulate(np.where(is_new, pos, 0), axis=1)
    comp = np.empty((nq, nd), dtype=np.int64)
    np.put_along_axis(comp, cols, first + 1, axis=1)
    return comp, trec


def minmax_norm(S: np.ndarray) -> tuple[np.ndarray, int]:
    lo = S.min(axis=1, keepdims=True)
    hi = S.max(axis=1, keepdims=True)
    span = hi - lo
    const = span[:, 0] == 0
    out = np.where(const[:, None], 0.0, (S - lo) / np.where(const[:, None], 1.0, span))
    return out, int(const.sum())


def rrf(rank_a: np.ndarray, rank_b: np.ndarray, k: int = RRF_K) -> np.ndarray:
    return 1.0 / (k + rank_a) + 1.0 / (k + rank_b)


# ------------------------------------------------------------------ nDCG@5 with exact trec semantics
def gold_structure(qids: list[str], docids: list[str], qrels: dict):
    dpos = {d: j for j, d in enumerate(docids)}
    gold_cols = [np.array([dpos[d] for d, r in qrels[q].items() if r > 0], dtype=np.int64) for q in qids]
    gold_rels = [np.array([r for d, r in qrels[q].items() if r > 0], dtype=np.int64) for q in qids]
    single = all(gc.size == 1 and int(gr[0]) == 1 for gc, gr in zip(gold_cols, gold_rels))
    return gold_cols, gold_rels, single


def _trec_rank_of(S: np.ndarray, rows: np.ndarray, g: np.ndarray) -> np.ndarray:
    """trec rank (1-based) of column g[i] in row rows[i]: 1 + #{s > s_g} + #{s == s_g and col > g}."""
    sub = S[rows]
    sg = sub[np.arange(len(rows)), g]
    cols = np.arange(S.shape[1])
    gt = (sub > sg[:, None]).sum(axis=1)
    eq_hi = ((sub == sg[:, None]) & (cols[None, :] > g[:, None])).sum(axis=1)
    return 1 + gt + eq_hi


def ndcg5(S: np.ndarray, gold_cols, gold_rels, single: bool, k: int = 5) -> np.ndarray:
    """Per-query nDCG@k of score matrix S (rows = sorted qids, cols = sorted docids)."""
    nq = S.shape[0]
    if single:
        g = np.fromiter((gc[0] for gc in gold_cols), dtype=np.int64, count=nq)
        r = _trec_rank_of(S, np.arange(nq), g).astype(np.float64)
        return np.where(r <= k, 1.0 / np.log2(r + 1.0), 0.0)   # IDCG = 1 for a single rel=1 gold
    out = np.zeros(nq, dtype=np.float64)
    for i in range(nq):
        gc, gr = gold_cols[i], np.maximum(gold_rels[i].astype(np.float64), 0.0)
        r = _trec_rank_of(S, np.full(gc.size, i), gc).astype(np.float64)
        hit = r <= k
        dcg = float(np.sum(gr[hit] / np.log2(r[hit] + 1.0)))
        ideal = np.sort(gr)[::-1][:k]
        idcg = float(np.sum(ideal / np.log2(np.arange(1, ideal.size + 1) + 1.0)))
        out[i] = dcg / idcg if idcg > 0.0 else 0.0
    return out


def ndcg5_dict(S: np.ndarray, qids: list[str], docids: list[str], qrels: dict) -> np.ndarray:
    """The project's own dict-based implementation (docrobust.eval.metrics.ndcg_at_k) as a cross-check."""
    from docrobust.eval import metrics as eval_metrics

    run = {q: dict(zip(docids, S[i].tolist())) for i, q in enumerate(qids)}
    per_query, _ = eval_metrics.ndcg_at_k(run, qrels, 5)
    return np.array([per_query[q] for q in qids], dtype=np.float64)


def self_test(seed: int = 0) -> dict:
    """Ranks and nDCG against brute force / scipy / the project function on tie-heavy random data."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(seed)
    S = rng.integers(0, 6, size=(40, 30)).astype(np.float64)   # heavy ties
    S[:, 5] = 0.0
    comp, trec = full_ranks(S)
    nd = S.shape[1]
    bf_comp = np.empty_like(comp)
    bf_trec = np.empty_like(trec)
    for i in range(S.shape[0]):
        for j in range(nd):
            gt = int((S[i] > S[i, j]).sum())
            bf_comp[i, j] = 1 + gt
            bf_trec[i, j] = 1 + gt + int(((S[i] == S[i, j]) & (np.arange(nd) > j)).sum())
    sp_comp = rankdata(-S, method="min", axis=1).astype(np.int64)
    qids = [f"q{i:03d}" for i in range(S.shape[0])]
    docids = [f"d{j:03d}" for j in range(nd)]
    qrels1 = {q: {docids[int(rng.integers(nd))]: 1} for q in qids}
    gc, gr, single = gold_structure(qids, docids, qrels1)
    fast = ndcg5(S, gc, gr, single)
    ref = ndcg5_dict(S, qids, docids, qrels1)
    pairs = rng.choice(nd, size=(len(qids), 2), replace=True)
    qrels2 = {q: {docids[int(a)]: 2, docids[int(b)]: 1} for q, (a, b) in zip(qids, pairs)}
    gc2, gr2, single2 = gold_structure(qids, docids, qrels2)
    gen = ndcg5(S, gc2, gr2, single2)
    ref2 = ndcg5_dict(S, qids, docids, qrels2)
    return {
        "competition_ranks_bruteforce_ok": bool((comp == bf_comp).all()),
        "competition_ranks_scipy_min_ok": bool((comp == sp_comp).all()),
        "trec_ranks_bruteforce_ok": bool((trec == bf_trec).all()),
        "ndcg_fastpath_vs_project_maxdiff": float(np.max(np.abs(fast - ref))),
        "ndcg_generic_vs_project_maxdiff": float(np.max(np.abs(gen - ref2))),
        "generic_path_used_multigold": (not single2),
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not serializable: {type(o)}")
