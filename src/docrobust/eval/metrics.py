"""Numpy-native IR metrics matching pytrec_eval (trec_eval) semantics exactly.

Data model (trec conventions, identical to pytrec_eval):
- run   = {qid: {docid: score(float)}}
- qrels = {qid: {docid: graded_relevance(int)}}, rel > 0 means relevant

Pinned trec_eval semantics:
- ranking: score descending, ties broken by docid DESCENDING (trec_eval order)
- ndcg_cut_k: gain = rel (linear, NOT 2^rel - 1), discount = log2(rank + 1)
  with 1-based ranks; ideal ranking from ALL judged docs in qrels (cut at k);
  ndcg = 0 when IDCG = 0; negative rel treated as 0 gain
- recall_k: |relevant retrieved in top k| / |relevant judged| (set semantics);
  0 when the query has no relevant docs
- MRR@k: 1/rank of first rel>0 doc within the cutoff, 0 if none (equals
  trec_eval recip_rank when k >= run depth)
- evaluated queries = run keys ∩ qrels keys (pytrec_eval default, no -c)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pytrec_eval

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]
PerQuery = dict[str, float]

DEFAULT_PYTREC_MEASURES = ("ndcg_cut.5,10", "recall.5,10", "recip_rank")


def _ranked(doc_scores: Mapping[str, float]) -> np.ndarray:
    """Docids sorted by score descending, docid descending on ties (trec_eval)."""
    if not doc_scores:
        return np.array([], dtype="U1")
    docids = np.array(list(doc_scores.keys()))
    scores = np.array(list(doc_scores.values()), dtype=np.float64)
    # lexsort: last key primary -> ascending (score, docid); reversed -> both descending
    return docids[np.lexsort((docids, scores))[::-1]]


def _common_qids(run: Run, qrels: Qrels) -> list[str]:
    qids = sorted(run.keys() & qrels.keys())
    if not qids:
        raise ValueError("run and qrels share no query ids")
    return qids


def _discounts(n: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(n, dtype=np.float64) + 2.0)


def ndcg_at_k(run: Run, qrels: Qrels, k: int) -> tuple[PerQuery, float]:
    """(per-query nDCG@k, mean). Matches pytrec_eval ndcg_cut_k to <1e-6."""
    per_query: PerQuery = {}
    for qid in _common_qids(run, qrels):
        judged = qrels[qid]
        ranked = _ranked(run[qid])[:k]
        gains = np.array([max(judged.get(d, 0), 0) for d in ranked], dtype=np.float64)
        dcg = float(gains @ _discounts(gains.size))
        ideal = np.sort(np.maximum(np.fromiter(judged.values(), dtype=np.float64, count=len(judged)), 0.0))[::-1][:k]
        idcg = float(ideal @ _discounts(ideal.size))
        per_query[qid] = dcg / idcg if idcg > 0.0 else 0.0
    return per_query, float(np.mean(list(per_query.values())))


def recall_at_k(run: Run, qrels: Qrels, k: int) -> tuple[PerQuery, float]:
    """(per-query Recall@k, mean). Set semantics; matches pytrec_eval recall_k."""
    per_query: PerQuery = {}
    for qid in _common_qids(run, qrels):
        relevant = {d for d, rel in qrels[qid].items() if rel > 0}
        if not relevant:
            per_query[qid] = 0.0
            continue
        top = _ranked(run[qid])[:k]
        per_query[qid] = sum(1 for d in top if d in relevant) / len(relevant)
    return per_query, float(np.mean(list(per_query.values())))


def mrr_at_k(run: Run, qrels: Qrels, k: int) -> tuple[PerQuery, float]:
    """(per-query MRR@k, mean). Reciprocal rank of first rel>0 doc in top k, else 0."""
    per_query: PerQuery = {}
    for qid in _common_qids(run, qrels):
        judged = qrels[qid]
        rr = 0.0
        for rank, docid in enumerate(_ranked(run[qid])[:k], start=1):
            if judged.get(docid, 0) > 0:
                rr = 1.0 / rank
                break
        per_query[qid] = rr
    return per_query, float(np.mean(list(per_query.values())))


def evaluate_with_pytrec(
    run: Run,
    qrels: Qrels,
    measures: Iterable[str] = DEFAULT_PYTREC_MEASURES,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """pytrec_eval wrapper: ({qid: {measure: value}}, {measure: mean})."""
    evaluator = pytrec_eval.RelevanceEvaluator(
        {q: {d: int(r) for d, r in ds.items()} for q, ds in qrels.items()},
        set(measures),
    )
    per_query = evaluator.evaluate({q: {d: float(s) for d, s in ds.items()} for q, ds in run.items()})
    if not per_query:
        raise ValueError("pytrec_eval evaluated no queries (run/qrels disjoint?)")
    keys = sorted({m for res in per_query.values() for m in res})
    means = {m: float(np.mean([res[m] for res in per_query.values()])) for m in keys}
    return per_query, means


def cross_check(run: Run, qrels: Qrels, k_values: tuple[int, ...] = (5, 10), tol: float = 1e-6) -> dict[str, float]:
    """Assert numpy metrics agree with pytrec_eval within tol; return max abs diffs.

    Checks ndcg_cut_k / recall_k for each k, plus recip_rank vs MRR at full depth.
    """
    ks = ",".join(str(k) for k in k_values)
    per_query_pt, _ = evaluate_with_pytrec(run, qrels, (f"ndcg_cut.{ks}", f"recall.{ks}", "recip_rank"))
    qids = sorted(per_query_pt)

    diffs: dict[str, float] = {}
    for k in k_values:
        nd, _ = ndcg_at_k(run, qrels, k)
        rc, _ = recall_at_k(run, qrels, k)
        diffs[f"ndcg_cut_{k}"] = max(abs(nd[q] - per_query_pt[q][f"ndcg_cut_{k}"]) for q in qids)
        diffs[f"recall_{k}"] = max(abs(rc[q] - per_query_pt[q][f"recall_{k}"]) for q in qids)
    depth = max(len(docs) for docs in run.values())
    mrr, _ = mrr_at_k(run, qrels, depth)
    diffs["recip_rank"] = max(abs(mrr[q] - per_query_pt[q]["recip_rank"]) for q in qids)

    for measure, diff in diffs.items():
        if diff > tol:
            raise AssertionError(f"numpy vs pytrec_eval disagree on {measure}: max |diff| = {diff:.3e} > {tol:.0e}")
    return diffs
