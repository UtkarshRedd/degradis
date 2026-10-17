"""Tests for docrobust.eval.metrics: hand-computed fixtures + pytrec_eval parity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from docrobust.eval.metrics import (
    cross_check,
    evaluate_with_pytrec,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

# ---------------------------------------------------------------------------
# Hand-computed fixture. Rankings are score-descending, docid-descending on
# ties (trec_eval convention). Gains are plain rel; discount log2(rank + 1).
#
# q1: run ranking = [d1, d2, d3, d4, d5] (strict score order)
#     rels along ranking = [3, 1, 0, 2, 0]
#     DCG@5  = 3/log2(2) + 1/log2(3) + 0/log2(4) + 2/log2(5) + 0/log2(6)
#            = 3 + 0.63092975 + 0 + 0.86135312 + 0            = 4.49228287
#     ideal rels (from qrels) = [3, 2, 1]
#     IDCG@5 = 3/log2(2) + 2/log2(3) + 1/log2(4)
#            = 3 + 1.26185951 + 0.5                           = 4.76185951
#     nDCG@5 = 4.49228287 / 4.76185951                        = 0.94338837
#     DCG@3  = 3 + 0.63092975 + 0 = 3.63092975; IDCG@3 = IDCG@5 (3 judged)
#     nDCG@3 = 3.63092975 / 4.76185951                        = 0.76250249
#     recall@3 = |{d1,d2} ∩ {d1,d2,d4}| / 3 = 2/3;  recall@5 = 3/3 = 1
#     MRR@5 = 1/1 (d1, rel 3, at rank 1)
#
# q2: run ranking = [c, a, d]; rels = [0, 1, 0]; b (rel 2) never retrieved
#     DCG@5  = 1/log2(3)              = 0.63092975
#     IDCG@5 = 2/log2(2) + 1/log2(3)  = 2.63092975
#     nDCG@5 = 0.63092975 / 2.63092975 = 0.23981247
#     recall@5 = 1/2;  MRR@5 = 1/2 (a at rank 2)
#
# q3: TIE — dA and dB share score 1.0; trec_eval breaks ties by docid
#     DESCENDING, so ranking = [dB, dA]; rels = [0, 1]
#     nDCG@5 = (1/log2(3)) / (1/log2(2)) = 0.63092975
#     recall@5 = 1/1;  MRR@5 = 1/2
# ---------------------------------------------------------------------------

QRELS = {
    "q1": {"d1": 3, "d2": 1, "d4": 2},
    "q2": {"a": 1, "b": 2},
    "q3": {"dA": 1},
}
RUN = {
    "q1": {"d1": 0.9, "d2": 0.8, "d3": 0.7, "d4": 0.1, "d5": 0.05},
    "q2": {"c": 0.9, "a": 0.5, "d": 0.4},
    "q3": {"dA": 1.0, "dB": 1.0},
}

LOG2_3 = math.log2(3.0)
LOG2_5 = math.log2(5.0)

Q1_NDCG5 = (3.0 + 1.0 / LOG2_3 + 2.0 / LOG2_5) / (3.0 + 2.0 / LOG2_3 + 1.0 / 2.0)
Q1_NDCG3 = (3.0 + 1.0 / LOG2_3) / (3.0 + 2.0 / LOG2_3 + 1.0 / 2.0)
Q2_NDCG5 = (1.0 / LOG2_3) / (2.0 + 1.0 / LOG2_3)
Q3_NDCG5 = 1.0 / LOG2_3


class TestHandComputed:
    def test_ndcg_at_5(self):
        per_query, mean = ndcg_at_k(RUN, QRELS, 5)
        assert per_query["q1"] == pytest.approx(Q1_NDCG5, abs=1e-9)
        assert per_query["q1"] == pytest.approx(0.94338837, abs=1e-8)
        assert per_query["q2"] == pytest.approx(Q2_NDCG5, abs=1e-9)
        assert per_query["q2"] == pytest.approx(0.23981247, abs=1e-8)
        assert per_query["q3"] == pytest.approx(Q3_NDCG5, abs=1e-9)
        assert per_query["q3"] == pytest.approx(0.63092975, abs=1e-8)
        assert mean == pytest.approx((Q1_NDCG5 + Q2_NDCG5 + Q3_NDCG5) / 3.0, abs=1e-9)

    def test_ndcg_at_3(self):
        per_query, _ = ndcg_at_k(RUN, QRELS, 3)
        assert per_query["q1"] == pytest.approx(Q1_NDCG3, abs=1e-9)
        assert per_query["q1"] == pytest.approx(0.76250249, abs=1e-8)

    def test_recall(self):
        per3, _ = recall_at_k(RUN, QRELS, 3)
        per5, mean5 = recall_at_k(RUN, QRELS, 5)
        assert per3["q1"] == pytest.approx(2.0 / 3.0)
        assert per5["q1"] == pytest.approx(1.0)
        assert per5["q2"] == pytest.approx(0.5)  # b judged rel 2 but never retrieved
        assert per5["q3"] == pytest.approx(1.0)
        assert mean5 == pytest.approx((1.0 + 0.5 + 1.0) / 3.0)

    def test_mrr(self):
        per_query, mean = mrr_at_k(RUN, QRELS, 5)
        assert per_query["q1"] == pytest.approx(1.0)
        assert per_query["q2"] == pytest.approx(0.5)
        assert per_query["q3"] == pytest.approx(0.5)  # tie -> dB (rel 0) outranks dA
        assert mean == pytest.approx(2.0 / 3.0)

    def test_mrr_cutoff(self):
        # q2's first relevant doc is at rank 2 -> 0 under a @1 cutoff
        per_query, _ = mrr_at_k(RUN, QRELS, 1)
        assert per_query["q2"] == 0.0

    def test_hand_fixture_matches_pytrec(self):
        per_query, means = evaluate_with_pytrec(RUN, QRELS, ("ndcg_cut.3,5", "recall.5", "recip_rank"))
        assert per_query["q1"]["ndcg_cut_5"] == pytest.approx(Q1_NDCG5, abs=1e-9)
        assert per_query["q1"]["ndcg_cut_3"] == pytest.approx(Q1_NDCG3, abs=1e-9)
        assert per_query["q2"]["ndcg_cut_5"] == pytest.approx(Q2_NDCG5, abs=1e-9)
        assert per_query["q3"]["ndcg_cut_5"] == pytest.approx(Q3_NDCG5, abs=1e-9)
        assert per_query["q3"]["recip_rank"] == pytest.approx(0.5)  # confirms tie convention
        assert means["recall_5"] == pytest.approx((1.0 + 0.5 + 1.0) / 3.0)

    def test_no_relevant_docs_gives_zero(self):
        qrels = {"q": {"d1": 0}}
        run = {"q": {"d1": 1.0, "d2": 0.5}}
        assert ndcg_at_k(run, qrels, 5)[0]["q"] == 0.0
        assert recall_at_k(run, qrels, 5)[0]["q"] == 0.0
        assert mrr_at_k(run, qrels, 5)[0]["q"] == 0.0

    def test_disjoint_queries_raise(self):
        with pytest.raises(ValueError):
            ndcg_at_k({"qX": {"d": 1.0}}, QRELS, 5)


def _random_fixture(seed: int = 1234, n_queries: int = 50):
    """Random run/qrels: graded rel 0..3, deliberate score ties (2-decimal
    rounding), plus judged-but-unretrieved docs to stress ideal/recall."""
    rng = np.random.default_rng(seed)
    pool = [f"d{j:03d}" for j in range(80)]
    run, qrels = {}, {}
    for i in range(n_queries):
        qid = f"q{i:03d}"
        n_docs = int(rng.integers(15, 40))
        docs = rng.choice(pool, size=n_docs, replace=False)
        scores = np.round(rng.random(n_docs), 2)  # forces ties -> exercises tie-break
        run[qid] = {str(d): float(s) for d, s in zip(docs, scores)}
        judged = rng.choice(docs, size=10, replace=False)
        rels = rng.integers(0, 4, size=judged.size)
        if not (rels > 0).any():
            rels[0] = 1
        qrels[qid] = {str(d): int(r) for d, r in zip(judged, rels)}
        if i % 3 == 0:  # judged docs the system never retrieved
            qrels[qid][f"unret{i:03d}"] = int(rng.integers(1, 4))
    return run, qrels


class TestPytrecParity:
    def test_randomized_parity(self):
        run, qrels = _random_fixture()
        per_pt, _ = evaluate_with_pytrec(run, qrels, ("ndcg_cut.5,10", "recall.5,10", "recip_rank"))
        assert len(per_pt) == 50
        for k in (5, 10):
            nd, _ = ndcg_at_k(run, qrels, k)
            rc, _ = recall_at_k(run, qrels, k)
            for qid in per_pt:
                assert abs(nd[qid] - per_pt[qid][f"ndcg_cut_{k}"]) < 1e-6, (qid, k)
                assert abs(rc[qid] - per_pt[qid][f"recall_{k}"]) < 1e-6, (qid, k)
        depth = max(len(v) for v in run.values())
        mrr, _ = mrr_at_k(run, qrels, depth)
        for qid in per_pt:
            assert abs(mrr[qid] - per_pt[qid]["recip_rank"]) < 1e-6, qid

    def test_cross_check_passes(self):
        run, qrels = _random_fixture(seed=99)
        diffs = cross_check(run, qrels, k_values=(5, 10), tol=1e-6)
        assert set(diffs) == {"ndcg_cut_5", "ndcg_cut_10", "recall_5", "recall_10", "recip_rank"}
        assert all(d <= 1e-6 for d in diffs.values())

    def test_cross_check_detects_mismatch(self):
        # exponential-gain nDCG must NOT match pytrec_eval — guard the guard
        run = {"q": {"d1": 0.9, "d2": 0.8}}
        qrels = {"q": {"d1": 1, "d2": 3}}
        per_pt, _ = evaluate_with_pytrec(run, qrels, ("ndcg_cut.5",))
        exp_gain = ((2**1 - 1) + (2**3 - 1) / math.log2(3)) / ((2**3 - 1) + (2**1 - 1) / math.log2(3))
        assert abs(exp_gain - per_pt["q"]["ndcg_cut_5"]) > 1e-3
