"""Per-query nDCG@5 for every stored (model, tatdqa, condition) cell, with the
project's own machinery, verified against results.jsonl.

Pipeline (mirrors examples/quickstart.py step 2 and scripts/merge_results.py):
  * corpus  : docrobust.retrieval.corpus.load_dataset_dir(corpora_dir, 'tatdqa')
  * orderings: sorted-docid rule (OrderResolver): docids sorted case-sensitively,
    qrels restricted to docids present, qids sorted among queries with gold;
    the sidecar orderings are checked to equal the rule for every cell
  * run     : docrobust.retrieval.matrices.run_from_matrix (fp16 -> float64)
  * metric  : docrobust.eval.metrics.ndcg_at_k(run, qrels, 5) (trec_eval semantics)

Outputs (in OUT_DIR):
  per_query_ndcg5.npz  : scores (n_cells, n_queries) float64; qids (n_queries)
  cells.json           : [{model_id, condition, stored_ndcg5, recomputed_mean, abs_dev}]
  verification.json    : max |recomputed mean - stored| over all cells, pass flag

Nothing under the repository is modified; matrices are loaded one at a time.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO = Path(r"<home>\Downloads\GenAI Research Project\docrobust")
sys.path.insert(0, str(REPO / "src"))

import docrobust  # noqa: F401  (import the package before anything torch-related on Windows)
import numpy as np  # noqa: E402

from docrobust.eval import metrics as eval_metrics  # noqa: E402
from docrobust.retrieval import matrices as mat  # noqa: E402
from docrobust.retrieval.corpus import load_dataset_dir  # noqa: E402

STORE = REPO / "results" / "merged_v2"
CORPORA = REPO / "data_cache" / "corpora"
SUBSET = "tatdqa"
OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-6


def resolve_sorted_order(dataset):
    docids = sorted(p.image_id for p in dataset.pages)
    docset = set(docids)
    qrels = {
        qid: kept
        for qid, docs in dataset.qrels.items()
        if (kept := {d: r for d, r in docs.items() if d in docset})
    }
    qids = sorted(q for q in dataset.queries if q in qrels)
    return qids, docids, qrels


def main() -> int:
    t0 = time.perf_counter()
    rows = []
    with (STORE / "results.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["subset"] == SUBSET:
                    rows.append(r)
    print(f"{len(rows)} store rows for {SUBSET}", flush=True)

    dataset = load_dataset_dir(CORPORA, SUBSET)
    qids, docids, qrels = resolve_sorted_order(dataset)
    print(f"resolved: {len(qids)} qids x {len(docids)} docids; "
          f"{sum(len(v) for v in qrels.values())} qrels entries", flush=True)
    qpos = {q: i for i, q in enumerate(qids)}

    scores_out = np.full((len(rows), len(qids)), np.nan, dtype=np.float64)
    cells = []
    worst = 0.0
    for ci, r in enumerate(rows):
        cond = mat.Condition.parse(r["condition"])
        base = STORE / "matrices" / mat.model_slug(r["model_id"]) / SUBSET / cond.slug
        npz_path, json_path = base.with_suffix(".npz"), base.with_suffix(".json")
        if not npz_path.is_file():
            raise SystemExit(f"missing matrix {npz_path}")
        if json_path.is_file():
            matrix = mat.load_score_matrix(STORE / "matrices", r["model_id"], SUBSET, cond)
            if matrix.qids != qids or matrix.docids != docids:
                raise SystemExit(f"{json_path}: sidecar orderings differ from the sorted-docid rule")
            provenance = str(matrix.metadata.get("column_order_provenance", "sidecar"))
        else:
            with np.load(npz_path) as z:
                scores = z["scores"]
            matrix = mat.ScoreMatrix(scores=scores, qids=qids, docids=docids, metadata={})
            provenance = "resolved_sorted_docids (no sidecar)"
        if matrix.scores.dtype != np.float16:
            raise SystemExit(f"{npz_path}: expected float16, got {matrix.scores.dtype}")
        if matrix.scores.shape != (len(qids), len(docids)):
            raise SystemExit(f"{npz_path}: shape {matrix.scores.shape}")
        run = mat.run_from_matrix(matrix)
        per_query, mean5 = eval_metrics.ndcg_at_k(run, qrels, 5)
        if len(per_query) != len(qids):
            raise SystemExit(f"{npz_path}: {len(per_query)} evaluated queries != {len(qids)}")
        for q, v in per_query.items():
            scores_out[ci, qpos[q]] = v
        stored = float(r["metrics"]["ndcg@5"])
        dev = abs(mean5 - stored)
        worst = max(worst, dev)
        cells.append({
            "model_id": r["model_id"], "condition": r["condition"], "slug": cond.slug,
            "corruption": r.get("corruption"), "severity": r.get("severity"),
            "stored_ndcg5": stored, "recomputed_mean": float(mean5), "abs_dev": dev,
            "n_queries_store": r.get("n_queries"), "column_order_provenance": provenance,
        })
        del matrix, run
        if (ci + 1) % 25 == 0 or ci + 1 == len(rows):
            print(f"  {ci + 1}/{len(rows)} cells  worst |dev| so far {worst:.3e}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    assert not np.isnan(scores_out).any()
    np.savez_compressed(OUT_DIR / "per_query_ndcg5.npz", scores=scores_out, qids=np.array(qids))
    (OUT_DIR / "cells.json").write_text(json.dumps(cells, indent=1), encoding="utf-8")
    verification = {
        "n_cells": len(cells), "n_queries": len(qids), "n_docs": len(docids),
        "max_abs_dev_mean_vs_store": worst, "tolerance": TOL, "pass": bool(worst <= TOL),
        "n_cells_exact_zero_dev": int(sum(1 for c in cells if c["abs_dev"] == 0.0)),
        "provenance_counts": {p: sum(1 for c in cells if c["column_order_provenance"] == p)
                              for p in sorted({c["column_order_provenance"] for c in cells})},
        "seconds": time.perf_counter() - t0,
    }
    (OUT_DIR / "verification.json").write_text(json.dumps(verification, indent=1), encoding="utf-8")
    print(json.dumps(verification, indent=1))
    return 0 if verification["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
