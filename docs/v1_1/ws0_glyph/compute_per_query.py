"""PS-0.4 step 3: per-query nDCG@5 for every stored (system, v1.0 subset, condition) cell with
condition in {clean, defocus_blur:3, defocus_blur:4}, verified against results.jsonl (CPU, minutes).

Exactly the tatdqa pipeline (docs/v1_1/ws0_tatdqa_strata/compute_per_query.py), per subset:
  * corpus   : docrobust.retrieval.corpus.load_dataset_dir(<DATA_ROOT>/data_cache/corpora, subset)
  * ordering : sorted-docid rule (docids sorted; qrels restricted to present docids; qids sorted among
               queries with gold); a sidecar ordering, when present, must equal the rule
  * run      : docrobust.retrieval.matrices.run_from_matrix (fp16 -> float64)
  * metric   : docrobust.eval.metrics.ndcg_at_k(run, qrels, 5) (trec_eval semantics)
Every recomputed cell mean must equal the stored nDCG@5 to 1e-6, else the script exits non-zero and the
analysis refuses to run. The frozen store is only read.

Outputs (<DATA_ROOT>/data_cache/v1_1/ws0_glyph/per_query/):
  <subset>.npz   scores (n_cells, n_queries) float64, qids, gold (gold image_id per qid)
  <subset>.json  cells [{model_id, condition, stored_ndcg5, recomputed_mean, abs_dev, provenance}]
and verification_per_query.json next to this script (committed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_glyph import (CONDITIONS, HERE, MATRICES, PER_QUERY_DIR, PILOT_ROWS, STORE,  # noqa: E402
                          V10_SUBSETS, iter_jsonl, resolve_sorted_order, write_json)

import docrobust  # noqa: E402,F401
import numpy as np  # noqa: E402
from docrobust.eval import metrics as eval_metrics  # noqa: E402
from docrobust.retrieval import matrices as mat  # noqa: E402

TOL = 1e-6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", default=V10_SUBSETS)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--out-dir", type=Path, default=PER_QUERY_DIR)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    store = [r for r in iter_jsonl(STORE / "results.jsonl")
             if r["condition"] in args.conditions and r["model_id"] not in PILOT_ROWS]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"conditions": args.conditions, "tolerance": TOL, "subsets": {}}
    worst_all = 0.0
    for subset in args.subsets:
        rows = sorted((r for r in store if r["subset"] == subset), key=lambda r: (r["model_id"], r["condition"]))
        qids, docids, qrels, _ds = resolve_sorted_order(subset)
        gold = []
        for q in qids:
            rel = [d for d, g in qrels[q].items() if g > 0]
            if len(rel) != 1:
                raise SystemExit(f"{subset}/{q}: expected exactly one gold page, found {len(rel)}")
            gold.append(rel[0])
        qpos = {q: i for i, q in enumerate(qids)}
        scores = np.full((len(rows), len(qids)), np.nan, dtype=np.float64)
        cells, worst = [], 0.0
        for ci, r in enumerate(rows):
            cond = mat.Condition.parse(r["condition"])
            base = MATRICES / mat.model_slug(r["model_id"]) / subset / cond.slug
            npz_path, json_path = base.with_suffix(".npz"), base.with_suffix(".json")
            if not npz_path.is_file():
                raise SystemExit(f"missing matrix {npz_path}")
            if json_path.is_file():
                matrix = mat.load_score_matrix(MATRICES, r["model_id"], subset, cond)
                if matrix.qids != qids or matrix.docids != docids:
                    raise SystemExit(f"{json_path}: sidecar orderings differ from the sorted-docid rule")
                prov = str(matrix.metadata.get("column_order_provenance", "sidecar"))
            else:
                with np.load(npz_path) as z:
                    sc = z["scores"]
                matrix = mat.ScoreMatrix(scores=sc, qids=qids, docids=docids, metadata={})
                prov = "resolved_sorted_docids (no sidecar)"
            if matrix.scores.dtype != np.float16 or matrix.scores.shape != (len(qids), len(docids)):
                raise SystemExit(f"{npz_path}: dtype {matrix.scores.dtype} shape {matrix.scores.shape}")
            per_query, mean5 = eval_metrics.ndcg_at_k(mat.run_from_matrix(matrix), qrels, 5)
            if len(per_query) != len(qids):
                raise SystemExit(f"{npz_path}: {len(per_query)} evaluated queries != {len(qids)}")
            for q, v in per_query.items():
                scores[ci, qpos[q]] = v
            stored = float(r["metrics"]["ndcg@5"])
            dev = abs(mean5 - stored)
            worst = max(worst, dev)
            cells.append({"model_id": r["model_id"], "condition": r["condition"], "stored_ndcg5": stored,
                          "recomputed_mean": float(mean5), "abs_dev": dev, "provenance": prov})
        if np.isnan(scores).any():
            raise SystemExit(f"{subset}: NaN per-query scores")
        np.savez_compressed(args.out_dir / f"{subset}.npz", scores=scores, qids=np.array(qids), gold=np.array(gold))
        write_json(args.out_dir / f"{subset}.json", cells)
        worst_all = max(worst_all, worst)
        summary["subsets"][subset] = {"n_cells": len(cells), "n_queries": len(qids), "n_docs": len(docids),
                                      "max_abs_dev": worst,
                                      "n_systems": len({c["model_id"] for c in cells})}
        print(f"{subset:40s} cells {len(cells):3d} queries {len(qids):5d} max|dev| {worst:.1e} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    summary.update({"max_abs_dev": worst_all, "pass": bool(worst_all <= TOL),
                    "n_cells": sum(v["n_cells"] for v in summary["subsets"].values()),
                    "seconds": round(time.perf_counter() - t0, 1)})
    write_json(HERE / "verification_per_query.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "subsets"}, indent=1))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
