"""Per-query nDCG@5 for the unfused and fused systems of one subset (PS-0.3 hybrid fusion).

At every condition where the Surya OCR rows have a stored matrix (reduced grid: clean + 12
types x s{2,4}; tabfquad: clean + jpeg_compression_s2), for every visual row with a matrix at
that cell:
  visual alone, each OCR row alone (verified against results.jsonl metrics.ndcg@5),
  and per (visual row, OCR row): rrf (competition ranks, k = 60), minmax (equal weights),
  rrf_trecties (sensitivity: trec tie-broken ranks).
Cross-check: on sample cells every fused and unfused per-query vector is recomputed with the
project's dict-based docrobust.eval.metrics.ndcg_at_k.

Usage: python compute_fusion_cells.py --subset <subset>  -> cells_<subset>.npz + cells_<subset>.json
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from common_fusion import (FUSION_VARIANTS, MATRICES, OCRSYS, OCR_PRIMARY, OCR_ROWS, OUT, PILOT,
                           canonical_scores, full_ranks, gold_structure, load_store_rows,
                           matrix_slugs, minmax_norm, ndcg5, ndcg5_dict, parse_slug,
                           resolve_sorted_order, rrf, self_test, slug_to_model_id, store_index,
                           write_json)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--crosscheck-models", default="vidore/colpali-v1.3,MrLight/dse-qwen2-2b-mrl-v1")
    ap.add_argument("--crosscheck-slugs", default="clean,defocus_blur_s4,motion_blur_s2")
    args = ap.parse_args()
    subset = args.subset
    t0 = time.perf_counter()

    st = self_test()
    if not (st["competition_ranks_bruteforce_ok"] and st["competition_ranks_scipy_min_ok"]
            and st["trec_ranks_bruteforce_ok"] and st["ndcg_fastpath_vs_project_maxdiff"] < 1e-12
            and st["ndcg_generic_vs_project_maxdiff"] < 1e-12):
        raise SystemExit(f"self-test failed: {st}")

    qids, docids, qrels = resolve_sorted_order(subset)
    if docids != sorted(docids):
        raise RuntimeError("docids not sorted case-sensitively")
    nq, nd = len(qids), len(docids)
    gold_cols, gold_rels, single = gold_structure(qids, docids, qrels)

    rows = load_store_rows()
    sidx = store_index(rows)
    slug2id = slug_to_model_id(rows)

    conds = matrix_slugs(OCR_PRIMARY, subset)
    if not conds:
        raise SystemExit(f"{OCR_PRIMARY} has no matrices for {subset}")
    ocr_present = {o: matrix_slugs(o, subset) for o in OCR_ROWS}
    visual_models = []
    for mdir in sorted(MATRICES.iterdir()):
        if not (mdir / subset).is_dir():
            continue
        mid = slug2id.get(mdir.name)
        if mid is None:
            raise RuntimeError(f"matrix dir {mdir.name} has no results row naming its model")
        if mid in OCRSYS or mid in PILOT:
            continue
        visual_models.append(mid)
    vis_conds = {m: [c for c in matrix_slugs(m, subset) if c in conds] for m in visual_models}
    print(f"{subset}: {nq} queries x {nd} docs; single-gold rel=1: {single}; {len(conds)} Surya conditions; "
          f"{len(visual_models)} visual rows", flush=True)

    vis = {m: np.full((len(conds), nq), np.nan) for m in visual_models}
    ocr = {o: np.full((len(conds), nq), np.nan) for o in OCR_ROWS}
    fused = {(m, o, v): np.full((len(conds), nq), np.nan)
             for m in visual_models for o in OCR_ROWS for v in FUSION_VARIANTS}
    verification = []
    provenance = {}
    const_rows = {}          # (system, cond) -> number of constant rows in min-max
    zero_frac = {}           # (ocr, cond) -> fraction of exactly-zero scores
    crosscheck = []
    cc_models = [m for m in args.crosscheck_models.split(",") if m in visual_models]
    cc_slugs = set(args.crosscheck_slugs.split(","))

    def verify(model_id, slug, per_query):
        label = parse_slug(slug)[0]
        row = sidx.get((model_id, subset, label))
        stored = None if row is None else float(row["metrics"]["ndcg@5"])
        mean = float(np.mean(per_query))
        verification.append({"model_id": model_id, "condition": label, "recomputed_mean": mean,
                             "stored_ndcg5": stored,
                             "abs_dev": None if stored is None else abs(mean - stored)})

    for c_i, c in enumerate(conds):
        o_data = {}
        for o in OCR_ROWS:
            if c not in ocr_present[o]:
                continue
            S_o, prov = canonical_scores(o, subset, c, qids, docids)
            provenance[prov] = provenance.get(prov, 0) + 1
            nd_o = ndcg5(S_o, gold_cols, gold_rels, single)
            ocr[o][c_i] = nd_o
            verify(o, c, nd_o)
            comp_o, trec_o = full_ranks(S_o)
            mm_o, k_o = minmax_norm(S_o)
            const_rows[(o, c)] = k_o
            zero_frac[(o, c)] = float((S_o == 0).mean())
            o_data[o] = (S_o, comp_o, trec_o, mm_o)
        for m in visual_models:
            if c not in vis_conds[m]:
                continue
            S_v, prov = canonical_scores(m, subset, c, qids, docids)
            provenance[prov] = provenance.get(prov, 0) + 1
            nd_v = ndcg5(S_v, gold_cols, gold_rels, single)
            vis[m][c_i] = nd_v
            verify(m, c, nd_v)
            comp_v, trec_v = full_ranks(S_v)
            mm_v, k_v = minmax_norm(S_v)
            const_rows[(m, c)] = k_v
            do_cc = (m in cc_models) and (c in cc_slugs)
            if do_cc:
                crosscheck.append({"model_id": m, "condition": c, "system": "visual",
                                   "max_abs_diff": float(np.max(np.abs(nd_v - ndcg5_dict(S_v, qids, docids, qrels))))})
            for o, (S_o, comp_o, trec_o, mm_o) in o_data.items():
                F = {"rrf": rrf(comp_v, comp_o), "rrf_trecties": rrf(trec_v, trec_o), "minmax": 0.5 * (mm_v + mm_o)}
                for v, Sf in F.items():
                    nd_f = ndcg5(Sf, gold_cols, gold_rels, single)
                    fused[(m, o, v)][c_i] = nd_f
                    if do_cc:
                        crosscheck.append({"model_id": m, "condition": c, "system": f"{v}|{o}",
                                           "max_abs_diff": float(np.max(np.abs(nd_f - ndcg5_dict(Sf, qids, docids, qrels))))})
                if do_cc:
                    crosscheck.append({"model_id": m, "condition": c, "system": f"ocr|{o}",
                                       "max_abs_diff": float(np.max(np.abs(ocr[o][c_i] - ndcg5_dict(S_o, qids, docids, qrels))))})
        print(f"  [{c_i + 1}/{len(conds)}] {c}  {time.perf_counter() - t0:.0f}s", flush=True)

    devs = [e["abs_dev"] for e in verification if e["abs_dev"] is not None]
    n_missing_store = sum(1 for e in verification if e["abs_dev"] is None)
    summary = {
        "subset": subset, "n_queries": nq, "n_docs": nd, "single_gold_rel1": single,
        "conditions": conds, "visual_models": visual_models, "ocr_rows": OCR_ROWS,
        "visual_conditions_present": {m: len(v) for m, v in vis_conds.items()},
        "ocr_conditions_present": {o: len(v) for o, v in ocr_present.items()},
        "self_test": st,
        "verification": {
            "n_unfused_cells": len(verification), "n_without_store_row": n_missing_store,
            "max_abs_dev_mean_vs_store": float(max(devs)) if devs else None,
            "n_exact_zero_dev": int(sum(1 for d in devs if d == 0.0)),
            "cells": verification,
        },
        "crosscheck_project_metrics": {
            "n_vectors": len(crosscheck),
            "max_abs_diff": float(max(e["max_abs_diff"] for e in crosscheck)) if crosscheck else None,
            "items": crosscheck,
        },
        "column_order_provenance_counts": provenance,
        "minmax_constant_rows": {f"{k[0]}|{k[1]}": v for k, v in const_rows.items() if v},
        "ocr_zero_score_fraction": {f"{k[0]}|{k[1]}": v for k, v in zero_frac.items()},
        "seconds": time.perf_counter() - t0,
    }
    arrays = {"qids": np.array(qids), "conds": np.array(conds)}
    for m, a in vis.items():
        arrays[f"vis|{m}"] = a
    for o, a in ocr.items():
        arrays[f"ocr|{o}"] = a
    for (m, o, v), a in fused.items():
        arrays[f"fused|{m}|{o}|{v}"] = a
    np.savez_compressed(OUT / f"cells_{subset}.npz", **arrays)
    write_json(OUT / f"cells_{subset}.json", summary)
    print(f"{subset}: unfused cells {len(verification)}, max |dev| vs store "
          f"{summary['verification']['max_abs_dev_mean_vs_store']}, cross-check max diff "
          f"{summary['crosscheck_project_metrics']['max_abs_diff']}, {summary['seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
