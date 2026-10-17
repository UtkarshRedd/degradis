"""Steps 2-4 (raw): per-cell, per-query page- and document-level metrics for one subset.

For every (model, condition) matrix present under results/merged_v2/matrices/*/<subset>/:
  - verify the sidecar orderings against the sorted-docid rule (merge_results.OrderResolver);
  - page level: exact trec_eval ranks (score desc, docid desc on ties) from the fp16 values
    cast to float64, per-query nDCG@5 / recall@1 / RR; the means are compared with the
    stored results.jsonl metrics (the verification of step 2);
  - document level: a document's score is max over its pages (variant 'top2': sum of its two
    best pages; control 'nosib': the gold document represented by its gold page(s) only,
    competitors max-pooled); document qrels: relevant iff any page relevant; ranks with the
    same trec rule over documents sorted by doc key; per-query nDCG@5 / recall@1 / RR;
  - mechanism fields: rank of the best gold page, rank of the gold document (all variants),
    rank of the best non-gold sibling page, and whether the document's max came from a sibling.
Cross-check: on a sample of cells the document-level numbers are recomputed with
docrobust.eval.metrics (dict-based, pytrec_eval-parity implementation).

Usage: python compute_cells.py --subset <subset>   -> cells_<subset>.npz + cells_<subset>.json
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from common import (MATRICES, OUT, load_manifest, load_matrix, load_store_rows, ndcg_at_k_from_ranks,
                    parse_slug, recall_at_k_from_ranks, resolve_sorted_order, rr_from_ranks, slug_to_model_id,
                    store_index, trec_ranks, write_json)

FIELDS = [
    "page_ndcg5", "page_recall1", "page_rr",
    "doc_ndcg5_max", "doc_recall1_max", "doc_rr_max",
    "doc_ndcg5_top2", "doc_recall1_top2", "doc_rr_top2",
    "doc_ndcg5_nosib", "doc_recall1_nosib", "doc_rr_nosib",
    "gold_page_rank", "gold_doc_rank_max", "gold_doc_rank_top2", "gold_doc_rank_nosib",
    "best_sib_rank", "sib_carries", "gold_page_score", "best_sib_score", "best_other_doc_score",
]


def pool_docs(S: np.ndarray, doc_cols: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(max over pages, sum of top-2 pages) per document; shapes (nq, n_docs)."""
    nq = S.shape[0]
    mx = np.empty((nq, len(doc_cols)), dtype=np.float64)
    t2 = np.empty((nq, len(doc_cols)), dtype=np.float64)
    for j, cols in enumerate(doc_cols):
        sub = S[:, cols]
        mx[:, j] = sub.max(axis=1)
        if cols.size == 1:
            t2[:, j] = sub[:, 0]
        else:
            part = np.partition(sub, sub.shape[1] - 2, axis=1)[:, -2:]
            t2[:, j] = part.sum(axis=1)
    return mx, t2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--crosscheck-slugs", default="clean,defocus_blur_s4,bad_photocopy_s2",
                    help="condition slugs whose document-level metrics are re-derived with docrobust.eval.metrics")
    args = ap.parse_args()
    subset = args.subset
    t_start = time.perf_counter()

    # ---- orderings (sorted-docid rule) + qrels via the project loader
    qids, docids, qrels = resolve_sorted_order(subset)
    nq, nd = len(qids), len(docids)
    if docids != sorted(docids):
        raise RuntimeError("docids not sorted case-sensitively")
    dpos = {d: j for j, d in enumerate(docids)}

    # ---- document structure from the manifest
    man = load_manifest(subset)
    doc_of_page = {r["image_id"]: r["doc_key"] for r in man}
    missing = [d for d in docids if d not in doc_of_page]
    if missing:
        raise RuntimeError(f"{len(missing)} corpus pages missing from the manifest, e.g. {missing[:3]}")
    doc_keys = sorted({doc_of_page[d] for d in docids})  # ascending: tie-break by key desc == column desc
    kpos = {k: j for j, k in enumerate(doc_keys)}
    page_doc = np.array([kpos[doc_of_page[d]] for d in docids], dtype=np.int64)  # column -> doc column
    doc_cols = [np.flatnonzero(page_doc == j) for j in range(len(doc_keys))]
    n_docs = len(doc_keys)

    # ---- per-query gold structure (generic: graded, multi-gold), all single-gold in this corpus
    gold_cols = [np.array([dpos[d] for d, r in qrels[q].items() if r > 0], dtype=np.int64) for q in qids]
    gold_rels = [np.array([r for d, r in qrels[q].items() if r > 0], dtype=np.int64) for q in qids]
    gold_docs = []          # per query: distinct gold doc columns (sorted)
    gold_doc_rels = []      # per query: rel of each gold doc = max page rel
    sib_cols = []           # per query: non-gold pages of the gold document(s)
    for gc, gr in zip(gold_cols, gold_rels):
        docs = {}
        for c, r in zip(gc, gr):
            docs[page_doc[c]] = max(docs.get(page_doc[c], 0), int(r))
        dk = np.array(sorted(docs), dtype=np.int64)
        gold_docs.append(dk)
        gold_doc_rels.append(np.array([docs[k] for k in dk], dtype=np.int64))
        gset = set(gc.tolist())
        sib_cols.append(np.array([c for k in dk for c in doc_cols[k].tolist() if c not in gset], dtype=np.int64))
    n_multi_gold = sum(1 for gc in gold_cols if gc.size > 1)

    # ---- which cells exist (matrices) and the stored rows
    rows = load_store_rows()
    sidx = store_index(rows)
    slug2id = slug_to_model_id(rows)
    cells = []
    for mdir in sorted(MATRICES.iterdir()):
        sdir = mdir / subset
        if not sdir.is_dir():
            continue
        model_id = slug2id.get(mdir.name)
        if model_id is None:
            raise RuntimeError(f"matrix dir {mdir.name} has no results row to name its model")
        for npz in sorted(sdir.glob("*.npz")):
            cells.append((model_id, npz.stem))
    models = sorted({m for m, _ in cells})
    slugs = sorted({s for _, s in cells}, key=lambda s: ("" if s == "clean" else s))
    m_index = {m: i for i, m in enumerate(models)}
    s_index = {s: i for i, s in enumerate(slugs)}
    present = np.zeros((len(models), len(slugs)), dtype=bool)
    arrays = {f: np.full((len(models), len(slugs), nq), np.nan, dtype=np.float64) for f in FIELDS}

    # store rows for this subset without a matrix (coverage report)
    store_cells = {(m, c) for (m, s, c) in sidx if s == subset}
    matrix_cells = {(m, parse_slug(s)[0]) for m, s in cells}
    rows_without_matrix = sorted(store_cells - matrix_cells)
    matrices_without_row = sorted(matrix_cells - store_cells)

    verification = []   # per cell deviations
    crosscheck = []     # doc-level dict-based re-derivation on a sample
    reindexed = []      # cells whose sidecar orderings were not the sorted rule (reindexed by id)
    cross_slugs = set(args.crosscheck_slugs.split(","))
    from docrobust.eval import metrics as eval_metrics  # docrobust imported before anything heavy

    for model_id, slug in cells:
        label, _, _ = parse_slug(slug)
        scores16, sq, sd, meta = load_matrix(model_id, subset, slug)
        if scores16.shape != (len(sq), len(sd)):
            raise RuntimeError(f"{model_id} {subset} {slug}: shape {scores16.shape} != sidecar ({len(sq)}, {len(sd)})")
        S = scores16.astype(np.float64)
        if sq != qids or sd != docids:
            # A run that recorded its own (non-sorted) orderings in the sidecar: reindex rows and
            # columns to the sorted rule (build_registered._canonical_matrix does the same). The
            # id SETS must match the corpus exactly; anything else is refused loudly.
            if set(sq) != set(qids) or set(sd) != set(docids):
                raise RuntimeError(f"{model_id} {subset} {slug}: sidecar id sets differ from the corpus "
                                   f"(qids {len(set(sq) ^ set(qids))} / docids {len(set(sd) ^ set(docids))} symmetric diff)")
            qpos = {q: i for i, q in enumerate(sq)}
            dposs = {d: j for j, d in enumerate(sd)}
            qo = np.array([qpos[q] for q in qids], dtype=np.int64)
            do = np.array([dposs[d] for d in docids], dtype=np.int64)
            S = S[np.ix_(qo, do)]
            reindexed.append({"model_id": model_id, "condition": label,
                              "column_order_provenance": meta.get("column_order_provenance"),
                              "sidecar_docids_sorted": sd == sorted(sd)})
        mi, si = m_index[model_id], s_index[slug]
        present[mi, si] = True

        # ---------------- page level (exact trec ranks)
        R = trec_ranks(S)
        g_ranks = [R[i, gc] for i, gc in enumerate(gold_cols)]
        page_ndcg5 = ndcg_at_k_from_ranks(g_ranks, gold_rels, 5)
        page_recall1 = recall_at_k_from_ranks(g_ranks, gold_rels, 1)
        page_rr = rr_from_ranks(g_ranks, gold_rels)
        arrays["page_ndcg5"][mi, si] = page_ndcg5
        arrays["page_recall1"][mi, si] = page_recall1
        arrays["page_rr"][mi, si] = page_rr
        arrays["gold_page_rank"][mi, si] = [float(r.min()) for r in g_ranks]
        arrays["gold_page_score"][mi, si] = [float(S[i, gc].max()) for i, gc in enumerate(gold_cols)]
        best_sib_rank = np.full(nq, np.nan)
        best_sib_score = np.full(nq, np.nan)
        for i, sc in enumerate(sib_cols):
            if sc.size:
                best_sib_rank[i] = R[i, sc].min()
                best_sib_score[i] = S[i, sc].max()
        arrays["best_sib_rank"][mi, si] = best_sib_rank
        arrays["best_sib_score"][mi, si] = best_sib_score

        # stored-row verification (step 2)
        row = sidx.get((model_id, subset, label))
        if row is not None:
            dev = {
                "model_id": model_id, "condition": label,
                "ndcg5_recomputed": float(np.mean(page_ndcg5)), "ndcg5_stored": row["metrics"]["ndcg@5"],
                "dev_ndcg5": abs(float(np.mean(page_ndcg5)) - row["metrics"]["ndcg@5"]),
                "dev_recall1": abs(float(np.mean(page_recall1)) - row["metrics"]["recall@1"]),
                "dev_mrr": abs(float(np.mean(page_rr)) - row["metrics"]["mrr"]),
                "n_queries_stored": row["n_queries"], "n_queries": nq,
            }
            verification.append(dev)

        # ---------------- document level
        Dmax, Dtop2 = pool_docs(S, doc_cols)
        Dnosib = Dmax.copy()
        for i, (gd, gc) in enumerate(zip(gold_docs, gold_cols)):
            for k in gd:
                own = gc[page_doc[gc] == k]
                Dnosib[i, k] = S[i, own].max()
        for name, D in (("max", Dmax), ("top2", Dtop2), ("nosib", Dnosib)):
            RD = trec_ranks(D)
            d_ranks = [RD[i, gd] for i, gd in enumerate(gold_docs)]
            arrays[f"doc_ndcg5_{name}"][mi, si] = ndcg_at_k_from_ranks(d_ranks, gold_doc_rels, 5)
            arrays[f"doc_recall1_{name}"][mi, si] = recall_at_k_from_ranks(d_ranks, gold_doc_rels, 1)
            arrays[f"doc_rr_{name}"][mi, si] = rr_from_ranks(d_ranks, gold_doc_rels)
            arrays[f"gold_doc_rank_{name}"][mi, si] = [float(r.min()) for r in d_ranks]
            if name == "max" and slug in cross_slugs:
                run = {q: dict(zip(doc_keys, D[i].tolist())) for i, q in enumerate(qids)}
                dq = {q: {doc_keys[k]: int(r) for k, r in zip(gold_docs[i], gold_doc_rels[i])} for i, q in enumerate(qids)}
                pn, _ = eval_metrics.ndcg_at_k(run, dq, 5)
                pr, _ = eval_metrics.recall_at_k(run, dq, 1)
                pm, _ = eval_metrics.mrr_at_k(run, dq, n_docs)
                crosscheck.append({
                    "model_id": model_id, "condition": label,
                    "max_dev_ndcg5": max(abs(pn[q] - arrays["doc_ndcg5_max"][mi, si, i]) for i, q in enumerate(qids)),
                    "max_dev_recall1": max(abs(pr[q] - arrays["doc_recall1_max"][mi, si, i]) for i, q in enumerate(qids)),
                    "max_dev_rr": max(abs(pm[q] - arrays["doc_rr_max"][mi, si, i]) for i, q in enumerate(qids)),
                })
        # does the gold document's max come from a sibling (strictly above every gold page)?
        gold_max = arrays["gold_page_score"][mi, si]
        arrays["sib_carries"][mi, si] = np.where(np.isnan(best_sib_score), 0.0, (best_sib_score > gold_max).astype(float))
        # best competitor document score (max-pooled, excluding the gold document(s))
        boc = np.empty(nq)
        for i, gd in enumerate(gold_docs):
            mask = np.ones(n_docs, dtype=bool)
            mask[gd] = False
            boc[i] = Dmax[i, mask].max() if mask.any() else np.nan
        arrays["best_other_doc_score"][mi, si] = boc

    dev_max = max((v["dev_ndcg5"] for v in verification), default=float("nan"))
    summary = {
        "subset": subset, "n_queries": nq, "n_pages": nd, "n_documents": n_docs,
        "n_queries_multi_gold": n_multi_gold,
        "n_queries_with_siblings": int(sum(1 for s in sib_cols if s.size)),
        "models": models, "condition_slugs": slugs, "present": present.tolist(),
        "n_cells": len(cells), "n_cells_verified_against_store": len(verification),
        "max_dev_ndcg5_vs_store": dev_max,
        "max_dev_recall1_vs_store": max((v["dev_recall1"] for v in verification), default=float("nan")),
        "max_dev_mrr_vs_store": max((v["dev_mrr"] for v in verification), default=float("nan")),
        "n_cells_over_1e-6": sum(1 for v in verification if v["dev_ndcg5"] > 1e-6),
        "rows_without_matrix": rows_without_matrix, "matrices_without_row": matrices_without_row,
        "reindexed_cells": reindexed,
        "doclevel_crosscheck_vs_docrobust_eval": {
            "n_cells": len(crosscheck),
            "max_dev_ndcg5": max((c["max_dev_ndcg5"] for c in crosscheck), default=float("nan")),
            "max_dev_recall1": max((c["max_dev_recall1"] for c in crosscheck), default=float("nan")),
            "max_dev_rr": max((c["max_dev_rr"] for c in crosscheck), default=float("nan")),
        },
        "verification_rows": verification,
        "seconds": time.perf_counter() - t_start,
    }
    np.savez_compressed(OUT / f"cells_{subset}.npz", present=present, page_doc=page_doc,
                        gold_page_col=np.array([gc[0] for gc in gold_cols]),
                        gold_doc_col=np.array([gd[0] for gd in gold_docs]),
                        doc_sizes=np.array([c.size for c in doc_cols]), **arrays)
    write_json(OUT / f"cells_{subset}.json", summary)
    print(f"{subset}: {len(cells)} cells, {len(models)} models, {len(slugs)} conditions, "
          f"{nq} q x {nd} pages -> {n_docs} docs; max|dev ndcg@5| = {dev_max:.2e} "
          f"(recall@1 {summary['max_dev_recall1_vs_store']:.2e}, mrr {summary['max_dev_mrr_vs_store']:.2e}); "
          f"doc-level crosscheck max dev {summary['doclevel_crosscheck_vs_docrobust_eval']['max_dev_ndcg5']:.2e} "
          f"over {len(crosscheck)} cells; rows w/o matrix {len(rows_without_matrix)}, matrices w/o row {len(matrices_without_row)}; "
          f"{summary['seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
