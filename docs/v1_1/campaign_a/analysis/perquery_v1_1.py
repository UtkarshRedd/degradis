"""Per-query backbone for the Campaign A analysis (twenty-third note on PS-D.f).

For every (row, subset, condition) cell of results/v1_1 this recomputes, from the
stored fp16 score matrices, with the v1.0 semantics (trec_eval: score descending,
ties broken by docid DESCENDING, linear gains, 1/log2(rank+1) discount, ideal from
all judged pages):

  nd       per-query nDCG@5 at corpus level (D1 graded, as stored)
  nd_bin   D1 only: nDCG@5 with binarised gains (rel > 0 -> 1), the PS-D.a check
  wf_*     template_collapse_v1_1 only: within-family metrics over the gold page's
           eight siblings with the tie rule of PS-C.a (a) (hit = 1/(t+1) when no
           sibling scores higher; rr and nDCG@5 averaged over the tied block)
  rt_*     realmmrag_finslides only: the same tie-aware hit over the real-template
           pools of PS-C.b (star = gold + cross-deck template siblings; family =
           the connected component)

and asserts that the mean of `nd` over a cell's queries reproduces the stored
metrics.ndcg@5 within 1e-9 (the analysis stops otherwise). Output (gitignored):
data_cache/perquery_cache_v1_1/<model_slug>/<subset>.npz, plus
docs/v1_1/campaign_a/analysis/perquery_verification.json. CPU only; the matrices
are read one at a time; nothing under results/ is modified.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
STORE = REPO / "results" / "v1_1"
CORP = REPO / "data_cache" / "corpora"
OUT = REPO / "data_cache" / "perquery_cache_v1_1"
HERE = Path(__file__).resolve().parent
VERSION = "pq11-1"
TOL = 1e-9
D1, D2, TC = "vidore_v3_finance_en", "realmmrag_finslides", "template_collapse_v1_1"


def slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def cond_file(cond: str) -> str:
    if cond == "clean":
        return "clean"
    c, s = cond.split(":")
    return f"{c}_s{s}"


def canonical_matrix(base: Path):
    """fp16 matrix -> float64 re-indexed to (sorted qids) x (sorted docids)."""
    with np.load(str(base) + ".npz") as z:
        S = z["scores"]
    if S.dtype != np.float16:
        raise SystemExit(f"{base}: expected float16, got {S.dtype}")
    sc = json.loads(Path(str(base) + ".json").read_text(encoding="utf-8"))
    qids, docids = sc["qids"], sc["docids"]
    if S.shape != (len(qids), len(docids)):
        raise SystemExit(f"{base}: shape {S.shape} != sidecar")
    qo = sorted(range(len(qids)), key=lambda i: qids[i])
    do = sorted(range(len(docids)), key=lambda j: docids[j])
    S = S.astype(np.float64)[np.ix_(qo, do)]
    return S, [qids[i] for i in qo], [docids[j] for j in do]


def load_qrels(subset: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    with open(CORP / subset / "qrels.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["qid"], {})[r["image_id"]] = int(r["rel"])
    return out


def nd5_single_gold(S: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Exact trec_eval nDCG@5 for one relevant page of gain 1 per query."""
    n_q, n_d = S.shape
    gs = S[np.arange(n_q), g]
    gt = (S > gs[:, None]).sum(axis=1)
    cols = np.arange(n_d)
    eq_hi = ((S == gs[:, None]) & (cols[None, :] > g[:, None])).sum(axis=1)
    rank = (1 + gt + eq_hi).astype(np.float64)
    return np.where(rank <= 5.0, 1.0 / np.log2(rank + 1.0), 0.0)


DISC5 = 1.0 / np.log2(np.arange(5, dtype=np.float64) + 2.0)


def nd5_graded(S: np.ndarray, G: np.ndarray, ideal_dcg: np.ndarray) -> np.ndarray:
    """Exact trec_eval nDCG@5 with graded gains G (n_q, n_d); ties by docid descending."""
    n_q, n_d = S.shape
    colkey = np.broadcast_to(-np.arange(n_d), S.shape)
    top = np.lexsort((colkey, -S), axis=-1)[:, :5]
    gains = np.take_along_axis(G, top, axis=1)
    dcg = gains @ DISC5[: gains.shape[1]]
    return np.where(ideal_dcg > 0, dcg / np.where(ideal_dcg > 0, ideal_dcg, 1.0), 0.0)


def tie_aware(sub_scores: np.ndarray, gold_pos: np.ndarray, valid: np.ndarray | None = None):
    """Vectorised validate.tie_aware_rank over rows of candidate scores.

    sub_scores (n, k): scores of each query's candidate pool; gold_pos (n,): the gold's
    column in that pool; valid (n, k) bool: pool membership (ragged pools padded)."""
    n, k = sub_scores.shape
    if valid is None:
        valid = np.ones((n, k), dtype=bool)
    gs = sub_scores[np.arange(n), gold_pos]
    other = valid.copy()
    other[np.arange(n), gold_pos] = False
    n_gt = ((sub_scores > gs[:, None]) & other).sum(axis=1)
    n_tie = ((sub_scores == gs[:, None]) & other).sum(axis=1)
    hit = np.where(n_gt == 0, 1.0 / (n_tie + 1.0), 0.0)
    rr = np.zeros(n)
    nd = np.zeros(n)
    for t in np.unique(n_tie):
        m = n_tie == t
        ranks = n_gt[m][:, None] + 1.0 + np.arange(t + 1)[None, :]
        rr[m] = (1.0 / ranks).mean(axis=1)
        nd[m] = np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean(axis=1)
    return hit, rr, nd, n_gt, n_tie


def tc_families(docids: list[str], qids: list[str]):
    """(n_q, 8) sibling columns (gold first) for every TC query, from query_meta.jsonl,
    checked against families.csv."""
    dpos = {d: j for j, d in enumerate(docids)}
    fam_of = {}
    with open(CORP / TC / "families.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fam_of[row["image_id"]] = row["family_id"]
    meta = {}
    with open(CORP / TC / "query_meta.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                meta[r["qid"]] = r
    cols = np.empty((len(qids), 8), dtype=np.int64)
    for i, q in enumerate(qids):
        m = meta[q]
        pages = [m["image_id"]] + list(m["hard_distractor_image_ids"])
        if len(pages) != 8 or len(set(pages)) != 8 or {fam_of[p] for p in pages} != {m["family_id"]}:
            raise SystemExit(f"TC family structure broken for {q}")
        cols[i] = [dpos[p] for p in pages]
    return cols


def rt_pools(docids: list[str], qids: list[str]):
    """Real-template pools (PS-C.b) for the FinSlides queries that have one."""
    fam = json.loads((REPO / "docs/v1_1/ws_c/real_template/real_template_families.json").read_text(encoding="utf-8"))
    dpos = {d: j for j, d in enumerate(docids)}
    qpos = {q: i for i, q in enumerate(qids)}
    rows, star, family, rt_qids = [], [], [], []
    for f in fam["families"]:
        fam_pages = [p["image_id"] for p in f["pages"]]
        for q in f["queries"]:
            s = [q["gold"]] + [h["image_id"] for h in q["hard_negatives"]]
            fp = [q["gold"]] + [p for p in fam_pages if p != q["gold"]]
            rows.append(qpos[q["qid"]])
            star.append([dpos[p] for p in s])
            family.append([dpos[p] for p in fp])
            rt_qids.append(q["qid"])

    def pad(lists):
        k = max(len(x) for x in lists)
        arr = np.zeros((len(lists), k), dtype=np.int64)
        val = np.zeros((len(lists), k), dtype=bool)
        for i, x in enumerate(lists):
            arr[i, : len(x)] = x
            val[i, : len(x)] = True
        return arr, val

    return np.array(rows), pad(star), pad(family), rt_qids


def process(task):
    model_id, subset, conds, stored = task
    t0 = time.perf_counter()
    qrels = load_qrels(subset)
    nd_rows, extra = [], {}
    qids_ref = docids_ref = None
    worst = 0.0
    cells = []
    for cond in conds:
        S, qids, docids = canonical_matrix(STORE / "matrices" / slug(model_id) / subset / cond_file(cond))
        if qids_ref is None:
            qids_ref, docids_ref = qids, docids
            dpos = {d: j for j, d in enumerate(docids)}
            if subset == D1:
                G = np.zeros((len(qids), len(docids)))
                for i, q in enumerate(qids):
                    for d, r in qrels[q].items():
                        if d in dpos:
                            G[i, dpos[d]] = max(r, 0)
                Gb = (G > 0).astype(np.float64)
                ideal = np.array([np.sort(G[i][G[i] > 0])[::-1][:5] @ DISC5[: min(5, int((G[i] > 0).sum()))]
                                  for i in range(len(qids))])
                ideal_b = np.array([DISC5[: min(5, int(Gb[i].sum()))].sum() for i in range(len(qids))])
            else:
                g = np.empty(len(qids), dtype=np.int64)
                for i, q in enumerate(qids):
                    rel = qrels[q]
                    if len(rel) != 1 or next(iter(rel.values())) != 1:
                        raise SystemExit(f"{subset} {q}: not single-gold rel=1")
                    g[i] = dpos[next(iter(rel))]
            if subset == TC:
                fam_cols = tc_families(docids, qids)
            if subset == D2:
                rt_rows, (st_cols, st_val), (fa_cols, fa_val), rt_qids = rt_pools(docids, qids)
        elif qids != qids_ref or docids != docids_ref:
            raise SystemExit(f"{model_id}/{subset}/{cond}: orderings differ across conditions")
        if subset == D1:
            nd = nd5_graded(S, G, ideal)
            extra.setdefault("nd_bin", []).append(nd5_graded(S, Gb, ideal_b))
        else:
            nd = nd5_single_gold(S, g)
        if subset == TC:
            sub = np.take_along_axis(S, fam_cols, axis=1)
            hit, rr, nd5w, n_gt, n_tie = tie_aware(sub, np.zeros(len(qids), dtype=np.int64))
            for k, v in (("wf_hit", hit), ("wf_rr", rr), ("wf_nd5", nd5w), ("wf_ntie", n_tie)):
                extra.setdefault(k, []).append(v)
        if subset == D2:
            for tag, cols, val in (("rt_star", st_cols, st_val), ("rt_family", fa_cols, fa_val)):
                sub = S[rt_rows[:, None], cols]
                hit, rr, _, _, n_tie = tie_aware(sub, np.zeros(len(rt_rows), dtype=np.int64), val)
                extra.setdefault(f"{tag}_hit", []).append(hit)
                extra.setdefault(f"{tag}_ntie", []).append(n_tie)
        mean = float(nd.mean())
        dev = abs(mean - stored[cond])
        worst = max(worst, dev)
        cells.append({"model_id": model_id, "subset": subset, "condition": cond,
                      "stored": stored[cond], "recomputed": mean, "abs_dev": dev})
        nd_rows.append(nd)
        del S
    out_dir = OUT / slug(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.vstack(v) for k, v in extra.items()}
    if subset == D2:
        arrays["rt_qids"] = np.array(rt_qids)
    np.savez_compressed(out_dir / f"{subset}.npz", version=VERSION, conds=np.array(conds), qids=np.array(qids_ref),
                        nd=np.vstack(nd_rows), **arrays)
    return {"model_id": model_id, "subset": subset, "n_cells": len(conds), "worst": worst, "cells": cells,
            "seconds": round(time.perf_counter() - t0, 1)}


def main() -> int:
    rows = [json.loads(line) for line in (STORE / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    index: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows:
        index.setdefault((r["model_id"], r["subset"]), {})[r["condition"]] = float(r["metrics"]["ndcg@5"])
    tasks = [(m, s, sorted(c), c) for (m, s), c in sorted(index.items(), key=lambda kv: (kv[0][1] != TC, kv[0]))]
    workers = int(os.environ.get("PQ_WORKERS", "4"))
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(process, tasks):
            results.append(res)
            print(f"  {res['model_id']:<45s} {res['subset']:<24s} {res['n_cells']:3d} cells  worst |dev| "
                  f"{res['worst']:.2e}  {res['seconds']:.0f}s  [{time.perf_counter() - t0:.0f}s]", flush=True)
    worst = max(r["worst"] for r in results)
    ver = {"version": VERSION, "store": "results/v1_1 @ 4b73a7a", "n_cells": sum(r["n_cells"] for r in results),
           "n_row_subset_pairs": len(results), "max_abs_dev_vs_store": worst, "tolerance": TOL,
           "pass": bool(worst <= TOL),
           "cells": [c for r in results for c in r["cells"]]}
    (HERE / "perquery_verification.json").write_text(json.dumps(ver, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in ver.items() if k != "cells"}, indent=1))
    return 0 if ver["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
