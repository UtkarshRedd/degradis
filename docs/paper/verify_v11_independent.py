#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent recompute of the key Degradis v1.1 results, from raw data.

Written only from the written definitions. It does not import or read the
project's own analysis scripts, its per-query caches, or its analysis outputs.

Inputs (read only):
  results/v1_1, results/v1_1_jpeg_control, results/merged_v2
      results.jsonl (one row per cell) and matrices/<model>/<subset>/<cond>.npz
      (float16 "scores", n_queries x n_docs) with a .json sidecar (qids, docids)
  data_cache/corpora/<subset>/qrels.jsonl
  data_cache/corpora/vidore_v3_finance_en/queries.jsonl       (content_type)
  data_cache/corpora/template_collapse_v1_1/query_meta.jsonl  (TC families)
  docs/calibration/calibration_table.csv                      (v1.0 OCR panel)
  docs/v1_1/ws_d/calibration/run/calibration_raw.jsonl        (own OCR panel)
  docs/paper/canonical_numbers.json: ONLY provenance.systems.visual10_full_490

Output:
  docs/v1_1/campaign_a/analysis/independent_recompute_v11.json

CPU only. Loads one score matrix at a time.
Run:  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe docs/paper/verify_v11_independent.py
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import csv
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "docs" / "v1_1" / "campaign_a" / "analysis" / "independent_recompute_v11.json"

STORES = {
    "v11": ROOT / "results" / "v1_1",               # Campaign A (registered, lossless clean)
    "jpg": ROOT / "results" / "v1_1_jpeg_control",  # clean_jpeg:1 control
    "v10": ROOT / "results" / "merged_v2",          # v1.0
}
CORPORA = ROOT / "data_cache" / "corpora"

D1 = "vidore_v3_finance_en"
D2 = "realmmrag_finslides"
TC = "template_collapse_v1_1"
HARD = (D1, D2)
SUBSET_TAG = {D1: "D1", D2: "D2", TC: "TC"}

TYPES = (
    "bad_photocopy", "brightness", "contrast", "defocus_blur", "ink_bleed",
    "jpeg_compression", "motion_blur", "perspective", "pixelate",
    "resolution_loss", "rotation", "shadow_lighting",
)
SEVS = (1, 2, 3, 4)
CONDS48 = tuple(f"{t}:{s}" for t in TYPES for s in SEVS)
BASES = ("registered", "clean_jpeg")

EXCLUDED_MODELS = {"vidore/colSmol-256M"}
NEMO = "nvidia/llama-nemotron-colembed-vl-3b-v2"
TOMORO = "TomoroAI/tomoro-colqwen3-embed-8b"
TESS = "ocr/bm25-tesseract"
SURYA = "ocr/bm25-surya"
BGE_SURYA = "ocr/bge-m3-surya"
OCR_ROWS = (TESS, SURYA, BGE_SURYA)
COLQWEN2 = "vidore/colqwen2-v1.0"
DSE = "MrLight/dse-qwen2-2b-mrl-v1"
GME = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
JMULTI = "jinaai/jina-embeddings-v4#multi"
JSINGLE = "jinaai/jina-embeddings-v4#single"
MULTI8 = (
    "vidore/colpali-v1.3", "vidore/colqwen2-v1.0", "vidore/colqwen2.5-v0.2",
    "ModernVBERT/colmodernvbert", "OpenSearch-AI/Ops-Colqwen3-4B",
    "jinaai/jina-embeddings-v4#multi", NEMO, TOMORO,
)
ENGINE_SWAP_CONDS = ("defocus_blur:1", "defocus_blur:2", "defocus_blur:3",
                     "defocus_blur:4", "motion_blur:4", "ink_bleed:4")
TC_ACC_CONDS = ("defocus_blur:1", "defocus_blur:2", "defocus_blur:3", "defocus_blur:4")

CUTOFF = 5
CHUNK = 1024  # (query, relevant doc) pairs ranked per block
SELF_CHECK_TOL = 1e-9


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cond_slug(cond):
    if cond == "clean":
        return "clean"
    ctype, sev = cond.split(":")
    return f"{ctype}_s{int(sev)}"


def matrix_paths(store, model, subset, cond):
    stem = STORES[store] / "matrices" / model.replace("/", "__") / subset / cond_slug(cond)
    return Path(str(stem) + ".npz"), Path(str(stem) + ".json")


def fmean(values):
    values = list(values)
    return float(sum(values) / len(values))


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# judgments and nDCG@5 (trec_eval semantics)
# ----------------------------------------------------------------------------
class Judgments:
    """qrels of one subset plus the ideal DCG@5 of each query."""

    def __init__(self, subset):
        self.subset = subset
        self.rels = defaultdict(dict)
        for row in read_jsonl(CORPORA / subset / "qrels.jsonl"):
            qid, doc = row["qid"], row["image_id"]
            if doc in self.rels[qid]:
                raise ValueError(f"duplicate qrel {subset} {qid} {doc}")
            self.rels[qid][doc] = int(row["rel"])
        self.idcg = {}
        for qid, docs in self.rels.items():
            gains = sorted((rel for rel in docs.values() if rel > 0), reverse=True)[:CUTOFF]
            self.idcg[qid] = sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def load_matrix(store, model, subset, cond):
    npz_path, side_path = matrix_paths(store, model, subset, cond)
    with open(side_path, encoding="utf-8") as fh:
        side = json.load(fh)
    qids, docids = side["qids"], side["docids"]
    with np.load(npz_path) as z:
        scores = z["scores"].astype(np.float64)
    if scores.shape != (len(qids), len(docids)):
        raise ValueError(f"shape mismatch {npz_path}: {scores.shape} vs {len(qids)}x{len(docids)}")
    if len(set(docids)) != len(docids) or len(set(qids)) != len(qids):
        raise ValueError(f"duplicate ids in {side_path}")
    return scores, qids, docids


def ndcg5_per_query(scores, qids, docids, judg):
    """Per-query nDCG@5, trec_eval semantics.

    Ranking: score descending, ties broken by docid descending (string order).
    For every judged relevant document its rank is
        1 + #{docs with a higher score} + #{docs with an equal score and a larger docid}.
    DCG@5 = sum over relevant docs ranked 1..5 of rel / log2(rank + 1) (linear gain, rel > 0);
    ideal DCG@5 from all judged pages with rel > 0, sorted by rel, top 5.
    """
    n_docs = len(docids)
    col = {d: j for j, d in enumerate(docids)}
    desc = sorted(range(n_docs), key=lambda j: docids[j], reverse=True)
    tie_pos = np.empty(n_docs, dtype=np.int64)
    tie_pos[desc] = np.arange(n_docs)  # 0 = largest docid = wins every tie

    q_idx, d_idx, gain = [], [], []
    missing_rel_docs = 0
    for i, qid in enumerate(qids):
        if qid not in judg.rels:
            raise ValueError(f"query {qid} has no qrels in {judg.subset}")
        for doc, rel in judg.rels[qid].items():
            if rel <= 0:
                continue
            j = col.get(doc)
            if j is None:
                missing_rel_docs += 1  # counts in the ideal, can never be retrieved
                continue
            q_idx.append(i)
            d_idx.append(j)
            gain.append(float(rel))
    q_idx = np.asarray(q_idx, dtype=np.int64)
    d_idx = np.asarray(d_idx, dtype=np.int64)
    gain = np.asarray(gain, dtype=np.float64)

    rank = np.empty(len(q_idx), dtype=np.int64)
    for a in range(0, len(q_idx), CHUNK):
        b = min(a + CHUNK, len(q_idx))
        rows = scores[q_idx[a:b]]
        g = scores[q_idx[a:b], d_idx[a:b]][:, None]
        higher = np.count_nonzero(rows > g, axis=1)
        wins_tie = np.count_nonzero((rows == g) & (tie_pos[None, :] < tie_pos[d_idx[a:b]][:, None]), axis=1)
        rank[a:b] = 1 + higher + wins_tie
    contrib = np.where(rank <= CUTOFF, gain / np.log2(rank + 1.0), 0.0)
    dcg = np.bincount(q_idx, weights=contrib, minlength=len(qids))
    idcg = np.array([judg.idcg[q] for q in qids], dtype=np.float64)
    ndcg = np.zeros(len(qids), dtype=np.float64)
    pos = idcg > 0
    ndcg[pos] = dcg[pos] / idcg[pos]
    return ndcg, missing_rel_docs


def tc_within_family_accuracy(scores, qids, docids, tc_primary):
    """Mean hit over primary TC queries: gold vs its 7 family siblings.

    n_gt = siblings scoring strictly higher than the gold; n_tie = siblings with
    exactly the gold's score; hit = 1/(n_tie+1) if n_gt == 0 else 0.
    """
    qpos = {q: i for i, q in enumerate(qids)}
    col = {d: j for j, d in enumerate(docids)}
    qi = np.array([qpos[q] for q, _, _ in tc_primary], dtype=np.int64)
    gj = np.array([col[g] for _, g, _ in tc_primary], dtype=np.int64)
    sj = np.array([[col[s] for s in sibs] for _, _, sibs in tc_primary], dtype=np.int64)
    gold = scores[qi, gj][:, None]
    sib = scores[qi[:, None], sj]
    n_gt = np.count_nonzero(sib > gold, axis=1)
    n_tie = np.count_nonzero(sib == gold, axis=1)
    hit = np.where(n_gt == 0, 1.0 / (n_tie + 1.0), 0.0)
    return float(hit.mean())


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def sign_flip_p(d):
    """Exact two-sided sign-flip p over all 2^n sign patterns."""
    d = np.asarray(d, dtype=np.float64)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    means = np.abs(signs @ d) / len(d)
    return float(np.mean(means >= obs - 1e-12)), int(len(signs))


def cr1_standardized_slope(x, y, groups):
    """Standardized OLS slope of y on x (= Pearson r) with a CR1 cluster-robust SE."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    zx = (x - x.mean()) / x.std(ddof=1)
    zy = (y - y.mean()) / y.std(ddof=1)
    sxx = float(np.sum(zx * zx))
    r = float(np.sum(zx * zy) / sxx)
    e = zy - r * zx
    labels, inv = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    G = len(labels)
    score_g = np.bincount(inv, weights=zx * e, minlength=G)
    meat = float(np.sum(score_g ** 2))
    se = math.sqrt((G / (G - 1)) * ((n - 1) / (n - 2)) * meat) / sxx
    tcrit = float(stats.t.ppf(0.975, G - 1))
    return {
        "n": int(n),
        "G": int(G),
        "df": int(G - 1),
        "standardized_slope": r,
        "pearson_r_numpy": float(np.corrcoef(x, y)[0, 1]),
        "se_cr1": se,
        "t_crit_0975": tcrit,
        "ci95_low": r - tcrit * se,
        "ci95_high": r + tcrit * se,
    }


def ols_slope(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xc = x - x.mean()
    return float(np.sum(xc * (y - y.mean())) / np.sum(xc * xc))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()

    # ---- V10 list: the one allowed lookup ----------------------------------
    with open(ROOT / "docs" / "paper" / "canonical_numbers.json", encoding="utf-8") as fh:
        V10 = list(json.load(fh)["provenance"]["systems"]["visual10_full_490"])
    if len(V10) != 10:
        raise ValueError("expected 10 V10 systems")

    # ---- stores -------------------------------------------------------------
    store_val = {}
    for tag, path in STORES.items():
        for row in read_jsonl(path / "results.jsonl"):
            if row["model_id"] in EXCLUDED_MODELS:
                continue
            key = (tag, row["model_id"], row["subset"], row["condition"])
            if key in store_val:
                raise ValueError(f"duplicate store row {key}")
            store_val[key] = float(row["metrics"]["ndcg@5"])
    rows15 = V10 + [NEMO, TOMORO] + list(OCR_ROWS)
    v11_models = sorted({k[1] for k in store_val if k[0] == "v11"})
    if sorted(rows15) != v11_models:
        raise ValueError(f"unexpected v1.1 rows: {v11_models}")
    V10_SUBSETS = sorted({k[2] for k in store_val if k[0] == "v10"})
    if len(V10_SUBSETS) != 10:
        raise ValueError(f"expected 10 v1.0 subsets, got {V10_SUBSETS}")

    # ---- judgments / metadata ----------------------------------------------
    judg = {s: Judgments(s) for s in sorted({k[2] for k in store_val})}

    tc_primary = []
    for row in read_jsonl(CORPORA / TC / "query_meta.jsonl"):
        if row["variant"] != "primary":
            continue
        sibs = list(row["hard_distractor_image_ids"])
        if len(sibs) != 7 or row["image_id"] in sibs:
            raise ValueError(f"bad TC family for {row['qid']}")
        tc_primary.append((row["qid"], row["image_id"], sibs))
    # gold of each primary query must agree with qrels
    for qid, gold, _ in tc_primary:
        if judg[TC].rels[qid] != {gold: 1}:
            raise ValueError(f"TC qrels disagree with query_meta for {qid}")

    d1_strata = {}
    content_type_empty = 0
    d1_label_sets = defaultdict(int)
    d1_nonstandard = set()  # queries with a label outside Chart/Table/Text (kept by the rule)
    for row in read_jsonl(CORPORA / D1 / "queries.jsonl"):
        labels = row.get("content_type") or []
        d1_label_sets["|".join(sorted(labels))] += 1
        if any(lab not in ("Chart", "Table", "Text") for lab in labels):
            d1_nonstandard.add(row["qid"])
        if not labels:
            content_type_empty += 1
        if "Chart" in labels:
            d1_strata[row["qid"]] = "Chart"
        elif "Table" in labels:
            d1_strata[row["qid"]] = "Table"
        else:
            d1_strata[row["qid"]] = "Text"

    # ---- OCR calibration panels --------------------------------------------
    v10_panel = {}
    with open(ROOT / "docs" / "calibration" / "calibration_table.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v10_panel[f"{row['corruption']}:{int(row['severity'])}"] = float(row["cer_mean"])
    own_acc = defaultdict(list)
    for row in read_jsonl(ROOT / "docs" / "v1_1" / "ws_d" / "calibration" / "run" / "calibration_raw.jsonl"):
        own_acc[(row["subset"], f"{row['corruption']}:{int(row['severity'])}")].append(float(row["cer"]))
    own_panel = {k: fmean(v) for k, v in own_acc.items()}
    own_panel_pages = {k: len(v) for k, v in own_acc.items()}
    for s in HARD:
        for c in CONDS48:
            if (s, c) not in own_panel:
                raise ValueError(f"own panel missing {s} {c}")
    for c in CONDS48:
        if c not in v10_panel:
            raise ValueError(f"v1.0 panel missing {c}")

    # ---- evaluate every store cell from its matrix -------------------------
    mine = {}
    d1_perquery = {}   # (store, model, cond) -> {qid: ndcg}
    tc_acc = {}        # (store, model, cond) -> accuracy
    nonfinite_total = 0
    missing_rel_total = 0
    keys = sorted(store_val)
    log(f"evaluating {len(keys)} cells ...")
    for n, key in enumerate(keys, 1):
        tag, model, subset, cond = key
        scores, qids, docids = load_matrix(tag, model, subset, cond)
        nonfinite_total += int(np.count_nonzero(~np.isfinite(scores)))
        ndcg, missing = ndcg5_per_query(scores, qids, docids, judg[subset])
        missing_rel_total += missing
        mine[key] = float(ndcg.mean())
        if subset == D1 and tag in ("v11", "jpg"):
            d1_perquery[(tag, model, cond)] = dict(zip(qids, ndcg.tolist()))
        if subset == TC and (cond == "clean" or cond == "clean_jpeg:1" or cond in TC_ACC_CONDS):
            tc_acc[(tag, model, cond)] = tc_within_family_accuracy(scores, qids, docids, tc_primary)
        del scores
        if n % 250 == 0 or n == len(keys):
            log(f"  {n}/{len(keys)} cells, {time.time() - t0:.0f}s")

    used = set()

    def cm(tag, model, subset, cond):
        key = (tag, model, subset, cond)
        used.add(key)
        return mine[key]

    def base_val(model, subset, base):
        if base == "registered":
            return cm("v11", model, subset, "clean")
        return cm("jpg", model, subset, "clean_jpeg:1")

    def R(model, subset, cond, base):
        return cm("v11", model, subset, cond) / base_val(model, subset, base)

    def R_v10(model, subset, cond):
        return cm("v10", model, subset, cond) / cm("v10", model, subset, "clean")

    out = {}

    # ---- 1. clean quality (lossless) ---------------------------------------
    out["clean_quality_lossless_ndcg5"] = {
        m: {"D1": cm("v11", m, D1, "clean"), "D2": cm("v11", m, D2, "clean")} for m in rows15
    }

    # ---- 2. container ratio -------------------------------------------------
    cr = {}
    for m in rows15:
        cr[m] = {}
        for s in (D1, D2, TC):
            lossless = cm("v11", m, s, "clean")
            jpeg = cm("jpg", m, s, "clean_jpeg:1")
            cr[m][SUBSET_TAG[s]] = {"ndcg5_clean": lossless, "ndcg5_clean_jpeg": jpeg, "CR": jpeg / lossless}
    out["container_ratio"] = cr

    # ---- 3. D-H1 -------------------------------------------------------------
    cond = "defocus_blur:4"
    v10R = {m: fmean(R_v10(m, s, cond) for s in V10_SUBSETS) for m in V10}
    dh1 = {}
    for base in BASES:
        hard = {m: 0.5 * (R(m, D1, cond, base) + R(m, D2, cond, base)) for m in V10}
        d = [hard[m] - v10R[m] for m in V10]
        p, n_pat = sign_flip_p(d)
        fleet_hard = fmean(hard.values())
        fleet_v10 = fmean(v10R.values())
        dh1[base] = {
            "condition": cond,
            "hard_split_fleet_R": fleet_hard,
            "hard_split_fleet_rel_drop_pct": 100 * (1 - fleet_hard),
            "v10_fleet_R": fleet_v10,
            "v10_fleet_rel_drop_pct": 100 * (1 - fleet_v10),
            "mean_d": fmean(d),
            "n_negative_d": int(sum(x < 0 for x in d)),
            "sign_flip_p_two_sided": p,
            "n_sign_patterns": n_pat,
            "per_system": {m: {"hard_R": hard[m], "v10_R": v10R[m], "d": hard[m] - v10R[m]} for m in V10},
        }
    out["DH1"] = dh1

    # ---- 4. D-H2 (D1 strata) -------------------------------------------------
    strata_names = ("Chart", "Table", "Text")

    def stratum_qids(exclude=frozenset()):
        return {st: sorted(q for q, v in d1_strata.items() if v == st and q not in exclude)
                for st in strata_names}

    strata_qids = stratum_qids()

    def stratum_mean(tag, model, cond, qlist):
        per_q = d1_perquery[(tag, model, cond)]
        used.add((tag, model, D1, cond))
        return fmean(per_q[q] for q in qlist)

    def dh2_block(base, cond, sq, with_per_system=True):
        fleet, per_sys = {}, {}
        for st in strata_names:
            vals = {}
            for m in V10:
                num = stratum_mean("v11", m, cond, sq[st])
                den = stratum_mean("v11", m, "clean", sq[st]) if base == "registered" \
                    else stratum_mean("jpg", m, "clean_jpeg:1", sq[st])
                vals[m] = num / den
            fleet[st] = fmean(vals.values())
            per_sys[st] = vals
        block = {
            "fleet_R_Chart": fleet["Chart"],
            "fleet_R_Table": fleet["Table"],
            "fleet_R_Text": fleet["Text"],
            "dR_Table_minus_Text": fleet["Table"] - fleet["Text"],
        }
        if with_per_system:
            block["per_system_R"] = {m: {st: per_sys[st][m] for st in strata_names} for m in V10}
        return block

    dh2 = {"stratum_sizes": {st: len(strata_qids[st]) for st in strata_names},
           "n_queries_empty_content_type": content_type_empty,
           "label_sets_in_queries_jsonl": dict(sorted(d1_label_sets.items())),
           "n_queries_with_labels_outside_Chart_Table_Text": len(d1_nonstandard)}
    for base in BASES:
        dh2[base] = {cond: dh2_block(base, cond, strata_qids) for cond in ("defocus_blur:3", "motion_blur:4")}
    # Sensitivity only (not the definition): drop queries carrying any label outside Chart/Table/Text.
    sq_excl = stratum_qids(frozenset(d1_nonstandard))
    dh2["sensitivity_excluding_queries_with_other_labels"] = {
        "stratum_sizes": {st: len(sq_excl[st]) for st in strata_names},
        **{base: {cond: dh2_block(base, cond, sq_excl, with_per_system=False)
                  for cond in ("defocus_blur:3", "motion_blur:4")} for base in BASES},
    }
    out["DH2"] = dh2

    # ---- 5. per-type relative drop at s4, hard split, V10 fleet -----------
    out["per_type_rel_drop_pct_s4_hard_split_V10"] = {
        base: {t: 100 * (1 - fmean(0.5 * (R(m, D1, f"{t}:4", base) + R(m, D2, f"{t}:4", base)) for m in V10))
               for t in TYPES}
        for base in BASES
    }

    # ---- 6. legibility (own panel) -------------------------------------------
    leg = {}
    for base in BASES:
        xs, rs, diffs, g_sc, g_c = [], [], [], [], []
        for m in V10:
            for s in HARD:
                b = base_val(m, s, base)
                for c in CONDS48:
                    v = cm("v11", m, s, c)
                    xs.append(own_panel[(s, c)])
                    rs.append(v / b)
                    diffs.append(v - b)
                    g_sc.append(f"{s}|{c}")
                    g_c.append(c)
        leg[base] = {
            "n_cells": len(xs),
            "pearson_r_R_vs_own_dCER": float(stats.pearsonr(xs, rs)[0]),
            "ols_slope_x100_ndcg_diff_on_own_dCER": 100 * ols_slope(xs, diffs),
            "cr1_clusters_subset_condition": cr1_standardized_slope(xs, rs, g_sc),
            "cr1_clusters_condition": cr1_standardized_slope(xs, rs, g_c),
        }
    out["legibility_own_panel"] = leg

    # ---- 7. v1.0 dissociation ------------------------------------------------
    xs, rs, g_s, g_c = [], [], [], []
    for m in V10:
        for s in V10_SUBSETS:
            for c in CONDS48:
                xs.append(v10_panel[c])
                rs.append(R_v10(m, s, c))
                g_s.append(s)
                g_c.append(c)
    out["v10_dissociation"] = {
        "n_cells": len(xs),
        "pearson_r_R_vs_v10_panel_cer": float(stats.pearsonr(xs, rs)[0]),
        "cr1_clusters_subset": cr1_standardized_slope(xs, rs, g_s),
        "cr1_clusters_condition": cr1_standardized_slope(xs, rs, g_c),
    }

    # ---- 8. engine swap ------------------------------------------------------
    es = {}
    for base in BASES:
        pairs = []
        for s in (D1, D2, TC):
            for c in ENGINE_SWAP_CONDS:
                rt = R(TESS, s, c, base)
                rsu = R(SURYA, s, c, base)
                pairs.append({"subset": SUBSET_TAG[s], "condition": c, "R_tesseract": rt, "R_surya": rsu})
        es[base] = {
            "n_pairs": len(pairs),
            "mean_R_bm25_tesseract": fmean(p["R_tesseract"] for p in pairs),
            "mean_R_bm25_surya": fmean(p["R_surya"] for p in pairs),
            "n_pairs_surya_R_gt_tesseract_R": int(sum(p["R_surya"] > p["R_tesseract"] for p in pairs)),
            "pairs": pairs,
        }
    out["engine_swap"] = es

    # ---- 9. monotonicity -----------------------------------------------------
    mono = {}
    for base in BASES:
        mono[base] = {}
        for s in HARD:
            n_mono, n_all = 0, 0
            for m in V10:
                for t in TYPES:
                    x = [base_val(m, s, base)] + [cm("v11", m, s, f"{t}:{sev}") for sev in SEVS]
                    n_all += 1
                    if all(x[i + 1] - x[i] <= 0.01 for i in range(len(x) - 1)):
                        n_mono += 1
            mono[base][SUBSET_TAG[s]] = {"n_ladders": n_all, "n_monotone": n_mono,
                                         "pct_monotone": 100.0 * n_mono / n_all}
    out["monotonicity_hard_split_V10"] = mono

    # ---- 10. cells with R > 1.02 --------------------------------------------
    out["cells_R_gt_1_02_V10"] = {
        base: {SUBSET_TAG[s]: {"n_cells": len(V10) * len(CONDS48),
                               "n_R_gt_1_02": int(sum(R(m, s, c, base) > 1.02 for m in V10 for c in CONDS48))}
               for s in HARD}
        for base in BASES
    }

    # ---- 11. H1 contrasts on the hard split ----------------------------------
    h1 = {}
    for base in BASES:
        flat = {m: 0.5 * (fmean(R(m, D1, c, base) for c in CONDS48) + fmean(R(m, D2, c, base) for c in CONDS48))
                for m in V10}
        h1[base] = {
            "colqwen2_minus_dse_x100": 100 * (flat[COLQWEN2] - flat[DSE]),
            "colqwen2_minus_gme_x100": 100 * (flat[COLQWEN2] - flat[GME]),
            "jina_multi_minus_jina_single_x100": 100 * (flat[JMULTI] - flat[JSINGLE]),
            "flat_R": flat,
        }
    out["H1_contrasts_hard_split"] = h1

    # ---- 12. TC within-family accuracy --------------------------------------
    def acc(model, cond):
        if cond == "clean_jpeg:1":
            used.add(("jpg", model, TC, cond))
            return tc_acc[("jpg", model, cond)]
        used.add(("v11", model, TC, cond))
        return tc_acc[("v11", model, cond)]

    per_row = {}
    for m in rows15:
        per_row[m] = {"clean": acc(m, "clean"), "clean_jpeg:1": acc(m, "clean_jpeg:1")}
        for c in TC_ACC_CONDS:
            if ("v11", m, c) in tc_acc:
                per_row[m][c] = acc(m, c)
    c1 = {}
    for base, bcond in (("registered", "clean"), ("clean_jpeg", "clean_jpeg:1")):
        c1[base] = {
            "colqwen2_minus_dse_x100": 100 * (acc(COLQWEN2, bcond) - acc(DSE, bcond)),
            "colqwen2_minus_gme_x100": 100 * (acc(COLQWEN2, bcond) - acc(GME, bcond)),
            "jina_multi_minus_jina_single_x100": 100 * (acc(JMULTI, bcond) - acc(JSINGLE, bcond)),
        }
    out["TC_within_family_accuracy_primary"] = {"n_primary_queries": len(tc_primary),
                                                "per_row": per_row, "C1": c1}

    # ---- 13. C2 ------------------------------------------------------------------
    c2 = {}
    for base, bcond in (("registered", "clean"), ("clean_jpeg", "clean_jpeg:1")):
        rows = {}
        for m in MULTI8:
            l_tc = 100 * (acc(m, bcond) - acc(m, "defocus_blur:2"))
            l_v10 = fmean(100 * (cm("v10", m, s, "clean") - cm("v10", m, s, "defocus_blur:2")) for s in V10_SUBSETS)
            rows[m] = {"L_TC": l_tc, "L_v10": l_v10, "L_TC_minus_L_v10": l_tc - l_v10}
        c2[base] = {"statistic_mean_L_TC_minus_L_v10": fmean(r["L_TC_minus_L_v10"] for r in rows.values()),
                    "per_row": rows}
    out["C2"] = c2

    # ---- self-check -----------------------------------------------------------
    def dev_summary(keyset):
        devs = {k: abs(mine[k] - store_val[k]) for k in keyset}
        worst = max(devs, key=devs.get)
        return {
            "max_abs_dev_ndcg_vs_store": devs[worst],
            "n_cells_checked": len(devs),
            "n_cells_dev_gt_1e-9": int(sum(v > SELF_CHECK_TOL for v in devs.values())),
            "worst_cell": list(worst),
            "n_cells_by_store": {tag: int(sum(1 for k in keyset if k[0] == tag)) for tag in STORES},
        }

    self_check = dev_summary(used)
    self_check["tolerance"] = SELF_CHECK_TOL
    self_check["passed"] = self_check["max_abs_dev_ndcg_vs_store"] <= SELF_CHECK_TOL
    self_check["all_store_cells"] = dev_summary(set(store_val))
    self_check["nonfinite_scores_seen"] = nonfinite_total
    self_check["relevant_docs_missing_from_matrices"] = missing_rel_total

    result = {
        "meta": {
            "script": "docs/paper/verify_v11_independent.py",
            "description": "Independent recompute of key v1.1 results from stores, float16 score "
                           "matrices, qrels and OCR panels (no project analysis code or outputs used).",
            "V10": V10,
            "rows15": rows15,
            "v10_subsets": V10_SUBSETS,
            "baselines": {"registered": "results/v1_1 'clean' (lossless page)",
                          "clean_jpeg": "results/v1_1_jpeg_control 'clean_jpeg:1'",
                          "v1.0": "results/merged_v2 'clean'"},
            "ndcg": "nDCG@5, trec_eval semantics: score desc, ties by docid desc, linear gain, "
                    "ideal from all judged rel>0 pages; cell = mean over all matrix rows",
            "own_panel": "calibration_raw.jsonl cer averaged over pages per (subset, corruption, severity); "
                         "dim_scan rows present but unused (not one of the 12 types)",
            "own_panel_pages_per_cell": sorted(set(own_panel_pages.values())),
            "runtime_seconds": None,
        },
        "self_check": self_check,
    }
    result.update(out)
    result["panels"] = {
        "own_panel_cer": {f"{SUBSET_TAG[s]}|{c}": own_panel[(s, c)] for s in HARD for c in CONDS48},
        "v10_panel_cer_mean": {c: v10_panel[c] for c in CONDS48},
    }
    result["meta"]["runtime_seconds"] = time.time() - t0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
    log(f"wrote {OUT_PATH}")
    log(f"self-check (used cells): max |dev| = {self_check['max_abs_dev_ndcg_vs_store']:.3e} "
        f"over {self_check['n_cells_checked']} cells; passed = {self_check['passed']}")
    log(f"self-check (all store cells): max |dev| = {self_check['all_store_cells']['max_abs_dev_ndcg_vs_store']:.3e} "
        f"over {self_check['all_store_cells']['n_cells_checked']} cells")
    return 0 if self_check["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
