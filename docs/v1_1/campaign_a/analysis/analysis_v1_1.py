"""Campaign A analysis (Analysis 1 of PS-D.f), carried out as fixed by the twenty-third
note on PS-D.f (docs/paper/V1_1_PRESPEC.md, commit 7c0e752) before any statistic here
was computed.

Inputs
  data_cache/perquery_cache_v1_1   per-query backbone of results/v1_1 (perquery_v1_1.py;
                                   every cell reproduces the store within 1.1e-16)
  data_cache/perquery_cache        v1.0 per-query cache validated by canonical v1.2 (pq-1)
  docs/paper/canonical_numbers.json  frozen v1.0 values for descriptive comparisons
  docs/calibration/calibration_table.csv, docs/v1_1/ws_d/calibration/run/calibration_raw.jsonl
Outputs (same directory): analysis_results.json, analysis_tables.md

Conventions (PRESPEC preamble and the note): R = mean nDCG@5 corrupted / mean clean over
a subset's queries; fleet = visual-10 (V10); equal-subset-weight macros; bootstrap draws
from numpy PCG64 seeded by int(sha256(label)[:8], 16), 10,000 resamples (confirmatory)
or 2,000 (exploratory), queries resampled within subset / stratum / family, one draw
shared by every system and by clean and corrupted cells; nearest-rank percentile 95%
CIs; exact sign-flip over systems (all 2^n patterns) or Monte-Carlo sign-flip over
queries (10,000, +1 smoothing); Holm at FWER 0.05 per confirmatory family; BH-FDR per
exploratory grid. CPU only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
PQ11 = REPO / "data_cache" / "perquery_cache_v1_1"
PQ10 = REPO / "data_cache" / "perquery_cache" / "perquery"
CORP = REPO / "data_cache" / "corpora"
CANON = json.loads((REPO / "docs/paper/canonical_numbers.json").read_text(encoding="utf-8"))

B_CONF, B_EXPL, B_FLIP, EPS = 10000, 2000, 10000, 1e-12
D1, D2, TC = "vidore_v3_finance_en", "realmmrag_finslides", "template_collapse_v1_1"
HARD = [D1, D2]
V10_SUBS = ["arxivqa", "docvqa", "infovqa", "shiftproject", "syntheticdocqa_artificial_intelligence",
            "syntheticdocqa_energy", "syntheticdocqa_government_reports", "syntheticdocqa_healthcare_industry",
            "tabfquad", "tatdqa"]
V10 = list(CANON["provenance"]["systems"]["visual10_full_490"])
NEMO, TOMO = "nvidia/llama-nemotron-colembed-vl-3b-v2", "TomoroAI/tomoro-colqwen3-embed-8b"
V12 = V10 + [NEMO, TOMO]
OCR3 = ["ocr/bm25-tesseract", "ocr/bm25-surya", "ocr/bge-m3-surya"]
ALL15 = V12 + OCR3
MULTI8 = ["vidore/colpali-v1.3", "vidore/colqwen2-v1.0", "vidore/colqwen2.5-v0.2", "ModernVBERT/colmodernvbert",
          "OpenSearch-AI/Ops-Colqwen3-4B", "jinaai/jina-embeddings-v4#multi", NEMO, TOMO]
SIZE_B = CANON["capacity"]["param_sizes_B_used"]
CORRS = ["bad_photocopy", "brightness", "contrast", "defocus_blur", "ink_bleed", "jpeg_compression", "motion_blur",
         "perspective", "pixelate", "resolution_loss", "rotation", "shadow_lighting"]
COND48 = [f"{c}:{s}" for c in CORRS for s in (1, 2, 3, 4)]
COND24 = [f"{c}:{s}" for c in CORRS for s in (2, 4)]
OCR7_CORR = ["defocus_blur:1", "defocus_blur:2", "defocus_blur:3", "defocus_blur:4", "motion_blur:4", "ink_bleed:4"]
SLICE_L = ["defocus_blur:3", "defocus_blur:4", "ink_bleed:4", "motion_blur:3", "motion_blur:4", "pixelate:4",
           "resolution_loss:4"]
SENS_DROP = {D1: ["vidore_v3_finance_en_q00251", "vidore_v3_finance_en_q00285"],
             D2: [f"realmmrag_finslides_q{n}" for n in ("00027", "00553", "00190", "00191", "00449", "00851")]}
SHORT = {"Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": "GME", "ModernVBERT/colmodernvbert": "ColModernVBERT",
         "MrLight/dse-qwen2-2b-mrl-v1": "DSE", "OpenSearch-AI/Ops-Colqwen3-4B": "Ops-ColQwen3",
         "vidore/colpali-v1.3": "ColPali", "vidore/colqwen2-v1.0": "ColQwen2", "vidore/colqwen2.5-v0.2": "ColQwen2.5",
         "Qwen/Qwen3-VL-Embedding-2B": "Qwen3-VL-Emb", "jinaai/jina-embeddings-v4#multi": "jina-multi",
         "jinaai/jina-embeddings-v4#single": "jina-single", NEMO: "Nemotron", TOMO: "Tomoro",
         "ocr/bm25-tesseract": "Tess-BM25", "ocr/bm25-surya": "Surya-BM25", "ocr/bge-m3-surya": "Surya-BGE-M3"}


# ------------------------------------------------------------------ statistics helpers
def seed(label: str) -> int:
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)


def gen(label: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed(label)))


def pct_ci(v) -> list[float]:
    s = np.sort(np.asarray(v, dtype=np.float64))
    s = s[~np.isnan(s)]
    n = s.size
    return [float(s[max(0, math.ceil(0.025 * n) - 1)]), float(s[max(0, math.ceil(0.975 * n) - 1)])]


def boot_W(label: str, groups: list[np.ndarray], n: int, B: int) -> np.ndarray:
    """(n, B) float64 multinomial resample counts, resampled within each group (sizes kept)."""
    W = np.zeros((n, B), dtype=np.float64)
    for gi, g in enumerate(groups):
        if len(g) == 0:
            continue
        cnt = gen(f"{label}|g{gi}").multinomial(len(g), np.full(len(g), 1.0 / len(g)), size=B)
        W[g, :] = cnt.T
    return W


def signflip_exact(d) -> float:
    d = np.asarray(d, dtype=np.float64)
    n = d.size
    pat = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1) * 2.0 - 1.0
    t = pat @ d / n
    return float(np.mean(np.abs(t) >= abs(d.mean()) - EPS))


def signflip_mc(d, label: str, B: int = B_FLIP, chunk: int = 1000) -> float:
    d = np.asarray(d, dtype=np.float64)
    t_obs = d.mean()
    g = gen(label)
    cnt = 0
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        Z = g.integers(0, 2, size=(d.size, b)).astype(np.float64) * 2.0 - 1.0
        cnt += int(np.sum(np.abs(d @ Z / d.size) >= abs(t_obs) - EPS))
    return (1 + cnt) / (B + 1)


def holm(pmap: dict, m: int) -> dict:
    items = sorted(pmap.items(), key=lambda kv: (kv[1], kv[0]))
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def bh(pmap: dict) -> dict:
    items = sorted(pmap.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    q, prev = {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        prev = min(prev, p * m / (i + 1))
        q[k] = prev
    return q


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    xd, yd = x - x.mean(), y - y.mean()
    den = math.sqrt(float(xd @ xd)) * math.sqrt(float(yd @ yd))
    return float(xd @ yd) / den if den > 0 else float("nan")


def partial(rxy, rxz, ryz) -> float:
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size)
    ranks[order] = np.arange(1, x.size + 1)
    for v in np.unique(x):  # average ties
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def spearman(a, b) -> float:
    return pearson(rankdata(a), rankdata(b))


def r6(o):
    if isinstance(o, (float, np.floating)):
        return None if (isinstance(o, float) and math.isnan(o)) or (isinstance(o, np.floating) and np.isnan(o)) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {str(k): r6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [r6(v) for v in o]
    if isinstance(o, np.ndarray):
        return [r6(v) for v in o.tolist()]
    return o


# ------------------------------------------------------------------ data access
@lru_cache(maxsize=None)
def pq11(model: str, subset: str) -> dict:
    with np.load(PQ11 / model.replace("/", "__") / f"{subset}.npz", allow_pickle=False) as z:
        if str(z["version"]) != "pq11-1":
            raise SystemExit("unexpected v1.1 cache version")
        d = {k: z[k] for k in z.files}
    d["cidx"] = {str(c): i for i, c in enumerate(d["conds"])}
    d["qids"] = [str(q) for q in d["qids"]]
    return d


@lru_cache(maxsize=None)
def pq10(model: str, subset: str) -> dict:
    with np.load(PQ10 / model.replace("/", "__") / f"{subset}.npz", allow_pickle=False) as z:
        if str(z["version"]) != "pq-1":
            raise SystemExit("unexpected v1.0 cache version")
        d = {"nd": z["nd"].astype(np.float64), "conds": [str(c) for c in z["conds"]], "qids": [str(q) for q in z["qids"]]}
    d["cidx"] = {c: i for i, c in enumerate(d["conds"])}
    return d


def v11(model, subset, cond, field="nd"):
    d = pq11(model, subset)
    return d[field][d["cidx"][cond]].astype(np.float64)


def v10(model, subset, cond):
    d = pq10(model, subset)
    return d["nd"][d["cidx"][cond]]


def has11(model, subset, cond):
    return cond in pq11(model, subset)["cidx"]


def qids11(subset):
    return pq11(V10[0], subset)["qids"]


def ratio_boot(xc, x0, W):
    """(point R, (B,) resampled R) for per-query vectors xc (corrupted) and x0 (clean)."""
    return float(xc.mean() / x0.mean()), (xc @ W) / (x0 @ W)


# ------------------------------------------------------------------ query metadata
def d1_strata():
    qids = qids11(D1)
    ct = {}
    with open(CORP / D1 / "queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                ct[r["qid"]] = set(r["content_type"])
    prim = np.array(["Chart" if "Chart" in ct[q] else "Table" if "Table" in ct[q] else "Text" for q in qids])
    multi = {lab: np.array([lab in ct[q] for q in qids]) for lab in ("Chart", "Table", "Text")}
    return prim, multi


def tc_meta():
    qids = qids11(TC)
    meta = {}
    with open(CORP / TC / "query_meta.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                meta[r["qid"]] = r
    prim = np.array([meta[q]["variant"] == "primary" for q in qids])
    fam = np.array([meta[q]["family_id"] for q in qids])
    stratum = np.array([meta[q]["stratum"] for q in qids])
    genre = np.array([meta[q]["genre"] for q in qids])
    return prim, fam, stratum, genre


def groups_of(labels: np.ndarray, idx: np.ndarray) -> list[np.ndarray]:
    """Index groups (positions within idx) by label."""
    lab = labels[idx]
    return [np.flatnonzero(lab == u) for u in np.unique(lab)]


# ------------------------------------------------------------------ analyses
def descriptive_clean():
    prim, fam, stratum, _ = tc_meta()
    out = {}
    v10_clean = {r["model"]: r["mean_clean_ndcg5"] for r in CANON["clean_league"]["visual12_ranked"]}
    v10_ocr = {r["model"]: r.get("mean_clean_ndcg5_over_available_subsets")
               for r in CANON["clean_league"]["ocr_reference_rows_never_pooled_with_visual"]}
    for m in ALL15:
        rt = pq11(m, D2)
        out[m] = {
            "D1_clean_ndcg5": float(v11(m, D1, "clean").mean()),
            "D1_clean_ndcg5_binarised": float(v11(m, D1, "clean", "nd_bin").mean()),
            "D2_clean_ndcg5": float(v11(m, D2, "clean").mean()),
            "TC_corpus_clean_ndcg5_primary": float(v11(m, TC, "clean")[prim].mean()),
            "TC_withinfamily_acc_clean_primary": float(v11(m, TC, "clean", "wf_hit")[prim].mean()),
            "TC_withinfamily_acc_clean_pilotstyle": float(v11(m, TC, "clean", "wf_hit")[~prim].mean()),
            "TC_withinfamily_tied_gold_share_clean_primary": float((v11(m, TC, "clean", "wf_ntie")[prim] > 0).mean()),
            "RT_star_acc_clean": float(rt["rt_star_hit"][rt["cidx"]["clean"]].mean()),
            "RT_family_acc_clean": float(rt["rt_family_hit"][rt["cidx"]["clean"]].mean()),
            "v10_clean_macro": v10_clean.get(m, v10_ocr.get(m)),
        }
        out[m]["hard_clean_macro"] = (out[m]["D1_clean_ndcg5"] + out[m]["D2_clean_ndcg5"]) / 2
    # chance levels
    rt = pq11(V10[0], D2)
    rt_ncand = None
    fam_json = json.loads((REPO / "docs/v1_1/ws_c/real_template/real_template_families.json").read_text(encoding="utf-8"))
    rt_ncand = [1 + len(q["hard_negatives"]) for f in fam_json["families"] for q in f["queries"]]
    chance = {"TC_withinfamily": 0.125, "RT_star_mean": float(np.mean([1.0 / k for k in rt_ncand])),
              "RT_n_queries": len(rt_ncand)}
    return {"per_row": out, "chance": chance}


def type_tables(Wd):
    """Per-type fleet-mean R (V10) by severity on D1, D2, hard split, with exploratory CIs; v1.0 beside."""
    v10_tab = CANON["registered"]["headline_drops_perquery"]["visual10_full_table"]
    res = {}
    for c in CORRS:
        res[c] = {}
        for s in (1, 2, 3, 4):
            cond = f"{c}:{s}"
            e = {}
            per_sub_boot = {}
            for sub in HARD:
                pts, boots = [], []
                for m in V10:
                    p, b = ratio_boot(v11(m, sub, cond), v11(m, sub, "clean"), Wd[sub])
                    pts.append(p); boots.append(b)
                e[f"{sub}_fleet_R"] = float(np.mean(pts))
                per_sub_boot[sub] = np.mean(boots, axis=0)
                e[f"{sub}_fleet_R_ci95"] = pct_ci(per_sub_boot[sub])
                e[f"{sub}_min_R"] = float(np.min(pts)); e[f"{sub}_max_R"] = float(np.max(pts))
            hard_b = (per_sub_boot[D1] + per_sub_boot[D2]) / 2
            e["hard_fleet_R"] = (e[f"{D1}_fleet_R"] + e[f"{D2}_fleet_R"]) / 2
            e["hard_fleet_R_ci95"] = pct_ci(hard_b)
            e["hard_drop_pct"] = 100 * (1 - e["hard_fleet_R"])
            e["hard_drop_pct_ci95"] = [100 * (1 - e["hard_fleet_R_ci95"][1]), 100 * (1 - e["hard_fleet_R_ci95"][0])]
            v = v10_tab[c][f"s{s}"]
            e["v10_drop_pct"] = v["mean_rel_drop_pct"]
            e["v10_drop_pct_ci95"] = v["ci95"]
            e["v10_fleet_R"] = 1 - v["mean_rel_drop_pct"] / 100
            res[c][f"s{s}"] = e
    return res


def per_system_summary(Wd):
    """V10 flat mean R (48), slice-L R, defocus s4 R on the hard split vs v1.0; V12 on the s2/s4 grid."""
    lg = {r["model"]: r for r in CANON["registered"]["league_perquery"]["visual10_all_severities"]["ranked"]}
    sl = {r["model"]: r for r in CANON["registered"]["hard_slice"]["slice_L"]["ranked"]}
    d4 = {r["model"]: r for r in CANON["registered"]["hard_slice"]["defocus_blur_s4"]["ranked"]}
    s24 = CANON["overall_mean_R"]["visual12_s24"]["per_model_mean_R"]
    out = {}
    for m in V12:
        conds = COND48 if m in V10 else COND24
        e = {}
        for tag, cl in (("flat", conds), ("s24", COND24), ("sliceL", [c for c in SLICE_L if has11(m, D1, c)]),
                        ("defocus4", ["defocus_blur:4"])):
            sub_pts, sub_boot = [], []
            for sub in HARD:
                x0 = v11(m, sub, "clean")
                m0 = x0 @ Wd[sub]
                Rs = [v11(m, sub, c).mean() / x0.mean() for c in cl]
                Rb = np.mean([(v11(m, sub, c) @ Wd[sub]) / m0 for c in cl], axis=0)
                e[f"{tag}_{sub}"] = float(np.mean(Rs))
                sub_pts.append(np.mean(Rs)); sub_boot.append(Rb)
            e[f"{tag}_hard"] = float(np.mean(sub_pts))
            e[f"{tag}_hard_ci95"] = pct_ci(np.mean(sub_boot, axis=0))
            e[f"{tag}_n_conditions"] = len(cl)
        e["v10_flat"] = lg[m]["macro_mean_R"] if m in lg else None
        e["v10_sliceL"] = sl[m]["macro_mean_R"] if m in sl else None
        e["v10_defocus4"] = d4[m]["macro_mean_R"] if m in d4 else None
        e["v10_s24"] = s24.get(m)
        e["size_B"] = SIZE_B.get(m)
        out[m] = e
    # capacity (exploratory): r(mean R on s2/s4 grid, size) over V12, as canonical capacity
    ms = V12
    cap = {"r_meanR_s24_size_hard": pearson([out[m]["s24_hard"] for m in ms], [SIZE_B[m] for m in ms]),
           "r_meanR_s24_size_v10": CANON["capacity"]["r_meanR_size"],
           "r_defocus4_size_hard": pearson([out[m]["defocus4_hard"] for m in ms], [SIZE_B[m] for m in ms])}
    fleet = {k: float(np.mean([out[m][k] for m in V10])) for k in ("flat_hard", "sliceL_hard", "defocus4_hard",
                                                                    "v10_flat", "v10_sliceL", "v10_defocus4")}
    fleet.update({f"{k}_V12": float(np.mean([out[m][k] for m in V12])) for k in ("s24_hard", "v10_s24")})
    return {"per_system": out, "fleet_V10": fleet, "capacity": cap}


def monotonicity():
    res = {}
    for sub in HARD:
        n = ci = so = 0
        for m in V10:
            for c in CORRS:
                lad = [v11(m, sub, f"{c}:{s}").mean() for s in (1, 2, 3, 4)]
                cl = v11(m, sub, "clean").mean()
                n += 1
                ci += all(b - a <= 0.01 for a, b in zip([cl] + lad[:-1], lad))
                so += all(b - a <= 0.01 for a, b in zip(lad[:-1], lad[1:]))
        res[sub] = {"n_ladders": n, "clean_inclusive_pct": 100 * ci / n, "severity_only_pct": 100 * so / n}
    res["v10"] = {k: CANON["monotonicity"]["visual10"][k] for k in ("clean_inclusive_pct", "severity_only_pct", "n_ladders")}
    return res


def r_above_one():
    out = {}
    for sub in HARD:
        rows = []
        for m in V12:
            cl = v11(m, sub, "clean").mean()
            for c in COND48:
                if has11(m, sub, c):
                    R = v11(m, sub, c).mean() / cl
                    rows.append((m, c, R))
        above = [r for r in rows if r[2] > 1.0]
        by_m = {}
        for m, c, R in rows:
            by_m.setdefault(m, []).append(R)
        out[sub] = {"n_cells": len(rows), "n_R_gt_1": len(above), "n_R_gt_1_02": sum(1 for r in above if r[2] > 1.02),
                    "top": [{"model": m, "condition": c, "R": R} for m, c, R in sorted(above, key=lambda r: -r[2])[:12]],
                    "per_model_share_gt_1": {m: float(np.mean(np.array(v) > 1.0)) for m, v in by_m.items()}}
    return out


# ------------------------------------------------------------------ confirmatory D
def dh1():
    cond = "defocus_blur:4"
    subs = HARD + V10_SUBS
    Rp, Rb, Rbin_p, Rbin_b = {}, {}, {}, {}
    for sub in subs:
        n = len(qids11(sub)) if sub in HARD else len(pq10(V10[0], sub)["qids"])
        W = boot_W(f"v1_1|DH1|{sub}", [np.arange(n)], n, B_CONF)
        for m in V12:
            if sub in HARD:
                Rp[(m, sub)], Rb[(m, sub)] = ratio_boot(v11(m, sub, cond), v11(m, sub, "clean"), W)
                if sub == D1:
                    Rbin_p[m], Rbin_b[m] = ratio_boot(v11(m, sub, cond, "nd_bin"), v11(m, sub, "clean", "nd_bin"), W)
            else:
                Rp[(m, sub)], Rb[(m, sub)] = ratio_boot(v10(m, sub, cond), v10(m, sub, "clean"), W)
        del W

    def stat(systems, binarised=False):
        hard = {m: ((Rbin_p[m] if binarised else Rp[(m, D1)]) + Rp[(m, D2)]) / 2 for m in systems}
        hardb = {m: ((Rbin_b[m] if binarised else Rb[(m, D1)]) + Rb[(m, D2)]) / 2 for m in systems}
        v = {m: np.mean([Rp[(m, s)] for s in V10_SUBS]) for m in systems}
        vb = {m: np.mean([Rb[(m, s)] for s in V10_SUBS], axis=0) for m in systems}
        d = np.array([hard[m] - v[m] for m in systems])
        db = np.mean([hardb[m] - vb[m] for m in systems], axis=0)
        return {"delta": float(d.mean()), "delta_ci95": pct_ci(db),
                "hard_fleet_R": float(np.mean(list(hard.values()))),
                "hard_fleet_R_ci95": pct_ci(np.mean(list(hardb.values()), axis=0)),
                "v10_fleet_R": float(np.mean(list(v.values()))),
                "v10_fleet_R_ci95": pct_ci(np.mean(list(vb.values()), axis=0)),
                "p_signflip_exact": signflip_exact(d), "n_systems": len(systems),
                "per_system": {m: {"hard_R": hard[m], "D1_R": (Rbin_p[m] if binarised else Rp[(m, D1)]),
                                   "D2_R": Rp[(m, D2)], "v10_R": v[m], "diff": hard[m] - v[m]} for m in systems},
                "n_negative": int((d < 0).sum())}

    res = {"condition": cond, "primary_V10": stat(V10), "check_D1_binarised_V10": stat(V10, True),
           "sensitivity_V12": stat(V12)}
    # PS-D.a sensitivity: drop the affected queries (fresh draws on the reduced sets)
    Rs, Rsb = {}, {}
    for sub in HARD:
        keep = np.array([q not in SENS_DROP[sub] for q in qids11(sub)])
        n = int(keep.sum())
        W = boot_W(f"v1_1|DH1|sens|{sub}", [np.arange(n)], n, B_CONF)
        for m in V10:
            Rs[(m, sub)], Rsb[(m, sub)] = ratio_boot(v11(m, sub, cond)[keep], v11(m, sub, "clean")[keep], W)
    hard = {m: (Rs[(m, D1)] + Rs[(m, D2)]) / 2 for m in V10}
    hardb = {m: (Rsb[(m, D1)] + Rsb[(m, D2)]) / 2 for m in V10}
    v = {m: np.mean([Rp[(m, s)] for s in V10_SUBS]) for m in V10}
    vb = {m: np.mean([Rb[(m, s)] for s in V10_SUBS], axis=0) for m in V10}
    d = np.array([hard[m] - v[m] for m in V10])
    res["sensitivity_PSDa_dropped_queries"] = {"delta": float(d.mean()),
                                               "delta_ci95": pct_ci(np.mean([hardb[m] - vb[m] for m in V10], axis=0)),
                                               "p_signflip_exact": signflip_exact(d),
                                               "dropped": SENS_DROP}
    p = res["primary_V10"]
    res["decision_inputs"] = {"delta_negative": p["delta"] < 0, "ci_excludes_0": p["delta_ci95"][1] < 0,
                              "p": p["p_signflip_exact"]}
    return res


def dh2():
    prim, multi = d1_strata()
    it, ix = np.flatnonzero(prim == "Table"), np.flatnonzero(prim == "Text")
    conds = ["defocus_blur:3", "motion_blur:4"]
    Wt = boot_W("v1_1|DH2|Table", [np.arange(it.size)], it.size, B_CONF)
    Wx = boot_W("v1_1|DH2|Text", [np.arange(ix.size)], ix.size, B_CONF)
    out = {"strata_sizes": {"Table": int(it.size), "Text": int(ix.size), "Chart": int((prim == "Chart").sum())},
           "conditions": {}}
    for cond in conds:
        per, dsys, db = {}, [], []
        for m in V10:
            x0, xc = v11(m, D1, "clean"), v11(m, D1, cond)
            rt, rtb = ratio_boot(xc[it], x0[it], Wt)
            rx, rxb = ratio_boot(xc[ix], x0[ix], Wx)
            per[m] = {"R_table": rt, "R_text": rx, "dR": rt - rx}
            dsys.append(rt - rx); db.append(rtb - rxb)
        dsys = np.array(dsys)
        dR = float(dsys.mean())
        # label permutation among Table + Text queries (check)
        pool = np.concatenate([it, ix])
        g = gen(f"v1_1|DH2|perm|{cond}")
        A = np.zeros((B_CONF, pool.size))
        for b in range(B_CONF):
            A[b, g.permutation(pool.size)[: it.size]] = 1.0
        perm_stat = np.zeros(B_CONF)
        for m in V10:
            x0, xc = v11(m, D1, "clean")[pool], v11(m, D1, cond)[pool]
            rt = (A @ xc) / (A @ x0)
            rx = ((1 - A) @ xc) / ((1 - A) @ x0)
            perm_stat += (rt - rx) / len(V10)
        p_perm = (1 + int(np.sum(np.abs(perm_stat) >= abs(dR) - EPS))) / (B_CONF + 1)
        # multi-labelled view (check): Table-labelled vs Text-labelled, overlapping
        mt, mx = np.flatnonzero(multi["Table"]), np.flatnonzero(multi["Text"])
        mv = float(np.mean([v11(m, D1, cond)[mt].mean() / v11(m, D1, "clean")[mt].mean()
                            - v11(m, D1, cond)[mx].mean() / v11(m, D1, "clean")[mx].mean() for m in V10]))
        out["conditions"][cond] = {
            "fleet_R_table": float(np.mean([per[m]["R_table"] for m in V10])),
            "fleet_R_text": float(np.mean([per[m]["R_text"] for m in V10])),
            "dR": dR, "dR_ci95": pct_ci(np.mean(db, axis=0)), "p_signflip_exact": signflip_exact(dsys),
            "n_systems_negative": int((dsys < 0).sum()), "p_label_permutation": p_perm,
            "multilabel_view_dR": mv, "multilabel_sizes": {"Table": int(mt.size), "Text": int(mx.size)},
            "per_system": per}
    c3, c4 = (out["conditions"][c] for c in conds)
    out["iut"] = {"both_negative_ci_excluding_0": bool(c3["dR"] < 0 and c3["dR_ci95"][1] < 0
                                                         and c4["dR"] < 0 and c4["dR_ci95"][1] < 0),
                  "p": max(c3["p_signflip_exact"], c4["p_signflip_exact"])}
    # sensitivity: drop q00251/q00285
    keep = np.array([q not in SENS_DROP[D1] for q in qids11(D1)])
    sens = {}
    for cond in conds:
        vals = []
        for m in V10:
            x0, xc = v11(m, D1, "clean"), v11(m, D1, cond)
            a = keep & (prim == "Table"); b_ = keep & (prim == "Text")
            vals.append(xc[a].mean() / x0[a].mean() - xc[b_].mean() / x0[b_].mean())
        sens[cond] = {"dR": float(np.mean(vals)), "dropped_in_strata": {q: str(prim[qids11(D1).index(q)]) for q in SENS_DROP[D1]}}
    out["sensitivity_PSDa_dropped_queries"] = sens
    # descriptive ladders of dR (fleet) for the damaging types
    lad = {}
    for c in ("defocus_blur", "motion_blur", "ink_bleed", "bad_photocopy"):
        lad[c] = {}
        for s in (1, 2, 3, 4):
            cond = f"{c}:{s}"
            vals = {"Table": [], "Text": [], "Chart": []}
            for m in V10:
                x0, xc = v11(m, D1, "clean"), v11(m, D1, cond)
                for lab in vals:
                    msk = prim == lab
                    vals[lab].append(xc[msk].mean() / x0[msk].mean())
            lad[c][f"s{s}"] = {lab: float(np.mean(v)) for lab, v in vals.items()}
    out["ladders_fleet_R_by_stratum"] = lad
    out["clean_fleet_ndcg5_by_stratum"] = {lab: float(np.mean([v11(m, D1, "clean")[prim == lab].mean() for m in V10]))
                                           for lab in ("Table", "Text", "Chart")}
    return out


# ------------------------------------------------------------------ confirmatory C
def tc_primary_weights(label, B, by_stratum=False):
    prim, fam, stratum, _ = tc_meta()
    idx = np.flatnonzero(prim)
    labels = np.char.add(np.char.add(fam[idx].astype(str), "|"), stratum[idx].astype(str)) if by_stratum else fam[idx]
    groups = [np.flatnonzero(labels == u) for u in np.unique(labels)]
    return idx, boot_W(label, groups, idx.size, B)


def c1():
    idx, W = tc_primary_weights("v1_1|C1|TC", B_CONF)
    acc = {m: v11(m, TC, "clean", "wf_hit")[idx] for m in ALL15}
    acc_out = {m: {"acc": float(a.mean()), "acc_ci95": pct_ci((a @ W) / idx.size)} for m, a in acc.items()}
    pairs = [("vidore/colqwen2-v1.0", "MrLight/dse-qwen2-2b-mrl-v1"),
             ("vidore/colqwen2-v1.0", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"),
             ("jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single")]
    cons = {}
    for a, b in pairs:
        d = acc[a] - acc[b]
        cons[f"{SHORT[a]} - {SHORT[b]}"] = {"diff_pts": 100 * float(d.mean()),
                                            "diff_pts_ci95": [100 * x for x in pct_ci((d @ W) / idx.size)],
                                            "p_signflip_mc": signflip_mc(d, f"v1_1|C1|flip|{a}|{b}"),
                                            "acc_multi": float(acc[a].mean()), "acc_single": float(acc[b].mean())}
    iut = {"all_positive_ci_excluding_0": all(v["diff_pts"] > 0 and v["diff_pts_ci95"][0] > 0 for v in cons.values()),
           "p": max(v["p_signflip_mc"] for v in cons.values())}
    # tie diagnostics for the single-vector rows
    prim = tc_meta()[0]
    ties = {m: float((v11(m, TC, "clean", "wf_ntie")[prim] > 0).mean()) for m in ALL15}
    return {"n_queries_primary": int(idx.size), "chance": 0.125, "accuracy_clean_primary": acc_out,
            "contrasts": cons, "iut": iut, "share_queries_with_tied_gold_clean": ties}


def c2():
    idx, Wtc = tc_primary_weights("v1_1|C2|TC", B_CONF)
    cond = "defocus_blur:2"
    Ltc, Ltc_b = {}, {}
    for m in MULTI8:
        a0, a2 = v11(m, TC, "clean", "wf_hit")[idx], v11(m, TC, cond, "wf_hit")[idx]
        Ltc[m] = 100 * float(a0.mean() - a2.mean())
        Ltc_b[m] = 100 * ((a0 - a2) @ Wtc) / idx.size
    del Wtc
    Lv, Lv_b = {m: [] for m in MULTI8}, {m: [] for m in MULTI8}
    for sub in V10_SUBS:
        n = len(pq10(V10[0], sub)["qids"])
        W = boot_W(f"v1_1|C2|{sub}", [np.arange(n)], n, B_CONF)
        for m in MULTI8:
            dx = v10(m, sub, "clean") - v10(m, sub, cond)
            Lv[m].append(100 * float(dx.mean()))
            Lv_b[m].append(100 * (dx @ W) / n)
        del W
    per, d, db = {}, [], []
    for m in MULTI8:
        lv, lvb = float(np.mean(Lv[m])), np.mean(Lv_b[m], axis=0)
        per[m] = {"L_TC_withinfamily_pts": Ltc[m], "L_v10_corpus_pts": lv, "diff": Ltc[m] - lv,
                  "L_TC_withinfamily_ci95": pct_ci(Ltc_b[m])}
        d.append(Ltc[m] - lv); db.append(Ltc_b[m] - lvb)
    d = np.array(d)
    # descriptive: the same TC pages and queries scored at corpus level (task slack within one set)
    prim = tc_meta()[0]
    same_pages = {m: {"L_TC_corpus_pts": 100 * float((v11(m, TC, "clean") - v11(m, TC, cond))[prim].mean()),
                      "L_TC_withinfamily_pts": Ltc[m]} for m in MULTI8}
    return {"condition": cond, "rows": MULTI8, "statistic_mean_diff_pts": float(d.mean()),
            "ci95": pct_ci(np.mean(db, axis=0)), "p_signflip_exact": signflip_exact(d), "n_rows_positive": int((d > 0).sum()),
            "per_row": per, "same_pages_corpus_vs_withinfamily": same_pages}


# ------------------------------------------------------------------ exploratory C
def c3():
    prim, fam, stratum, _ = tc_meta()
    idx, W = tc_primary_weights("v1_1|C3|TC", B_EXPL, by_stratum=True)
    st = stratum[idx]
    fg, tb = st == "figure", st == "table"
    nf, nt = int(fg.sum()), int(tb.sum())
    Wf, Wt = W[fg], W[tb]
    # within-family stratum-label permutation (figure vs table), same draws for every test
    fam_i = fam[idx]
    ft_pos = np.flatnonzero(fg | tb)
    fams = np.unique(fam_i[ft_pos])
    g = gen("v1_1|C3|perm")
    Pf = np.zeros((B_EXPL, idx.size))
    for f in fams:
        pos = ft_pos[fam_i[ft_pos] == f]
        k = int(fg[pos].sum())
        for b in range(B_EXPL):
            Pf[b, pos[g.permutation(pos.size)[:k]]] = 1.0
    Pt = np.zeros_like(Pf)
    Pt[:, ft_pos] = 1.0 - Pf[:, ft_pos]
    conds_primary = ["defocus_blur:2", "defocus_blur:3"]
    conds_secondary = [f"{c}:{s}" for c in ("motion_blur", "ink_bleed", "bad_photocopy") for s in (2, 3)]
    res, pmap = {}, {}
    for m in MULTI8:
        a0 = v11(m, TC, "clean", "wf_hit")[idx]
        res[m] = {"clean_acc": {s: float(a0[st == s].mean()) for s in ("table", "figure", "body")}}
        for cond in conds_primary + conds_secondary:
            if not has11(m, TC, cond):
                continue
            ac = v11(m, TC, cond, "wf_hit")[idx]
            loss = a0 - ac
            lf, lt = float(loss[fg].mean()), float(loss[tb].mean())
            dboot = (loss[fg] @ Wf) / nf - (loss[tb] @ Wt) / nt
            perm = (Pf @ loss) / nf - (Pt @ loss) / nt
            p = (1 + int(np.sum(np.abs(perm) >= abs(lf - lt) - EPS))) / (B_EXPL + 1)
            res[m][cond] = {"loss_figure_pts": 100 * lf, "loss_table_pts": 100 * lt, "loss_body_pts": 100 * float(loss[st == "body"].mean()),
                            "diff_pts": 100 * (lf - lt), "diff_pts_ci95": [100 * x for x in pct_ci(dboot)], "p_perm": p,
                            "acc": {s: float(ac[st == s].mean()) for s in ("table", "figure", "body")}}
            pmap[(m, cond)] = p
    q = bh(pmap)
    for (m, cond), qv in q.items():
        res[m][cond]["q_bh"] = qv
    summary = {}
    for cond in conds_primary + conds_secondary:
        rows = [m for m in MULTI8 if cond in res[m]]
        summary[cond] = {"n_rows": len(rows),
                         "n_positive": sum(res[m][cond]["diff_pts"] > 0 for m in rows),
                         "n_positive_significant_bh": sum(res[m][cond]["diff_pts"] > 0 and res[m][cond]["q_bh"] <= 0.05 for m in rows),
                         "n_negative_significant_bh": sum(res[m][cond]["diff_pts"] < 0 and res[m][cond]["q_bh"] <= 0.05 for m in rows)}
    return {"per_row": res, "summary": summary, "n_tests_bh": len(pmap)}


def c4():
    prim = tc_meta()[0]
    rows = ALL15
    tc = {m: float(v11(m, TC, "clean", "wf_hit")[prim].mean()) for m in rows}
    rt = {}
    for m in rows:
        d = pq11(m, D2)
        rt[m] = float(d["rt_star_hit"][d["cidx"]["clean"]].mean())
    rho15 = spearman([tc[m] for m in rows], [rt[m] for m in rows])
    rho12 = spearman([tc[m] for m in V12], [rt[m] for m in V12])
    # bootstrap CI (exploratory): TC within family x stratum, RT queries resampled
    idx, W = tc_primary_weights("v1_1|C4|TC", B_EXPL, by_stratum=True)
    nrt = pq11(V10[0], D2)["rt_star_hit"].shape[1]
    Wr = boot_W("v1_1|C4|RT", [np.arange(nrt)], nrt, B_EXPL)
    tcb = {m: (v11(m, TC, "clean", "wf_hit")[idx] @ W) / idx.size for m in rows}
    rtb = {m: (pq11(m, D2)["rt_star_hit"][pq11(m, D2)["cidx"]["clean"]] @ Wr) / nrt for m in rows}
    b15 = [spearman([tcb[m][b] for m in rows], [rtb[m][b] for m in rows]) for b in range(B_EXPL)]
    b12 = [spearman([tcb[m][b] for m in V12], [rtb[m][b] for m in V12]) for b in range(B_EXPL)]
    return {"TC_withinfamily_acc_clean": tc, "RT_star_acc_clean": rt, "rho_15": rho15, "rho_15_ci95": pct_ci(b15),
            "rho_12_visual": rho12, "rho_12_ci95": pct_ci(b12), "criterion": 0.8}


# ------------------------------------------------------------------ exploratory D
def dh3_dh4():
    prim, _ = d1_strata()
    ich, ix, it = (np.flatnonzero(prim == lab) for lab in ("Chart", "Text", "Table"))
    Wc = boot_W("v1_1|DH3|Chart", [np.arange(ich.size)], ich.size, B_EXPL)
    Wx = boot_W("v1_1|DH3|Text", [np.arange(ix.size)], ix.size, B_EXPL)
    Wt = boot_W("v1_1|DH3|Table", [np.arange(it.size)], it.size, B_EXPL)

    def perm_matrix(label, a, b):
        pool = np.concatenate([a, b])
        g = gen(label)
        A = np.zeros((B_EXPL, pool.size))
        for k in range(B_EXPL):
            A[k, g.permutation(pool.size)[: a.size]] = 1.0
        return pool, A

    res3, pmap3 = {}, {}
    for other, io, Wo in (("Text", ix, Wx), ("Table", it, Wt)):
        pool, A = perm_matrix(f"v1_1|DH3|perm|{other}", ich, io)
        for c in ("defocus_blur", "motion_blur"):
            for s in (1, 2, 3, 4):
                cond = f"{c}:{s}"
                pts, boots, perm = [], [], np.zeros(B_EXPL)
                for m in V10:
                    x0, xc = v11(m, D1, "clean"), v11(m, D1, cond)
                    rc, rcb = ratio_boot(xc[ich], x0[ich], Wc)
                    ro, rob = ratio_boot(xc[io], x0[io], Wo)
                    pts.append(rc - ro); boots.append(rcb - rob)
                    xp0, xpc = x0[pool], xc[pool]
                    perm += ((A @ xpc) / (A @ xp0) - ((1 - A) @ xpc) / ((1 - A) @ xp0)) / len(V10)
                d = float(np.mean(pts))
                p = (1 + int(np.sum(np.abs(perm) >= abs(d) - EPS))) / (B_EXPL + 1)
                key = f"Chart-{other}|{cond}"
                res3[key] = {"dR": d, "ci95": pct_ci(np.mean(boots, axis=0)), "p_perm": p, "primary": s == 2}
                pmap3[key] = p
    for k, q in bh(pmap3).items():
        res3[k]["q_bh"] = q
    # D-H4: difference-in-differences, OCR rows vs V10, Chart vs Text
    pool, A = perm_matrix("v1_1|DH4|perm", ich, ix)
    res4, pmap4 = {}, {}
    for o in OCR3:
        for cond in OCR7_CORR:
            x0o, xco = v11(o, D1, "clean"), v11(o, D1, cond)
            if x0o[ich].mean() == 0 or x0o[ix].mean() == 0:
                res4[f"{o}|{cond}"] = {"did": None, "note": "clean stratum mean is 0"}
                continue
            ocr_gap = xco[ich].mean() / x0o[ich].mean() - xco[ix].mean() / x0o[ix].mean()
            vis_gap = np.mean([v11(m, D1, cond)[ich].mean() / v11(m, D1, "clean")[ich].mean()
                               - v11(m, D1, cond)[ix].mean() / v11(m, D1, "clean")[ix].mean() for m in V10])
            did = float(ocr_gap - vis_gap)
            ob = (xco[ich] @ Wc) / (x0o[ich] @ Wc) - (xco[ix] @ Wx) / (x0o[ix] @ Wx)
            vb = np.mean([(v11(m, D1, cond)[ich] @ Wc) / (v11(m, D1, "clean")[ich] @ Wc)
                          - (v11(m, D1, cond)[ix] @ Wx) / (v11(m, D1, "clean")[ix] @ Wx) for m in V10], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                po = (A @ xco[pool]) / (A @ x0o[pool]) - ((1 - A) @ xco[pool]) / ((1 - A) @ x0o[pool])
                pv = np.mean([(A @ v11(m, D1, cond)[pool]) / (A @ v11(m, D1, "clean")[pool])
                              - ((1 - A) @ v11(m, D1, cond)[pool]) / ((1 - A) @ v11(m, D1, "clean")[pool]) for m in V10], axis=0)
            perm = po - pv
            perm = perm[np.isfinite(perm)]
            p = (1 + int(np.sum(np.abs(perm) >= abs(did) - EPS))) / (perm.size + 1)
            res4[f"{o}|{cond}"] = {"did": did, "ocr_chart_minus_text": float(ocr_gap), "v10_chart_minus_text": float(vis_gap),
                                   "ci95": pct_ci((ob - vb)[np.isfinite(ob - vb)]), "p_perm": p}
            pmap4[f"{o}|{cond}"] = p
    for k, q in bh(pmap4).items():
        res4[k]["q_bh"] = q
    return {"DH3": res3, "DH4": res4}


def dh6(Wd):
    lg = {r["model"]: r["macro_mean_R"] for r in CANON["registered"]["league_perquery"]["visual10_all_severities"]["ranked"]}
    s24 = CANON["overall_mean_R"]["visual12_s24"]["per_model_mean_R"]

    def flat(m, conds, sub, W=None):
        x0 = v11(m, sub, "clean")
        if W is None:
            return float(np.mean([v11(m, sub, c).mean() for c in conds]) / x0.mean())
        return np.mean([(v11(m, sub, c) @ W) for c in conds], axis=0) / (x0 @ W)

    hard10 = {m: (flat(m, COND48, D1) + flat(m, COND48, D2)) / 2 for m in V10}
    hard12 = {m: (flat(m, COND24, D1) + flat(m, COND24, D2)) / 2 for m in V12}
    rho10 = spearman([hard10[m] for m in V10], [lg[m] for m in V10])
    rho12 = spearman([hard12[m] for m in V12], [s24[m] for m in V12])
    # bootstrap: hard split resampled (v1.0 orderings held at their frozen values; their CIs are narrow)
    hb10 = {m: (flat(m, COND48, D1, Wd[D1]) + flat(m, COND48, D2, Wd[D2])) / 2 for m in V10}
    b10 = [spearman([hb10[m][b] for m in V10], [lg[m] for m in V10]) for b in range(B_EXPL)]
    hb12 = {m: (flat(m, COND24, D1, Wd[D1]) + flat(m, COND24, D2, Wd[D2])) / 2 for m in V12}
    b12 = [spearman([hb12[m][b] for m in V12], [s24[m] for m in V12]) for b in range(B_EXPL)]
    return {"rho_V10_flat48": rho10, "rho_V10_ci95": pct_ci(b10), "rho_V12_s24": rho12, "rho_V12_ci95": pct_ci(b12),
            "criterion": 0.8, "hard_flat_R_V10": hard10, "v10_flat_R_V10": {m: lg[m] for m in V10},
            "hard_s24_R_V12": hard12, "v10_s24_R_V12": {m: s24[m] for m in V12},
            "ci_note": "hard-split side resampled (2,000); v1.0 side held at its frozen point values"}


# ------------------------------------------------------------------ exploratory additions
def legibility():
    cal10 = {}
    with open(REPO / "docs/calibration/calibration_table.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                cal10[(row["corruption"], int(row["severity"]))] = (float(row["ssim_mean"]), float(row["cer_mean"]))
            except (ValueError, TypeError):
                pass
    raw = {}
    for line in (REPO / "docs/v1_1/ws_d/calibration/run/calibration_raw.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            raw.setdefault((r["subset"], r["corruption"], int(r["severity"])), []).append((r["ssim"], r["cer"]))
    calD = {k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs])), len(vs)) for k, vs in raw.items()}

    def med(trip):
        R = [t[0] for t in trip]; S = [t[1] for t in trip]; C = [t[2] for t in trip]
        rc, rs, sc = pearson(R, C), pearson(R, S), pearson(S, C)
        return {"n": len(trip), "r_R_dCER": rc, "r_R_SSIM": rs, "r_SSIM_dCER": sc,
                "partial_R_SSIM_given_CER": partial(rs, rc, sc), "partial_R_CER_given_SSIM": partial(rc, rs, sc)}

    def reg(pairs):
        x = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs])
        X = np.vstack([np.ones_like(x), x]).T
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ beta
        return {"n": len(pairs), "slope_pts_per_unit_cer": 100 * float(beta[1]), "intercept": float(beta[0]),
                "r2": float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())}

    out = {}
    for covname, getcov in (("v10_condition_level", lambda sub, c, s: cal10[(c, s)]),
                            ("own_subset_panel", lambda sub, c, s: calD[(sub, c, s)][:2])):
        trip_all, reg_all, cond_level = [], [], []
        per_sub = {}
        for sub in HARD:
            trip = []
            for m in V10:
                cl = v11(m, sub, "clean").mean()
                for c in CORRS:
                    for s in (1, 2, 3, 4):
                        cond = f"{c}:{s}"
                        R = v11(m, sub, cond).mean() / cl
                        ssim, cer = getcov(sub, c, s)
                        trip.append((R, ssim, cer))
                        reg_all.append((cer, v11(m, sub, cond).mean() - cl))
            per_sub[sub] = med(trip)
            trip_all += trip
            for c in CORRS:
                for s in (1, 2, 3, 4):
                    ssim, cer = getcov(sub, c, s)
                    cond_level.append((float(np.mean([v11(m, sub, f"{c}:{s}").mean() / v11(m, sub, "clean").mean() for m in V10])), ssim, cer))
        out[covname] = {"pooled_D1_D2": med(trip_all), "per_subset": per_sub,
                        "condition_level": med(cond_level), "regression_dndcg_on_dcer": reg(reg_all)}
    out["v10_reference"] = {"visual10": CANON["mediation"]["visual10"],
                            "regression": CANON["extend"]["h2_regression"]["visual10"]["bivariate"],
                            "condition_level": CANON["registered"]["mediation_sensitivity"]["condition_level"]}
    # panel dCER per subset for the damaging and geometric types at s4 (descriptive, PS-D.c)
    out["panel_dcer_s4"] = {sub: {c: calD[(sub, c, 4)][1] for c in CORRS} for sub in HARD}
    out["panel_dcer_s4_v10"] = {c: cal10[(c, 4)][1] for c in CORRS}
    out["panel_monotone_ladders"] = {sub: sum(all(calD[(sub, c, s + 1)][1] >= calD[(sub, c, s)][1] for s in (1, 2, 3))
                                              for c in CORRS) for sub in HARD}
    return out


def ocr_vs_visual():
    prim = tc_meta()[0]
    out = {}
    for sub in HARD + [TC]:
        mask = prim if sub == TC else np.ones(len(qids11(sub)), dtype=bool)
        e = {}
        for cond in ["clean"] + OCR7_CORR:
            row = {}
            for o in OCR3 + ["V10"]:
                ms = V10 if o == "V10" else [o]
                nd = np.mean([v11(m, sub, cond)[mask].mean() for m in ms])
                R = np.mean([v11(m, sub, cond)[mask].mean() / v11(m, sub, "clean")[mask].mean() for m in ms])
                row[o] = {"ndcg5": float(nd), "R": float(R)}
            e[cond] = row
        out[sub] = e
    # engine swap: Tesseract -> Surya with BM25 fixed, 18 corrupted (subset, condition) pairs
    pairs = []
    for sub in HARD + [TC]:
        mask = prim if sub == TC else np.ones(len(qids11(sub)), dtype=bool)
        for cond in OCR7_CORR:
            rt = v11(OCR3[0], sub, cond)[mask].mean() / v11(OCR3[0], sub, "clean")[mask].mean()
            rs = v11(OCR3[1], sub, cond)[mask].mean() / v11(OCR3[1], sub, "clean")[mask].mean()
            pairs.append({"subset": sub, "condition": cond, "R_tesseract": float(rt), "R_surya_bm25": float(rs)})
    swap = {"n_pairs": len(pairs), "mean_R_tesseract": float(np.mean([p["R_tesseract"] for p in pairs])),
            "mean_R_surya_bm25": float(np.mean([p["R_surya_bm25"] for p in pairs])),
            "surya_ahead": sum(p["R_surya_bm25"] > p["R_tesseract"] for p in pairs), "pairs": pairs,
            "v10_reference": CANON["ocr"]["tesseract_vs_surya_matched_pairs"]}
    # within-family (value discrimination) under corruption for OCR rows and fleet groups
    wf = {}
    groups = {"multi8": MULTI8, "single4": [m for m in V12 if m not in MULTI8]}
    for cond in ["clean"] + OCR7_CORR:
        r = {o: float(v11(o, TC, cond, "wf_hit")[prim].mean()) for o in OCR3}
        for gname, ms in groups.items():
            r[gname] = float(np.mean([v11(m, TC, cond, "wf_hit")[prim].mean() for m in ms if has11(m, TC, cond)]))
        wf[cond] = r
    return {"per_subset": out, "engine_swap": swap, "withinfamily_acc_TC": wf,
            "v10_defocus_s4_pools": CANON["ocr"]["defocus_s4_pools"]}


def h1_hard(Wd):
    pairs = [("vidore/colqwen2-v1.0", "MrLight/dse-qwen2-2b-mrl-v1"),
             ("vidore/colqwen2-v1.0", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"),
             ("jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single")]
    v10c = CANON["h1_contrasts"]
    keys = ["colqwen2_minus_dse", "colqwen2_minus_gme", "jina_multi_minus_single"]
    out = {}
    for (a, b), k in zip(pairs, keys):
        vals, boots, clean_gap = [], [], []
        for sub in HARD:
            fa = np.mean([v11(a, sub, c) for c in COND48], axis=0)
            fb = np.mean([v11(b, sub, c) for c in COND48], axis=0)
            ra = fa.mean() / v11(a, sub, "clean").mean(); rb = fb.mean() / v11(b, sub, "clean").mean()
            vals.append(ra - rb)
            boots.append((fa @ Wd[sub]) / (v11(a, sub, "clean") @ Wd[sub]) - (fb @ Wd[sub]) / (v11(b, sub, "clean") @ Wd[sub]))
            clean_gap.append(v11(a, sub, "clean").mean() - v11(b, sub, "clean").mean())
        out[k] = {"hard_diff_R_pts": 100 * float(np.mean(vals)), "hard_ci95_pts": [100 * x for x in pct_ci(np.mean(boots, axis=0))],
                  "per_subset_pts": {s: 100 * float(v) for s, v in zip(HARD, vals)},
                  "hard_clean_gap_pts": 100 * float(np.mean(clean_gap)), "v10_overall_pts": v10c[k]["overall_pt"]}
    return out


def tc_corpus_vs_family():
    """Template-collapse descriptive ladders: corpus-level R (primary) vs within-family accuracy, all rows."""
    prim, _, stratum, genre = tc_meta()
    out = {}
    for m in ALL15:
        e = {}
        for cond in ["clean", "defocus_blur:2", "defocus_blur:4", "motion_blur:4", "ink_bleed:4", "rotation:4",
                     "jpeg_compression:4", "pixelate:4", "resolution_loss:4", "bad_photocopy:4"]:
            if not has11(m, TC, cond):
                continue
            e[cond] = {"acc_wf": float(v11(m, TC, cond, "wf_hit")[prim].mean()),
                       "ndcg5_corpus": float(v11(m, TC, cond)[prim].mean())}
        out[m] = e
    genres = {m: {g: float(v11(m, TC, "clean", "wf_hit")[prim & (genre == g)].mean()) for g in np.unique(genre)} for m in ALL15}
    return {"per_row": out, "clean_acc_by_genre": genres}


# ------------------------------------------------------------------ main
def main():
    t0 = time.perf_counter()
    Wd = {sub: boot_W(f"v1_1|expl|{sub}", [np.arange(len(qids11(sub)))], len(qids11(sub)), B_EXPL) for sub in HARD}
    R = {"meta": {"note_ref": "docs/paper/V1_1_PRESPEC.md, twenty-third note on PS-D.f (commit 7c0e752)",
                  "store": "results/v1_1 @ 4b73a7a (1,683 cells)", "v10_store": "results/merged_v2 (sha a39d03b2)",
                  "perquery_backbone": "docs/v1_1/campaign_a/analysis/perquery_verification.json (max |dev| 1.1e-16)",
                  "fleet": "V10", "B_confirmatory": B_CONF, "B_exploratory": B_EXPL, "B_signflip_mc": B_FLIP,
                  "provisional": "C1-C4 provisional until the author's 100+100 WS-C checks (PS-C.b)"}}
    steps = [("clean", descriptive_clean), ("type_tables", lambda: type_tables(Wd)),
             ("per_system", lambda: per_system_summary(Wd)), ("monotonicity", monotonicity),
             ("R_above_one", r_above_one), ("DH1", dh1), ("DH2", dh2), ("C1", c1), ("C2", c2)]
    for name, fn in steps:
        R[name] = fn()
        print(f"  {name} done [{time.perf_counter() - t0:.0f}s]", flush=True)
    R["holm_D"] = holm({"DH1": R["DH1"]["primary_V10"]["p_signflip_exact"], "DH2": R["DH2"]["iut"]["p"]}, 2)
    R["holm_C"] = holm({"C1": R["C1"]["iut"]["p"], "C2": R["C2"]["p_signflip_exact"]}, 2)
    R["decisions"] = {
        "DH1": bool(R["DH1"]["decision_inputs"]["delta_negative"] and R["DH1"]["decision_inputs"]["ci_excludes_0"]
                    and R["holm_D"]["DH1"] < 0.05),
        "DH2": bool(R["DH2"]["iut"]["both_negative_ci_excluding_0"] and R["holm_D"]["DH2"] < 0.05),
        "C1": bool(R["C1"]["iut"]["all_positive_ci_excluding_0"] and R["holm_C"]["C1"] < 0.05),
        "C2": bool(R["C2"]["statistic_mean_diff_pts"] > 0 and R["C2"]["ci95"][0] > 0 and R["holm_C"]["C2"] < 0.05)}
    for name, fn in (("C3", c3), ("C4", c4), ("DH3_DH4", dh3_dh4), ("DH6", lambda: dh6(Wd)), ("legibility", legibility),
                     ("ocr_vs_visual", ocr_vs_visual), ("H1_hard", lambda: h1_hard(Wd)), ("TC_ladders", tc_corpus_vs_family)):
        R[name] = fn()
        print(f"  {name} done [{time.perf_counter() - t0:.0f}s]", flush=True)
    R["not_tested"] = {"DH5": "Campaign A embedded only D2's level-0 query text; no score exists for rephrased levels",
                       "DH7": "D3 (MMDocIR financial) was not part of Campaign A",
                       "DH3_D3_half": "D3 not run",
                       "label_stratified_infovqa_finslides": "wait for the author's review and the kappa gate (PS-0.1d, PS-D.b)"}
    (HERE / "analysis_results.json").write_text(json.dumps(r6(R), indent=1), encoding="utf-8")
    print(f"written analysis_results.json [{time.perf_counter() - t0:.0f}s]")


if __name__ == "__main__":
    main()
