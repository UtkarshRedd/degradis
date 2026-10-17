"""Aggregate the per-query fusion cells into R, fleet means, bootstrap CIs, tables and the report.

Inputs : cells_<subset>.npz / .json written by compute_fusion_cells.py
Outputs: fusion_results.json, fusion_report.md (the Reading section is taken from reading.md if present)

Statistics (V1_1_PRESPEC.md PS-0.3, conventions of the v1.0 plan):
  * per (system, subset, condition): mean per-query nDCG@5; R = corrupted / clean within (system, subset)
  * fleet mean: equal weight over the visual-10 rows x the six Surya subsets (balanced panel)
  * differences: R_fused - R_visual and R_fused - max(R_visual, R_ocr) (max at the fleet level per
    condition; a per-(model, subset)-cell max variant alongside); "all corrupted" = mean over the 24
    corrupted conditions of the per-condition difference
  * per-query bootstrap: B = 2,000, seed 20260925, queries resampled with replacement within subset
    (stratified), every statistic recomputed per resample, percentile 95% CIs
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np

from common_fusion import (ALL_SUBSETS, BOOT_B, BOOT_SEED, CI_FOCUS, EXTRA_SUBSETS, FUSION_VARIANTS,
                           OCR_PRIMARY, OCR_ROWS, OCR_SECONDARY, OUT, PRIMARY_VARIANTS, REDUCED_ROWS,
                           RRF_K, SURYA_SUBSETS, VIS10, VIS12, parse_slug, write_json)

SHORT = {
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": "GME-2B", "ModernVBERT/colmodernvbert": "ColModernVBERT",
    "MrLight/dse-qwen2-2b-mrl-v1": "DSE-2B", "OpenSearch-AI/Ops-Colqwen3-4B": "Ops-ColQwen3-4B",
    "vidore/colpali-v1.3": "ColPali-1.3", "vidore/colqwen2-v1.0": "ColQwen2", "vidore/colqwen2.5-v0.2": "ColQwen2.5",
    "Qwen/Qwen3-VL-Embedding-2B": "Qwen3-VL-Emb-2B", "jinaai/jina-embeddings-v4#multi": "Jina-v4 multi",
    "jinaai/jina-embeddings-v4#single": "Jina-v4 single", "nvidia/llama-nemotron-colembed-vl-3b-v2": "Nemotron-3B (reduced)",
    "TomoroAI/tomoro-colqwen3-embed-8b": "Tomoro-8B (reduced)",
    "ocr/bm25-surya": "Surya->BM25", "ocr/bge-m3-surya": "Surya->BGE-M3",
}
VNAME = {"rrf": "RRF (k=60)", "minmax": "min-max", "rrf_trecties": "RRF, trec tie-broken ranks"}


def load_subset(s):
    z = np.load(OUT / f"cells_{s}.npz", allow_pickle=False)
    arrays = {k: z[k] for k in z.files if k not in ("qids", "conds")}
    meta = json.loads((OUT / f"cells_{s}.json").read_text(encoding="utf-8"))
    return z["qids"].tolist(), z["conds"].tolist(), arrays, meta


def ci(xb: np.ndarray) -> list[float]:
    lo, hi = np.percentile(xb, [2.5, 97.5], axis=-1)
    return [float(lo), float(hi)]


def pe(point: float, xb: np.ndarray) -> dict:
    return {"point": float(point), "ci95": ci(xb)}


def f3(x) -> str:
    return f"{x:.3f}"


def fd(d: dict) -> str:
    return f"{d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def cond_name(slug: str) -> tuple[str, str]:
    _, t, s = parse_slug(slug)
    return ("clean", "") if t is None else (t, f"s{s}")


def main() -> int:
    t0 = time.perf_counter()
    data = {s: load_subset(s) for s in ALL_SUBSETS}
    conds = data[SURYA_SUBSETS[0]][1]
    for s in SURYA_SUBSETS:
        if data[s][1] != conds:
            raise RuntimeError(f"{s}: condition list differs from {SURYA_SUBSETS[0]}")
    clean_i = conds.index("clean")
    corr = [i for i, c in enumerate(conds) if c != "clean"]
    focus = [conds.index(c) for c in CI_FOCUS]

    # ---------------- verification summary (unfused means vs the store; cross-check vs project function)
    ver_rows = []
    for s in ALL_SUBSETS:
        m = data[s][3]
        ver_rows.append({
            "subset": s, "n_queries": m["n_queries"], "n_docs": m["n_docs"], "single_gold_rel1": m["single_gold_rel1"],
            "n_conditions": len(m["conditions"]), "n_visual_rows": len(m["visual_models"]),
            "n_unfused_cells": m["verification"]["n_unfused_cells"],
            "n_without_store_row": m["verification"]["n_without_store_row"],
            "max_abs_dev_vs_store": m["verification"]["max_abs_dev_mean_vs_store"],
            "n_exact_zero_dev": m["verification"]["n_exact_zero_dev"],
            "crosscheck_vectors": m["crosscheck_project_metrics"]["n_vectors"],
            "crosscheck_max_abs_diff": m["crosscheck_project_metrics"]["max_abs_diff"],
            "column_order_provenance": m["column_order_provenance_counts"],
            "minmax_constant_rows": m["minmax_constant_rows"],
            "self_test": m["self_test"],
        })
    verification = {
        "rows": ver_rows,
        "total_unfused_cells": int(sum(r["n_unfused_cells"] for r in ver_rows)),
        "total_without_store_row": int(sum(r["n_without_store_row"] for r in ver_rows)),
        "max_abs_dev_vs_store": float(max(r["max_abs_dev_vs_store"] for r in ver_rows)),
        "total_exact_zero_dev": int(sum(r["n_exact_zero_dev"] for r in ver_rows)),
        "crosscheck_total_vectors": int(sum(r["crosscheck_vectors"] for r in ver_rows)),
        "crosscheck_max_abs_diff": float(max(r["crosscheck_max_abs_diff"] for r in ver_rows)),
        "pass": bool(max(r["max_abs_dev_vs_store"] for r in ver_rows) <= 1e-6
                     and max(r["crosscheck_max_abs_diff"] for r in ver_rows) <= 1e-9),
    }

    # ---------------- point estimates and bootstrap per subset
    rng = np.random.default_rng(BOOT_SEED)
    M, R, Mb, Rb = {}, {}, {}, {}
    for s in ALL_SUBSETS:  # fixed order -> reproducible stream
        qids, sconds, arrays, _ = data[s]
        ci_s = sconds.index("clean")
        n = len(qids)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOT_B).astype(np.float64) / n   # (B, n)
        M[s], R[s], Mb[s], Rb[s] = {}, {}, {}, {}
        for k, A in arrays.items():
            if np.isnan(A).any():
                continue  # a visual row without a matrix at some cell of this subset (none expected)
            mean = A.mean(axis=1)
            M[s][k] = mean
            R[s][k] = mean / mean[ci_s]
            mb = A @ W.T
            Mb[s][k] = mb
            Rb[s][k] = mb / mb[ci_s]
    print(f"bootstrap means done {time.perf_counter() - t0:.0f}s", flush=True)

    def stack(src, keyfn, models, subsets):
        return np.array([[src[s][keyfn(m)] for s in subsets] for m in models])

    def fleet_block(o: str, v: str, subsets, models=VIS10):
        """Point + bootstrap fleet statistics for (ocr row o, variant v) over `subsets`."""
        kf = lambda m: f"fused|{m}|{o}|{v}"  # noqa: E731
        kv = lambda m: f"vis|{m}"  # noqa: E731
        Rf, Rv = stack(R, kf, models, subsets), stack(R, kv, models, subsets)           # (nm, ns, nc)
        Ro = np.array([R[s][f"ocr|{o}"] for s in subsets])                             # (ns, nc)
        Af, Av = stack(M, kf, models, subsets), stack(M, kv, models, subsets)
        Ao = np.array([M[s][f"ocr|{o}"] for s in subsets])
        Rfb, Rvb = stack(Rb, kf, models, subsets), stack(Rb, kv, models, subsets)       # (nm, ns, nc, B)
        Rob = np.array([Rb[s][f"ocr|{o}"] for s in subsets])
        Afb, Avb = stack(Mb, kf, models, subsets), stack(Mb, kv, models, subsets)
        Aob = np.array([Mb[s][f"ocr|{o}"] for s in subsets])
        out = {
            "R_fused": Rf.mean(axis=(0, 1)), "R_visual": Rv.mean(axis=(0, 1)), "R_ocr": Ro.mean(axis=0),
            "R_fused_b": Rfb.mean(axis=(0, 1)), "R_visual_b": Rvb.mean(axis=(0, 1)), "R_ocr_b": Rob.mean(axis=0),
            "A_fused": Af.mean(axis=(0, 1)), "A_visual": Av.mean(axis=(0, 1)), "A_ocr": Ao.mean(axis=0),
            "A_fused_b": Afb.mean(axis=(0, 1)), "A_visual_b": Avb.mean(axis=(0, 1)), "A_ocr_b": Aob.mean(axis=0),
            "R_fused_per_model": Rf.mean(axis=1), "R_visual_per_model": Rv.mean(axis=1),          # (nm, nc)
            "A_fused_per_model": Af.mean(axis=1), "A_visual_per_model": Av.mean(axis=1),
            "R_fused_per_subset": Rf.mean(axis=0), "R_visual_per_subset": Rv.mean(axis=0), "R_ocr_per_subset": Ro,
            "A_fused_per_subset": Af.mean(axis=0), "A_visual_per_subset": Av.mean(axis=0), "A_ocr_per_subset": Ao,
            "R_fused_cells": Rf, "R_visual_cells": Rv,
        }
        out["d_vis"] = out["R_fused"] - out["R_visual"]
        out["d_vis_b"] = out["R_fused_b"] - out["R_visual_b"]
        out["d_best"] = out["R_fused"] - np.maximum(out["R_visual"], out["R_ocr"])
        out["d_best_b"] = out["R_fused_b"] - np.maximum(out["R_visual_b"], out["R_ocr_b"])
        out["d_ocr"] = out["R_fused"] - out["R_ocr"]
        out["d_ocr_b"] = out["R_fused_b"] - out["R_ocr_b"]
        out["d_best_cell"] = (Rf - np.maximum(Rv, Ro[None])).mean(axis=(0, 1))
        out["d_best_cell_b"] = (Rfb - np.maximum(Rvb, Rob[None])).mean(axis=(0, 1))
        out["dA_vis"] = out["A_fused"] - out["A_visual"]
        out["dA_vis_b"] = out["A_fused_b"] - out["A_visual_b"]
        out["dA_ocr"] = out["A_fused"] - out["A_ocr"]
        out["dA_ocr_b"] = out["A_fused_b"] - out["A_ocr_b"]
        out["dA_best"] = out["A_fused"] - np.maximum(out["A_visual"], out["A_ocr"])
        out["dA_best_b"] = out["A_fused_b"] - np.maximum(out["A_visual_b"], out["A_ocr_b"])
        return out

    def summarize(fb: dict, sconds: list[str], corr_idx: list[int]) -> dict:
        per_cond = {}
        for i, c in enumerate(sconds):
            per_cond[c] = {
                "R_fused": pe(fb["R_fused"][i], fb["R_fused_b"][i]),
                "R_visual": pe(fb["R_visual"][i], fb["R_visual_b"][i]),
                "R_ocr": pe(fb["R_ocr"][i], fb["R_ocr_b"][i]),
                "dR_fused_minus_visual": pe(fb["d_vis"][i], fb["d_vis_b"][i]),
                "dR_fused_minus_best": pe(fb["d_best"][i], fb["d_best_b"][i]),
                "dR_fused_minus_best_percell": pe(fb["d_best_cell"][i], fb["d_best_cell_b"][i]),
                "dR_fused_minus_ocr": pe(fb["d_ocr"][i], fb["d_ocr_b"][i]),
                "ndcg5_fused": pe(fb["A_fused"][i], fb["A_fused_b"][i]),
                "ndcg5_visual": pe(fb["A_visual"][i], fb["A_visual_b"][i]),
                "ndcg5_ocr": pe(fb["A_ocr"][i], fb["A_ocr_b"][i]),
                "dndcg5_fused_minus_visual": pe(fb["dA_vis"][i], fb["dA_vis_b"][i]),
                "dndcg5_fused_minus_ocr": pe(fb["dA_ocr"][i], fb["dA_ocr_b"][i]),
                "dndcg5_fused_minus_best": pe(fb["dA_best"][i], fb["dA_best_b"][i]),
            }
        allc = {}
        if corr_idx:
            for key, kb, name in [("R_fused", "R_fused_b", "R_fused"), ("R_visual", "R_visual_b", "R_visual"),
                                  ("R_ocr", "R_ocr_b", "R_ocr"),
                                  ("d_vis", "d_vis_b", "dR_fused_minus_visual"), ("d_best", "d_best_b", "dR_fused_minus_best"),
                                  ("d_best_cell", "d_best_cell_b", "dR_fused_minus_best_percell"),
                                  ("d_ocr", "d_ocr_b", "dR_fused_minus_ocr"),
                                  ("A_fused", "A_fused_b", "ndcg5_fused"), ("A_visual", "A_visual_b", "ndcg5_visual"),
                                  ("A_ocr", "A_ocr_b", "ndcg5_ocr"),
                                  ("dA_vis", "dA_vis_b", "dndcg5_fused_minus_visual"), ("dA_ocr", "dA_ocr_b", "dndcg5_fused_minus_ocr"),
                                  ("dA_best", "dA_best_b", "dndcg5_fused_minus_best")]:
                allc[name] = pe(fb[key][corr_idx].mean(), fb[kb][corr_idx].mean(axis=0))
        return {"per_condition": per_cond, "mean_over_corrupted_conditions": allc}

    # ---------------- six-subset panel
    panel = {"fleet": {}, "per_model_macro_over_subsets": {}, "per_subset_fleet": {}, "per_model_subset_R": {}}
    blocks = {}
    for o in OCR_ROWS:
        panel["fleet"][o], panel["per_model_macro_over_subsets"][o] = {}, {}
        panel["per_subset_fleet"][o], panel["per_model_subset_R"][o] = {}, {}
        for v in FUSION_VARIANTS:
            fb = fleet_block(o, v, SURYA_SUBSETS)
            blocks[(o, v)] = fb
            panel["fleet"][o][v] = summarize(fb, conds, corr)
            # per model (VIS12: the two reduced rows individually), macro over the six subsets
            fb12 = fleet_block(o, v, SURYA_SUBSETS, models=VIS12)
            pm = {}
            for mi, m in enumerate(VIS12):
                pm[m] = {"in_visual10": m in VIS10, "R_fused": dict(zip(conds, fb12["R_fused_per_model"][mi].tolist())),
                         "R_visual": dict(zip(conds, fb12["R_visual_per_model"][mi].tolist())),
                         "ndcg5_fused": dict(zip(conds, fb12["A_fused_per_model"][mi].tolist())),
                         "ndcg5_visual": dict(zip(conds, fb12["A_visual_per_model"][mi].tolist())),
                         "R_fused_mean_corrupted": float(fb12["R_fused_per_model"][mi][corr].mean()),
                         "R_visual_mean_corrupted": float(fb12["R_visual_per_model"][mi][corr].mean())}
            panel["per_model_macro_over_subsets"][o][v] = pm
            ps = {}
            for si, s in enumerate(SURYA_SUBSETS):
                ps[s] = {"R_fused": dict(zip(conds, fb["R_fused_per_subset"][si].tolist())),
                         "R_visual": dict(zip(conds, fb["R_visual_per_subset"][si].tolist())),
                         "R_ocr": dict(zip(conds, fb["R_ocr_per_subset"][si].tolist())),
                         "ndcg5_fused": dict(zip(conds, fb["A_fused_per_subset"][si].tolist())),
                         "ndcg5_visual": dict(zip(conds, fb["A_visual_per_subset"][si].tolist())),
                         "ndcg5_ocr": dict(zip(conds, fb["A_ocr_per_subset"][si].tolist()))}
            panel["per_subset_fleet"][o][v] = ps
            panel["per_model_subset_R"][o][v] = {
                m: {s: {"R_fused": dict(zip(conds, fb12["R_fused_cells"][mi][si].tolist())),
                        "R_visual": dict(zip(conds, fb12["R_visual_cells"][mi][si].tolist()))}
                    for si, s in enumerate(SURYA_SUBSETS)} for mi, m in enumerate(VIS12)}
    print(f"panel done {time.perf_counter() - t0:.0f}s", flush=True)

    # ---------------- tabfquad (two cells): point estimates + CIs, reported apart
    extra = {}
    for s in EXTRA_SUBSETS:
        sconds = data[s][1]
        extra[s] = {"conditions": sconds, "fleet": {}}
        for o in OCR_ROWS:
            extra[s]["fleet"][o] = {}
            for v in FUSION_VARIANTS:
                fb = fleet_block(o, v, [s])
                extra[s]["fleet"][o][v] = summarize(fb, sconds, [i for i, c in enumerate(sconds) if c != "clean"])

    # ---------------- prediction check (PS-0.3): under blur, is fusion >= the better component?
    prediction = {}
    for o in OCR_ROWS:
        prediction[o] = {}
        for v in PRIMARY_VARIANTS:
            pc = panel["fleet"][o][v]["per_condition"]
            prediction[o][v] = {
                c: {"better_component": ("visual" if pc[c]["R_visual"]["point"] >= pc[c]["R_ocr"]["point"] else "ocr"),
                    "dR_fused_minus_best": pc[c]["dR_fused_minus_best"],
                    "at_least_as_robust_point": pc[c]["dR_fused_minus_best"]["point"] >= 0.0,
                    "ci_excludes_zero": (pc[c]["dR_fused_minus_best"]["ci95"][0] > 0.0) or (pc[c]["dR_fused_minus_best"]["ci95"][1] < 0.0),
                    "clean_gap_closed_share": (pc["clean"]["dndcg5_fused_minus_ocr"]["point"]
                                               / (pc["clean"]["ndcg5_visual"]["point"] - pc["clean"]["ndcg5_ocr"]["point"]))
                    }
                for c in ["defocus_blur_s2", "defocus_blur_s4", "motion_blur_s2", "motion_blur_s4"]
            }

    results = {
        "meta": {
            "prespec": "docs/paper/V1_1_PRESPEC.md PS-0.3 Hybrid fusion (exploratory; no confirmatory claim)",
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "store": "results/merged_v2 (frozen)", "metric": "nDCG@5, trec_eval semantics", "R": "corrupted/clean within (system, subset)",
            "panel_subsets": SURYA_SUBSETS, "extra_subsets": {s: data[s][1] for s in EXTRA_SUBSETS},
            "conditions": conds, "visual10": VIS10, "reduced_rows_reported_not_pooled": REDUCED_ROWS,
            "ocr_rows": {"primary": OCR_PRIMARY, "secondary": OCR_SECONDARY},
            "fusion": {
                "rrf": f"1/({RRF_K}+r_visual) + 1/({RRF_K}+r_ocr); r = competition (min) rank over all candidate pages, 1-based",
                "rrf_trecties": "sensitivity: ranks tie-broken by the trec rule (score desc, docid desc)",
                "minmax": "per query (s-min)/(max-min) over all candidate pages for each system, equal-weight mean; constant rows -> 0",
                "evaluation": "fused float64 scores ranked with the trec rule (docrobust.eval.metrics semantics)",
            },
            "fleet_mean": "equal weight over visual-10 rows x six subsets (balanced); OCR row: mean over the six subsets",
            "differences": {"dR_fused_minus_visual": "fleet R_fused - fleet R_visual",
                            "dR_fused_minus_best": "fleet R_fused - max(fleet R_visual, R_ocr), max per condition",
                            "dR_fused_minus_best_percell": "mean over (model, subset) of R_fused - max(R_visual, R_ocr(subset))",
                            "mean_over_corrupted_conditions": "mean over the 24 corrupted conditions of the per-condition statistic"},
            "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "unit": "query", "stratified_within_subset": True,
                          "interval": "percentile 2.5/97.5", "resample_order": ALL_SUBSETS},
            "focus_cells": CI_FOCUS,
        },
        "verification": verification,
        "panel_six_subsets": panel,
        "extra_cells": extra,
        "prediction_check": prediction,
        "seconds": time.perf_counter() - t0,
    }
    write_json(OUT / "fusion_results.json", results)
    write_report(results, blocks, conds, corr, focus)
    print(f"done {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


# ====================================================================== report
def write_report(res: dict, blocks: dict, conds: list[str], corr: list[int], focus: list[int]) -> None:
    L: list[str] = []
    ver = res["verification"]
    L.append("# Degradis v1.1 WS-0 — PS-0.3 hybrid fusion (visual + Surya OCR rows), zero-GPU analysis")
    L.append("")
    L.append(f"Generated {res['meta']['generated_utc'][:19]}Z from the frozen store `results/merged_v2` "
             "(nothing in the repository was modified; no Hub access). Exploratory analysis under the "
             "pre-specification PS-0.3; no confirmatory claim. Numbers enter the paper only through canonical v2.")
    L.append("")
    L.append("## Method")
    L.append("")
    L.append("- **Cells.** Every (subset, condition) where a visual row and `ocr/bm25-surya` both have a stored matrix: "
             "the six Surya subsets (arxivqa, docvqa, syntheticdocqa_{artificial_intelligence, government_reports, "
             "healthcare_industry}, tatdqa) on the reduced grid (clean + 12 types × s{2,4} = 25 conditions), plus the two "
             "tabfquad cells (clean, jpeg_compression s2), reported apart. Visual rows: the visual-10 fleet plus the two "
             "reduced-grid rows (Nemotron-3B, Tomoro-8B), which are reported individually and never pooled into fleet means.")
    L.append("- **Per-query pipeline** (the sibling analyses' verified one): corpus orderings by the sorted-docid rule of "
             "`scripts/merge_results.py` through the project loader; fp16 matrices cast to float64; ranking with the "
             "trec_eval rule of `docrobust.eval.metrics` (score descending, ties by docid descending); nDCG@5 with linear "
             "gain and 1/log2(rank+1). Every subset is single-gold rel=1, so the exact rank formula of "
             "`examples/quickstart.py` step 4 applies; the generic graded path is implemented and self-tested too.")
    L.append(f"- **Fusion** of the visual matrix A and the OCR matrix B at the same cell (both components see the same "
             f"corrupted pages): (1) **RRF**, score = 1/({RRF_K}+r_A) + 1/({RRF_K}+r_B) over the full candidate list, with "
             "competition (min) ranks so that a block of tied scores (BM25 gives exactly 0 to 1–60% of the pages per query; fp16 "
             "ties) shares one rank and the tie order cannot inject docid order into the fused list; a sensitivity variant "
             "uses the trec tie-broken ranks instead. (2) **min–max score fusion**, per query (s−min)/(max−min) over all candidate "
             "pages for each system, then the equal-weight mean (BM25 scores live on an unbounded scale, cosine/MaxSim scores on "
             "others; min–max puts them on [0,1] per query; a constant row would map to 0 — none occurred). Fused float64 "
             "scores are ranked with the same trec rule.")
    L.append("- **Statistics.** Per (system, subset, condition) mean nDCG@5; R = corrupted/clean within (system, subset); fleet "
             "mean with equal weight over the visual-10 rows × six subsets (balanced), the OCR row averaged over the six subsets. "
             "Differences R_fused − R_visual and R_fused − max(R_visual, R_ocr) (max of the fleet means per condition; a stricter "
             "per-(model, subset)-cell max is in the JSON); \"all corrupted\" = mean over the 24 corrupted conditions. Per-query "
             f"bootstrap, B = {res['meta']['bootstrap']['B']}, seed {res['meta']['bootstrap']['seed']}, queries resampled with "
             "replacement within subset (stratified), every statistic recomputed per resample, percentile 95% CIs. "
             "No multiplicity correction (exploratory grid; the four pre-named contrasts are defocus s4, motion s4, ink_bleed s4, all-corrupted).")
    L.append("")
    L.append("## Verification")
    L.append("")
    L.append("| subset | queries × pages | conditions | visual rows | unfused cells checked | max \\|recomputed mean − stored nDCG@5\\| | exact-zero cells | project-function cross-check (vectors, max diff) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in ver["rows"]:
        L.append(f"| {r['subset']} | {r['n_queries']} × {r['n_docs']} | {r['n_conditions']} | {r['n_visual_rows']} | "
                 f"{r['n_unfused_cells']} | {r['max_abs_dev_vs_store']:.1e} | {r['n_exact_zero_dev']}/{r['n_unfused_cells']} | "
                 f"{r['crosscheck_vectors']}, {r['crosscheck_max_abs_diff']:.1e} |")
    L.append("")
    L.append(f"Totals: {ver['total_unfused_cells']} unfused (visual-alone and OCR-alone) cells, every one with a store row "
             f"({ver['total_without_store_row']} without); max deviation of the recomputed mean from the stored `metrics.ndcg@5` = "
             f"**{ver['max_abs_dev_vs_store']:.1e}** ({ver['total_exact_zero_dev']} exactly zero). On {ver['crosscheck_total_vectors']} "
             f"sample per-query vectors (visual, OCR and all fused variants at clean, defocus s4 and motion s2 for ColPali and DSE) the "
             f"vectorized evaluator agrees with `docrobust.eval.metrics.ndcg_at_k` to {ver['crosscheck_max_abs_diff']:.1e}. "
             f"Rank conventions were self-tested against brute force and `scipy.stats.rankdata(method='min')`. "
             f"Verification {'PASSED' if ver['pass'] else 'FAILED'}.")
    L.append("")

    def block_tables(o: str, full: bool):
        name = SHORT[o]
        pcs = {v: res["panel_six_subsets"]["fleet"][o][v] for v in FUSION_VARIANTS}
        L.append(f"### Fused with {name} ({'primary' if o == OCR_PRIMARY else 'secondary'})")
        L.append("")
        L.append(f"**Table R — relative robustness R (fleet mean, visual-10 × six subsets) by type × severity.** "
                 f"Δ columns: R_fused − R_visual with per-query bootstrap 95% CI.")
        L.append("")
        L.append("| type | sev | R_visual | R_ocr | R_RRF | R_minmax | ΔR RRF − visual | ΔR minmax − visual |")
        L.append("|---|---|---|---|---|---|---|---|")
        for i in corr:
            c = conds[i]
            t, sv = cond_name(c)
            p = pcs["rrf"]["per_condition"][c]
            q = pcs["minmax"]["per_condition"][c]
            L.append(f"| {t} | {sv} | {f3(p['R_visual']['point'])} | {f3(p['R_ocr']['point'])} | {f3(p['R_fused']['point'])} | "
                     f"{f3(q['R_fused']['point'])} | {fd(p['dR_fused_minus_visual'])} | {fd(q['dR_fused_minus_visual'])} |")
        a, b = pcs["rrf"]["mean_over_corrupted_conditions"], pcs["minmax"]["mean_over_corrupted_conditions"]
        L.append(f"| **mean, 24 corrupted** | | {f3(a['R_visual']['point'])} | {f3(a['R_ocr']['point'])} | {f3(a['R_fused']['point'])} | "
                 f"{f3(b['R_fused']['point'])} | {fd(a['dR_fused_minus_visual'])} | {fd(b['dR_fused_minus_visual'])} |")
        L.append("")
        L.append("**Table B — R_fused − max(R_visual, R_ocr) (better component at the fleet level per condition) and the "
                 "stricter per-(model, subset)-cell version; 95% CIs.**")
        L.append("")
        L.append("| type | sev | better component | RRF − best | minmax − best | RRF − best (per cell) | minmax − best (per cell) |")
        L.append("|---|---|---|---|---|---|---|")
        for i in corr:
            c = conds[i]
            t, sv = cond_name(c)
            p, q = pcs["rrf"]["per_condition"][c], pcs["minmax"]["per_condition"][c]
            better = "visual" if p["R_visual"]["point"] >= p["R_ocr"]["point"] else "OCR"
            L.append(f"| {t} | {sv} | {better} | {fd(p['dR_fused_minus_best'])} | {fd(q['dR_fused_minus_best'])} | "
                     f"{fd(p['dR_fused_minus_best_percell'])} | {fd(q['dR_fused_minus_best_percell'])} |")
        L.append(f"| **mean, 24 corrupted** | | | {fd(a['dR_fused_minus_best'])} | {fd(b['dR_fused_minus_best'])} | "
                 f"{fd(a['dR_fused_minus_best_percell'])} | {fd(b['dR_fused_minus_best_percell'])} |")
        L.append("")
        L.append("**Table A — absolute nDCG@5 (fleet mean): do the fused systems keep the visual fleet's quality?** "
                 "Δ columns: fused − visual (95% CI).")
        L.append("")
        L.append("| condition | visual | OCR | RRF | minmax | Δ RRF − visual | Δ minmax − visual |")
        L.append("|---|---|---|---|---|---|---|")
        rows_a = [conds.index("clean")] + (corr if full else focus)
        for i in rows_a:
            c = conds[i]
            p, q = pcs["rrf"]["per_condition"][c], pcs["minmax"]["per_condition"][c]
            L.append(f"| {c} | {f3(p['ndcg5_visual']['point'])} | {f3(p['ndcg5_ocr']['point'])} | {f3(p['ndcg5_fused']['point'])} | "
                     f"{f3(q['ndcg5_fused']['point'])} | {fd(p['dndcg5_fused_minus_visual'])} | {fd(q['dndcg5_fused_minus_visual'])} |")
        L.append(f"| **mean, 24 corrupted** | {f3(a['ndcg5_visual']['point'])} | {f3(a['ndcg5_ocr']['point'])} | {f3(a['ndcg5_fused']['point'])} | "
                 f"{f3(b['ndcg5_fused']['point'])} | {fd(a['dndcg5_fused_minus_visual'])} | {fd(b['dndcg5_fused_minus_visual'])} |")
        L.append("")
        gap = pcs["rrf"]["per_condition"]["clean"]
        gap_pts = gap["ndcg5_visual"]["point"] - gap["ndcg5_ocr"]["point"]
        L.append(f"Clean absolute gap visual − OCR = {gap_pts:.3f} nDCG@5. Fused − OCR at clean: RRF {fd(gap['dndcg5_fused_minus_ocr'])}, "
                 f"min–max {fd(pcs['minmax']['per_condition']['clean']['dndcg5_fused_minus_ocr'])} "
                 f"(shares of the gap: {gap['dndcg5_fused_minus_ocr']['point'] / gap_pts:.2f} and "
                 f"{pcs['minmax']['per_condition']['clean']['dndcg5_fused_minus_ocr']['point'] / gap_pts:.2f}).")
        L.append("")
        L.append("**Table C — the four pre-named contrasts (fleet-mean differences, 95% CIs).**")
        L.append("")
        L.append("| contrast | RRF: ΔR vs visual | RRF: ΔR vs best | minmax: ΔR vs visual | minmax: ΔR vs best | RRF: ΔnDCG vs visual | minmax: ΔnDCG vs visual |")
        L.append("|---|---|---|---|---|---|---|")
        for c in CI_FOCUS + ["mean over 24 corrupted"]:
            if c in conds:
                p, q = pcs["rrf"]["per_condition"][c], pcs["minmax"]["per_condition"][c]
            else:
                p, q = a, b
            L.append(f"| {c} | {fd(p['dR_fused_minus_visual'])} | {fd(p['dR_fused_minus_best'])} | {fd(q['dR_fused_minus_visual'])} | "
                     f"{fd(q['dR_fused_minus_best'])} | {fd(p['dndcg5_fused_minus_visual'])} | {fd(q['dndcg5_fused_minus_visual'])} |")
        L.append("")
        if full:
            L.append("**Table M — per visual row (macro over the six subsets): R_visual / R_RRF / R_minmax at the three s4 cells and the mean over the 24 corrupted conditions.**")
            L.append("")
            L.append("| row | defocus s4 | motion s4 | ink_bleed s4 | mean 24 corrupted | clean nDCG@5 visual / RRF / minmax |")
            L.append("|---|---|---|---|---|---|")
            pm_r = res["panel_six_subsets"]["per_model_macro_over_subsets"][o]["rrf"]
            pm_m = res["panel_six_subsets"]["per_model_macro_over_subsets"][o]["minmax"]
            for m in VIS12:
                r, mm = pm_r[m], pm_m[m]
                cells = []
                for c in CI_FOCUS:
                    cells.append(f"{f3(r['R_visual'][c])} / {f3(r['R_fused'][c])} / {f3(mm['R_fused'][c])}")
                cells.append(f"{f3(r['R_visual_mean_corrupted'])} / {f3(r['R_fused_mean_corrupted'])} / {f3(mm['R_fused_mean_corrupted'])}")
                cells.append(f"{f3(r['ndcg5_visual']['clean'])} / {f3(r['ndcg5_fused']['clean'])} / {f3(mm['ndcg5_fused']['clean'])}")
                L.append(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
            L.append("")
            L.append("**Table S — per subset (fleet mean over visual-10 within subset): R at defocus s4 and motion s4, visual / OCR / RRF / minmax.**")
            L.append("")
            L.append("| subset | clean nDCG@5 visual / OCR / RRF / minmax | defocus s4 R visual / OCR / RRF / minmax | motion s4 R visual / OCR / RRF / minmax | ink_bleed s4 R visual / OCR / RRF / minmax |")
            L.append("|---|---|---|---|---|")
            ps_r = res["panel_six_subsets"]["per_subset_fleet"][o]["rrf"]
            ps_m = res["panel_six_subsets"]["per_subset_fleet"][o]["minmax"]
            for s in SURYA_SUBSETS:
                r, mm = ps_r[s], ps_m[s]
                cells = [f"{f3(r['ndcg5_visual']['clean'])} / {f3(r['ndcg5_ocr']['clean'])} / {f3(r['ndcg5_fused']['clean'])} / {f3(mm['ndcg5_fused']['clean'])}"]
                for c in CI_FOCUS:
                    cells.append(f"{f3(r['R_visual'][c])} / {f3(r['R_ocr'][c])} / {f3(r['R_fused'][c])} / {f3(mm['R_fused'][c])}")
                L.append(f"| {s} | " + " | ".join(cells) + " |")
            L.append("")

    L.append("## Results — six-subset panel, fleet means over the visual-10 rows")
    L.append("")
    block_tables(OCR_PRIMARY, full=True)
    block_tables(OCR_SECONDARY, full=False)

    L.append("### Sensitivity — RRF with trec tie-broken ranks instead of competition ranks")
    L.append("")
    L.append("| OCR row | contrast | ΔR vs visual, competition ranks (primary) | ΔR vs visual, trec-rule ranks | ΔnDCG vs visual, primary | ΔnDCG vs visual, trec-rule |")
    L.append("|---|---|---|---|---|---|")
    for o in OCR_ROWS:
        for c in CI_FOCUS + ["mean over 24 corrupted"]:
            if c in conds:
                p = res["panel_six_subsets"]["fleet"][o]["rrf"]["per_condition"][c]
                q = res["panel_six_subsets"]["fleet"][o]["rrf_trecties"]["per_condition"][c]
            else:
                p = res["panel_six_subsets"]["fleet"][o]["rrf"]["mean_over_corrupted_conditions"]
                q = res["panel_six_subsets"]["fleet"][o]["rrf_trecties"]["mean_over_corrupted_conditions"]
            L.append(f"| {SHORT[o]} | {c} | {fd(p['dR_fused_minus_visual'])} | {fd(q['dR_fused_minus_visual'])} | "
                     f"{fd(p['dndcg5_fused_minus_visual'])} | {fd(q['dndcg5_fused_minus_visual'])} |")
    L.append("")

    L.append("### The two tabfquad cells (clean + jpeg_compression s2; not in the fleet means)")
    L.append("")
    L.append("| OCR row | variant | clean nDCG@5 visual / OCR / fused | R jpeg s2 visual / OCR / fused | ΔR fused − visual (CI) | ΔnDCG clean fused − visual (CI) |")
    L.append("|---|---|---|---|---|---|")
    for s, ex in res["extra_cells"].items():
        for o in OCR_ROWS:
            for v in PRIMARY_VARIANTS:
                pc = ex["fleet"][o][v]["per_condition"]
                cl, j = pc["clean"], pc["jpeg_compression_s2"]
                L.append(f"| {SHORT[o]} | {VNAME[v]} | {f3(cl['ndcg5_visual']['point'])} / {f3(cl['ndcg5_ocr']['point'])} / {f3(cl['ndcg5_fused']['point'])} | "
                         f"{f3(j['R_visual']['point'])} / {f3(j['R_ocr']['point'])} / {f3(j['R_fused']['point'])} | {fd(j['dR_fused_minus_visual'])} | {fd(cl['dndcg5_fused_minus_visual'])} |")
    L.append("")

    L.append("## Outcome against the PS-0.3 prediction")
    L.append("")
    L.append("Prediction: fusion is at least as robust as the better component under blur (where the transcript fails first) "
             "and closes part of the absolute-quality gap. Point estimates and CIs (fleet level, Surya→BM25 primary):")
    L.append("")
    L.append("| variant | cell | better component | R_fused − R_best (CI) | holds at the point | CI excludes 0 |")
    L.append("|---|---|---|---|---|---|")
    for o in [OCR_PRIMARY, OCR_SECONDARY]:
        for v in PRIMARY_VARIANTS:
            for c, d in res["prediction_check"][o][v].items():
                L.append(f"| {SHORT[o]} · {VNAME[v]} | {c} | {d['better_component']} | {fd(d['dR_fused_minus_best'])} | "
                         f"{'yes' if d['at_least_as_robust_point'] else 'no'} | {'yes' if d['ci_excludes_zero'] else 'no'} |")
    L.append("")

    L.append("## Reading")
    L.append("")
    reading = OUT / "reading.md"
    L.append(reading.read_text(encoding="utf-8").strip() if reading.is_file() else "_(reading.md not yet written)_")
    L.append("")
    L.append("## Caveats")
    L.append("")
    L.append("- The Surya panel is the reduced grid (clean + s2/s4) on six subsets (plus two tabfquad cells); the fleet means here are "
             "not the paper's ten-subset, 49-condition visual-10 means, and the tabfquad cells are excluded from them to keep the panel balanced.")
    L.append("- Fusing a lexical (or dense text) system with a visual retriever is a standard hybrid-retrieval baseline, not a contribution; "
             "it is reported as a descriptive robustness reading of the frozen matrices.")
    L.append("- BM25 scores are unbounded and query-dependent while the visual scores are cosine or MaxSim sums; that is why score fusion uses "
             "per-query min–max normalization, and why RRF (rank-only) is the primary comparison. Fusion weights were not tuned (equal weights, k = 60); "
             "a tuned hybrid could look different in either direction.")
    L.append("- RRF is computed over the full candidate list with competition ranks; BM25 gives exactly zero to a large share of pages "
             "(up to ~60% per query on arxivqa clean), so the choice of tie convention matters — the trec-rule variant is shown as a sensitivity check.")
    L.append("- Both components are corrupted at the same cell; the fused system's clean reference is the fusion of the two clean matrices, so R_fused "
             "is a within-system ratio like every other R in the store. Fusion is composed from persisted scores; the BM25 corpus statistics are "
             "those of the stored run (no recompute), exactly as the matrices were scored.")
    L.append("- Exploratory: per-query bootstrap CIs, no multiplicity correction, two OCR rows × two fusion variants × 25 cells; the four pre-named "
             "contrasts are the ones to read, the rest is context.")
    L.append("")
    L.append("## Files")
    L.append("")
    L.append("`fusion_results.json` (all numbers, per model, per subset, per (model, subset) R, CIs), `cells_<subset>.npz/json` (per-query nDCG@5 for "
             "every system and cell + verification), `common_fusion.py`, `compute_fusion_cells.py`, `aggregate_fusion.py`, `peek_matrices.py`.")
    (OUT / "fusion_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
