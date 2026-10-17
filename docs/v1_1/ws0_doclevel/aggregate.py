"""Steps 3-5: aggregate the per-cell outputs (cells_<subset>.npz/json) into
doclevel_results.json and tables.md (markdown tables for the report).

Definitions
- R_page  = mean_q nDCG@5(page, corrupted) / mean_q nDCG@5(page, clean)   (the store's R)
- R_doc   = the same ratio for document-level nDCG@5 (doc score = max over its pages;
            variants: top2 = sum of the two best pages; nosib = control in which the gold
            document is represented by its gold page only, competitors max-pooled)
- gap     = R_doc - R_page ("buffering gap"); decomposition
            gap = (R_doc_max - R_doc_nosib) [sibling carry] + (R_doc_nosib - R_page) [pool collapse]
- fleet   = mean over the visual-10 systems; macro = equal-weight mean over subsets
- CI      = per-query paired bootstrap (queries resampled with replacement within each subset,
            the same resample applied to clean/corrupted and page/document), N_BOOT resamples,
            percentile 2.5/97.5, seeded; macro CI from the per-resample subset means.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from common import DAMAGING, OUT, PLAN_MULTIPAGE, SEVERITIES, SYNTHETIC, VIS10, parse_slug, write_json

SEED = 20260925
N_BOOT = 2000
METRICS = ["page_ndcg5", "page_recall1", "page_rr",
           "doc_ndcg5_max", "doc_recall1_max", "doc_rr_max",
           "doc_ndcg5_top2", "doc_recall1_top2", "doc_rr_top2",
           "doc_ndcg5_nosib", "doc_recall1_nosib", "doc_rr_nosib"]
ALL_TYPES = ["bad_photocopy", "brightness", "contrast", "defocus_blur", "ink_bleed", "jpeg_compression",
             "motion_blur", "perspective", "pixelate", "resolution_loss", "rotation", "shadow_lighting"]


def load_cells(subset):
    p = OUT / f"cells_{subset}.npz"
    if not p.is_file():
        return None, None
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads((OUT / f"cells_{subset}.json").read_text(encoding="utf-8"))
    return arrays, meta


def pct(v, lo=2.5, hi=97.5):
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def fmt_ci(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def main() -> int:
    t0 = time.perf_counter()
    doc_struct = json.loads((OUT / "doc_structure.json").read_text(encoding="utf-8"))
    results = {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "store": "results/merged_v2 (frozen v1.0)", "seed": SEED, "n_bootstrap": N_BOOT,
            "vis10": VIS10, "damaging_types": DAMAGING,
            "document_key_rule": "image_filename with a trailing /page_N.jpg stripped (shiftproject, syntheticdocqa_*); "
                                 "image_filename itself otherwise (tatdqa PDF path, docvqa doc id, single files)",
            "doc_score_rules": {"max": "max over the document's pages", "top2": "sum of the two best pages (single page: its score)",
                                "nosib": "control: gold document = its gold page only; competitors max-pooled"},
            "doc_qrels_rule": "a document is relevant iff any of its pages is relevant (rel = max page rel)",
            "ranking_rule": "trec_eval: score descending, ties by id descending (page: image_id; document: doc key)",
            "R_rule": "ratio of subset means, corrupted / clean (docrobust.eval.robustness.relative_robustness)",
        },
        "doc_structure": doc_struct,
        "verification": {},
        "single_page_identity_check": {},
        "per_cell": {},
        "fleet_vis10": {},
        "bootstrap": {},
        "mechanism": {},
        "clean_ceiling": {},
    }
    macro_gap_b: dict[str, list[np.ndarray]] = {}      # label -> per-subset (B,) fleet gap vectors (synthetic)
    macro_gap_top2_b: dict[str, list[np.ndarray]] = {}
    macro_gap_nosib_b: dict[str, list[np.ndarray]] = {}
    macro_rpage_b: dict[str, list[np.ndarray]] = {}
    macro_rdoc_b: dict[str, list[np.ndarray]] = {}
    per_model_gap_b: dict[str, dict[str, list[np.ndarray]]] = {}  # label -> model -> per-subset (B,)

    for s_i, subset in enumerate(PLAN_MULTIPAGE):
        arrays, meta = load_cells(subset)
        if arrays is None:
            print(f"WARNING: no cells for {subset}; skipped")
            continue
        models, slugs = meta["models"], meta["condition_slugs"]
        labels = [parse_slug(s)[0] for s in slugs]
        present = np.array(meta["present"], dtype=bool)
        ci = slugs.index("clean")
        Q = meta["n_queries"]
        multipage = doc_struct[subset]["n_documents_multipage"] > 0

        # ---- verification summary (step 2)
        results["verification"][subset] = {
            "n_cells": meta["n_cells"], "n_cells_verified_against_store": meta["n_cells_verified_against_store"],
            "max_dev_ndcg5": meta["max_dev_ndcg5_vs_store"], "max_dev_recall1": meta["max_dev_recall1_vs_store"],
            "max_dev_mrr": meta["max_dev_mrr_vs_store"], "n_cells_over_1e-6": meta["n_cells_over_1e-6"],
            "rows_without_matrix": meta["rows_without_matrix"], "matrices_without_row": meta["matrices_without_row"],
            "reindexed_cells": meta.get("reindexed_cells", []),
            "doclevel_crosscheck_vs_docrobust_eval": meta["doclevel_crosscheck_vs_docrobust_eval"],
            "n_models": len(models), "n_conditions": len(slugs),
        }

        # ---- per-cell means and R (all systems, all conditions)
        means = {k: arrays[k].mean(axis=2) for k in METRICS}  # (M, C); NaN where absent
        R = {k: means[k] / means[k][:, [ci]] for k in METRICS}
        per_cell = {}
        for mi, m in enumerate(models):
            per_cell[m] = {}
            for c, label in enumerate(labels):
                if not present[mi, c]:
                    continue
                d = {k: float(means[k][mi, c]) for k in METRICS}
                d.update({f"R_{k}": float(R[k][mi, c]) for k in METRICS})
                d["gap_max"] = d["R_doc_ndcg5_max"] - d["R_page_ndcg5"]
                d["gap_top2"] = d["R_doc_ndcg5_top2"] - d["R_page_ndcg5"]
                d["gap_nosib"] = d["R_doc_ndcg5_nosib"] - d["R_page_ndcg5"]
                d["gap_recall1_max"] = d["R_doc_recall1_max"] - d["R_page_recall1"]
                d["gap_rr_max"] = d["R_doc_rr_max"] - d["R_page_rr"]
                per_cell[m][label] = d
        results["per_cell"][subset] = per_cell

        if not multipage:
            # single-page subset: document level must coincide with page level up to tie-breaking by key
            diffs = {}
            for v in ("max", "top2", "nosib"):
                dd = np.abs(arrays[f"doc_ndcg5_{v}"] - arrays["page_ndcg5"])
                diffs[v] = {"max_abs_per_query_diff": float(np.nanmax(dd)),
                            "n_query_cells_differing": int(np.nansum(dd > 0)),
                            "max_abs_mean_diff": float(np.nanmax(np.abs(means[f"doc_ndcg5_{v}"] - means["page_ndcg5"])))}
            results["single_page_identity_check"][subset] = diffs
            continue

        # ---- fleet (visual-10) point estimates
        vis_idx = [models.index(m) for m in VIS10]
        for m in VIS10:
            if m not in models:
                raise RuntimeError(f"{subset}: visual-10 system {m} missing")
        if not present[vis_idx].all():
            raise RuntimeError(f"{subset}: some visual-10 cell missing")
        fleet = {}
        for c, label in enumerate(labels):
            f = {}
            for k in METRICS:
                f[f"R_{k}"] = float(np.mean(R[k][vis_idx, c]))
                f[k] = float(np.mean(means[k][vis_idx, c]))
            f["gap_max"] = f["R_doc_ndcg5_max"] - f["R_page_ndcg5"]
            f["gap_top2"] = f["R_doc_ndcg5_top2"] - f["R_page_ndcg5"]
            f["gap_nosib"] = f["R_doc_ndcg5_nosib"] - f["R_page_ndcg5"]
            f["gap_sibling_part"] = f["R_doc_ndcg5_max"] - f["R_doc_ndcg5_nosib"]
            f["gap_pool_part"] = f["R_doc_ndcg5_nosib"] - f["R_page_ndcg5"]
            f["gap_recall1_max"] = f["R_doc_recall1_max"] - f["R_page_recall1"]
            f["gap_rr_max"] = f["R_doc_rr_max"] - f["R_page_rr"]
            f["per_model_gap_max"] = {m: float(R["doc_ndcg5_max"][models.index(m), c] - R["page_ndcg5"][models.index(m), c]) for m in VIS10}
            f["n_models_gap_positive"] = int(sum(1 for v in f["per_model_gap_max"].values() if v > 0))
            fleet[label] = f
        results["fleet_vis10"][subset] = fleet
        results["clean_ceiling"][subset] = {
            "fleet_clean_page_ndcg5": fleet["clean"]["page_ndcg5"], "fleet_clean_doc_ndcg5_max": fleet["clean"]["doc_ndcg5_max"],
            "fleet_clean_page_recall1": fleet["clean"]["page_recall1"], "fleet_clean_doc_recall1_max": fleet["clean"]["doc_recall1_max"],
            "n_documents": meta["n_documents"], "n_pages": meta["n_pages"],
            "doc_ndcg5_floor_if_all_docs_in_top5": (1.0 / np.log2(6.0)) if meta["n_documents"] <= 5 else 0.0,
        }

        # ---- per-query paired bootstrap (fleet gap; the same resample for every level/condition/model)
        rng = np.random.default_rng([SEED, s_i])
        idx = rng.integers(0, Q, size=(N_BOOT, Q))
        Pc = arrays["page_ndcg5"][vis_idx, ci, :][:, idx].mean(axis=2)          # (10, B)
        Dc = {v: arrays[f"doc_ndcg5_{v}"][vis_idx, ci, :][:, idx].mean(axis=2) for v in ("max", "top2", "nosib")}
        boot = {}
        for c, label in enumerate(labels):
            if c == ci:
                continue
            Px = arrays["page_ndcg5"][vis_idx, c, :][:, idx].mean(axis=2)
            Rp = Px / Pc
            entry = {}
            gaps = {}
            for v in ("max", "top2", "nosib"):
                Dx = arrays[f"doc_ndcg5_{v}"][vis_idx, c, :][:, idx].mean(axis=2)
                Rd = Dx / Dc[v]
                g = Rd - Rp                               # (10, B)
                gaps[v] = g
                fg = g.mean(axis=0)                       # fleet gap per resample
                lo, hi = pct(fg)
                entry[f"gap_{v}"] = {"point": fleet[label][f"gap_{v}"], "ci_low": lo, "ci_high": hi,
                                     "boot_mean": float(fg.mean())}
                if v == "max":
                    rp_lo, rp_hi = pct(Rp.mean(axis=0))
                    rd_lo, rd_hi = pct(Rd.mean(axis=0))
                    entry["R_page_ci"] = [rp_lo, rp_hi]
                    entry["R_doc_max_ci"] = [rd_lo, rd_hi]
                    entry["frac_resamples_gap_positive"] = float(np.mean(fg > 0))
                    macro_rpage_b.setdefault(label, []).append(Rp.mean(axis=0))
                    macro_rdoc_b.setdefault(label, []).append(Rd.mean(axis=0))
                    macro_gap_b.setdefault(label, []).append(fg) if subset in SYNTHETIC else None
                    if subset in SYNTHETIC:
                        pm = per_model_gap_b.setdefault(label, {})
                        for j, m in enumerate(VIS10):
                            pm.setdefault(m, []).append(g[j])
                elif v == "top2" and subset in SYNTHETIC:
                    macro_gap_top2_b.setdefault(label, []).append(fg)
                elif v == "nosib" and subset in SYNTHETIC:
                    macro_gap_nosib_b.setdefault(label, []).append(fg)
            # per-model CIs for the damaging types (all severities)
            _, corr, _ = parse_slug(slugs[c])
            if corr in DAMAGING:
                entry["per_model_gap_max_ci"] = {m: list(pct(gaps["max"][j])) for j, m in enumerate(VIS10)}
            boot[label] = entry
        results["bootstrap"][subset] = boot

        # ---- mechanism (all systems, all corrupted conditions)
        mech = {}
        for mi, m in enumerate(models):
            mech[m] = {}
            if not present[mi, ci]:
                continue
            gpr_clean = arrays["gold_page_rank"][mi, ci]
            for c, label in enumerate(labels):
                if not present[mi, c]:
                    continue
                gpr = arrays["gold_page_rank"][mi, c]
                gdr = arrays["gold_doc_rank_max"][mi, c]
                gdr_ns = arrays["gold_doc_rank_nosib"][mi, c]
                gdr_t2 = arrays["gold_doc_rank_top2"][mi, c]
                sib = arrays["sib_carries"][mi, c]
                bsr = arrays["best_sib_rank"][mi, c]
                e = {
                    "frac_gold_page_in_top5": float(np.mean(gpr <= 5)),
                    "frac_gold_doc_in_top5_max": float(np.mean(gdr <= 5)),
                    "frac_gold_doc_in_top5_nosib": float(np.mean(gdr_ns <= 5)),
                    "frac_gold_doc_in_top5_top2": float(np.mean(gdr_t2 <= 5)),
                    "frac_sib_carries_all_queries": float(np.mean(sib)),
                    "mean_best_sib_rank_all_queries": float(np.nanmean(bsr)),
                    "median_best_sib_rank_all_queries": float(np.nanmedian(bsr)),
                    "mean_gold_page_rank": float(np.mean(gpr)), "median_gold_page_rank": float(np.median(gpr)),
                }
                for name, sel in (("gold_page_out_of_top5", gpr > 5),
                                  ("dropped_from_top5_vs_clean", (gpr_clean <= 5) & (gpr > 5))):
                    n = int(sel.sum())
                    resc = sel & (gdr <= 5)
                    nr = int(resc.sum())
                    sub = {
                        "n": n, "n_rescued_max": nr, "frac_rescued_max": (nr / n) if n else None,
                        "n_rescued_nosib": int((sel & (gdr_ns <= 5)).sum()),
                        "frac_rescued_nosib": (float((sel & (gdr_ns <= 5)).sum()) / n) if n else None,
                        "n_rescued_top2": int((sel & (gdr_t2 <= 5)).sum()),
                        "frac_sib_carries_among_rescued": float(np.mean(sib[resc])) if nr else None,
                        "n_sib_carries_among_rescued": int(np.sum(sib[resc])) if nr else 0,
                        "mean_best_sib_rank_among_rescued": float(np.nanmean(bsr[resc])) if nr else None,
                        "median_best_sib_rank_among_rescued": float(np.nanmedian(bsr[resc])) if nr else None,
                        "mean_gold_page_rank_among_rescued": float(np.mean(gpr[resc])) if nr else None,
                        "mean_best_sib_rank_among_not_rescued": float(np.nanmean(bsr[sel & ~resc])) if (n - nr) else None,
                        "frac_best_sib_in_top5_among_rescued": float(np.mean(bsr[resc] <= 5)) if nr else None,
                        "frac_best_sib_outranks_gold_among_rescued": float(np.mean(bsr[resc] < gpr[resc])) if nr else None,
                    }
                    e[name] = sub
                mech[m][label] = e
        results["mechanism"][subset] = mech

    # ---- macro (equal-weight over the 4 synthetic subsets): fleet point estimates + CIs
    macro = {}
    syn_present = [s for s in SYNTHETIC if s in results["fleet_vis10"]]
    labels_all = sorted({l for s in syn_present for l in results["fleet_vis10"][s]}, key=lambda l: ("" if l == "clean" else l))
    for label in labels_all:
        entry = {}
        for key in ("R_page_ndcg5", "R_doc_ndcg5_max", "R_doc_ndcg5_top2", "R_doc_ndcg5_nosib", "gap_max", "gap_top2", "gap_nosib",
                    "gap_sibling_part", "gap_pool_part", "R_page_recall1", "R_doc_recall1_max", "gap_recall1_max",
                    "R_page_rr", "R_doc_rr_max", "gap_rr_max", "page_ndcg5", "doc_ndcg5_max"):
            vals = [results["fleet_vis10"][s][label][key] for s in syn_present]
            entry[key] = float(np.mean(vals))
        entry["per_subset_gap_max"] = {s: results["fleet_vis10"][s][label]["gap_max"] for s in syn_present}
        if label in macro_gap_b:
            fg = np.mean(macro_gap_b[label], axis=0)
            entry["gap_max_ci"] = list(pct(fg))
            entry["frac_resamples_gap_max_positive"] = float(np.mean(fg > 0))
            entry["gap_top2_ci"] = list(pct(np.mean(macro_gap_top2_b[label], axis=0)))
            entry["gap_nosib_ci"] = list(pct(np.mean(macro_gap_nosib_b[label], axis=0)))
            entry["R_page_ci"] = list(pct(np.mean([v for s, v in zip([s for s in PLAN_MULTIPAGE if s in results["fleet_vis10"]], macro_rpage_b[label]) if s in SYNTHETIC], axis=0)))
            entry["R_doc_max_ci"] = list(pct(np.mean([v for s, v in zip([s for s in PLAN_MULTIPAGE if s in results["fleet_vis10"]], macro_rdoc_b[label]) if s in SYNTHETIC], axis=0)))
            entry["per_model_gap_max"] = {m: float(np.mean([results["fleet_vis10"][s][label]["per_model_gap_max"][m] for s in syn_present])) for m in VIS10}
            entry["per_model_gap_max_ci"] = {m: list(pct(np.mean(per_model_gap_b[label][m], axis=0))) for m in VIS10}
            entry["n_models_gap_positive"] = int(sum(1 for v in entry["per_model_gap_max"].values() if v > 0))
        macro[label] = entry
    results["macro_synthetic_fleet"] = macro
    results["meta"]["synthetic_subsets_used"] = syn_present

    # ---- per-system macro over the synthetic subsets where the system has the cell (all systems)
    per_system = {}
    all_models = sorted({m for s in syn_present for m in results["per_cell"][s]})
    for m in all_models:
        per_system[m] = {}
        for label in labels_all:
            cells = [results["per_cell"][s][m][label] for s in syn_present if label in results["per_cell"][s].get(m, {})]
            if not cells:
                continue
            per_system[m][label] = {
                "n_subsets": len(cells),
                "subsets": [s for s in syn_present if label in results["per_cell"][s].get(m, {})],
                "R_page": float(np.mean([c["R_page_ndcg5"] for c in cells])),
                "R_doc_max": float(np.mean([c["R_doc_ndcg5_max"] for c in cells])),
                "R_doc_top2": float(np.mean([c["R_doc_ndcg5_top2"] for c in cells])),
                "R_doc_nosib": float(np.mean([c["R_doc_ndcg5_nosib"] for c in cells])),
                "gap_max": float(np.mean([c["gap_max"] for c in cells])),
                "gap_top2": float(np.mean([c["gap_top2"] for c in cells])),
                "gap_nosib": float(np.mean([c["gap_nosib"] for c in cells])),
                "clean_page_ndcg5": float(np.mean([c["page_ndcg5"] for c in cells])) if label == "clean" else None,
                "clean_doc_ndcg5_max": float(np.mean([c["doc_ndcg5_max"] for c in cells])) if label == "clean" else None,
            }
    results["per_system_macro_synthetic"] = per_system

    # ---- fleet mechanism summary (visual-10 pooled counts) per subset and pooled over the synthetic subsets
    mech_fleet = {}
    for label in labels_all:
        if label == "clean":
            continue
        per_sub = {}
        pooled = {"gold_page_out_of_top5": dict(n=0, n_rescued_max=0, n_rescued_nosib=0, n_rescued_top2=0, n_sib=0, sib_ranks=[], sib_ranks_not=[], n_bsr_top5=0, n_sib_outranks=0),
                  "dropped_from_top5_vs_clean": dict(n=0, n_rescued_max=0, n_rescued_nosib=0, n_rescued_top2=0, n_sib=0, sib_ranks=[], sib_ranks_not=[], n_bsr_top5=0, n_sib_outranks=0)}
        for s in syn_present:
            arrays, meta = load_cells(s)
            models, slugs = meta["models"], meta["condition_slugs"]
            lab = [parse_slug(x)[0] for x in slugs]
            if label not in lab:
                continue
            c, ci = lab.index(label), slugs.index("clean")
            sub_acc = {k: dict(n=0, n_rescued_max=0, n_rescued_nosib=0, n_rescued_top2=0, n_sib=0, sib_ranks=[], sib_ranks_not=[], n_bsr_top5=0, n_sib_outranks=0) for k in pooled}
            for m in VIS10:
                mi = models.index(m)
                gpr, gpr_c = arrays["gold_page_rank"][mi, c], arrays["gold_page_rank"][mi, ci]
                gdr, gdr_ns, gdr_t2 = arrays["gold_doc_rank_max"][mi, c], arrays["gold_doc_rank_nosib"][mi, c], arrays["gold_doc_rank_top2"][mi, c]
                sib, bsr = arrays["sib_carries"][mi, c], arrays["best_sib_rank"][mi, c]
                for name, sel in (("gold_page_out_of_top5", gpr > 5), ("dropped_from_top5_vs_clean", (gpr_c <= 5) & (gpr > 5))):
                    resc = sel & (gdr <= 5)
                    for acc in (sub_acc[name], pooled[name]):
                        acc["n"] += int(sel.sum()); acc["n_rescued_max"] += int(resc.sum())
                        acc["n_rescued_nosib"] += int((sel & (gdr_ns <= 5)).sum()); acc["n_rescued_top2"] += int((sel & (gdr_t2 <= 5)).sum())
                        acc["n_sib"] += int(sib[resc].sum()); acc["sib_ranks"].extend(bsr[resc][~np.isnan(bsr[resc])].tolist())
                        acc["sib_ranks_not"].extend(bsr[sel & ~resc][~np.isnan(bsr[sel & ~resc])].tolist())
                        acc["n_bsr_top5"] += int(np.sum(bsr[resc] <= 5)); acc["n_sib_outranks"] += int(np.sum(bsr[resc] < gpr[resc]))
            per_sub[s] = {k: _finish(v) for k, v in sub_acc.items()}
        mech_fleet[label] = {"per_subset": per_sub, "pooled_synthetic": {k: _finish(v) for k, v in pooled.items()}}
    results["mechanism_fleet_vis10"] = mech_fleet

    write_json(OUT / "doclevel_results.json", results)
    write_tables(results)
    print(f"aggregate: wrote doclevel_results.json + tables.md in {time.perf_counter() - t0:.1f}s")
    return 0


def _finish(acc):
    n, nr = acc["n"], acc["n_rescued_max"]
    return {
        "n": n, "n_rescued_max": nr, "frac_rescued_max": nr / n if n else None,
        "frac_rescued_nosib": acc["n_rescued_nosib"] / n if n else None,
        "frac_rescued_top2": acc["n_rescued_top2"] / n if n else None,
        "frac_sib_carries_among_rescued": acc["n_sib"] / nr if nr else None,
        "frac_best_sib_outranks_gold_among_rescued": acc["n_sib_outranks"] / nr if nr else None,
        "frac_best_sib_in_top5_among_rescued": acc["n_bsr_top5"] / nr if nr else None,
        "mean_best_sib_rank_among_rescued": float(np.mean(acc["sib_ranks"])) if acc["sib_ranks"] else None,
        "median_best_sib_rank_among_rescued": float(np.median(acc["sib_ranks"])) if acc["sib_ranks"] else None,
        "mean_best_sib_rank_among_not_rescued": float(np.mean(acc["sib_ranks_not"])) if acc["sib_ranks_not"] else None,
    }


def write_tables(res) -> None:
    L = []
    ds = res["doc_structure"]
    L.append("### T1. Document structure per subset (corpus_manifest.csv)\n")
    L.append("| subset | pages | documents | multi-page docs | % pages in multi-page docs | pages/doc median (max) | queries | queries with gold in a multi-page doc | queries with >1 gold page | (query, doc) pairs with >1 gold page |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, r in ds.items():
        L.append(f"| {s} | {r['n_pages']} | {r['n_documents']} | {r['n_documents_multipage']} | {100*r['frac_pages_in_multipage_docs']:.1f} | "
                 f"{r['pages_per_doc']['median']:.0f} ({r['pages_per_doc']['max']}) | {r['n_queries_with_gold']} | {r['n_queries_gold_in_multipage_doc']} | "
                 f"{r['n_queries_multi_gold_pages']} | {r['n_query_doc_pairs_with_gt1_gold_page']} |")
    L.append("")
    L.append("### T2. Verification of the stored page-level metrics (results.jsonl) from the fp16 matrices\n")
    L.append("| subset | cells (matrices) | verified vs store | max dev nDCG@5 | max dev recall@1 | max dev MRR | cells > 1e-6 (nDCG@5) | reindexed sidecars | doc-level cross-check cells / max dev |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, v in res["verification"].items():
        cc = v["doclevel_crosscheck_vs_docrobust_eval"]
        L.append(f"| {s} | {v['n_cells']} | {v['n_cells_verified_against_store']} | {v['max_dev_ndcg5']:.1e} | {v['max_dev_recall1']:.1e} | "
                 f"{v['max_dev_mrr']:.1e} | {v['n_cells_over_1e-6']} | {len(v['reindexed_cells'])} | {cc['n_cells']} / {max(cc['max_dev_ndcg5'], cc['max_dev_recall1'], cc['max_dev_rr']):.1e} |")
    L.append("")
    if res["single_page_identity_check"]:
        L.append("### T2b. Single-page subsets: document level == page level (identity check)\n")
        L.append("| subset | variant | max |doc - page| per query-cell | query-cells differing | max |mean diff| |")
        L.append("|---|---|---:|---:|---:|")
        for s, d in res["single_page_identity_check"].items():
            for v, e in d.items():
                L.append(f"| {s} | {v} | {e['max_abs_per_query_diff']:.1e} | {e['n_query_cells_differing']} | {e['max_abs_mean_diff']:.1e} |")
        L.append("")
    cc = res["clean_ceiling"]
    L.append("### T3. Clean ceilings, visual-10 fleet mean (page vs document level)\n")
    L.append("| subset | pages -> documents | clean page nDCG@5 | clean doc nDCG@5 (max) | clean page recall@1 | clean doc recall@1 (max) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for s, v in cc.items():
        L.append(f"| {s} | {v['n_pages']} -> {v['n_documents']} | {v['fleet_clean_page_ndcg5']:.3f} | {v['fleet_clean_doc_ndcg5_max']:.3f} | "
                 f"{v['fleet_clean_page_recall1']:.3f} | {v['fleet_clean_doc_recall1_max']:.3f} |")
    L.append("")
    mac = res["macro_synthetic_fleet"]
    L.append("### T4. Damaging types: visual-10 fleet mean, macro over the 4 synthetic subsets (nDCG@5-based R)\n")
    L.append("| type | s | R_page | R_doc (max) | gap = R_doc - R_page | 95% CI (per-query bootstrap) | frac resamples gap>0 | models gap>0 | R_doc (top2) | gap top2 | R_doc (nosib control) | sibling part | pool part |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for t in DAMAGING:
        for sev in SEVERITIES:
            lab = f"{t}:{sev}"
            if lab not in mac:
                continue
            e = mac[lab]
            ci = fmt_ci(*e["gap_max_ci"]) if "gap_max_ci" in e else ""
            L.append(f"| {t} | {sev} | {e['R_page_ndcg5']:.3f} | {e['R_doc_ndcg5_max']:.3f} | {e['gap_max']:+.3f} | {ci} | "
                     f"{e.get('frac_resamples_gap_max_positive', float('nan')):.3f} | {e.get('n_models_gap_positive', '')}/10 | {e['R_doc_ndcg5_top2']:.3f} | {e['gap_top2']:+.3f} | "
                     f"{e['R_doc_ndcg5_nosib']:.3f} | {e['gap_sibling_part']:+.3f} | {e['gap_pool_part']:+.3f} |")
    L.append("")
    L.append("### T5. All 12 types at s2 and s4: visual-10 fleet mean, macro over the 4 synthetic subsets\n")
    L.append("| type | R_page s2 | R_doc s2 | gap s2 [CI] | R_page s4 | R_doc s4 | gap s4 [CI] |")
    L.append("|---|---:|---:|---|---:|---:|---|")
    for t in ALL_TYPES:
        cells = []
        for sev in (2, 4):
            e = mac.get(f"{t}:{sev}")
            if e is None:
                cells.append("| | | ")
                continue
            cells.append(f"{e['R_page_ndcg5']:.3f} | {e['R_doc_ndcg5_max']:.3f} | {e['gap_max']:+.3f} {fmt_ci(*e['gap_max_ci'])}")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("### T6. Per-subset visual-10 fleet gap (R_doc(max) - R_page, nDCG@5) with per-query bootstrap CIs, damaging types s2-s4\n")
    subs = [s for s in res["fleet_vis10"]]
    L.append("| type | s | " + " | ".join(s.replace("syntheticdocqa_", "synth_") for s in subs) + " |")
    L.append("|---|---:|" + "---|" * len(subs))
    for t in DAMAGING:
        for sev in (2, 3, 4):
            lab = f"{t}:{sev}"
            row = []
            for s in subs:
                f = res["fleet_vis10"][s].get(lab)
                b = res["bootstrap"][s].get(lab)
                if f is None:
                    row.append("")
                    continue
                if s == "shiftproject":
                    row.append(f"{f['gap_max']:+.3f} {fmt_ci(b['gap_max']['ci_low'], b['gap_max']['ci_high'])} (5-doc pool; recall@1 gap {f['gap_recall1_max']:+.3f})")
                else:
                    row.append(f"{f['gap_max']:+.3f} {fmt_ci(b['gap_max']['ci_low'], b['gap_max']['ci_high'])}")
            L.append(f"| {t} | {sev} | " + " | ".join(row) + " |")
    L.append("")
    L.append("### T7. Per-system R_page vs R_doc(max) at s4, macro over the synthetic subsets where the system has the cell\n")
    ps = res["per_system_macro_synthetic"]
    L.append("| system | n subsets | " + " | ".join(f"{t} s4: R_page / R_doc / gap" for t in DAMAGING) + " |")
    L.append("|---|---:|" + "---|" * len(DAMAGING))
    for m in sorted(ps, key=lambda x: (x not in VIS10, x)):
        row = []
        ns = None
        for t in DAMAGING:
            e = ps[m].get(f"{t}:4")
            if e is None:
                row.append("-")
                continue
            ns = e["n_subsets"]
            row.append(f"{e['R_page']:.3f} / {e['R_doc_max']:.3f} / {e['gap_max']:+.3f}")
        tag = " (visual-10)" if m in VIS10 else ""
        L.append(f"| {m}{tag} | {ns if ns is not None else '-'} | " + " | ".join(row) + " |")
    L.append("")
    L.append("### T8. Mechanism at defocus_blur:4 (and the other damaging types at s4), visual-10 pooled over the 4 synthetic subsets\n")
    L.append("| condition | selection | n (query x model) | rescued at doc level (max) | rescued under nosib control | rescued (top2) | doc max from a sibling, among rescued | best sibling outranks gold, among rescued | best sibling in page top-5, among rescued | mean / median best-sibling page rank (rescued) | mean best-sibling rank (not rescued) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    mf = res["mechanism_fleet_vis10"]
    for t in DAMAGING:
        for sev in (2, 3, 4):
            lab = f"{t}:{sev}"
            if lab not in mf:
                continue
            for name in ("gold_page_out_of_top5", "dropped_from_top5_vs_clean"):
                e = mf[lab]["pooled_synthetic"][name]
                if not e["n"]:
                    continue
                L.append(f"| {lab} | {name} | {e['n']} | {100*e['frac_rescued_max']:.1f}% | {100*e['frac_rescued_nosib']:.1f}% | {100*e['frac_rescued_top2']:.1f}% | "
                         f"{100*(e['frac_sib_carries_among_rescued'] or 0):.1f}% | {100*(e['frac_best_sib_outranks_gold_among_rescued'] or 0):.1f}% | "
                         f"{100*(e['frac_best_sib_in_top5_among_rescued'] or 0):.1f}% | "
                         f"{(e['mean_best_sib_rank_among_rescued'] or float('nan')):.1f} / {(e['median_best_sib_rank_among_rescued'] or float('nan')):.0f} | "
                         f"{(e['mean_best_sib_rank_among_not_rescued'] or float('nan')):.1f} |")
    L.append("")
    L.append("### T8b. Mechanism at defocus_blur:4 per synthetic subset (visual-10 pooled), selection = gold page out of page top-5\n")
    L.append("| subset | n | rescued (max) | rescued (nosib) | sibling carries among rescued | mean best-sibling rank (rescued) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    if "defocus_blur:4" in mf:
        for s, d in mf["defocus_blur:4"]["per_subset"].items():
            e = d["gold_page_out_of_top5"]
            L.append(f"| {s} | {e['n']} | {100*e['frac_rescued_max']:.1f}% | {100*e['frac_rescued_nosib']:.1f}% | {100*(e['frac_sib_carries_among_rescued'] or 0):.1f}% | {(e['mean_best_sib_rank_among_rescued'] or float('nan')):.1f} |")
    L.append("")
    L.append("### T8c. Mechanism at defocus_blur:4 per system (macro-free: pooled over the synthetic subsets the system covers), selection = gold page out of page top-5\n")
    L.append("| system | n | rescued (max) | rescued (nosib) | sibling carries among rescued | mean best-sibling rank (rescued) | frac sib-carries, all queries (clean -> s4) |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    mech = res["mechanism"]
    systems = sorted({m for s in SYNTHETIC if s in mech for m in mech[s]}, key=lambda x: (x not in VIS10, x))
    for m in systems:
        n = nr = nns = nsib = 0
        ranks = []
        sc_clean, sc_s4 = [], []
        for s in SYNTHETIC:
            e = mech.get(s, {}).get(m, {}).get("defocus_blur:4")
            if e is None:
                continue
            o = e["gold_page_out_of_top5"]
            n += o["n"]; nr += o["n_rescued_max"]; nns += o["n_rescued_nosib"]; nsib += o["n_sib_carries_among_rescued"]
            if o["mean_best_sib_rank_among_rescued"] is not None:
                ranks.append((o["mean_best_sib_rank_among_rescued"], o["n_rescued_max"]))
            sc_s4.append(e["frac_sib_carries_all_queries"])
            sc_clean.append(mech[s][m]["clean"]["frac_sib_carries_all_queries"])
        if n == 0:
            continue
        mr = sum(r * w for r, w in ranks) / max(1, sum(w for _, w in ranks)) if ranks else float("nan")
        L.append(f"| {m} | {n} | {100*nr/n:.1f}% | {100*nns/n:.1f}% | {100*nsib/max(1,nr):.1f}% | {mr:.1f} | {np.mean(sc_clean):.2f} -> {np.mean(sc_s4):.2f} |")
    L.append("")
    if "shiftproject" in res["fleet_vis10"]:
        L.append("### T9. shiftproject (5 documents, 1,000 pages): visual-10 fleet R at page vs document level, damaging types\n")
        L.append("| type | s | R_page nDCG@5 | R_doc nDCG@5 (max; floor 0.387 at the doc level) | R_page recall@1 | R_doc recall@1 (max) | R_page MRR | R_doc MRR (max) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        f = res["fleet_vis10"]["shiftproject"]
        for t in DAMAGING:
            for sev in (2, 3, 4):
                e = f.get(f"{t}:{sev}")
                if e is None:
                    continue
                L.append(f"| {t} | {sev} | {e['R_page_ndcg5']:.3f} | {e['R_doc_ndcg5_max']:.3f} | {e['R_page_recall1']:.3f} | {e['R_doc_recall1_max']:.3f} | {e['R_page_rr']:.3f} | {e['R_doc_rr_max']:.3f} |")
        L.append("")
    (OUT / "tables.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
