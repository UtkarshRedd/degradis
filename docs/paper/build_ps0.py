"""Canonical section "ps0_exploratory" (builder v4.1, canonical v2.1.0, 2026-10-17).

The four zero-GPU exploratory analyses of docs/paper/V1_1_PRESPEC.md PS-0 on the frozen ViDoRe V1 store
(results/merged_v2), whose addenda say "these numbers enter the paper only through canonical v2":

  PS-0.1 / PS-0.1a  tatdqa answer-location strata (TAT-QA answer_from: table / text / table-text)
  PS-0.2 / PS-0.2a  document-level protocol (four syntheticDocQA subsets; document score = max over pages)
  PS-0.3 / PS-0.3a  hybrid fusion of each visual row with an OCR row (RRF k=60, equal-weight min-max)
  PS-0.4 / PS-0.4a  type size: within-subset slope of per-query blur loss on log2 median word-box height

Each block copies values from the committed result file of its analysis (the analyses themselves verified
every stored cell they use, max deviation 0.0); the SHA-256 of every source file is recorded. Called from
build_canonical.py; every earlier section of canonical_numbers.json stays byte-identical (freeze guard).
"""
import json
import os

import public_inputs as PI

FILES = {
    "tatdqa_strata": "docs/v1_1/ws0_tatdqa_strata/strata_results.json",
    "document_level": "docs/v1_1/ws0_doclevel/doclevel_results.json",
    "fusion": "docs/v1_1/ws0_fusion/fusion_results.json",
    "type_size": "docs/v1_1/ws0_glyph/glyph_results.json",
}


def _pt(x):
    """{'point', 'ci95'} -> (point, ci95)"""
    return x["point"], x["ci95"]


def _tatdqa(T):
    out = {
        "prespec": "PS-0.1 (prediction a) and addendum PS-0.1a",
        "labels": T["meta"]["strata_source"],
        "n_queries": T["meta"]["n_queries"],
        "n_pages": T["meta"]["n_docs"],
        "strata_counts": {k: T["meta"]["strata_counts"][k] for k in ("table", "text", "table-text")},
        "fleet": "visual-10 fleet mean of within-stratum R",
        "bootstrap_resamples": T["bootstrap"]["n_resamples"],
        "bootstrap_design": T["bootstrap"]["design"],
        "contrasts_table_minus_text": {},
        "verification": {"n_cells": T["verification"]["n_cells"],
                         "max_abs_dev_vs_store": T["verification"]["max_abs_dev_mean_vs_store"]},
    }
    for cond, e in T["bootstrap"]["contrasts"].items():
        out["contrasts_table_minus_text"][cond] = {
            "primary": e["primary"],
            "R_table": e["fleet_mean_R_table"],
            "R_text": e["fleet_mean_R_text"],
            "R_table_text": e["fleet_mean_R_tabletext"],
            "dR": e["dR_table_minus_text"],
            "dR_ci95": e["dR_table_minus_text_ci95"],
            "dR_page_cluster_ci95": e["dR_table_minus_text_page_cluster_ci95"],
            "p_label_permutation": e["label_permutation_p_two_sided"],
        }
    return out


def _doclevel(D):
    subsets = D["meta"]["synthetic_subsets_used"]
    msf = D["macro_synthetic_fleet"]
    conds = {}
    for cond, e in msf.items():
        if cond == "clean":
            continue
        pm = e.get("per_model_gap_max", {})
        conds[cond] = {
            "R_page": e["R_page_ndcg5"], "R_page_ci95": e["R_page_ci"],
            "R_doc_max": e["R_doc_ndcg5_max"], "R_doc_max_ci95": e["R_doc_max_ci"],
            "R_doc_top2": e["R_doc_ndcg5_top2"],
            "gap_max": e["gap_max"], "gap_max_ci95": e["gap_max_ci"],
            "gap_top2": e["gap_top2"],
            "gap_sibling_part": e["gap_sibling_part"], "gap_pool_part": e["gap_pool_part"],
            "n_systems_gap_positive": sum(v > 0 for v in pm.values()), "n_systems": len(pm),
        }
    mech = D["mechanism_fleet_vis10"]["defocus_blur:4"]["pooled_synthetic"]["gold_page_out_of_top5"]
    return {
        "prespec": "PS-0.2 and addendum PS-0.2a",
        "subsets": subsets,
        "document_score": "max over the document's pages (primary); sum of the top two pages (variant)",
        "document_qrels": D["meta"]["doc_qrels_rule"],
        "fleet": "visual-10, macro over the four syntheticDocQA subsets, nDCG@5-based R",
        "clean_macro": {"page_ndcg5": msf["clean"].get("page_ndcg5"), "doc_ndcg5_max": msf["clean"].get("doc_ndcg5_max")},
        "conditions": conds,
        "mechanism_defocus_s4": {
            "n_cases_gold_page_out_of_page_top5": mech["n"],
            "n_rescued": mech["n_rescued_max"],
            "frac_document_still_in_top5": mech["frac_rescued_max"],
            "frac_rescued_by_sibling_page": mech["frac_sib_carries_among_rescued"],
            "frac_rescued_without_siblings": mech["frac_rescued_nosib"],
            "best_sibling_rank_median": mech["median_best_sib_rank_among_rescued"],
            "best_sibling_rank_mean": mech["mean_best_sib_rank_among_rescued"],
        },
    }


def _fusion(F):
    out = {
        "prespec": "PS-0.3 and addendum PS-0.3a",
        "subsets": F["meta"]["panel_subsets"],
        "rules": "reciprocal-rank fusion (k = 60) and equal-weight min-max score fusion, untuned",
        "fleet": F["meta"]["fleet_mean"],
        "per_ocr_row": {},
    }
    for ocr, rules in F["panel_six_subsets"]["fleet"].items():
        out["per_ocr_row"][ocr] = {}
        for rule in ("rrf", "minmax"):
            blk = rules[rule]
            pc = {}
            for cond, e in blk["per_condition"].items():
                pc[cond] = {k: {"point": v["point"], "ci95": v["ci95"]} for k, v in e.items()
                            if isinstance(v, dict) and "point" in v}
            mean = {k: {"point": v["point"], "ci95": v["ci95"]}
                    for k, v in blk["mean_over_corrupted_conditions"].items() if isinstance(v, dict) and "point" in v}
            out["per_ocr_row"][ocr][rule] = {"per_condition": pc, "mean_over_corrupted_conditions": mean}
    return out


def _type_size(G):
    pq = G["covariates"]["log2_median_h_tiled"]["per_query"]
    pc = G["covariates"]["log2_median_h_tiled"]["page_cluster"]
    out = {
        "prespec": "PS-0.4 and addendum PS-0.4a",
        "covariate": "log2 of the median docTR word-box height (px) of the gold page, read on native-resolution 1024-px tiles",
        "loss": "per-query nDCG@5 clean minus corrupted; slopes in nDCG@5 units per doubling of type size (x100 = points)",
        "model": "pooled within-subset slope with subset fixed effects, visual-10 fleet",
        "bootstrap_resamples": pq["B"],
        "excluded_queries_no_covariate": {s: v["n_excluded_no_covariate"] for s, v in pq["excluded"].items()},
        "per_query_verification": G["meta"]["per_query_verification"],
        "conditions": {},
    }
    for cond in ("defocus_blur:3", "defocus_blur:4"):
        f, g = pq["fleet"][cond], pc["fleet"][cond]
        p2 = f["P2_spearman_slope_vs_R"]
        out["conditions"][cond] = {
            "fe_slope": f["fe_slope"]["point"],
            "fe_slope_ci95_per_query": f["fe_slope"]["ci95"],
            "fe_slope_ci95_page_cluster": g["fe_slope"]["ci95"],
            "per_subset_slope": {s: {"point": v["point"], "ci95": v["ci95"],
                                     "negative_ci_excludes_0": v["negative_ci_excludes_0"]}
                                 for s, v in f["per_subset_slope"].items()},
            "P1_subsets_negative_with_ci": f["P1_subsets_negative_with_ci"],
            "P1_holds": f["P1_holds"],
            "P2_spearman_slope_vs_fleet_R": p2["point"], "P2_ci95": p2["ci95"],
            "P2_n_subsets": p2["n_subsets"], "P2_threshold": p2["threshold"], "P2_holds": p2["holds"],
        }
    return out


def build_ps0(repo):
    data, prov = {}, {}
    for key, rel in FILES.items():
        path = os.path.join(repo, rel)
        data[key] = json.load(open(path, encoding="utf-8"))
        # recorded hash checked against the committed file (public_inputs.py)
        prov[key] = {"path": rel, "sha256": PI.input_sha256(rel, ("ps0_exploratory", "provenance", "files", key,
                                                                   "sha256"))}
    return {
        "provenance": {
            "canonical_version": "2.1.0",
            "readme": ("Exploratory zero-GPU analyses on the frozen ViDoRe V1 store (V1_1_PRESPEC.md PS-0; no "
                       "confirmatory family). Values copied from the committed result files below; every earlier "
                       "section of this file is byte-identical to canonical v2.0.0."),
            "store": "results/merged_v2 (frozen)",
            "files": prov,
        },
        "tatdqa_strata": _tatdqa(data["tatdqa_strata"]),
        "document_level": _doclevel(data["document_level"]),
        "fusion": _fusion(data["fusion"]),
        "type_size": _type_size(data["type_size"]),
    }
