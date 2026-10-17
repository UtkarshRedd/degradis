"""Stratum x condition x system aggregation of per-query nDCG@5 for tatdqa,
fleet (visual-10) means, severity ladders and per-query bootstrap CIs for the
stratum contrast dR = R_table - R_text.

Inputs (same directory): per_query_ndcg5.npz, cells.json, verification.json,
query_strata.json, join_report.json.  Output: strata_results.json, tables.md.

Definitions
  stratum mean      m(sys, cond, S) = mean_{q in S} nDCG5(sys, cond, q)
  within-stratum R  R(sys, cond, S) = m(sys, cond, S) / m(sys, clean, S)
  fleet-mean R      mean over the visual-10 systems of R(sys, cond, S)
                    (the paper's league convention: mean of per-system R);
                    the ratio of fleet-mean nDCGs is reported alongside
  dR                fleet-mean R(table) - fleet-mean R(text)
Bootstrap: queries resampled with replacement WITHIN each stratum (sizes kept),
the same resample reused for clean and corrupted cells and for every system
(paired); percentile 95% CI; B = 2000; seed = 20260925.  A label-permutation
p-value (stratum labels shuffled among table+text queries, B permutations)
is reported as a secondary check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(r"<home>\Downloads\GenAI Research Project\docrobust")
SEED = 20260925
B = 2000
VISUAL10 = [
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "ModernVBERT/colmodernvbert",
    "MrLight/dse-qwen2-2b-mrl-v1", "OpenSearch-AI/Ops-Colqwen3-4B",
    "vidore/colpali-v1.3", "vidore/colqwen2-v1.0", "vidore/colqwen2.5-v0.2",
    "Qwen/Qwen3-VL-Embedding-2B", "jinaai/jina-embeddings-v4#multi",
    "jinaai/jina-embeddings-v4#single",
]
DAMAGING = ["defocus_blur", "motion_blur", "ink_bleed", "bad_photocopy"]
PRIMARY_CONTRASTS = [("defocus_blur", 2), ("defocus_blur", 3), ("defocus_blur", 4), ("motion_blur", 4)]
STRATA = ["table", "text", "table-text"]


def main() -> None:
    z = np.load(HERE / "per_query_ndcg5.npz")
    scores, qids = z["scores"], [str(q) for q in z["qids"]]
    cells = json.loads((HERE / "cells.json").read_text(encoding="utf-8"))
    verification = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    if not verification["pass"]:
        raise SystemExit("per-query pipeline did not reproduce the store; refusing to aggregate")
    strata = json.loads((HERE / "query_strata.json").read_text(encoding="utf-8"))
    join_report = json.loads((HERE / "join_report.json").read_text(encoding="utf-8"))

    qpos = {q: i for i, q in enumerate(qids)}
    label = np.array([strata[q]["answer_from"] if q in strata else "unmatched" for q in qids])
    masks = {s: label == s for s in STRATA}
    masks["all"] = np.ones(len(qids), dtype=bool)
    masks["matched"] = label != "unmatched"
    n_by = {s: int(m.sum()) for s, m in masks.items()}

    row = {(c["model_id"], c["condition"]): i for i, c in enumerate(cells)}
    systems = sorted({c["model_id"] for c in cells})
    conditions = sorted({c["condition"] for c in cells},
                        key=lambda c: (c != "clean", c.split(":")[0], int(c.split(":")[1]) if ":" in c else 0))
    corruptions = sorted({c["corruption"] for c in cells if c["corruption"]})

    def smean(sys_id: str, cond: str, s: str) -> float:
        return float(scores[row[(sys_id, cond)], masks[s]].mean())

    # ---------------------------------------------------------------- per system
    per_system = {}
    for sys_id in systems:
        conds = [c for c in conditions if (sys_id, c) in row]
        per_system[sys_id] = {"n_conditions": len(conds), "conditions": {}}
        clean = {s: smean(sys_id, "clean", s) for s in masks}
        for c in conds:
            entry = {}
            for s in masks:
                m = smean(sys_id, c, s)
                entry[s] = {"ndcg5": m, "n": n_by[s],
                            "R": (m / clean[s]) if clean[s] > 0 else None,
                            "delta_pts": 100.0 * (m - clean[s])}
            per_system[sys_id]["conditions"][c] = entry

    # ---------------------------------------------------------------- R('all') must equal the store's R
    stored_R = {}
    with (REPO / "results" / "merged_v2" / "results.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["subset"] == "tatdqa" and r.get("relative_robustness_ndcg5") is not None:
                    stored_R[(r["model_id"], r["condition"])] = float(r["relative_robustness_ndcg5"])
    dev_R = [abs(per_system[m]["conditions"][c]["all"]["R"] - v) for (m, c), v in stored_R.items()]
    verification["R_all_vs_store"] = {"n_cells_compared": len(dev_R), "max_abs_dev": float(max(dev_R)),
                                      "pass": bool(max(dev_R) <= 1e-9)}
    if not verification["R_all_vs_store"]["pass"]:
        raise SystemExit("R over all queries does not reproduce the store's relative_robustness_ndcg5")

    # ---------------------------------------------------------------- fleet (visual-10)
    fleet = {}
    for c in conditions:
        if not all((m, c) in row for m in VISUAL10):
            continue
        entry = {}
        for s in masks:
            per_model_R = [per_system[m]["conditions"][c][s]["R"] for m in VISUAL10]
            per_model_nd = [per_system[m]["conditions"][c][s]["ndcg5"] for m in VISUAL10]
            per_model_clean = [per_system[m]["conditions"]["clean"][s]["ndcg5"] for m in VISUAL10]
            entry[s] = {
                "fleet_mean_ndcg5": float(np.mean(per_model_nd)),
                "fleet_mean_R": float(np.mean(per_model_R)),
                "R_of_fleet_means": float(np.mean(per_model_nd) / np.mean(per_model_clean)),
                "fleet_mean_delta_pts": float(100.0 * (np.mean(per_model_nd) - np.mean(per_model_clean))),
                "n": n_by[s], "n_systems": len(VISUAL10),
            }
        entry["contrasts"] = {
            "table_minus_text_fleet_mean_R": entry["table"]["fleet_mean_R"] - entry["text"]["fleet_mean_R"],
            "tabletext_minus_text_fleet_mean_R": entry["table-text"]["fleet_mean_R"] - entry["text"]["fleet_mean_R"],
            "table_minus_text_pts": entry["table"]["fleet_mean_delta_pts"] - entry["text"]["fleet_mean_delta_pts"],
        }
        fleet[c] = entry

    # ---------------------------------------------------------------- ladders (fleet + per model)
    ladders = {}
    for corr in corruptions:
        ladders[corr] = {}
        for s in STRATA + ["all"]:
            ladders[corr][s] = {
                "fleet_mean_R_by_severity": {
                    str(sv): fleet[f"{corr}:{sv}"][s]["fleet_mean_R"] for sv in (1, 2, 3, 4) if f"{corr}:{sv}" in fleet},
                "per_model_R_by_severity": {
                    m: {str(sv): per_system[m]["conditions"][f"{corr}:{sv}"][s]["R"]
                        for sv in (1, 2, 3, 4) if f"{corr}:{sv}" in per_system[m]["conditions"]}
                    for m in systems},
            }

    # ---------------------------------------------------------------- bootstrap
    rng = np.random.default_rng(SEED)
    idx_t = np.flatnonzero(masks["table"]); idx_x = np.flatnonzero(masks["text"]); idx_tt = np.flatnonzero(masks["table-text"])
    boot_t = rng.integers(0, idx_t.size, size=(B, idx_t.size))
    boot_x = rng.integers(0, idx_x.size, size=(B, idx_x.size))
    boot_tt = rng.integers(0, idx_tt.size, size=(B, idx_tt.size))
    pool = np.concatenate([idx_t, idx_x])
    perms = np.stack([rng.permutation(pool.size) for _ in range(B)])
    # page-cluster resampling (sensitivity): pages drawn with replacement, all their queries kept
    page_of_q = np.array([strata[q]["image_id"] for q in qids])
    pages_u, page_idx = np.unique(page_of_q, return_inverse=True)
    cluster_draws = rng.integers(0, pages_u.size, size=(B, pages_u.size))
    Wq = np.stack([np.bincount(d, minlength=pages_u.size) for d in cluster_draws]).astype(np.float64)[:, page_idx]

    def fleet_R_cluster(cond: str, mask: np.ndarray) -> np.ndarray:
        acc = np.zeros(B)
        for m in VISUAL10:
            corr = scores[row[(m, cond)]] * mask; clean = scores[row[(m, "clean")]] * mask
            acc += (Wq @ corr) / (Wq @ clean)
        return acc / len(VISUAL10)

    def fleet_R_boot(cond: str, idx: np.ndarray, boot: np.ndarray) -> np.ndarray:
        """(B,) fleet-mean R over VISUAL10 for the resampled queries idx[boot]."""
        acc = np.zeros(B)
        for m in VISUAL10:
            corr = scores[row[(m, cond)], idx]; clean = scores[row[(m, "clean")], idx]
            acc += corr[boot].mean(axis=1) / clean[boot].mean(axis=1)
        return acc / len(VISUAL10)

    def fleet_R_point(cond: str, idx: np.ndarray) -> float:
        return float(np.mean([scores[row[(m, cond)], idx].mean() / scores[row[(m, "clean")], idx].mean()
                              for m in VISUAL10]))

    bootstrap = {"seed": SEED, "n_resamples": B, "systems": VISUAL10,
                 "design": "stratified per-query resampling within stratum, paired across clean/corrupted and systems",
                 "contrasts": {}}
    contrast_list = [(c, sv) for c in DAMAGING for sv in (1, 2, 3, 4)]
    for corr, sv in contrast_list:
        cond = f"{corr}:{sv}"
        if cond not in fleet:
            continue
        rt, rx, rtt = fleet_R_boot(cond, idx_t, boot_t), fleet_R_boot(cond, idx_x, boot_x), fleet_R_boot(cond, idx_tt, boot_tt)
        d = rt - rx; d2 = rtt - rx
        point = fleet_R_point(cond, idx_t) - fleet_R_point(cond, idx_x)
        point2 = fleet_R_point(cond, idx_tt) - fleet_R_point(cond, idx_x)
        # label permutation among table+text queries
        perm_stats = np.empty(B)
        for b in range(B):
            p = pool[perms[b]]
            perm_stats[b] = fleet_R_point(cond, p[:idx_t.size]) - fleet_R_point(cond, p[idx_t.size:])
        p_perm = (1 + int(np.count_nonzero(np.abs(perm_stats) >= abs(point)))) / (1 + B)
        dc = fleet_R_cluster(cond, masks["table"]) - fleet_R_cluster(cond, masks["text"])
        bootstrap["contrasts"][cond] = {
            "dR_table_minus_text_page_cluster_ci95": [float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))],
            "n_pages_cluster": int(pages_u.size),
            "primary": (corr, sv) in PRIMARY_CONTRASTS,
            "fleet_mean_R_table": fleet[cond]["table"]["fleet_mean_R"],
            "fleet_mean_R_text": fleet[cond]["text"]["fleet_mean_R"],
            "fleet_mean_R_tabletext": fleet[cond]["table-text"]["fleet_mean_R"],
            "dR_table_minus_text": point,
            "dR_table_minus_text_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "dR_table_minus_text_boot_se": float(d.std(ddof=1)),
            "R_table_ci95": [float(np.percentile(rt, 2.5)), float(np.percentile(rt, 97.5))],
            "R_text_ci95": [float(np.percentile(rx, 2.5)), float(np.percentile(rx, 97.5))],
            "label_permutation_p_two_sided": p_perm,
            "dR_tabletext_minus_text": point2,
            "dR_tabletext_minus_text_ci95": [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))],
        }

    # ---------------------------------------------------------------- clean by stratum (context)
    clean_by_stratum = {m: {s: per_system[m]["conditions"]["clean"][s]["ndcg5"] for s in STRATA + ["all"]} for m in systems}
    # sensitivity of the fleet R definition (mean of per-system R vs ratio of fleet means)
    def_dev = max(abs(fleet[c][s]["fleet_mean_R"] - fleet[c][s]["R_of_fleet_means"])
                  for c in fleet for s in STRATA if c != "clean" and c.split(":")[0] in DAMAGING)
    def_dev_contrast = max(abs((fleet[c]["table"]["fleet_mean_R"] - fleet[c]["text"]["fleet_mean_R"])
                               - (fleet[c]["table"]["R_of_fleet_means"] - fleet[c]["text"]["R_of_fleet_means"]))
                           for c in fleet if c != "clean" and c.split(":")[0] in DAMAGING)
    definition_sensitivity = {"max_abs_dev_fleet_R_definitions_damaging": float(def_dev),
                              "max_abs_dev_dR_definitions_damaging": float(def_dev_contrast)}

    results = {
        "meta": {
            "analysis": "WS-0 element-evidence strata, tatdqa (Degradis v1.1 plan, PS-0.1)",
            "store": "results/merged_v2 (frozen v1.0), fp16 matrices, sorted-docid rule, docrobust.eval.metrics.ndcg_at_k",
            "strata_source": "TAT-QA test gold answer_from (question uids shared 1:1 with TAT-DQA test gold)",
            "upstream_files": join_report["upstream_files"],
            "upstream_zip_tatdqa_docs_test": "sha256 in strata_report.md (used only to inspect block schema; not needed for labels)",
            "licence_upstream": "CC BY 4.0 (TAT-DQA and TAT-QA)",
            "n_queries": len(qids), "n_docs": verification["n_docs"], "n_cells": verification["n_cells"],
            "strata_counts": n_by, "visual10": VISUAL10, "bootstrap_seed": SEED, "bootstrap_resamples": B,
        },
        "verification": verification,
        "join": {k: v for k, v in join_report.items() if k != "upstream_files"},
        "clean_ndcg5_by_stratum": clean_by_stratum,
        "definition_sensitivity": definition_sensitivity,
        "per_system": per_system,
        "fleet_visual10": fleet,
        "ladders": ladders,
        "bootstrap": bootstrap,
    }
    (HERE / "strata_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- markdown tables
    lines = []
    lines.append("### Fleet-mean R (visual-10) by stratum, four damaging types, s1-s4\n")
    lines.append("| type | stratum | n | s1 | s2 | s3 | s4 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for corr in DAMAGING:
        for s in STRATA + ["all"]:
            vals = [fleet[f"{corr}:{sv}"][s]["fleet_mean_R"] for sv in (1, 2, 3, 4)]
            lines.append(f"| {corr} | {s} | {n_by[s]} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    lines.append("")
    lines.append("### Fleet-mean nDCG@5 loss in points (visual-10) by stratum, four damaging types, s1-s4\n")
    lines.append("| type | stratum | s1 | s2 | s3 | s4 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for corr in DAMAGING:
        for s in STRATA + ["all"]:
            vals = [fleet[f"{corr}:{sv}"][s]["fleet_mean_delta_pts"] for sv in (1, 2, 3, 4)]
            lines.append(f"| {corr} | {s} | " + " | ".join(f"{v:+.1f}" for v in vals) + " |")
    lines.append("")
    lines.append("### Fleet-mean nDCG@5 (visual-10), clean, by stratum\n")
    lines.append("| stratum | n | fleet-mean nDCG@5 (clean) |")
    lines.append("|---|---:|---:|")
    for s in STRATA + ["all"]:
        lines.append(f"| {s} | {n_by[s]} | {fleet['clean'][s]['fleet_mean_ndcg5']:.4f} |")
    lines.append("")
    lines.append("### Stratum contrast dR = R_table - R_text (fleet-mean, visual-10), bootstrap 95% CI\n")
    lines.append("| condition | R_table | R_text | R_table-text | dR | 95% CI (per-query) | 95% CI (page-cluster) | perm p | primary |")
    lines.append("|---|---:|---:|---:|---:|---|---|---:|---|")
    for cond, e in bootstrap["contrasts"].items():
        lo, hi = e["dR_table_minus_text_ci95"]
        clo, chi = e["dR_table_minus_text_page_cluster_ci95"]
        lines.append(f"| {cond} | {e['fleet_mean_R_table']:.3f} | {e['fleet_mean_R_text']:.3f} | "
                     f"{e['fleet_mean_R_tabletext']:.3f} | {e['dR_table_minus_text']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                     f"[{clo:+.3f}, {chi:+.3f}] | {e['label_permutation_p_two_sided']:.4f} | {'yes' if e['primary'] else ''} |")
    lines.append("")
    lines.append(f"Definition sensitivity (damaging types): max |mean-of-R - ratio-of-means| = "
                 f"{definition_sensitivity['max_abs_dev_fleet_R_definitions_damaging']:.4f} for R, "
                 f"{definition_sensitivity['max_abs_dev_dR_definitions_damaging']:.4f} for dR.")
    lines.append(f"R('all') vs store relative_robustness_ndcg5: {verification['R_all_vs_store']['n_cells_compared']} cells, "
                 f"max |dev| = {verification['R_all_vs_store']['max_abs_dev']:.1e}.")
    lines.append("")
    lines.append("### Per-system within-stratum R at defocus_blur:3 and motion_blur:4 (table / text / table-text)\n")
    lines.append("| system | clean all | defocus s3 table | defocus s3 text | defocus s3 t-t | motion s4 table | motion s4 text | motion s4 t-t |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in systems:
        cs = per_system[m]["conditions"]
        def f(c, s):
            return f"{cs[c][s]['R']:.3f}" if c in cs else "-"
        lines.append(f"| {m} | {cs['clean']['all']['ndcg5']:.3f} | {f('defocus_blur:3','table')} | {f('defocus_blur:3','text')} | "
                     f"{f('defocus_blur:3','table-text')} | {f('motion_blur:4','table')} | {f('motion_blur:4','text')} | {f('motion_blur:4','table-text')} |")
    lines.append("")
    lines.append("### Fleet-mean R (visual-10) by stratum, all 12 types at s4 (and s2)\n")
    lines.append("| type | s2 table | s2 text | s2 t-t | s4 table | s4 text | s4 t-t |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for corr in corruptions:
        vals = [fleet[f"{corr}:{sv}"][s]["fleet_mean_R"] for sv in (2, 4) for s in STRATA]
        lines.append(f"| {corr} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    (HERE / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
