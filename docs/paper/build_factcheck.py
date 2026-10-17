"""Canonical section "factcheck_2026_10" (builder v4.1, canonical v2.1.0, 2026-10-17).

Small values the 2026-10-17 fact check of the long paper needs, recomputed from primary files so that every
number the paper prints has a canonical source:

  rotation_s4_surya_panel  V10 fleet R at rotation s4 on the six Surya (S6) subsets, beside the Surya rows
  shiftproject_clean       Tesseract->BM25's clean nDCG@5 on shiftproject and its rank among the visual rows
  jina_batch_d1            jina-v4 cells computed at page batch 16 (pod v11a1h-p1, kept out of the merge) and
                           at batch 4 (results/v1_1): |delta nDCG@5| per cell (ninth note on PS-D.f)
  equivalence_checks       the per-pod pre-go smoke checks (tabfquad cells against the ViDoRe V1 store)
  real_slide_families      counts of the real-template families (PS-C.a (d), PS-C.b)

Public tree: the batch-16 rows (B16_REL) are private-only and absent from the public code repository; their
values (the cells, the hash, the count, the largest difference) are then taken from the committed
canonical_numbers.json (public_inputs.recorded), and the batch-4 side of each cell is still re-checked against
results/v1_1. The pre-go equivalence-check logs (EQ_GLOB_REL) ship as pseudonymized copies (pod ids replaced;
docs/release/PSEUDONYMIZATION_MANIFEST_V1_1.json), each checked against the manifest and read as usual; only if
a tree has none of them are their values recorded too. Every recorded hash goes through public_inputs.py, so
the section is the same in both trees.

Called from build_canonical.py; every earlier section stays byte-identical (freeze guard).
"""
import glob
import json
import os

import public_inputs as PI

# Inputs a tree may lack (see the docstring).
B16_REL = "data_cache/v1_1_campaign_a/pulled_v11a1h/_ops/runs/v11a1h-p1/results/results.jsonl"
B16_WHY = "jina-v4 page-batch-16 rows, pulled from the private ops channel and kept out of the merge (private-only)"
EQ_GLOB_REL = "docs/v1_1/campaign_a/assignments/*/equivalence_check*"
EQ_WHY = ("per-pod pre-go smoke-check logs; the originals hold raw pod ids, the public tree ships the "
          "pseudonymized copies")


def _cells(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[(r["model_id"], r["subset"], r["condition"])] = float(r["metrics"]["ndcg@5"])
    return out


S6 = ["arxivqa", "docvqa", "syntheticdocqa_artificial_intelligence", "syntheticdocqa_government_reports",
      "syntheticdocqa_healthcare_industry", "tatdqa"]


def build_factcheck(repo, vis10, vis12):
    if os.path.normcase(os.path.abspath(repo)) != os.path.normcase(PI.ledger().repo):
        raise SystemExit("factcheck: repo %r is not the repository of public_inputs.py" % repo)
    v10_store = os.path.join(repo, "results", "merged_v2", "results.jsonl")
    v11_store = os.path.join(repo, "results", "v1_1", "results.jsonl")
    b16 = os.path.join(repo, *B16_REL.split("/"))
    fam = os.path.join(repo, "docs", "v1_1", "ws_c", "real_template", "real_template_families.json")
    cell = _cells(v10_store)

    def R(m, s, c):
        return cell[(m, s, c)] / cell[(m, s, "clean")]

    # rotation s4 on the Surya panel
    fleet = {s: sum(R(m, s, "rotation:4") for m in vis10) / len(vis10) for s in S6}
    rot = {"subsets": S6, "fleet_V10_per_subset": fleet,
           "fleet_V10_macro": sum(fleet.values()) / len(S6), "ocr_rows": {}}
    for o in ("ocr/bm25-surya", "ocr/bge-m3-surya"):
        rs = {s: R(o, s, "rotation:4") for s in S6}
        rot["ocr_rows"][o] = {"per_subset": rs, "macro": sum(rs.values()) / len(S6),
                              "n_subsets_below_fleet": sum(rs[s] < fleet[s] for s in S6)}

    # shiftproject clean
    sp = {m: cell[(m, "shiftproject", "clean")] for m in list(vis12) + ["ocr/bm25-tesseract"]}
    order = sorted(sp, key=lambda m: -sp[m])
    vis = {m: v for m, v in sp.items() if m != "ocr/bm25-tesseract"}
    shift = {"tesseract_clean_ndcg5": sp["ocr/bm25-tesseract"],
             "tesseract_rank_among_13": order.index("ocr/bm25-tesseract") + 1,
             "visual12_min": min(vis.values()), "visual12_max": max(vis.values()),
             "visual12_below_tesseract": sorted(m for m, v in vis.items() if v < sp["ocr/bm25-tesseract"])}

    # jina batch 16 vs 4 on D1
    jb = {"note": "ninth note on PS-D.f; batch-16 cells kept out of the merge (verify --exclude-rows)",
          "batch16_source": B16_REL, "cells": []}
    if PI.private_input(B16_REL, B16_WHY):
        jb["batch16_sha256"] = PI.input_sha256(B16_REL, ("factcheck_2026_10", "jina_batch_d1", "batch16_sha256"))
        c16, c4 = _cells(b16), _cells(v11_store)
        for k in sorted(c16):
            if k[0].startswith("jinaai/") and k in c4:
                jb["cells"].append({"model_id": k[0], "subset": k[1], "condition": k[2],
                                    "ndcg5_batch16": c16[k], "ndcg5_batch4": c4[k], "abs_diff": abs(c16[k] - c4[k])})
        jb["n_cells"] = len(jb["cells"])
        jb["max_abs_diff"] = max((c["abs_diff"] for c in jb["cells"]), default=None)
    else:
        # absent (public tree): the batch-16 side is recorded; its batch-4 side is re-checked on results/v1_1
        for k in ("cells", "batch16_sha256", "n_cells", "max_abs_diff"):
            jb[k] = PI.recorded(B16_REL, ("factcheck_2026_10", "jina_batch_d1", k))
        c4 = _cells(v11_store)
        for c in jb["cells"]:
            k = (c["model_id"], c["subset"], c["condition"])
            if k not in c4 or round(c4[k], 6) != c["ndcg5_batch4"]:
                raise SystemExit("factcheck: recorded jina cell %r does not match results/v1_1 (%r)" % (c, c4.get(k)))
        if jb["n_cells"] != len(jb["cells"]):
            raise SystemExit("factcheck: recorded jina_batch_d1.n_cells != len(cells)")

    # pre-go equivalence checks
    eq = {"rule": "each tabfquad smoke cell within 0.01 nDCG@5 of the ViDoRe V1 store (third/fourth PS-D.f notes)",
          "pods": {}}
    if PI.optional_input(EQ_GLOB_REL, EQ_WHY):
        for p in sorted(glob.glob(os.path.join(repo, "docs", "v1_1", "campaign_a", "assignments", "*", "equivalence_check*"))):
            PI.check_listed(os.path.relpath(p, repo).replace("\\", "/"))
            n, worst = 0, 0.0
            for line in open(p, encoding="utf-8"):
                parts = [x.strip() for x in line.split("|")]
                if len(parts) >= 5:
                    try:
                        a, b, d = float(parts[2]), float(parts[3]), float(parts[4])
                    except ValueError:
                        continue
                    n += 1
                    worst = max(worst, abs(d))
            eq["pods"][os.path.relpath(p, repo).replace("\\", "/")] = {"n_cells": n, "max_abs_diff": worst}
        eq["n_files"] = len(eq["pods"])
        eq["n_cells_min"] = min(v["n_cells"] for v in eq["pods"].values())
        eq["n_cells_max"] = max(v["n_cells"] for v in eq["pods"].values())
        eq["max_abs_diff"] = max(v["max_abs_diff"] for v in eq["pods"].values())
    else:
        # none present: every value these logs contribute is recorded
        for k in ("pods", "n_files", "n_cells_min", "n_cells_max", "max_abs_diff"):
            eq[k] = PI.recorded(EQ_GLOB_REL, ("factcheck_2026_10", "equivalence_checks", k))

    # real slide families
    F = json.load(open(fam, encoding="utf-8"))["counts"]
    fam_rel = os.path.relpath(fam, repo).replace("\\", "/")
    real = {"source": fam_rel, "sha256": PI.input_sha256(fam_rel, ("factcheck_2026_10", "real_slide_families", "sha256")),
            "families_with_queries": F["families_with_queries"], "queries": F["queries_in_families"],
            "look_alikes_per_query_min": F["hard_negatives_per_query"]["min"],
            "look_alikes_per_query_max": F["hard_negatives_per_query"]["max"],
            "chance_mean": F["chance_within_star_mean"],
            "queries_naming_answer_deck_year": F["queries_naming_the_gold_deck_year"],
            "pages_excluded_as_copies": F["pages_excluded_as_copies"]}

    stores = {"merged_v2": PI.input_sha256("results/merged_v2/results.jsonl",
                                           ("factcheck_2026_10", "provenance", "stores", "merged_v2")),
              "v1_1": PI.input_sha256("results/v1_1/results.jsonl", ("factcheck_2026_10", "provenance", "stores", "v1_1"))}
    return {"provenance": {"canonical_version": "2.1.0",
                           "readme": "values recomputed from primary files for the 2026-10-17 fact check of the long paper",
                           "stores": stores},
            "rotation_s4_surya_panel": rot, "shiftproject_clean": shift, "jina_batch_d1": jb,
            "equivalence_checks": eq, "real_slide_families": real}
