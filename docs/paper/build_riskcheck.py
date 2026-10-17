"""Canonical section "riskcheck_2026_10" (builder v4.2, canonical v2.2.0, 2026-10-17).

Pins the values a correction of the long paper cites after the 2026-10-17 risk check, so that each one has a
canonical source:

  v10_container_ratio_proxy        ViDoRe V1 side of the JPEG-path proxy: per visual row, the median, minimum
                                   and maximum over the ten V1 subsets of the proxy container ratio
                                   CR = nDCG@5(J) / nDCG@5(clean), J = mean of bad_photocopy:2 and
                                   shadow_lighting:2; and the ranges over the twelve rows
  dh6_consistent_baseline          the D-H6 ranking agreement with the same kind of baseline on both sides:
                                   hard split on the true clean-JPEG baseline vs ViDoRe V1 through the JPEG
                                   path (proxy); the proxy-vs-proxy rho stored by jpeg_path_check.py; the
                                   rank of Qwen3-VL-Embedding-2B in four orderings
  container_ratio_true_highlights  rows of the true clean-JPEG control whose CR lies outside [0.97, 1.03] on
                                   D1 or D2 (CR and its interval copied, not recomputed)
  label_sensitivity_finslides      the FinSlides label check on the 200 reviewed items (model vs author
                                   labels), copied

Inputs: docs/v1_1/campaign_a/analysis/jpeg_path_check.json (a committed POST-HOC diagnostic: jpeg_path_check.py
says it is descriptive and decides nothing; on ViDoRe V1 no true clean-JPEG control exists, so the proxy is the
only JPEG-path baseline there) and the "v1_1" section built just before this one. Spearman rho and ranks use
the D-H6 conventions of analysis_v1_1.py (rankdata: average ranks for ties; spearman = Pearson r of the
ranks); rank 1 = highest R. No random numbers.

Called from build_canonical.py; every earlier section stays byte-identical (freeze guard).
"""
import copy
import json
import math
import os
import sys

import numpy as np

import public_inputs as PI

JPEG_PATH_CHECK_REL = "docs/v1_1/campaign_a/analysis/jpeg_path_check.json"
D1, D2 = "vidore_v3_finance_en", "realmmrag_finslides"
QWEN3 = "Qwen/Qwen3-VL-Embedding-2B"
CR_BAND = (0.97, 1.03)


def _r6(o):
    if isinstance(o, float):
        return round(o, 6)
    if isinstance(o, dict):
        return {k: _r6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_r6(v) for v in o]
    return o


def _analysis_module(repo):
    an_dir = os.path.join(repo, "docs", "v1_1", "campaign_a", "analysis")
    if an_dir not in sys.path:
        sys.path.insert(0, an_dir)
    import analysis_v1_1 as A  # noqa: E402  (rankdata and spearman of D-H6; read only)
    return A


def _load_json(repo, rel):
    with open(os.path.join(repo, *rel.split("/")), encoding="utf-8") as f:
        return json.load(f)


def _rank_of(A, values, systems, who):
    """Rank of `who` among `systems` by `values` (1 = highest), ties averaged as in rankdata."""
    r = float(A.rankdata(-np.array([values[m] for m in systems], dtype=np.float64))[systems.index(who)])
    return int(r) if r == math.floor(r) else r


def build_riskcheck(repo, canonical, vis10, vis12):
    if os.path.normcase(os.path.abspath(repo)) != os.path.normcase(PI.ledger().repo):
        raise SystemExit("riskcheck: repo %r is not the repository of public_inputs.py" % repo)
    A = _analysis_module(repo)
    jp = _r6(_load_json(repo, JPEG_PATH_CHECK_REL))
    v11 = canonical["v1_1"]
    dh6_reg = _r6(v11["analysis"]["registered"]["DH6"])
    dh6_cj = _r6(v11["analysis"]["clean_jpeg"]["DH6"])
    cr_true = _r6(v11["jpeg_control"]["container_ratio"])
    sens = _r6(v11["strata"]["registered"][D2]["sensitivity_reviewed_200"])

    # ---------------- ViDoRe V1 side of the proxy container ratio
    cr = jp["container_ratio"]
    if sorted(cr) != sorted(vis12):
        raise SystemExit("riskcheck: jpeg_path_check.json container_ratio rows %r are not the twelve visual rows"
                         % sorted(cr))
    per_row = {m: {"v10_median": cr[m]["v10_median"], "v10_min": cr[m]["v10_min"], "v10_max": cr[m]["v10_max"]}
               for m in vis12}
    medians = [e["v10_median"] for e in per_row.values()]
    proxy = {
        "definition": ("proxy CR = nDCG@5(J) / nDCG@5(clean) per ViDoRe V1 subset, J = mean of bad_photocopy:2 "
                       "and shadow_lighting:2 (jpeg_path_check.py, post hoc, descriptive); per row the median, "
                       "minimum and maximum over the ten V1 subsets"),
        "n_rows": len(per_row),
        "v10_median_range": [min(medians), max(medians)],
        "v10_min_max_range": [min(e["v10_min"] for e in per_row.values()),
                              max(e["v10_max"] for e in per_row.values())],
        "per_row": per_row,
    }

    # ---------------- D-H6 on a consistent baseline
    lf = jp["league_flat_RJ"]
    for name, d in (("league_flat_RJ.v10", lf["v10"]), ("league_flat_RJ.hard", lf["hard"]),
                    ("clean_jpeg DH6.hard_flat_R_V10", dh6_cj["hard_flat_R_V10"]),
                    ("registered DH6.hard_flat_R_V10", dh6_reg["hard_flat_R_V10"]),
                    ("registered DH6.v10_flat_R_V10", dh6_reg["v10_flat_R_V10"])):
        if sorted(d) != sorted(vis10):
            raise SystemExit("riskcheck: %s does not hold the ten V10 systems" % name)
    rho_consistent = A.spearman([dh6_cj["hard_flat_R_V10"][m] for m in vis10], [lf["v10"][m] for m in vis10])
    rho_proxy_check = A.spearman([lf["hard"][m] for m in vis10], [lf["v10"][m] for m in vis10])
    if abs(rho_proxy_check - lf["rho"]) > 5e-7:
        raise SystemExit("riskcheck: league_flat_RJ.rho %r does not reproduce from its own rows (%r)"
                         % (lf["rho"], rho_proxy_check))
    dh6 = {
        "note": ("D-H6 ranking agreement (V10, flat mean R) with the same kind of baseline on both sides. The "
                 "canonical v1_1.analysis.clean_jpeg.DH6.rho_V10_flat48 pairs the hard split on the clean-JPEG "
                 "baseline with ViDoRe V1 on the lossless baseline; here ViDoRe V1 is also taken through the JPEG "
                 "path (proxy: no true clean-JPEG control exists on V1). The DH6 means are over the 48 conditions; "
                 "the jpeg_path_check.py league_flat_RJ means are over the 46 conditions other than the two J "
                 "rungs"),
        "n_systems": len(vis10),
        "rho_hard_clean_jpeg_vs_v1_proxy": rho_consistent,
        "rho_hard_proxy_vs_v1_proxy_stored": lf["rho"],
        "v1_proxy_flat_R_V10": {m: lf["v10"][m] for m in vis10},
        "rank_rule": "1 = highest R; ties take the average rank (analysis_v1_1.rankdata of -R)",
        "rank_Qwen3_VL_Embedding_2B": {
            "v1_lossless": _rank_of(A, dh6_reg["v10_flat_R_V10"], vis10, QWEN3),
            "v1_proxy": _rank_of(A, lf["v10"], vis10, QWEN3),
            "hard_clean_jpeg": _rank_of(A, dh6_cj["hard_flat_R_V10"], vis10, QWEN3),
            "hard_lossless": _rank_of(A, dh6_reg["hard_flat_R_V10"], vis10, QWEN3),
        },
        "sources": {
            "v1_lossless": "v1_1.analysis.registered.DH6.v10_flat_R_V10",
            "v1_proxy": JPEG_PATH_CHECK_REL + " league_flat_RJ.v10",
            "hard_clean_jpeg": "v1_1.analysis.clean_jpeg.DH6.hard_flat_R_V10",
            "hard_lossless": "v1_1.analysis.registered.DH6.hard_flat_R_V10",
            "hard_proxy": JPEG_PATH_CHECK_REL + " league_flat_RJ.hard",
        },
    }

    # ---------------- true clean-JPEG container ratios outside the band on D1 or D2
    lo, hi = CR_BAND
    rows = {}
    for m, e in cr_true.items():
        if any(not (lo <= e[s]["CR"] <= hi) for s in (D1, D2)):
            rows[m] = {s: {"CR": e[s]["CR"], "CR_ci95": copy.deepcopy(e[s]["CR_ci95"]),
                           "outside_band": not (lo <= e[s]["CR"] <= hi)} for s in (D1, D2)}
    highlights = {
        "rule": ("rows of v1_1.jpeg_control.container_ratio (true clean-JPEG control) with CR < 0.97 or CR > 1.03 "
                 "on D1 or D2; CR and CR_ci95 copied, not recomputed"),
        "band": [lo, hi],
        "n_rows_checked": len(cr_true),
        "n_rows": len(rows),
        "rows": rows,
    }

    return {
        "provenance": {
            "canonical_version": "2.2.0",
            "readme": ("values the correction of the long paper cites after the 2026-10-17 risk check; copied from, "
                       "or computed (Spearman rho, ranks) on, the inputs below; every earlier section is "
                       "byte-identical to canonical v2.1.0"),
        },
        "inputs": {
            "jpeg_path_check": {"path": JPEG_PATH_CHECK_REL,
                                "sha256": PI.input_sha256(JPEG_PATH_CHECK_REL,
                                                          ("riskcheck_2026_10", "inputs", "jpeg_path_check",
                                                           "sha256")),
                                "kind": "post-hoc diagnostic (jpeg_path_check.py): descriptive, decides nothing"},
            "canonical_sections": ["v1_1.analysis.registered.DH6", "v1_1.analysis.clean_jpeg.DH6",
                                   "v1_1.jpeg_control.container_ratio",
                                   "v1_1.strata.registered.realmmrag_finslides.sensitivity_reviewed_200"],
        },
        "v10_container_ratio_proxy": proxy,
        "dh6_consistent_baseline": dh6,
        "container_ratio_true_highlights": highlights,
        "label_sensitivity_finslides": sens,
    }
