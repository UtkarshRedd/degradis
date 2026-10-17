"""Canonical v2.0.0: the "v1_1" top-level section of canonical_numbers.json.

Called by build_canonical.py after the frozen v1.0 sections ("registered" and earlier), which it
leaves byte-identical. Every v1.1 number the long paper cites comes from here.

Inputs (all committed or regenerable; each file's SHA-256 is recorded in v1_1.provenance):
  results/v1_1/results.jsonl                 Campaign A store (1,683 cells, merge 4b73a7a)
  results/v1_1_jpeg_control/results.jsonl    clean-JPEG control store (45 cells, 15b29e1)
  docs/v1_1/campaign_a/analysis/*.json       the pre-specified analyses (twenty-third and
                                             twenty-fourth notes on PS-D.f; sixth note on
                                             PS-0.1d/PS-D.b; notes on PS-C.b)
  docs/v1_1/labels/agreement.json            the author's label review and the kappa gate
  docs/v1_1/ws_c/review/marks/*.json         the author's real-template query marks
  data_cache/perquery_cache_v1_1[_jpegctl]   per-query backbones (regenerable, verified against
                                             the stores to 1.1e-16 and 0): figure data and the
                                             clustered intervals below are computed from them
  docs/calibration/calibration_table.csv,
  docs/v1_1/ws_d/calibration/run/calibration_raw.jsonl   held-out dCER (v1.0 panel, own panels)

Public tree (builder v4.2): every recorded hash goes through public_inputs.py, so the pseudonymized copies
of the two stores are accepted through docs/release/PSEUDONYMIZATION_MANIFEST_V1_1.json and their private
hash is written. docs/v1_1/campaign_a/campaign_a.json is private-only (it holds prices and an account
balance); when it is absent, its hash and the subset sizes it gives (pages, queries, page class) come from
the committed canonical_numbers.json. Data roots (gitignored, regenerable or downloadable):
  DOCROBUST_PQ11_CACHE_DIR          v1.1 per-query cache    (default data_cache/perquery_cache_v1_1)
  DOCROBUST_PQ11_JPEGCTL_CACHE_DIR  control per-query cache (default data_cache/perquery_cache_v1_1_jpegctl)
  DOCROBUST_CORPORA_DIR, DOCROBUST_PQ_CACHE_DIR   as in build_registered.py (corpora; v1.0 cache)
Each override, when set, re-points the matching data root of analysis_v1_1.py (its code is unchanged).

Baselines (twenty-fourth note on PS-D.f): for D1, D2 and template collapse, descriptive robustness
numbers use R_J = corrupted / clean-JPEG ("clean_jpeg" blocks); confirmatory verdicts are those of
the registered statistics ("registered" blocks), which stand beside each confirmatory result.
Clean-page quality (nDCG@5, within-family accuracy) is always the lossless clean page: take it
from the "registered" analysis, whose "clean" block holds lossless values (the clean_jpeg analysis'
"clean" block holds clean-JPEG values and is kept only for completeness).

New statistics computed here (no RNG; deterministic):
  clustered_ci.v10_dissociation   the v1.0 dissociation slope (standardized, = r over V10's 4,800
                                  corrupted cells) with a CR1 cluster-robust SE clustered on the
                                  48 conditions (each condition's held-out dCER is shared by its
                                  100 cells), t with 47 df; the subset-clustered SE of
                                  canonical registered.mediation_sensitivity is reproduced first.
  clustered_ci.v11_legibility     the same for the hard split (V10 x D1, D2 x 48 conditions, R_J,
                                  each subset's own-panel dCER), clustered on the 96 (subset,
                                  condition) cells of the covariate and, conservatively, on the 48
                                  conditions.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

import public_inputs as PI

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
AN_DIR = os.path.join(REPO, "docs", "v1_1", "campaign_a", "analysis")
PQ11_CTL_DIR = (os.environ.get("DOCROBUST_PQ11_JPEGCTL_CACHE_DIR")
                or os.path.join(REPO, "data_cache", "perquery_cache_v1_1_jpegctl"))
CAMPAIGN_CONFIG_WHY = "Campaign A run configuration; it holds prices and an account balance"

T975 = {9: 2.262157, 47: 2.011741, 95: 1.985251}  # scipy.stats.t.ppf(0.975, df), 6 dp

FILES = {
    "analysis_registered": "docs/v1_1/campaign_a/analysis/analysis_results.json",
    "analysis_clean_jpeg": "docs/v1_1/campaign_a/analysis/analysis_results_rebased.json",
    "jpeg_control": "docs/v1_1/campaign_a/analysis/jpeg_control_results.json",
    "jina_batch_check": "docs/v1_1/campaign_a/analysis/jpeg_control_jina_batch_check.json",
    "strata_registered": "docs/v1_1/campaign_a/analysis/strata_labels_results.json",
    "c4_after_check_registered": "docs/v1_1/campaign_a/analysis/c4_after_check.json",
    "perquery_verification": "docs/v1_1/campaign_a/analysis/perquery_verification.json",
    "jpeg_control_perquery_verification": "docs/v1_1/campaign_a/analysis/jpeg_control_perquery_verification.json",
    "label_agreement": "docs/v1_1/labels/agreement.json",
    "real_template_marks": "docs/v1_1/ws_c/review/marks/real_template_marks_revised_2026-09-30T03-25Z.json",
    "campaign_config": "docs/v1_1/campaign_a/campaign_a.json",
}
STORES = {
    "campaign_a": ("results/v1_1/results.jsonl", "4b73a7a"),
    "jpeg_control": ("results/v1_1_jpeg_control/results.jsonl", "15b29e1"),
}
D1, D2, TC = "vidore_v3_finance_en", "realmmrag_finslides", "template_collapse_v1_1"
HARD = [D1, D2]
CTL = "clean_jpeg:1"


def _load(path):
    with open(os.path.join(REPO, path), encoding="utf-8") as f:
        return json.load(f)


def _cr1_slope(zx, e, groups):
    """CR1 SE of the standardized OLS slope (x centered): the formula of
    build_registered.py's subset-clustered interval, with any clustering."""
    n, G = len(zx), len(set(groups))
    sxx = float(zx @ zx)
    meat = 0.0
    for g in sorted(set(groups)):
        msk = groups == g
        meat += float(zx[msk] @ e[msk]) ** 2
    cfac = (G / (G - 1.0)) * ((n - 1.0) / (n - 2.0))
    return math.sqrt(cfac * meat) / sxx, G


def _standardized(x, y):
    zx = (x - x.mean()) / x.std(ddof=1)
    zy = (y - y.mean()) / y.std(ddof=1)
    r = float(np.corrcoef(x, y)[0, 1])
    return zx, zy - r * zx, r


def _ci(r, se, df):
    t = T975[df]
    return [r - t * se, r + t * se]


def v10_dissociation(R, cal_ext, vis10, reference):
    """Condition-clustered CI for the v1.0 pooled r(R, held-out dCER) over V10's corrupted cells."""
    cells = [(k, R[k], cal_ext[(k[2], k[3])]["cer"]) for k in sorted(R)
             if k[0] in set(vis10) and (k[2], k[3]) in cal_ext]
    xR = np.array([c[1] for c in cells])
    xC = np.array([c[2] for c in cells])
    zx, e, r = _standardized(xC, xR)
    sub = np.array([c[0][1] for c in cells])
    cond = np.array([f"{c[0][2]}:{c[0][3]}" for c in cells])
    se_sub, g_sub = _cr1_slope(zx, e, sub)
    ref = reference["cluster_robust_subset_clusters"]
    if abs(r - ref["pooled_r_visual10"]) > 1e-6 or abs(se_sub - ref["cr1_se"]) > 1e-6:
        raise SystemExit("v1_1: v1.0 dissociation inputs do not reproduce registered.mediation_sensitivity "
                         f"(r {r} vs {ref['pooled_r_visual10']}, SE {se_sub} vs {ref['cr1_se']})")
    se_cond, g_cond = _cr1_slope(zx, e, cond)
    return {
        "pooled_r_visual10": r, "n_cells": len(cells),
        "subset_clusters_reproduced": {"n_clusters": g_sub, "cr1_se": se_sub, "ci95_t_df9": _ci(r, se_sub, 9)},
        "condition_clusters": {"n_clusters": g_cond, "cr1_se": se_cond, "t_df": g_cond - 1,
                               "ci95": _ci(r, se_cond, g_cond - 1)},
        "note": "CR1 sandwich SE on the standardized OLS slope (= Pearson r); clusters = the 48 (corruption, "
                "severity) conditions, whose held-out dCER each of the 100 cells shares; t with 47 df. The "
                "subset-clustered SE of registered.mediation_sensitivity is reproduced first (asserted).",
    }


def _cal_own_panel():
    raw = {}
    with open(os.path.join(REPO, "docs/v1_1/ws_d/calibration/run/calibration_raw.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                raw.setdefault((r["subset"], r["corruption"], int(r["severity"])), []).append(r["cer"])
    return {k: float(np.mean(v)) for k, v in raw.items()}


def _cal_v10():
    out = {}
    with open(os.path.join(REPO, "docs/calibration/calibration_table.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                out[(row["corruption"], int(row["severity"]))] = float(row["cer_mean"])
            except (ValueError, TypeError):
                pass
    return out


def _analysis_modules():
    if AN_DIR not in sys.path:
        sys.path.insert(0, AN_DIR)
    import analysis_v1_1 as A  # noqa: E402  (per-query accessors; only the data roots below are re-pointed)
    import jpeg_control_v1_1 as J  # noqa: E402
    from pathlib import Path  # noqa: PLC0415 (the loader joins with "/")
    # Env overrides of the data roots (see the docstring); unset, the module's own paths stay.
    if os.environ.get("DOCROBUST_PQ11_CACHE_DIR"):
        A.PQ11 = Path(os.environ["DOCROBUST_PQ11_CACHE_DIR"])
    if os.environ.get("DOCROBUST_PQ_CACHE_DIR"):
        A.PQ10 = Path(os.environ["DOCROBUST_PQ_CACHE_DIR"]) / "perquery"
    if os.environ.get("DOCROBUST_CORPORA_DIR"):
        A.CORP = Path(os.environ["DOCROBUST_CORPORA_DIR"])
    ctl = J.control_loader(Path(PQ11_CTL_DIR))
    return A, ctl


def v11_legibility_and_figures(A, ctl, rebased_legibility):
    """Cell-level R_J vs own-panel dCER on the hard split (clustered CIs) and the figure data."""
    calD, cal10 = _cal_own_panel(), _cal_v10()
    xR, xC, sub_of, cond_of = [], [], [], []
    points = {s: [] for s in HARD}
    for s in HARD:
        for c in A.CORRS:
            for sev in (1, 2, 3, 4):
                cond = f"{c}:{sev}"
                rj, rr = [], []
                for m in A.V10:
                    cj = float(ctl(m, s)["nd"][0].mean())
                    cl = float(A.v11(m, s, "clean").mean())
                    x = float(A.v11(m, s, cond).mean())
                    rj.append(x / cj)
                    rr.append(x / cl)
                    xR.append(x / cj)
                    xC.append(calD[(s, c, sev)])
                    sub_of.append(s)
                    cond_of.append(cond)
                points[s].append({"condition": cond, "dcer_own_panel": calD[(s, c, sev)], "dcer_v10_panel": cal10[(c, sev)],
                                  "fleet_R_clean_jpeg": float(np.mean(rj)), "fleet_R_registered": float(np.mean(rr))})
    xR, xC = np.array(xR), np.array(xC)
    zx, e, r = _standardized(xC, xR)
    ref = rebased_legibility["own_subset_panel"]["pooled_D1_D2"]["r_R_dCER"]
    if abs(r - ref) > 1e-6:
        raise SystemExit(f"v1_1: hard-split legibility r {r} does not reproduce the committed {ref}")
    se_cell, g_cell = _cr1_slope(zx, e, np.array([f"{a}|{b}" for a, b in zip(sub_of, cond_of)]))
    se_cond, g_cond = _cr1_slope(zx, e, np.array(cond_of))
    legib = {
        "pooled_r_clean_jpeg_own_panel": r, "n_cells": len(xR),
        "subset_condition_clusters": {"n_clusters": g_cell, "cr1_se": se_cell, "t_df": g_cell - 1,
                                      "ci95": _ci(r, se_cell, g_cell - 1)},
        "condition_clusters": {"n_clusters": g_cond, "cr1_se": se_cond, "t_df": g_cond - 1,
                               "ci95": _ci(r, se_cond, g_cond - 1)},
        "note": "V10 x D1, D2 x 48 corrupted conditions; R_J (clean-JPEG baseline, twenty-fourth note on PS-D.f) "
                "against each subset's own-panel held-out dCER (PS-D.c); CR1 as for v1.0. The (subset, condition) "
                "clusters match the covariate's unit; the 48 condition clusters are the conservative variant.",
    }
    return legib, points


def tc_curves(A, ctl):
    """Within-family accuracy (primary phrasing) per row along the defocus ladder, and at s4 of the other
    types each row ran: lossless clean, clean-JPEG, then the corrupted conditions (all JPEG-stored)."""
    prim = A.tc_meta()[0]
    out = {}
    for m in A.ALL15:
        e = {"clean_lossless": float(A.v11(m, A.TC, "clean", "wf_hit")[prim].mean()),
             "clean_jpeg": float(ctl(m, A.TC)["wf_hit"][0][prim].mean())}
        for cond in [f"defocus_blur:{s}" for s in (1, 2, 3, 4)] + ["motion_blur:4", "ink_bleed:4", "rotation:4",
                                                                    "pixelate:4", "resolution_loss:4", "jpeg_compression:4"]:
            if A.has11(m, A.TC, cond):
                e[cond] = float(A.v11(m, A.TC, cond, "wf_hit")[prim].mean())
        out[m] = e
    return {"per_row": out, "chance": 0.125, "n_queries_primary": int(prim.sum()),
            "note": "tie-aware within-family hit (PS-C.a), primary phrasing; visual rows on the full grid (Nemotron "
                    "and Tomoro at s2/s4), OCR rows on the OCR-7 conditions"}


def _summ_verification(v):
    return {k: v[k] for k in ("version", "store", "n_cells", "max_abs_dev_vs_store", "tolerance", "pass") if k in v}


def build_v11(R, cal_ext, cfg, canonical):
    have_cfg = PI.private_input(FILES["campaign_config"], CAMPAIGN_CONFIG_WHY)
    prov_files = {}
    for k, p in FILES.items():
        if k == "campaign_config" and not have_cfg:
            sha = PI.recorded(p, ("v1_1", "provenance", "files", k, "sha256"))
        else:
            sha = PI.input_sha256(p, ("v1_1", "provenance", "files", k, "sha256"))
        prov_files[k] = {"path": p, "sha256": sha}
    stores = {}
    for k, (p, commit) in STORES.items():
        with open(os.path.join(REPO, p), encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        stores[k] = {"path": p, "sha256": PI.input_sha256(p, ("v1_1", "provenance", "stores", k, "sha256")),
                     "rows": n, "commit": commit}
    reg = _load(FILES["analysis_registered"])
    rjp = _load(FILES["analysis_clean_jpeg"])
    jc = _load(FILES["jpeg_control"])
    cfg_a = _load(FILES["campaign_config"]) if have_cfg else None
    agree = _load(FILES["label_agreement"])
    marks = _load(FILES["real_template_marks"])
    A, ctl = _analysis_modules()
    legib, points = v11_legibility_and_figures(A, ctl, rjp["legibility"])
    v10_cc = v10_dissociation(R, cal_ext, cfg["VIS10"], canonical["registered"]["mediation_sensitivity"])
    mk = {}
    for m in marks["marks"]:
        mk[m["mark"]] = mk.get(m["mark"], 0) + 1

    def confirm(key_reg, key_rjp):
        return {"registered": key_reg, "clean_jpeg": key_rjp}

    confirmatory = {
        "DH1": confirm(reg["DH1"], rjp["DH1"]),
        "DH2": confirm(reg["DH2"], rjp["DH2"]),
        "C1": confirm(reg["C1"], rjp["C1"]),
        "C2": confirm(reg["C2"], rjp["C2"]),
        "holm_D": confirm(reg["holm_D"], rjp["holm_D"]),
        "holm_C": confirm(reg["holm_C"], rjp["holm_C"]),
        "decisions": confirm(reg["decisions"], rjp["decisions"]),
        "decisions_compared": jc["decisions_compared"],
    }
    subsets = {}
    for key, lab in ((D1, "D1"), (D2, "D2"), (TC, "TC")):
        if cfg_a is not None:
            s = cfg_a["subsets"][key]
        else:  # private-only config absent (public tree): the sizes it gives are recorded
            s = {f: PI.recorded(FILES["campaign_config"], ("v1_1", "subsets", lab, f))
                 for f in ("pages", "queries", "page_class")}
        subsets[lab] = {"key": key, "pages": s["pages"], "queries": s["queries"], "page_class": s["page_class"]}
    subsets["TC"].update({"families": 200, "siblings_per_family": 8, "genres": 5, "queries_primary": 4800,
                          "queries_pilot_style": 4800, "strata_per_variant": {"table": 1600, "figure": 1600, "body": 1600}})
    return {
        "provenance": {
            "canonical_version": "2.0.0",
            "readme": ("v1.1 section (canonical v2.0.0). The frozen v1.0 sections above are byte-identical to "
                       "canonical v1.3.0. Descriptive robustness numbers for D1, D2 and template collapse: the "
                       "clean_jpeg blocks (R_J = corrupted / clean page stored as JPEG q85 like the corrupted "
                       "pages); confirmatory verdicts: the registered blocks; clean-page quality: the registered "
                       "analysis' clean block (lossless pages)."),
            "baseline_rule": "twenty-fourth note on PS-D.f (docs/paper/V1_1_PRESPEC.md, commit 3489f5b)",
            "stores": stores,
            "files": prov_files,
            "notes": ["twenty-third note on PS-D.f (7c0e752): Analysis 1",
                      "sixth note on PS-0.1d/PS-D.b (ee71cbe): label gate and strata",
                      "notes on PS-C.b (fce95f9, f7fd308): the author's query checks",
                      "twenty-fourth and twenty-fifth notes on PS-D.f (3489f5b, fe0bfdb): the clean-JPEG control"],
            "backbones": {"campaign_a": _summ_verification(_load(FILES["perquery_verification"])),
                          "jpeg_control": _summ_verification(_load(FILES["jpeg_control_perquery_verification"]))},
        },
        "subsets": subsets,
        "confirmatory": confirmatory,
        "analysis": {"registered": reg, "clean_jpeg": rjp},
        "jpeg_control": {"container_ratio": jc["container_ratio"],
                         "jina_batch_check": _load(FILES["jina_batch_check"]),
                         "backbone_max_abs_dev": jc["backbone_max_abs_dev"]},
        "strata": {"registered": _load(FILES["strata_registered"]),
                   "finslides_clean_jpeg": jc["finslides_strata_rebased"]},
        "c4_after_check": {"registered": _load(FILES["c4_after_check_registered"]),
                           "clean_jpeg": jc["C4_after_check_rebased"]},
        "label_gate": {sub: {k: v[k] for k in ("n_sample", "n_judged", "agreement_primary", "kappa_primary",
                                               "kappa_primary_ci95", "modes", "verdict") if k in v}
                       for sub, v in agree["subsets"].items()},
        "ws_c_checks": {"production": {"n": 100, "ok": 100, "ambiguous": 0, "wrong": 0,
                                       "record": "note on PS-C.b (fce95f9): no marks file; all 100 correct"},
                        "real_template": {"n": sum(mk.values()), **{f"n_{k}": v for k, v in sorted(mk.items())},
                                          "record": "second note on PS-C.b (f7fd308)"}},
        "figures": {"readability_points": points, "tc_curves": tc_curves(A, ctl)},
        "clustered_ci": {"v10_dissociation": v10_cc, "v11_legibility": legib},
    }
