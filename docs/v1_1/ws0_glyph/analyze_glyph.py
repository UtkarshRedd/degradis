"""PS-0.4 step 4: within-subset slope of per-query blur loss on the gold page's glyph covariate
(CPU, about a minute).  Proposed pre-specification: docs/v1_1/PRESPEC_ADDENDA_PROPOSED.md, PS-0.4a.

Unit: query q of subset s with its single gold page g(q).
  loss      L_mq(c) = nDCG@5_m(q, clean) - nDCG@5_m(q, c), c in {defocus_blur:3, defocus_blur:4}
            (positive = damage; the frozen per-query scores of compute_per_query.py)
  covariate x_q = log2(median word-box height, px) of g(q), tiled docTR view (primary);
            secondary: share of words < 12 px (tiled); linear median height (tiled); log2 median
            height from the whole-page calibration view. Queries whose gold page has < 5 kept
            words are excluded and counted.
  slopes    per subset: OLS slope of L on x (with intercept); pooled: the within (subset fixed
            effects) estimator over all ten subsets; macro: equal-subset-weight mean of the
            per-subset slopes (the project's weighting convention), reported alongside.
  fleet     mean over the visual-10 of each system's slope; every row is also reported alone,
            OCR rows never pooled with visual rows.
  CIs       per-query bootstrap, queries resampled with replacement within subset, the same
            resample for every system and both conditions (paired); B = 2,000, seed 20260925,
            percentile 95%; page-cluster bootstrap (gold pages resampled within subset) as a
            sensitivity.
Prediction checks (PS-0.4): (P1) negative fleet-mean slope with the CI excluding 0 in every subset
with more than 100 pages (all but tabfquad); (P2) Spearman rho between the per-subset fleet-mean
slope and the per-subset fleet-mean R at the same rung over those nine subsets (R over all queries of
the subset, i.e. the store's relative robustness, held fixed; only the slopes are resampled for its CI);
the ordering "matches" the fragility ranking if rho >= 0.60 (more fragile subset, steeper negative slope).

  python analyze_glyph.py                       # real run (requires page_glyph.csv for all pages)
  python analyze_glyph.py --dry-run-synthetic   # code test on SYNTHETIC covariates (not data)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_glyph import (HERE, PER_QUERY_DIR, SEED, TARGET_CONDITIONS, V10_SUBSETS, VIS10,  # noqa: E402
                          sha256_file, write_json)

import numpy as np  # noqa: E402

PRED_SUBSETS = [s for s in V10_SUBSETS if s != "tabfquad"]   # subsets with > 100 pages
RHO_MATCH = 0.60
COVARIATES = {  # name -> (csv column, transform, expected sign of the loss slope)
    "log2_median_h_tiled": ("tiled_median_h_px", "log2", -1),
    "share_lt12_tiled": ("tiled_share_lt12", "id", +1),
    "median_h_px_tiled": ("tiled_median_h_px", "id", -1),
    "log2_median_h_page": ("page_median_h_px", "log2", -1),
}
PRIMARY = "log2_median_h_tiled"


def load_covariates(path: Path, name: str) -> dict[tuple[str, str], float]:
    col, tr, _ = COVARIATES[name]
    view = col.split("_", 1)[0]
    out = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get(f"{view}_valid") != "1" or r[col] == "":
                continue
            v = float(r[col])
            out[(r["subset"], r["image_id"])] = math.log2(v) if tr == "log2" else v
    return out


def synthetic_covariates(name: str) -> dict[tuple[str, str], float]:
    """DRY RUN ONLY: a seeded random covariate per gold page (no relation to any measurement)."""
    rng = np.random.default_rng(12345)
    out = {}
    for s in V10_SUBSETS:
        with np.load(PER_QUERY_DIR / f"{s}.npz") as z:
            for g in sorted(set(z["gold"].tolist())):
                out[(s, g)] = float(rng.normal(4.5, 0.4)) if "share" not in name else float(rng.beta(1, 30))
    return out


def load_subset(s: str):
    with np.load(PER_QUERY_DIR / f"{s}.npz") as z:
        scores, qids, gold = z["scores"], z["qids"].tolist(), z["gold"].tolist()
    cells = json.loads((PER_QUERY_DIR / f"{s}.json").read_text(encoding="utf-8"))
    idx = {(c["model_id"], c["condition"]): i for i, c in enumerate(cells)}
    return scores, qids, gold, idx


def count_weights(rng, n: int, B: int, units: np.ndarray | None = None) -> np.ndarray:
    """(B, n) resampling weights: per-query (units None) or per cluster (units = cluster index per query)."""
    if units is None:
        draws = rng.integers(0, n, size=(B, n))
        return np.bincount((draws + (np.arange(B) * n)[:, None]).ravel(), minlength=B * n).reshape(B, n).astype(float)
    k = int(units.max()) + 1
    draws = rng.integers(0, k, size=(B, k))
    wc = np.bincount((draws + (np.arange(B) * k)[:, None]).ravel(), minlength=B * k).reshape(B, k).astype(float)
    return wc[:, units]


def moments(W: np.ndarray, x: np.ndarray, L: np.ndarray):
    """Weighted within-subset cross-products: (Cxx (B,), CxL (B, M)) with W (B, n), x (n,), L (n, M)."""
    N = W.sum(axis=1)
    Sx, Sxx = W @ x, W @ (x * x)
    SL, SxL = W @ L, W @ (x[:, None] * L)
    return Sxx - Sx * Sx / N, SxL - (Sx / N)[:, None] * SL


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Spearman rho of (R, k) arrays (average ranks)."""
    from scipy.stats import rankdata

    ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
    ra -= ra.mean(axis=-1, keepdims=True)
    rb -= rb.mean(axis=-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra * ra).sum(-1) * (rb * rb).sum(-1))


def ci(v: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def analyse(cov: dict, B: int, cluster: bool, systems_filter=None) -> dict:
    rng = np.random.default_rng(SEED)
    excluded = {}
    # --- assemble per subset
    data, full_scores = {}, {}
    for s in V10_SUBSETS:
        scores, qids, gold, idx = load_subset(s)
        keep = np.array([(s, g) in cov for g in gold])
        excluded[s] = {"n_queries": len(qids), "n_excluded_no_covariate": int((~keep).sum())}
        x = np.array([cov[(s, g)] for g, k in zip(gold, keep) if k], dtype=float)
        pages = np.unique(np.array(gold)[keep], return_inverse=True)[1]
        data[s] = (scores[:, keep], x, pages, idx)
        full_scores[s] = (scores, idx)  # P2 comparator uses ALL queries of the subset (= the store's R)
    systems = sorted({m for s in data for (m, c) in data[s][3]})
    if systems_filter:
        systems = [m for m in systems if m in systems_filter]
    # --- one resample per subset, shared by every system and condition
    W = {s: count_weights(rng, data[s][1].size, B, data[s][2] if cluster else None) for s in V10_SUBSETS}
    res = {"systems": {}, "fleet": {}, "B": B, "resampling": "page-cluster" if cluster else "per-query",
           "excluded": excluded}
    for c in TARGET_CONDITIONS:
        pts, boots = {}, {}
        for m in systems:
            sub_pt, sub_bt, R_pt, cxx_pt, cxl_pt, cxx_bt, cxl_bt = {}, {}, {}, 0.0, 0.0, 0.0, 0.0
            for s in V10_SUBSETS:
                scores, x, _pages, idx = data[s]
                if (m, "clean") not in idx or (m, c) not in idx or x.size < 3:
                    continue
                clean, corr = scores[idx[(m, "clean")]], scores[idx[(m, c)]]
                L = (clean - corr)[:, None]
                one = np.ones((1, x.size))
                cxx0, cxl0 = moments(one, x, L)
                cxxb, cxlb = moments(W[s], x, L)
                sub_pt[s] = float(cxl0[0, 0] / cxx0[0]) if cxx0[0] > 0 else float("nan")
                sub_bt[s] = cxlb[:, 0] / cxxb
                R_pt[s] = float(corr.mean() / clean.mean()) if clean.mean() > 0 else float("nan")
                cxx_pt += cxx0[0]; cxl_pt += cxl0[0, 0]; cxx_bt = cxx_bt + cxxb; cxl_bt = cxl_bt + cxlb[:, 0]
            if not sub_pt:
                continue
            fe_pt, fe_bt = cxl_pt / cxx_pt, cxl_bt / cxx_bt
            macro_pt = float(np.mean([sub_pt[s] for s in sub_pt]))
            macro_bt = np.mean(np.stack([sub_bt[s] for s in sub_pt]), axis=0)
            pts[m] = {"per_subset": sub_pt, "R": R_pt, "fe": float(fe_pt), "macro": macro_pt,
                      "subsets": sorted(sub_pt)}
            boots[m] = {"per_subset": sub_bt, "fe": fe_bt, "macro": macro_bt}
            res["systems"].setdefault(m, {})[c] = {
                "n_subsets": len(sub_pt),
                "fe_slope": {"point": float(fe_pt), "ci95": ci(fe_bt)},
                "macro_slope": {"point": macro_pt, "ci95": ci(macro_bt)},
                "per_subset_slope": {s: {"point": sub_pt[s], "ci95": ci(sub_bt[s])} for s in sub_pt},
                "per_subset_R_covariate_queries": R_pt,
            }
        fleet = [m for m in VIS10 if m in pts and set(pts[m]["subsets"]) == set(V10_SUBSETS)]
        if len(fleet) != len(VIS10):
            res["fleet"][c] = {"error": f"visual-10 incomplete for {c}: {sorted(set(VIS10) - set(fleet))}"}
            continue
        f_sub_pt = {s: float(np.mean([pts[m]["per_subset"][s] for m in fleet])) for s in V10_SUBSETS}
        f_sub_bt = {s: np.mean(np.stack([boots[m]["per_subset"][s] for m in fleet]), axis=0) for s in V10_SUBSETS}
        # fragility comparator: visual-10 mean of per-system R over ALL queries of the subset (the store's
        # relative_robustness_ndcg5), held fixed across resamples (only the slopes are resampled)
        f_R_pt = {}
        for s in V10_SUBSETS:
            sc, ix = full_scores[s]
            f_R_pt[s] = float(np.mean([sc[ix[(m, c)]].mean() / sc[ix[(m, "clean")]].mean() for m in fleet]))
        f_fe_bt = np.mean(np.stack([boots[m]["fe"] for m in fleet]), axis=0)
        f_ma_bt = np.mean(np.stack([boots[m]["macro"] for m in fleet]), axis=0)
        r_fixed = np.array([[f_R_pt[s] for s in PRED_SUBSETS]])
        rho_pt = float(spearman(np.array([[f_sub_pt[s] for s in PRED_SUBSETS]]), r_fixed)[0])
        rho_bt = spearman(np.stack([f_sub_bt[s] for s in PRED_SUBSETS], axis=1), np.repeat(r_fixed, B, axis=0))
        p1 = {s: {"point": f_sub_pt[s], "ci95": ci(f_sub_bt[s]),
                  "negative_ci_excludes_0": bool(ci(f_sub_bt[s])[1] < 0)} for s in V10_SUBSETS}
        res["fleet"][c] = {
            "systems": fleet,
            "fe_slope": {"point": float(np.mean([pts[m]["fe"] for m in fleet])), "ci95": ci(f_fe_bt)},
            "macro_slope": {"point": float(np.mean([pts[m]["macro"] for m in fleet])), "ci95": ci(f_ma_bt)},
            "per_subset_slope": p1,
            "per_subset_fleet_R_all_queries": {s: {"point": f_R_pt[s]} for s in V10_SUBSETS},
            "P1_subsets_negative_with_ci": sum(p1[s]["negative_ci_excludes_0"] for s in PRED_SUBSETS),
            "P1_holds": all(p1[s]["negative_ci_excludes_0"] for s in PRED_SUBSETS),
            "P2_spearman_slope_vs_R": {"point": rho_pt, "ci95": ci(rho_bt), "n_subsets": len(PRED_SUBSETS),
                                       "threshold": RHO_MATCH, "holds": bool(rho_pt >= RHO_MATCH)},
        }
    return res


def fmt(d: dict, scale: float = 100.0) -> str:
    return f"{d['point'] * scale:+.2f} [{d['ci95'][0] * scale:+.2f}, {d['ci95'][1] * scale:+.2f}]"


def report(results: dict, dry: bool) -> str:
    L = []
    if dry:
        L.append("# DRY RUN ON SYNTHETIC COVARIATES — NOT DATA\n")
        L.append("The covariate below is seeded random noise per gold page. This file only shows that the "
                 "analysis code runs end to end on the real frozen per-query scores. No number here is a result.\n")
    else:
        L.append("# PS-0.4 fine-glyph covariate — results\n")
    L.append(f"Generated {results['meta']['generated']}; covariate file sha256 {results['meta']['covariate_sha256']}.\n")
    L.append("Slopes are nDCG@5 loss points (x100) per unit of covariate (per doubling of type size for log2 "
             "covariates). Loss = clean - corrupted, so a negative slope on type size means smaller type loses more.\n")
    for cov_name, per in results["covariates"].items():
        for mode, r in per.items():
            L.append(f"## {cov_name} — {r['resampling']} bootstrap (B = {r['B']})\n")
            for c, f in r["fleet"].items():
                if "error" in f:
                    L.append(f"- {c}: {f['error']}")
                    continue
                L.append(f"### {c} (visual-10 fleet)\n")
                L.append(f"- pooled FE slope {fmt(f['fe_slope'])}; equal-subset macro {fmt(f['macro_slope'])}")
                L.append(f"- P1: {f['P1_subsets_negative_with_ci']}/{len(PRED_SUBSETS)} subsets negative with CI "
                         f"excluding 0 -> {'holds' if f['P1_holds'] else 'fails'}")
                p2 = f["P2_spearman_slope_vs_R"]
                L.append(f"- P2: Spearman rho(slope, R) = {p2['point']:+.2f} [{p2['ci95'][0]:+.2f}, {p2['ci95'][1]:+.2f}] "
                         f"over {p2['n_subsets']} subsets -> {'holds' if p2['holds'] else 'fails'} (threshold {RHO_MATCH})\n")
                L.append("| subset | fleet slope [95% CI] | fleet R |")
                L.append("|---|---|---:|")
                for s in V10_SUBSETS:
                    L.append(f"| {s} | {fmt(f['per_subset_slope'][s])} | {f['per_subset_fleet_R_all_queries'][s]['point']:.3f} |")
                L.append("")
            if mode == "per_query":
                L.append("#### Per system (pooled FE slope, loss points per unit)\n")
                L.append("| system | " + " | ".join(TARGET_CONDITIONS) + " |")
                L.append("|---|" + "---|" * len(TARGET_CONDITIONS))
                for m, byc in sorted(r["systems"].items()):
                    L.append(f"| {m} | " + " | ".join(fmt(byc[c]['fe_slope']) if c in byc else "-"
                                                     for c in TARGET_CONDITIONS) + " |")
                L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--covariates", type=Path, default=HERE / "page_glyph.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--dry-run-synthetic", action="store_true", help="SYNTHETIC covariates; writes DRYRUN_* files")
    ap.add_argument("--no-cluster", action="store_true", help="skip the page-cluster sensitivity")
    args = ap.parse_args(argv)

    ver = json.loads((HERE / "verification_per_query.json").read_text(encoding="utf-8"))
    if not ver.get("pass"):
        raise SystemExit("per-query pipeline did not reproduce the store; refusing to analyse")
    results = {"meta": {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "dry_run_synthetic": args.dry_run_synthetic, "seed": SEED,
                        "covariate_sha256": None if args.dry_run_synthetic else sha256_file(args.covariates),
                        "script_sha256": sha256_file(Path(__file__)),
                        "per_query_verification": {k: ver[k] for k in ("n_cells", "max_abs_dev", "pass")}},
               "covariates": {}}
    for name in COVARIATES:
        cov = synthetic_covariates(name) if args.dry_run_synthetic else load_covariates(args.covariates, name)
        results["covariates"][name] = {"per_query": analyse(cov, args.boot, cluster=False)}
        if name == PRIMARY and not args.no_cluster:
            results["covariates"][name]["page_cluster"] = analyse(cov, args.boot, cluster=True)
        print(f"[{name}] done", flush=True)
    prefix = "DRYRUN_" if args.dry_run_synthetic else ""
    write_json(args.out_dir / f"{prefix}glyph_results.json", results)
    (args.out_dir / f"{prefix}glyph_report.md").write_text(report(results, args.dry_run_synthetic), encoding="utf-8")
    print(f"wrote {args.out_dir / (prefix + 'glyph_results.json')} and the report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
