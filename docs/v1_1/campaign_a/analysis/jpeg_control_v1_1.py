"""The clean-JPEG control, carried out as fixed by the twenty-fourth note on PS-D.f
(docs/paper/V1_1_PRESPEC.md, commit 3489f5b) before any control cell existed. CPU only.

1. Per-query backbone for the 45 control cells (`clean_jpeg:1`, 15 rows x D1, D2, template
   collapse) of the control store, by the code of perquery_v1_1.process (trec_eval nDCG@5,
   D1 binarised, template-collapse within-family, FinSlides real-template pools); every cell's
   mean nDCG@5 must reproduce the stored value within 1e-9. Cache: <cache>/<model>/<subset>.npz.
2. Container ratio CR = mean at clean_jpeg:1 / mean at clean, per row and set, with a per-query
   bootstrap CI (2,000 resamples, one draw shared by the two cells): nDCG@5 over every query of
   the set (template collapse: resampled within family), and for template collapse also
   primary-phrasing within-family accuracy. The proxy of jpeg_path_check.py beside it.
3. Re-based analysis: analysis_v1_1.py's statistics, the FinSlides evidence strata
   (strata_labels.finslides) and C4 after the real-template check (c4_after_check.py's three
   variants) re-run by the same code and the same draws with every clean cell of D1, D2 and
   template collapse replaced by its clean-JPEG cell, i.e. R_J = corrupted / clean-JPEG; the v1.0
   side as stored. The decisions are compared with the registered ones.

Usage: jpeg_control_v1_1.py [--store results/v1_1_jpeg_control] [--cache DIR] [--out-dir DIR]
Outputs (--out-dir, default this directory): jpeg_control_perquery_verification.json,
jpeg_control_results.json (CR table, decisions compared, R_J summaries) and
analysis_results_rebased.json (the full re-based analysis, same layout as analysis_results.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_v1_1 as A  # noqa: E402
import perquery_v1_1 as P  # noqa: E402

CTL = "clean_jpeg:1"
SETS = [A.D1, A.D2, A.TC]
B = 2000
FIELDS = ("nd", "nd_bin", "wf_hit", "wf_rr", "wf_nd5", "wf_ntie", "rt_star_hit", "rt_star_ntie", "rt_family_hit",
          "rt_family_ntie")
C4_MARKS = A.REPO / "docs/v1_1/ws_c/review/marks/real_template_marks_revised_2026-09-30T03-25Z.json"


# ------------------------------------------------------------------ 1. backbone
def build_cache(store: Path, cache: Path) -> dict:
    rows = [json.loads(line) for line in (store / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    stored = {(r["model_id"], r["subset"]): float(r["metrics"]["ndcg@5"]) for r in rows if r["condition"] == CTL}
    want = {(m, s) for m in A.ALL15 for s in SETS}
    missing = sorted(want - set(stored))
    if missing:
        raise SystemExit(f"control store {store} lacks {len(missing)} cells, e.g. {missing[:3]}")
    P.STORE, P.OUT = store, cache  # process() reads and writes through these module globals (serial run)
    results = []
    t0 = time.perf_counter()
    for (m, s) in sorted(want, key=lambda k: (k[1] != A.TC, k)):
        res = P.process((m, s, [CTL], {CTL: stored[(m, s)]}))
        results.append(res)
        print(f"  {m:<45s} {s:<24s} |dev| {res['worst']:.2e}  [{time.perf_counter() - t0:.0f}s]", flush=True)
    worst = max(r["worst"] for r in results)
    try:
        where = str(store.relative_to(A.REPO)).replace("\\", "/")
    except ValueError:  # a store outside the repository (the identity test's stand-in)
        where = str(store)
    return {"version": P.VERSION, "store": where, "n_cells": len(results),
            "max_abs_dev_vs_store": worst, "tolerance": P.TOL, "pass": bool(worst <= P.TOL),
            "cells": [c for r in results for c in r["cells"]]}


def control_loader(cache: Path):
    @lru_cache(maxsize=None)
    def ctl(model: str, subset: str) -> dict:
        with np.load(cache / model.replace("/", "__") / f"{subset}.npz", allow_pickle=False) as z:
            if str(z["version"]) != P.VERSION or [str(c) for c in z["conds"]] != [CTL]:
                raise SystemExit(f"{model}/{subset}: unexpected control cache")
            d = {k: z[k] for k in z.files}
        d["qids"] = [str(q) for q in d["qids"]]
        return d
    return ctl


# ------------------------------------------------------------------ 2. container ratios
def container_ratios(ctl) -> dict:
    proxy = json.loads((HERE / "jpeg_path_check.json").read_text(encoding="utf-8"))["container_ratio"]
    idx, Wtc = A.tc_primary_weights("v1_1|jpegctl|CR|TC-primary", B)
    _, fam, _, _ = A.tc_meta()
    out = {}
    for s in SETS:
        n = len(A.qids11(s))
        groups = A.groups_of(fam, np.arange(n)) if s == A.TC else [np.arange(n)]
        W = A.boot_W(f"v1_1|jpegctl|CR|{s}", groups, n, B)
        for m in A.ALL15:
            x0, xj = A.v11(m, s, "clean"), ctl(m, s)["nd"][0].astype(np.float64)
            if ctl(m, s)["qids"] != A.qids11(s):
                raise SystemExit(f"{m}/{s}: control qids differ from Campaign A")
            pt, bs = A.ratio_boot(xj, x0, W)
            e = {"clean_ndcg5": float(x0.mean()), "clean_jpeg_ndcg5": float(xj.mean()), "CR": pt, "CR_ci95": A.pct_ci(bs),
                 "proxy_CR": (proxy.get(m) or {}).get(s)}
            if s == A.TC:
                a0 = A.v11(m, s, "clean", "wf_hit")[idx]
                aj = ctl(m, s)["wf_hit"][0].astype(np.float64)[idx]
                ap, ab = A.ratio_boot(aj, a0, Wtc)
                e.update({"clean_withinfamily_acc": float(a0.mean()), "clean_jpeg_withinfamily_acc": float(aj.mean()),
                          "CR_withinfamily_acc": ap, "CR_withinfamily_acc_ci95": A.pct_ci(ab),
                          "acc_diff_pts": 100 * float(aj.mean() - a0.mean()),
                          "acc_diff_pts_ci95": [100 * x for x in A.pct_ci(((aj - a0) @ Wtc) / idx.size)]})
            out.setdefault(m, {})[s] = e
        del W
    return out


# ------------------------------------------------------------------ 3. re-based analysis
def install_rebase(ctl):
    """Every later call of A.pq11 (and so A.v11, and every script importing A) sees the clean-JPEG
    cell in place of the clean cell on D1, D2 and template collapse."""
    orig = A.pq11

    @lru_cache(maxsize=None)
    def pq11_rebased(model: str, subset: str) -> dict:
        d = dict(orig(model, subset))
        if subset not in SETS:
            return d
        c = ctl(model, subset)
        if c["qids"] != d["qids"]:
            raise SystemExit(f"{model}/{subset}: control qids differ from Campaign A")
        if "rt_qids" in d and [str(q) for q in c["rt_qids"]] != [str(q) for q in d["rt_qids"]]:
            raise SystemExit(f"{model}/{subset}: control real-template qids differ")
        i = d["cidx"]["clean"]
        for k in FIELDS:
            if k in d:
                arr = np.array(d[k], copy=True)
                arr[i] = c[k][0]
                d[k] = arr
        return d

    A.pq11 = pq11_rebased


def run_analysis() -> dict:
    """analysis_v1_1.main's steps and decision rules, returned instead of written."""
    t0 = time.perf_counter()
    Wd = {sub: A.boot_W(f"v1_1|expl|{sub}", [np.arange(len(A.qids11(sub)))], len(A.qids11(sub)), A.B_EXPL) for sub in A.HARD}
    R = {"meta": {"note_ref": "docs/paper/V1_1_PRESPEC.md, twenty-fourth note on PS-D.f (commit 3489f5b): the "
                              "twenty-third note's analysis with every clean cell of D1, D2 and template collapse "
                              "replaced by its clean-JPEG cell (R_J); v1.0 as stored",
                  "B_confirmatory": A.B_CONF, "B_exploratory": A.B_EXPL, "B_signflip_mc": A.B_FLIP}}
    steps = [("clean", A.descriptive_clean), ("type_tables", lambda: A.type_tables(Wd)),
             ("per_system", lambda: A.per_system_summary(Wd)), ("monotonicity", A.monotonicity),
             ("R_above_one", A.r_above_one), ("DH1", A.dh1), ("DH2", A.dh2), ("C1", A.c1), ("C2", A.c2)]
    for name, fn in steps:
        R[name] = fn()
        print(f"  rebased {name} done [{time.perf_counter() - t0:.0f}s]", flush=True)
    R["holm_D"] = A.holm({"DH1": R["DH1"]["primary_V10"]["p_signflip_exact"], "DH2": R["DH2"]["iut"]["p"]}, 2)
    R["holm_C"] = A.holm({"C1": R["C1"]["iut"]["p"], "C2": R["C2"]["p_signflip_exact"]}, 2)
    R["decisions"] = {
        "DH1": bool(R["DH1"]["decision_inputs"]["delta_negative"] and R["DH1"]["decision_inputs"]["ci_excludes_0"]
                    and R["holm_D"]["DH1"] < 0.05),
        "DH2": bool(R["DH2"]["iut"]["both_negative_ci_excluding_0"] and R["holm_D"]["DH2"] < 0.05),
        "C1": bool(R["C1"]["iut"]["all_positive_ci_excluding_0"] and R["holm_C"]["C1"] < 0.05),
        "C2": bool(R["C2"]["statistic_mean_diff_pts"] > 0 and R["C2"]["ci95"][0] > 0 and R["holm_C"]["C2"] < 0.05)}
    for name, fn in (("C3", A.c3), ("C4", A.c4), ("DH3_DH4", A.dh3_dh4), ("DH6", lambda: A.dh6(Wd)),
                     ("legibility", A.legibility), ("ocr_vs_visual", A.ocr_vs_visual), ("H1_hard", lambda: A.h1_hard(Wd)),
                     ("TC_ladders", A.tc_corpus_vs_family)):
        R[name] = fn()
        print(f"  rebased {name} done [{time.perf_counter() - t0:.0f}s]", flush=True)
    R["not_tested"] = {"DH5": "Campaign A embedded only D2's level-0 query text; no score exists for rephrased levels",
                       "DH7": "D3 (MMDocIR financial) was not part of Campaign A",
                       "DH3_D3_half": "D3 not run",
                       "label_stratified_infovqa_finslides": "wait for the author's review and the kappa gate (PS-0.1d, PS-D.b)"}
    return R


def c4_after_check_variants() -> dict:
    """c4_after_check.py's three variants, same code and draws (re-based through A.pq11)."""
    marks = {m["qid"]: m["mark"] for m in json.loads(C4_MARKS.read_text(encoding="utf-8"))["marks"]}
    wrong = sorted(q for q, v in marks.items() if v == "wrong")
    ambiguous = sorted(q for q, v in marks.items() if v == "ambiguous")
    prim = A.tc_meta()[0]
    rows = A.ALL15
    tc = {m: float(A.v11(m, A.TC, "clean", "wf_hit")[prim].mean()) for m in rows}
    idx, W = A.tc_primary_weights("v1_1|C4|TC", 2000, by_stratum=True)
    tcb = {m: (A.v11(m, A.TC, "clean", "wf_hit")[idx] @ W) / idx.size for m in rows}
    rt_qids = [str(q) for q in A.pq11(A.V10[0], A.D2)["rt_qids"]]
    out = {"marks_file": C4_MARKS.name, "variants": {}}
    for tag, drop in (("all_228_as_reported", set()), ("without_wrong", set(wrong)),
                      ("without_wrong_and_ambiguous", set(wrong) | set(ambiguous))):
        keep = np.array([q not in drop for q in rt_qids])
        n = int(keep.sum())
        rt = {m: float(A.pq11(m, A.D2)["rt_star_hit"][A.pq11(m, A.D2)["cidx"]["clean"]][keep].mean()) for m in rows}
        Wr = A.boot_W(f"v1_1|C4|RT|{tag}", [np.arange(n)], n, 2000)
        rtb = {m: (A.pq11(m, A.D2)["rt_star_hit"][A.pq11(m, A.D2)["cidx"]["clean"]][keep] @ Wr) / n for m in rows}
        b15 = [A.spearman([tcb[m][b] for m in rows], [rtb[m][b] for m in rows]) for b in range(2000)]
        b12 = [A.spearman([tcb[m][b] for m in A.V12], [rtb[m][b] for m in A.V12]) for b in range(2000)]
        out["variants"][tag] = {"n_queries": n,
                                "rho_15": A.spearman([tc[m] for m in rows], [rt[m] for m in rows]), "rho_15_ci95": A.pct_ci(b15),
                                "rho_12_visual": A.spearman([tc[m] for m in A.V12], [rt[m] for m in A.V12]),
                                "rho_12_ci95": A.pct_ci(b12)}
    return out


def compare_decisions(reg: dict, reb: dict) -> dict:
    out = {}
    for k in ("DH1", "DH2", "C1", "C2"):
        out[k] = {"registered": reg["decisions"][k], "rebased": reb["decisions"][k],
                  "same": reg["decisions"][k] == reb["decisions"][k]}
    out["holm_D"] = {"registered": reg["holm_D"], "rebased": reb["holm_D"]}
    out["holm_C"] = {"registered": reg["holm_C"], "rebased": reb["holm_C"]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", type=Path, default=A.REPO / "results" / "v1_1_jpeg_control")
    ap.add_argument("--cache", type=Path, default=A.REPO / "data_cache" / "perquery_cache_v1_1_jpegctl")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    ver = build_cache(args.store.resolve(), args.cache.resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "jpeg_control_perquery_verification.json").write_text(json.dumps(ver, indent=1), encoding="utf-8")
    if not ver["pass"]:
        print(f"backbone FAILED: max |dev| {ver['max_abs_dev_vs_store']:.3e}")
        return 1
    ctl = control_loader(args.cache.resolve())
    out = {"note_ref": "docs/paper/V1_1_PRESPEC.md, twenty-fourth note on PS-D.f (commit 3489f5b)",
           "control_store": ver["store"], "backbone_max_abs_dev": ver["max_abs_dev_vs_store"],
           "container_ratio": container_ratios(ctl)}
    print(f"  container ratios done [{time.perf_counter() - t0:.0f}s]", flush=True)
    registered = json.loads((HERE / "analysis_results.json").read_text(encoding="utf-8"))
    install_rebase(ctl)
    reb = run_analysis()
    out["decisions_compared"] = compare_decisions(registered, reb)
    out["finslides_strata_rebased"] = __import__("strata_labels").finslides()
    out["C4_after_check_rebased"] = c4_after_check_variants()
    (args.out_dir / "analysis_results_rebased.json").write_text(json.dumps(A.r6(reb), indent=1), encoding="utf-8")
    (args.out_dir / "jpeg_control_results.json").write_text(json.dumps(A.r6(out), indent=1), encoding="utf-8")
    print(f"written jpeg_control_results.json + analysis_results_rebased.json [{time.perf_counter() - t0:.0f}s]")
    print(json.dumps(A.r6(out["decisions_compared"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
