"""Evidence-strata analyses that use the model-assigned labels, run as fixed by the sixth note on
PS-0.1d and PS-D.b (docs/paper/V1_1_PRESPEC.md, commit ee71cbe), after the author's review and gate:

  (i)  infovqa, PS-0.1 on the frozen v1.0 store: gate passed (kappa 0.927), so these are evidence labels.
  (ii) FinSlides (D2), exploratory and indicative: gate failed (kappa 0.598), labels stay model-assigned.
       The D1 contrasts of the twenty-third PS-D.f note with the FinSlides primary strata, plus a
       sensitivity on the 200 reviewed items with the author's labels.

Labels: docs/v1_1/labels/frozen/*_evidence_labels.jsonl (primary stratum = first label in the fixed
precedence). Per-query nDCG@5: the v1.0 cache (pq-1) and the Campaign A cache (pq11-1) via analysis_v1_1.
Bootstrap: queries resampled within stratum, B = 2,000, seeds from int(sha256(label)[:8], 16); percentile
95% CIs; stratum-label permutation p (2,000, +1 smoothing); exact sign-flip over the ten systems; BH-FDR
within each grid. Output: strata_labels_results.json (same directory). CPU only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v1_1 as A  # noqa: E402

B = 2000
LAB = A.REPO / "docs/v1_1/labels"


def load_labels(subset):
    out = {}
    for line in (LAB / "frozen" / f"{subset}_evidence_labels.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["qid"]] = r
    man = json.loads((LAB / "frozen/labels_manifest.json").read_text(encoding="utf-8"))
    prec = man["subsets"][subset]["run_manifest"]["precedence"]
    for r in out.values():
        derived = next((k for k in prec if k in (r["labels"] or [])), None)
        if derived != r["primary"]:
            raise SystemExit(f"{r['qid']}: frozen primary {r['primary']} != precedence-derived {derived}")
    return out, prec


def author_labels(subset):
    ex = json.loads(next((LAB / "review_marks").glob("evidence_review_marks_*.json")).read_text(encoding="utf-8"))
    return {r["qid"]: (r["model_labels"] if r["verdict"] == "correct" else r["author_labels"])
            for r in ex["items"] if r["subset"] == subset and r["verdict"] in ("correct", "wrong")}


def strata_contrast(get, models, idx_a, idx_b, conds, label, perm=True):
    """Fleet-mean R(a) - R(b) per condition with within-stratum bootstrap CIs, exact sign-flip over
    systems and a stratum-label permutation p. get(m, cond) -> per-query nDCG@5 vector."""
    Wa = A.boot_W(f"{label}|a", [np.arange(idx_a.size)], idx_a.size, B)
    Wb = A.boot_W(f"{label}|b", [np.arange(idx_b.size)], idx_b.size, B)
    pool = np.concatenate([idx_a, idx_b])
    if perm:
        g = A.gen(f"{label}|perm")
        P = np.zeros((B, pool.size))
        for k in range(B):
            P[k, g.permutation(pool.size)[: idx_a.size]] = 1.0
    out = {}
    for cond in conds:
        per, dsys, db, pst = {}, [], [], np.zeros(B)
        for m in models:
            x0, xc = get(m, "clean"), get(m, cond)
            ra, rab = A.ratio_boot(xc[idx_a], x0[idx_a], Wa)
            rb, rbb = A.ratio_boot(xc[idx_b], x0[idx_b], Wb)
            per[m] = {"R_a": ra, "R_b": rb, "dR": ra - rb}
            dsys.append(ra - rb)
            db.append(rab - rbb)
            if perm:
                with np.errstate(divide="ignore", invalid="ignore"):
                    pst += ((P @ xc[pool]) / (P @ x0[pool]) - ((1 - P) @ xc[pool]) / ((1 - P) @ x0[pool])) / len(models)
        dsys = np.array(dsys)
        d = float(dsys.mean())
        e = {"R_a": float(np.mean([v["R_a"] for v in per.values()])), "R_b": float(np.mean([v["R_b"] for v in per.values()])),
             "dR": d, "ci95": A.pct_ci(np.mean(db, axis=0)), "p_signflip_exact": A.signflip_exact(dsys),
             "n_systems_negative": int((dsys < 0).sum()), "n_systems": len(models), "per_system": per}
        if perm:
            pst = pst[np.isfinite(pst)]
            e["p_perm"] = (1 + int(np.sum(np.abs(pst) >= abs(d) - A.EPS))) / (pst.size + 1)
        out[cond] = e
    return out


def ladders(get, models, masks, corrs):
    res = {}
    for c in corrs:
        res[c] = {}
        for s in (1, 2, 3, 4):
            cond = f"{c}:{s}"
            res[c][f"s{s}"] = {k: float(np.mean([get(m, cond)[mk].mean() / get(m, "clean")[mk].mean() for m in models]))
                               for k, mk in masks.items() if mk.sum() > 0}
    return res


def infovqa():
    lab, prec = load_labels("infovqa")
    qids = A.pq10(A.V10[0], "infovqa")["qids"]
    if set(qids) != set(lab):
        raise SystemExit("infovqa qids differ between the v1.0 cache and the frozen labels")
    prim = np.array([lab[q]["primary"] for q in qids])
    get = lambda m, c: A.v10(m, "infovqa", c)
    idx = {k: np.flatnonzero(prim == k) for k in prec}
    conds = ["defocus_blur:2", "defocus_blur:3", "defocus_blur:4", "motion_blur:4"]
    res = {"strata_sizes": {k: int(v.size) for k, v in idx.items()},
           "clean_fleet_ndcg5": {k: float(np.mean([get(m, "clean")[v].mean() for m in A.V10])) for k, v in idx.items()}}
    res["figure_minus_text"] = strata_contrast(get, A.V10, idx["figure"], idx["text"], conds, "v1_1|IV|fig-text")
    res["map_minus_text"] = strata_contrast(get, A.V10, idx["map"], idx["text"], conds, "v1_1|IV|map-text", perm=False)
    res["visual_object_minus_text"] = strata_contrast(get, A.V10, idx["visual_object"], idx["text"], conds, "v1_1|IV|vo-text", perm=False)
    res["table_list_minus_text"] = strata_contrast(get, A.V10, idx["table_list"], idx["text"], conds, "v1_1|IV|tl-text", perm=False)
    q = A.bh({c: e["p_perm"] for c, e in res["figure_minus_text"].items()})
    for c in q:
        res["figure_minus_text"][c]["q_bh"] = q[c]
    # multi-labelled view (InfographicVQA convention: a query counts in every stratum it carries)
    mfig = np.array(["figure" in lab[q]["labels"] for q in qids])
    mtext = np.array(["text" in lab[q]["labels"] for q in qids])
    res["multilabel_figure_minus_text"] = {c: float(np.mean([get(m, c)[mfig].mean() / get(m, "clean")[mfig].mean()
                                                             - get(m, c)[mtext].mean() / get(m, "clean")[mtext].mean()
                                                             for m in A.V10])) for c in conds}
    res["multilabel_sizes"] = {"figure": int(mfig.sum()), "text": int(mtext.sum())}
    res["ladders"] = ladders(get, A.V10, {k: prim == k for k in prec}, ["defocus_blur", "motion_blur", "ink_bleed"])
    f = res["figure_minus_text"]
    res["prediction_b"] = {"figure_loses_more_at_s2": f["defocus_blur:2"]["dR"] < 0,
                           "s2_ci_excludes_0": f["defocus_blur:2"]["ci95"][1] < 0,
                           "text_retains_less_at_s4": f["defocus_blur:4"]["dR"] > 0,
                           "s4_ci_excludes_0": f["defocus_blur:4"]["ci95"][0] > 0}
    return res


def finslides():
    lab, prec = load_labels("realmmrag_finslides")
    qids = A.qids11(A.D2)
    if set(qids) != set(lab):
        raise SystemExit("FinSlides qids differ between the Campaign A cache and the frozen labels")
    prim = np.array([lab[q]["primary"] for q in qids])
    get = lambda m, c: A.v11(m, A.D2, c)
    it, ix, ic = (np.flatnonzero(prim == k) for k in ("table_cell", "body_text", "chart_figure_label"))
    res = {"strata_sizes": {k: int((prim == k).sum()) for k in prec},
           "clean_fleet_ndcg5": {k: float(np.mean([get(m, "clean")[prim == k].mean() for m in A.V10])) for k in prec if (prim == k).sum()},
           "label_status": "model-assigned (kappa 0.598 < 0.85): indicative only"}
    res["table_minus_text"] = strata_contrast(get, A.V10, it, ix, ["defocus_blur:3", "motion_blur:4"], "v1_1|D2|tab-text")
    grid = [f"{c}:{s}" for c in ("defocus_blur", "motion_blur") for s in (1, 2, 3, 4)]
    res["chart_minus_text"] = strata_contrast(get, A.V10, ic, ix, grid, "v1_1|D2|chart-text")
    res["chart_minus_table"] = strata_contrast(get, A.V10, ic, it, grid, "v1_1|D2|chart-table")
    # OCR difference-in-differences, chart - text
    did = {}
    for o in A.OCR3:
        for cond in A.OCR7_CORR:
            x0, xc = get(o, "clean"), get(o, cond)
            ocr = xc[ic].mean() / x0[ic].mean() - xc[ix].mean() / x0[ix].mean()
            vis = np.mean([get(m, cond)[ic].mean() / get(m, "clean")[ic].mean() - get(m, cond)[ix].mean() / get(m, "clean")[ix].mean()
                           for m in A.V10])
            did[f"{o}|{cond}"] = {"ocr_chart_minus_text": float(ocr), "v10_chart_minus_text": float(vis), "did": float(ocr - vis)}
    res["ocr_did_chart_minus_text"] = did
    pm = {f"table-text|{c}": e["p_perm"] for c, e in res["table_minus_text"].items()}
    pm.update({f"chart-text|{c}": e["p_perm"] for c, e in res["chart_minus_text"].items()})
    pm.update({f"chart-table|{c}": e["p_perm"] for c, e in res["chart_minus_table"].items()})
    res["q_bh"] = A.bh(pm)
    res["ladders"] = ladders(get, A.V10, {k: prim == k for k in prec}, ["defocus_blur", "motion_blur", "ink_bleed"])
    # sensitivity: the 200 reviewed items, model labels vs the author's labels, same queries
    auth = author_labels("realmmrag_finslides")
    pos = {q: i for i, q in enumerate(qids)}
    rev = np.array([pos[q] for q in auth])
    ap = np.array([next((k for k in prec if k in auth[q]), None) for q in auth])
    mp = prim[rev]
    sens = {}
    for tag, lab_arr in (("model_labels", mp), ("author_labels", ap)):
        e = {}
        for cond in ("defocus_blur:3", "motion_blur:4"):
            vals = []
            for m in A.V10:
                x0, xc = get(m, "clean")[rev], get(m, cond)[rev]
                t, x = lab_arr == "table_cell", lab_arr == "body_text"
                vals.append(xc[t].mean() / x0[t].mean() - xc[x].mean() / x0[x].mean())
            e[cond] = float(np.mean(vals))
        e["n_table"] = int((lab_arr == "table_cell").sum())
        e["n_text"] = int((lab_arr == "body_text").sum())
        e["n_chart"] = int((lab_arr == "chart_figure_label").sum())
        sens[tag] = e
    res["sensitivity_reviewed_200"] = sens
    return res


def main():
    out = {"note_ref": "sixth note on PS-0.1d and PS-D.b (commit ee71cbe)", "B": B,
           "infovqa": infovqa(), "realmmrag_finslides": finslides()}
    (Path(__file__).resolve().parent / "strata_labels_results.json").write_text(json.dumps(A.r6(out), indent=1), encoding="utf-8")
    print("written strata_labels_results.json")


if __name__ == "__main__":
    main()
