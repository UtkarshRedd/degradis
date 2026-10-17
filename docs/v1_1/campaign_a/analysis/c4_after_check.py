"""C4 after the author's real-template check (second note on PS-C.b): the wrong query is dropped, and a
sensitivity also drops the ambiguous ones. Same statistic as analysis_v1_1.c4 (Spearman rho between the
fifteen rows' clean within-family accuracy on the synthetic set and on the FinSlides real-template star
pools; the twelve visual rows alone as a second view), exploratory bootstrap CI (B = 2,000). Output:
c4_after_check.json (same directory). CPU only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v1_1 as A  # noqa: E402

B = 2000
MARKS = A.REPO / "docs/v1_1/ws_c/review/marks/real_template_marks_revised_2026-09-30T03-25Z.json"


def main():
    marks = {m["qid"]: m["mark"] for m in json.loads(MARKS.read_text(encoding="utf-8"))["marks"]}
    wrong = sorted(q for q, v in marks.items() if v == "wrong")
    ambiguous = sorted(q for q, v in marks.items() if v == "ambiguous")
    prim = A.tc_meta()[0]
    rows = A.ALL15
    tc = {m: float(A.v11(m, A.TC, "clean", "wf_hit")[prim].mean()) for m in rows}
    idx, W = A.tc_primary_weights("v1_1|C4|TC", B, by_stratum=True)  # the draws used for C4 in analysis_v1_1
    tcb = {m: (A.v11(m, A.TC, "clean", "wf_hit")[idx] @ W) / idx.size for m in rows}
    rt_qids = [str(q) for q in A.pq11(A.V10[0], A.D2)["rt_qids"]]
    out = {"marks_file": MARKS.name, "wrong_dropped": wrong, "ambiguous": ambiguous, "variants": {}}
    for tag, drop in (("all_228_as_reported", set()), ("without_wrong", set(wrong)),
                      ("without_wrong_and_ambiguous", set(wrong) | set(ambiguous))):
        keep = np.array([q not in drop for q in rt_qids])
        n = int(keep.sum())
        rt = {m: float(A.pq11(m, A.D2)["rt_star_hit"][A.pq11(m, A.D2)["cidx"]["clean"]][keep].mean()) for m in rows}
        Wr = A.boot_W(f"v1_1|C4|RT|{tag}", [np.arange(n)], n, B)
        rtb = {m: (A.pq11(m, A.D2)["rt_star_hit"][A.pq11(m, A.D2)["cidx"]["clean"]][keep] @ Wr) / n for m in rows}
        b15 = [A.spearman([tcb[m][b] for m in rows], [rtb[m][b] for m in rows]) for b in range(B)]
        b12 = [A.spearman([tcb[m][b] for m in A.V12], [rtb[m][b] for m in A.V12]) for b in range(B)]
        out["variants"][tag] = {"n_queries": n,
                                "rho_15": A.spearman([tc[m] for m in rows], [rt[m] for m in rows]), "rho_15_ci95": A.pct_ci(b15),
                                "rho_12_visual": A.spearman([tc[m] for m in A.V12], [rt[m] for m in A.V12]), "rho_12_ci95": A.pct_ci(b12),
                                "RT_star_acc_clean": rt}
    (Path(__file__).resolve().parent / "c4_after_check.json").write_text(json.dumps(A.r6(out), indent=1), encoding="utf-8")
    for tag, v in out["variants"].items():
        print(f"{tag:28s} n={v['n_queries']}  rho15 {v['rho_15']:.3f} {[round(x, 3) for x in v['rho_15_ci95']]}"
              f"  rho12 {v['rho_12_visual']:.3f} {[round(x, 3) for x in v['rho_12_ci95']]}")


if __name__ == "__main__":
    main()
