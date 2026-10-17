import json
from common import OUT, VIS10, DAMAGING
r = json.loads((OUT / "doclevel_results.json").read_text(encoding="utf-8"))
mac = r["macro_synthetic_fleet"]
print("== per-model gap (macro over 4 synthetic) with per-query bootstrap CI ==")
for lab in ["defocus_blur:3", "defocus_blur:4", "motion_blur:4", "ink_bleed:4", "bad_photocopy:4"]:
    e = mac[lab]
    n_pos = sum(1 for m in VIS10 if e["per_model_gap_max_ci"][m][0] > 0)
    n_neg = sum(1 for m in VIS10 if e["per_model_gap_max_ci"][m][1] < 0)
    print(f"{lab}: fleet gap {e['gap_max']:+.3f} {e['gap_max_ci']}, models with CI>0: {n_pos}/10, CI<0: {n_neg}/10")
    for m in VIS10:
        lo, hi = e["per_model_gap_max_ci"][m]
        print(f"    {m:40s} gap {e['per_model_gap_max'][m]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("== fleet absolute nDCG@5 (macro synthetic) page vs doc ==")
for lab in ["clean", "defocus_blur:3", "defocus_blur:4", "motion_blur:4", "ink_bleed:4"]:
    e = mac[lab]
    print(f"{lab:16s} page {e['page_ndcg5']:.3f}  doc(max) {e['doc_ndcg5_max']:.3f}")
print("== s2-s4 damaging gaps compact ==")
for t in DAMAGING:
    for s in (2, 3, 4):
        e = mac[f"{t}:{s}"]
        print(f"{t:14s} s{s}: R_page {e['R_page_ndcg5']:.3f} R_doc {e['R_doc_ndcg5_max']:.3f} gap {e['gap_max']:+.3f} CI [{e['gap_max_ci'][0]:+.3f}, {e['gap_max_ci'][1]:+.3f}] top2 {e['gap_top2']:+.3f} nosib {e['gap_nosib']:+.3f} sib_part {e['gap_sibling_part']:+.3f} pool_part {e['gap_pool_part']:+.3f} recall1 gap {e['gap_recall1_max']:+.3f}")
print("== shiftproject fleet, defocus s4 bootstrap (nDCG@5 gap) ==")
b = r["bootstrap"]["shiftproject"]["defocus_blur:4"]
print(b["gap_max"], "R_page_ci", b["R_page_ci"], "R_doc_ci", b["R_doc_max_ci"])
print("== mechanism pooled defocus s4 ==")
print(json.dumps(r["mechanism_fleet_vis10"]["defocus_blur:4"]["pooled_synthetic"], indent=1))
print("== verification totals ==")
tot = sum(v["n_cells"] for v in r["verification"].values()); print("cells", tot, "max dev ndcg5", max(v["max_dev_ndcg5"] for v in r["verification"].values()))
print("reindexed:", [(s, len(v["reindexed_cells"])) for s, v in r["verification"].items() if v["reindexed_cells"]])
