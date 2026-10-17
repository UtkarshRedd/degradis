"""POST-HOC diagnostic (not in the twenty-third note; added after the results showed R > 1
at mild severities on D1/D2): the clean condition reads the lossless corpus PNGs, every
corrupted condition reads a JPEG q85 shard (runner.py; pod_build_shards.sh). If a row is
sensitive to the JPEG round trip itself, its R carries a constant factor that is not
corruption damage.

Proxy for "clean through the JPEG path": J = the mean nDCG@5 of two near-identity rungs,
bad_photocopy s2 and shadow_lighting s2 (held-out dCER 0.002 and 0.005 on the v1.0 panel;
v1.0 fleet R 1.000 for both), available for all twelve visual rows. Reported:
  container ratio  CR = nDCG(J) / nDCG(clean), per row and subset, v1.0 and v1.1
  R_J(c)           = nDCG(c) / nDCG(J): the key results re-baselined on the JPEG path
Descriptive and post hoc; it decides nothing. A true clean-JPEG control needs one GPU pass
(the clean pages through the same q85 round trip). Output: jpeg_path_check.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_v1_1 as A  # noqa: E402

J = ["bad_photocopy:2", "shadow_lighting:2"]


def nd11(m, s, c):
    return float(A.v11(m, s, c).mean())


def nd10(m, s, c):
    return float(A.v10(m, s, c).mean())


def main():
    out = {"definition": __doc__.strip().splitlines()[0], "J_conditions": J}
    cr = {}
    for m in A.V12:
        e = {}
        for s in A.HARD + [A.TC]:
            e[s] = np.mean([nd11(m, s, c) for c in J]) / nd11(m, s, "clean")
        v = [np.mean([nd10(m, s, c) for c in J]) / nd10(m, s, "clean") for s in A.V10_SUBS]
        e["v10_median"], e["v10_min"], e["v10_max"] = float(np.median(v)), float(np.min(v)), float(np.max(v))
        cr[m] = e
    out["container_ratio"] = cr

    def RJ11(m, s, c):
        return nd11(m, s, c) / np.mean([nd11(m, s, j) for j in J])

    def RJ10(m, s, c):
        return nd10(m, s, c) / np.mean([nd10(m, s, j) for j in J])

    # D-H1 on the JPEG path
    d4 = "defocus_blur:4"
    hard = {m: np.mean([RJ11(m, s, d4) for s in A.HARD]) for m in A.V10}
    v10 = {m: np.mean([RJ10(m, s, d4) for s in A.V10_SUBS]) for m in A.V10}
    d = np.array([hard[m] - v10[m] for m in A.V10])
    out["DH1_on_jpeg_path"] = {"hard_fleet_RJ": float(np.mean(list(hard.values()))), "v10_fleet_RJ": float(np.mean(list(v10.values()))),
                               "delta": float(d.mean()), "p_signflip_exact": A.signflip_exact(d), "n_negative": int((d < 0).sum())}
    # per-type s4 drops on the JPEG path (hard split, V10)
    out["s4_drop_pct_on_jpeg_path"] = {c: 100 * (1 - float(np.mean([RJ11(m, s, f"{c}:4") for m in A.V10 for s in A.HARD])))
                                       for c in A.CORRS}
    out["s4_drop_pct_v10_on_jpeg_path"] = {c: 100 * (1 - float(np.mean([RJ10(m, s, f"{c}:4") for m in A.V10 for s in A.V10_SUBS])))
                                           for c in A.CORRS}
    # league (flat mean over the 48 conditions; J rungs excluded from the mean) and D-H6 on the JPEG path
    conds = [c for c in A.COND48 if c not in J]
    lh = {m: float(np.mean([RJ11(m, s, c) for s in A.HARD for c in conds])) for m in A.V10}
    lv = {m: float(np.mean([RJ10(m, s, c) for s in A.V10_SUBS for c in conds])) for m in A.V10}
    out["league_flat_RJ"] = {"hard": lh, "v10": lv, "rho": A.spearman([lh[m] for m in A.V10], [lv[m] for m in A.V10]),
                             "hard_rank": sorted(lh, key=lambda m: -lh[m]), "v10_rank": sorted(lv, key=lambda m: -lv[m])}
    # the v1.0 H1 contrasts on the JPEG path
    h1 = {}
    for a, b, k in (("vidore/colqwen2-v1.0", "MrLight/dse-qwen2-2b-mrl-v1", "colqwen2_minus_dse"),
                    ("vidore/colqwen2-v1.0", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "colqwen2_minus_gme"),
                    ("jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single", "jina_multi_minus_single")):
        h1[k] = {"hard_pts": 100 * (np.mean([RJ11(a, s, c) for s in A.HARD for c in conds])
                                    - np.mean([RJ11(b, s, c) for s in A.HARD for c in conds])),
                 "v10_pts": 100 * (np.mean([RJ10(a, s, c) for s in A.V10_SUBS for c in conds])
                                   - np.mean([RJ10(b, s, c) for s in A.V10_SUBS for c in conds]))}
    out["H1_on_jpeg_path"] = h1
    # how much of the hard split's mild-rung "gain" disappears on the JPEG path
    out["fleet_s1_R_hard"] = {"on_clean": float(np.mean([nd11(m, s, f"{c}:1") / nd11(m, s, "clean") for m in A.V10 for s in A.HARD for c in A.CORRS])),
                              "on_jpeg_path": float(np.mean([RJ11(m, s, f"{c}:1") for m in A.V10 for s in A.HARD for c in A.CORRS]))}
    (Path(__file__).resolve().parent / "jpeg_path_check.json").write_text(json.dumps(A.r6(out), indent=1), encoding="utf-8")
    print(json.dumps(A.r6(out), indent=1)[:6000])


if __name__ == "__main__":
    main()
