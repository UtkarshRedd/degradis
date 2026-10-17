# Clean-JPEG control: results (2026-09-30)

Design and use fixed before any cell existed: twenty-fourth note on PS-D.f (`3489f5b`); the jina-v4 page-batch fix:
twenty-fifth note (`fe0bfdb`, wording `3d8d501`). Analysis: `jpeg_control_v1_1.py` (`5c95e85`; identity test on a
stand-in store: 0 differences in 3,885 leaves). Outputs in this directory: `jpeg_control_results.json` (container
ratios, decisions compared, FinSlides strata and C4 re-based), `analysis_results_rebased.json` (the whole
twenty-third-note analysis re-based, same layout as `analysis_results.json`), `jpeg_control_perquery_verification.json`,
`jpeg_control_jina_batch_check.json`.

## Runs and checks

- Store `results/v1_1_jpeg_control`: 45 cells (15 rows x D1, D2, template collapse; condition `clean_jpeg:1`), merged
  from four run views with 0 conflicts, coverage 45/45; `results/v1_1` unchanged. Matrices stay local (gitignored), as
  for `results/v1_1`; the pods' matrix tarballs are in the ops channel under `_ops/runs/<run>/results/`.
- Runs (all Secure; Community had no capacity): `v11a4-p1` D1 visual (RTX 4090, 12 cells, 10 stored), `v11a4-p2` D2 and
  TC visual (RTX 4090; stopped rc 7 on the jina pair at batch 16, 20 cells, 18 stored), `v11a4-p3` the three OCR rows
  on all sets (L40S, 9 cells), `v11a4b-p1` the jina pair at batch 4 on all sets and Tomoro on D2 and TC (L40S, 8 cells).
  Every pod passed the pre-go checks (tabfquad smoke within 0.0053 of v1.0) and was terminated after close-out.
- The JPEG pages are byte-identical across machines: one shard lineage digest per set over the three hosts that built it.
- Backbone: all 45 cells reproduce the stored nDCG@5 exactly (max |dev| 0).
- jina page batch (descriptive, outside the store): batch 16 against batch 4 moves nDCG@5 by at most 0.004 (D1 single
  0.4833 vs 0.4873; the other three cells within 0.001).

## Container ratio CR = nDCG@5 on the clean page stored as JPEG / on the lossless clean page

Per-query bootstrap, 2,000 resamples, one draw shared by the two cells (TC within family). "proxy" = the post hoc
estimate of `jpeg_path_check.py` (mean of bad_photocopy s2 and shadow_lighting s2 over clean). Last column: clean-JPEG
minus clean within-family accuracy on the TC primary phrasing, in points.

| System | D1 CR [95% CI] | D2 CR [95% CI] | TC CR [95% CI] | TC within-family accuracy, points |
|---|---|---|---|---|
| GME | 1.030 [0.982, 1.084] (proxy 1.007) | 0.976 [0.946, 1.009] (proxy 0.954) | 1.031 [0.997, 1.066] (proxy 1.040) | -0.0 [-1.3, +1.2] |
| ColModernVBERT | 0.992 [0.977, 1.008] (proxy 1.009) | 0.994 [0.985, 1.004] (proxy 0.988) | 0.996 [0.992, 0.999] (proxy 0.959) | -0.2 [-0.8, +0.3] |
| DSE | 1.038 [1.006, 1.072] (proxy 1.018) | 1.065 [1.046, 1.085] (proxy 1.044) | 1.033 [1.003, 1.065] (proxy 1.026) | +0.1 [-1.2, +1.4] |
| Ops-ColQwen3 | 1.001 [0.991, 1.011] (proxy 1.004) | 1.021 [1.009, 1.033] (proxy 1.009) | 0.998 [0.993, 1.003] (proxy 0.982) | -0.1 [-1.0, +0.8] |
| ColPali | 1.026 [1.002, 1.052] (proxy 1.015) | 0.987 [0.971, 1.002] (proxy 0.984) | 1.001 [0.987, 1.015] (proxy 0.959) | -0.6 [-1.7, +0.6] |
| ColQwen2 | 1.093 [1.044, 1.144] (proxy 1.085) | 1.191 [1.151, 1.232] (proxy 1.160) | 1.036 [1.019, 1.053] (proxy 1.003) | +1.5 [-0.0, +3.2] |
| ColQwen2.5 | 1.005 [0.991, 1.019] (proxy 0.999) | 1.004 [0.987, 1.022] (proxy 0.979) | 0.998 [0.988, 1.008] (proxy 0.956) | +0.4 [-0.8, +1.6] |
| Qwen3-VL-Emb | 0.997 [0.979, 1.015] (proxy 1.006) | 1.059 [1.033, 1.087] (proxy 1.033) | 1.001 [0.977, 1.025] (proxy 0.976) | +0.1 [-1.1, +1.3] |
| jina-v4 multi | 0.988 [0.971, 1.005] (proxy 0.992) | 1.003 [0.988, 1.017] (proxy 0.993) | 1.003 [0.996, 1.010] (proxy 0.967) | -0.3 [-1.4, +0.8] |
| jina-v4 single | 1.001 [0.984, 1.019] (proxy 0.984) | 1.000 [0.979, 1.022] (proxy 0.965) | 0.999 [0.974, 1.025] (proxy 0.990) | +0.1 [-1.1, +1.3] |
| Nemotron | 0.992 [0.984, 1.000] (proxy 0.994) | 1.002 [0.997, 1.007] (proxy 1.000) | 1.002 [1.000, 1.003] (proxy 0.999) | +0.0 [-0.1, +0.2] |
| Tomoro | 1.010 [0.997, 1.022] (proxy 1.000) | 0.995 [0.987, 1.003] (proxy 0.990) | 0.993 [0.988, 0.999] (proxy 0.972) | -0.8 [-1.9, +0.3] |
| Tesseract + BM25 | 0.997 [0.991, 1.003] | 0.995 [0.978, 1.013] | 0.997 [0.994, 1.001] | -0.6 [-1.2, -0.0] |
| Surya + BM25 | 1.001 [1.000, 1.004] | 0.993 [0.984, 1.002] | 1.000 [0.998, 1.001] | -0.1 [-0.4, +0.2] |
| Surya + BGE-M3 | 1.011 [0.991, 1.030] | 0.995 [0.982, 1.008] | 1.012 [0.986, 1.037] | +0.1 [-1.0, +1.3] |

The JPEG round trip raises the scores of ColQwen2 (+9% D1, +19% D2, +4% TC), DSE (+3% to +7%), Qwen3-VL-Embedding
(+6% on D2), ColPali (+2.6% on D1) and Ops-ColQwen3 (+2% on D2). Every other row, and all three OCR rows, stays within
about 1% (GME's CIs include 1 on every set). The proxy had the right direction for ColQwen2 and DSE but understated
both (ColQwen2 on D2: 1.160 against 1.191), and it overstated GME's drop on D2 (0.954 against 0.976).
Within-family accuracy on template collapse moves by at most 1.5 points.

## Confirmatory tests: registered (clean baseline) and re-based (clean-JPEG baseline)

| Test | Registered | Re-based | Verdict |
|---|---|---|---|
| D-H1: hard minus v1.0 R at defocus s4 (V10) | -0.455 [-0.478, -0.430], 10/10, Holm p 0.004 | -0.457 [-0.480, -0.433], 10/10, Holm p 0.004 | supported, both |
| D-H2: D1 table minus text dR, defocus s3 / motion s4 | -0.165 / -0.141 | -0.163 / -0.140 | supported, both |
| C1: ColQwen2 - DSE / ColQwen2 - GME / jina multi - single, points | +27.4 / +27.1 / +46.0 | +28.9 / +28.7 / +45.6 | supported, both |
| C2: TC minus v1.0 loss at defocus s2, points | -0.28 [-0.82, +0.25], Holm p 0.77 | -0.28 [-0.83, +0.25], Holm p 0.71 | not supported, both |

## Exploratory results: what changes under the clean-JPEG baseline

| Result | Registered | Re-based |
|---|---|---|
| Cells with R > 1.02 (D1 / D2) | 105 / 108 | 27 / 30 |
| Ladders falling smoothly, clean included (D1 / D2; v1.0 85%) | 66.7% / 60.0% | 79.2% / 84.2% |
| ColQwen2 - DSE, hard split, R points | +8.7 [+5.9, +11.5] | +0.3 [-1.6, +2.2] |
| ColQwen2 - GME, hard split, R points | +12.8 [+9.5, +16.0] | -0.0 [-2.3, +2.2] |
| jina multi - single, hard split, R points | +0.1 [-1.6, +1.8] | +0.5 [-1.1, +2.1] |
| r(size, mean R at s2/s4), hard split (v1.0 0.53) | 0.07 | 0.46 |
| D-H6: V10 ranking by flat mean R, hard vs v1.0 (criterion >= 0.8) | 0.87 [0.76, 0.93] | 0.62 [0.46, 0.82] |
| D-H6 sensitivity: V12 on s2/s4 | 0.84 [0.75, 0.87] | 0.87 [0.76, 0.92] |
| Legibility, own-panel dCER: r / R^2 | -0.754 / 0.56 | -0.776 / 0.59 |
| Fleet flat mean R, hard split | 0.933 | 0.911 |
| C4: rho between TC and real-template accuracy orderings | 0.13 | 0.10 |

Under the clean-JPEG baseline the top four rows by flat mean R on the hard split are within 0.003 of each other (GME
0.930, ColQwen2 0.930, Ops-ColQwen3 0.929, DSE 0.927), so the flat-48 ranking of D-H6 is close to a tie at the top; the
s2/s4 view meets the criterion.

## What does not change

Severe damage on the hard split (V10 fleet, relative drop at s4): defocus 90.1% -> 90.3%, motion blur 63.8% -> 64.8%,
ink bleed 51.6% -> 52.7%, pixelate 27.0% -> 28.9%, resolution loss 21.4% -> 23.2%. The mild types no longer show
negative drops (JPEG compression s4 -2.3% -> +0.1%). OCR: the engine swap Tesseract -> Surya with BM25 fixed keeps Surya
ahead on 18/18 pairs (mean R 0.197 against 0.587). Nemotron is still the most blur-robust row (defocus s4 R 0.215) and
ColModernVBERT the least (0.039).
