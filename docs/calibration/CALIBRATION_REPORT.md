# W2-3 Severity Calibration Report

**Date:** 2026-07-02
**Inputs:** `docs/calibration/calibration_raw.jsonl` (9,100 rows), `docs/calibration/calibration_table.csv` (52 condition aggregates), `docs/calibration/VISUAL_QA.md` (visual gate incl. §7 post-fix addendum)
**Status:** analysis complete; LOCKED 2026-07-02 (see §8)

---

## 1. Methodology recap

- **Protocol.** Severities are fixed **parametrically**; the covariates below are **descriptive evidence, never a tuner**. Each of the 13 registry corruption types (12 core + the `dim_scan` compound) was applied at severities 1–4 to every corpus page with the canonical loader seeding `derive_seed(subset_key|image_id|corruption|severity)` via `apply_corruption` — the rows measure exactly the pixels the released benchmark ships. Parameters are the post-visual-QA values (VISUAL_QA.md §7 addendum: ink_bleed s1 respaced, contrast s4 0.05→0.1, JPEG qualities {25,15,10,7}, shadow_lighting placement checksum-pinned per page).
- **Covariates.** Per (page, type, severity): grayscale SSIM-to-clean, MS-SSIM-to-clean, and **delta-CER** = `jiwer.cer(OCR(clean), OCR(corrupted))` on whitespace-normalized text — the pseudo-reference CER against the clean-page OCR of the same page, so the clean baseline is 0 by construction. Delta-CER is non-negative in all 9,100 rows.
- **Engine.** docTR, the pinned **held-out** engine (never a baseline; baselines are Surya + Tesseract). Baseline-engine CER is in-system degradation and is never a calibration input.
- **Corpus.** 175 real ViDoRe pages: 7 subsets x 25 pages (`shiftproject`, `syntheticdocqa_artificial_intelligence`, `syntheticdocqa_energy`, `syntheticdocqa_government_reports`, `syntheticdocqa_healthcare_industry`, `tabfquad`, `tatdqa`). 13 types x 4 severities x 175 pages = 9,100 condition cells; n = 175 for every aggregate below (no missing cells).
- **Statistics.** Severity trends use the project's own eval stack — `docrobust.eval.bootstrap.severity_trend` on per-page delta-CER keyed by severity (per-page OLS slope of delta-CER on severity; two-sided one-sample t-test of the 175 slopes against 0), with `docrobust.eval.bootstrap.holm_correction` across the 13 types. This dogfoods the exact machinery the paper's significance claims use. Stds are population stds (ddof=0), matching `calibration_table.csv` (verified numerically).

## 2. Per-type severity ladders

Mean ± std over the 175 pages. Delta-CER is the ordering covariate; MS-SSIM is the perceptual covariate (known limits: saturated for geometric types, floor-collapsed for `dim_scan` — see §5 and VISUAL_QA.md §5.5c).

| type | s1 ΔCER | s2 ΔCER | s3 ΔCER | s4 ΔCER | s1 MS-SSIM | s2 MS-SSIM | s3 MS-SSIM | s4 MS-SSIM |
|---|---|---|---|---|---|---|---|---|
| bad_photocopy | 0.0012 ± 0.0039 | 0.0018 ± 0.0044 | 0.0029 ± 0.0062 | 0.0063 ± 0.0149 | 0.971 ± 0.022 | 0.936 ± 0.049 | 0.899 ± 0.076 | 0.825 ± 0.131 |
| brightness | 0.0096 ± 0.0204 | 0.0130 ± 0.0257 | 0.0197 ± 0.0524 | 0.0315 ± 0.0769 | 0.966 ± 0.022 | 0.937 ± 0.029 | 0.898 ± 0.039 | 0.853 ± 0.052 |
| contrast | 0.0095 ± 0.0165 | 0.0123 ± 0.0218 | 0.0190 ± 0.0296 | 0.0586 ± 0.1076 | 0.856 ± 0.039 | 0.793 ± 0.056 | 0.718 ± 0.076 | 0.633 ± 0.100 |
| defocus_blur | 0.0252 ± 0.0404 | 0.0775 ± 0.0939 | 0.5165 ± 0.1585 | 0.7877 ± 0.0900 | 0.945 ± 0.023 | 0.910 ± 0.036 | 0.849 ± 0.061 | 0.781 ± 0.086 |
| dim_scan | 0.0111 ± 0.0160 | 0.0147 ± 0.0214 | 0.0233 ± 0.0301 | 0.0525 ± 0.0567 | 0.816 ± 0.025 | 0.690 ± 0.036 | 0.538 ± 0.042 | 0.388 ± 0.037 |
| ink_bleed | 0.0114 ± 0.0173 | 0.0198 ± 0.0265 | 0.0811 ± 0.0867 | 0.7197 ± 0.2733 | 0.988 ± 0.005 | 0.964 ± 0.014 | 0.887 ± 0.042 | 0.752 ± 0.081 |
| jpeg_compression | 0.0063 ± 0.0105 | 0.0088 ± 0.0145 | 0.0122 ± 0.0178 | 0.0192 ± 0.0245 | 0.996 ± 0.002 | 0.995 ± 0.003 | 0.991 ± 0.004 | 0.988 ± 0.007 |
| motion_blur | 0.0212 ± 0.0291 | 0.0564 ± 0.0606 | 0.2628 ± 0.2138 | 0.8592 ± 0.1906 | 0.923 ± 0.033 | 0.880 ± 0.046 | 0.830 ± 0.067 | 0.752 ± 0.097 |
| perspective | 0.0589 ± 0.0879 | 0.1632 ± 0.1474 | 0.2729 ± 0.1919 | 0.3417 ± 0.1944 | 0.470 ± 0.136 | 0.460 ± 0.131 | 0.458 ± 0.132 | 0.463 ± 0.135 |
| pixelate | 0.0083 ± 0.0134 | 0.0099 ± 0.0159 | 0.0184 ± 0.0265 | 0.1529 ± 0.1446 | 0.989 ± 0.007 | 0.994 ± 0.007 | 0.968 ± 0.014 | 0.945 ± 0.026 |
| resolution_loss | 0.0074 ± 0.0125 | 0.0110 ± 0.0177 | 0.0226 ± 0.0330 | 0.1056 ± 0.1125 | 0.991 ± 0.005 | 0.985 ± 0.009 | 0.955 ± 0.020 | 0.931 ± 0.030 |
| rotation | 0.2244 ± 0.1213 | 0.4635 ± 0.0775 | 0.6069 ± 0.0566 | 0.6846 ± 0.0478 | 0.470 ± 0.136 | 0.457 ± 0.136 | 0.456 ± 0.135 | 0.463 ± 0.132 |
| shadow_lighting | 0.0050 ± 0.0082 | 0.0055 ± 0.0084 | 0.0067 ± 0.0109 | 0.0085 ± 0.0152 | 0.974 ± 0.004 | 0.940 ± 0.011 | 0.890 ± 0.021 | 0.784 ± 0.043 |

**All 13 mean delta-CER ladders are monotone non-decreasing s1→s4.** MS-SSIM means are monotone decreasing for 10/13 types; the 3 exceptions are the two geometric types (saturated, §5) and pixelate's known s1↔s2 wobble (x0.5 is an exact power-of-two factor that reconstructs more cleanly than fractional x0.6 — flagged in VISUAL_QA.md; delta-CER stays ordered there, 0.0083→0.0099).

The visual-QA fixes are validated by the grid: ink_bleed s1 is no longer a null condition (ΔCER 0.0114, MS-SSIM 0.988 vs the pre-fix ~1.0/invisible); contrast's ladder is even with no s3→s4 cliff (0.0095/0.0123/0.0190/0.0586); jpeg_compression has four distinct rungs (trend p ≈ 4e-21); the pinned shadow_lighting is monotone in both covariates.

## 3. Severity trend tests (dogfooded eval stack)

`severity_trend` on per-page delta-CER; Holm-adjusted over the 13 types via `holm_correction`. "Pages non-decr" = fraction of the 175 pages whose per-page delta-CER is non-decreasing across s1–4 (strict, and with a 0.005 absolute-CER tolerance for OCR noise); "slope > 0" = fraction of pages with a positive per-page OLS slope (from `TrendResult.per_query_slopes`).

| type | slope (ΔCER/sev) | t | p (raw) | p (Holm) | mono mean? | pages non-decr (strict) | pages non-decr (tol .005) | pages slope > 0 |
|---|---|---|---|---|---|---|---|---|
| bad_photocopy | +0.0016 | 5.0 | 1.5e-06 | 2.9e-06 | yes | 0.829 | 0.994 | 0.777 |
| brightness | +0.0072 | 3.9 | 1.5e-04 | 1.5e-04 | yes | 0.749 | 0.960 | 0.886 |
| contrast | +0.0154 | 6.6 | 6.1e-10 | 2.5e-09 | yes | 0.829 | 0.971 | 0.994 |
| defocus_blur | +0.2726 | 108.8 | 6.4e-162 | 8.3e-161 | yes | 0.994 | 1.000 | 1.000 |
| dim_scan | +0.0133 | 11.9 | 2.3e-24 | 1.6e-23 | yes | 0.800 | 0.949 | 0.994 |
| ink_bleed | +0.2186 | 34.2 | 3.2e-79 | 3.2e-78 | yes | 0.937 | 0.994 | 0.994 |
| jpeg_compression | +0.0042 | 10.8 | 4.4e-21 | 2.2e-20 | yes | 0.663 | 0.960 | 0.971 |
| motion_blur | +0.2721 | 56.6 | 5.0e-114 | 6.0e-113 | yes | 0.960 | 0.966 | 1.000 |
| perspective | +0.0958 | 18.5 | 5.8e-43 | 5.2e-42 | yes | 0.263 | 0.303 | 0.937 |
| pixelate | +0.0443 | 13.6 | 3.1e-29 | 2.5e-28 | yes | 0.657 | 0.949 | 1.000 |
| resolution_loss | +0.0306 | 11.8 | 4.2e-24 | 2.5e-23 | yes | 0.829 | 0.977 | 0.994 |
| rotation | +0.1524 | 56.0 | 2.9e-113 | 3.2e-112 | yes | 0.966 | 0.971 | 1.000 |
| shadow_lighting | +0.0012 | 5.2 | 4.9e-07 | 1.5e-06 | yes | 0.634 | 0.954 | 0.754 |

**Broken-ladder flags (non-monotone mean OR trend p ≥ 0.05): none.** Every type has a monotone mean ladder and a positive severity trend significant at raw and Holm-adjusted p < 0.001.

Two per-page patterns worth stating honestly (neither is a broken ladder):

1. **Perspective's step-wise page monotonicity is low (26.3% strict) although 93.7% of pages have a positive overall slope.** Cause: the warp corner-jitter is redrawn per (page, severity) — the same per-severity-redraw mechanism class documented for shadow_lighting pre-pin — so an individual page can draw a milder-looking s3 warp than its s2 even while its severity slope is strongly positive. The population ladder is unambiguous (t = 18.5). This is a property of randomized geometry parameters, not of the parameter ladder.
2. **Small-effect types (shadow_lighting, bad_photocopy, jpeg_compression at low severities) wobble at the OCR-noise floor**: strict page monotonicity 0.63–0.83, but 0.95–0.99 within a 0.005-CER tolerance. Their trends remain decisively positive.

## 4. Cross-type comparability — the calibration band table

Spread of the 13 type-mean delta-CERs at each nominal severity level (the RoDLA-mPE-style deliverable):

| severity | min (type) | median | max (type) | max/min | IQR across types |
|---|---|---|---|---|---|
| s1 | 0.0012 (bad_photocopy) | 0.0096 | 0.2244 (rotation) | ~180x | [0.0074, 0.0212] |
| s2 | 0.0018 (bad_photocopy) | 0.0130 | 0.4635 (rotation) | ~265x | [0.0099, 0.0564] |
| s3 | 0.0029 (bad_photocopy) | 0.0226 | 0.6069 (rotation) | ~211x | [0.0184, 0.2628] |
| s4 | 0.0063 (bad_photocopy) | 0.1056 | 0.8592 (motion_blur) | ~136x | [0.0315, 0.6846] |

**Cross-type outliers.** 31 of the 156 ordered type pairs are inverted (type A's s4 milder than type B's s1):

- Mild extreme: **bad_photocopy** (s4 = 0.0063, milder than 11 other types' s1) and **shadow_lighting** (s4 = 0.0085, milder than 8 types' s1); jpeg_compression s4 (0.0192) sits below 4 types' s1. These are OCR-mild but visually strong types — their MS-SSIM s4 drops (0.825, 0.784, and 0.988 for jpeg) and the visual QA confirm real, severe-looking degradation that docTR largely reads through.
- Harsh extreme: **rotation** s1 (0.2244) already exceeds 8 other types' s4, and **perspective** s1 (0.0589) exceeds 6 types' s4 — a 1.5° tilt costs the held-out engine more CER than the harshest photocopy/shadow/JPEG condition.

**Honest assessment (paper phrasing):** the Degradis severity levels are **within-type ordinal, not cross-type cardinal**. Within every type, s1 < s2 < s3 < s4 holds in mean delta-CER and is trend-confirmed (all Holm p < 0.001); across types, the same nominal level spans more than two orders of magnitude of held-out-engine delta-CER (~136x–265x), and 31/156 type pairs invert the s1/s4 ordering. This matches the ImageNet-C/RoDLA design point: severity indices encode parameter ladders, not equated difficulty. Cross-type comparisons must therefore be made through the published band table above (or through the mCE normalization of the eval stack), never by treating equal severity indices as equal difficulty. The band table is the instrument the paper publishes for exactly this purpose.

## 5. Geometric family reality check (rotation, perspective)

The known concern: SSIM/MS-SSIM are insensitive to global misregistration, so the geometric types were expected to have no usable perceptual ladder — and if delta-CER had also been flat (a rotation-robust OCR engine), their severity validity would have rested on the visual QA gate plus parameter monotonicity alone.

**Outcome: the contingency did not materialize — delta-CER gives both geometric types a strong, usable ladder.** docTR is *not* rotation-robust:

- **rotation:** MS-SSIM means are pinned in a 0.014-wide band (0.470/0.457/0.456/0.463 — non-monotone, saturated as predicted in VISUAL_QA.md §3). Delta-CER climbs 0.224 → 0.464 → 0.607 → 0.685 (slope +0.152/severity, t = 56.0, p ≈ 3e-113; 96.6% of pages strictly monotone).
- **perspective:** MS-SSIM means in a 0.013-wide band (0.470/0.460/0.458/0.463). Delta-CER climbs 0.059 → 0.163 → 0.273 → 0.342 (slope +0.096/severity, t = 18.5, p ≈ 6e-43; 93.7% of pages with positive slope).

For completeness, the per-page MS-SSIM trend test does detect a statistically nonzero negative slope even for the geometric pair (rotation −0.0023/sev, p = 0.0022; perspective −0.0024/sev, p = 0.022) — but the effect is ~7–60x smaller than every other type's MS-SSIM slope (next smallest: jpeg_compression −0.0029 with p ≈ 5e-51; typical types −0.02 to −0.14) and the means are not even monotone. **Statement for the paper:** MS-SSIM is uninformative for the geometric family; delta-CER is the ordering covariate there, and it orders both types decisively. No type in the release relies on the visual-QA-only validity fallback.

(Every non-geometric type has both covariates strongly ordered, with the two documented MS-SSIM caveats: pixelate's s1↔s2 power-of-two wobble and dim_scan's noise-driven low absolute level (0.816 at s1, SSIM 0.39) — in both cases delta-CER carries the ordering.)

## 6. Heterogeneity across subsets

Between-subset range of s4 mean delta-CER, all types (max subset mean − min subset mean): ink_bleed 0.410, perspective 0.243, pixelate 0.242, motion_blur 0.219, defocus_blur 0.156, resolution_loss 0.133, brightness 0.069, rotation 0.067, contrast 0.059, dim_scan 0.054, jpeg_compression 0.026, shadow_lighting 0.017, bad_photocopy 0.015.

### Top-3 most subset-variable types

**ink_bleed** — per-subset mean ΔCER:

| subset | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| shiftproject | 0.0216 | 0.0341 | 0.0880 | 0.4870 |
| syntheticdocqa_artificial_intelligence | 0.0059 | 0.0111 | 0.0495 | 0.6863 |
| syntheticdocqa_energy | 0.0066 | 0.0123 | 0.0564 | 0.7080 |
| syntheticdocqa_government_reports | 0.0087 | 0.0156 | 0.0504 | 0.6872 |
| syntheticdocqa_healthcare_industry | 0.0117 | 0.0243 | 0.0985 | 0.7442 |
| tabfquad | 0.0146 | 0.0238 | 0.1172 | 0.8968 |
| tatdqa | 0.0104 | 0.0173 | 0.1077 | 0.8282 |

s4 spans 0.49 (shiftproject) to 0.90 (tabfquad): fixed-pixel ink kernels hit small glyphs hardest (tabfquad/tatdqa tables), while shiftproject's larger type survives longer. Ladder is monotone in every subset.

**perspective** — per-subset mean ΔCER:

| subset | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| shiftproject | 0.1076 | 0.2089 | 0.3203 | 0.4031 |
| syntheticdocqa_artificial_intelligence | 0.0453 | 0.1635 | 0.2808 | 0.3263 |
| syntheticdocqa_energy | 0.0267 | 0.1268 | 0.2385 | 0.3292 |
| syntheticdocqa_government_reports | 0.0489 | 0.1672 | 0.2609 | 0.4065 |
| syntheticdocqa_healthcare_industry | 0.0626 | 0.1763 | 0.2886 | 0.3355 |
| tabfquad | 0.0337 | 0.1079 | 0.1288 | 0.1739 |
| tatdqa | 0.0879 | 0.1915 | 0.3922 | 0.4169 |

Direction *inverts* vs the blur family: tabfquad is the **mildest** subset (s4 0.174 vs 0.326–0.417 elsewhere) — on the extreme-aspect crops the no-clip canvas policy converts warp into content shrink (the documented rotation/perspective limitation, VISUAL_QA.md §5.5b), and short single-table pages give the warp less text to disrupt. Monotone in every subset.

**pixelate** — per-subset mean ΔCER:

| subset | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| shiftproject | 0.0168 | 0.0194 | 0.0313 | 0.1495 |
| syntheticdocqa_artificial_intelligence | 0.0045 | 0.0052 | 0.0102 | 0.0767 |
| syntheticdocqa_energy | 0.0052 | 0.0062 | 0.0124 | 0.1030 |
| syntheticdocqa_government_reports | 0.0070 | 0.0058 | 0.0128 | 0.0801 |
| syntheticdocqa_healthcare_industry | 0.0070 | 0.0106 | 0.0166 | 0.1423 |
| tabfquad | 0.0111 | 0.0137 | 0.0288 | 0.3191 |
| tatdqa | 0.0063 | 0.0082 | 0.0170 | 0.1999 |

tabfquad s4 (0.319) is ~2.5x the other-subset mean — same fixed-pixel-scale mechanism as the blur family. (government_reports has a −0.0012 s1→s2 dip, inside OCR noise; its trend is still positive.)

### Blur family on tiny crops (the predicted effect)

tabfquad mean vs the other-6-subset mean confirms VISUAL_QA.md's fixed-pixel-kernel prediction that small crops sit ~1–2 rungs harsher:

- defocus_blur: 2.3x at s1, 2.6x at s2 (0.162 vs 0.063), compressing to 1.1x at s4 (both near ceiling);
- motion_blur: 1.9–2.2x at s1–s3 (s3: 0.484 vs 0.226);
- resolution_loss: 1.2x → 2.0x (s4: 0.187 vs 0.092); pixelate: 1.4x → 2.5x (s4: 0.319 vs 0.125).

Conversely bad_photocopy is *weaker* on tiny pages (blob scale ~ page scale), as the visual QA recorded. These are documented, expected consequences of the locked fixed-pixel-parameter policy — subset heterogeneity to state as a limitation, not a calibration defect.

### dim_scan (compound condition, reported separately)

| subset | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| shiftproject | 0.0255 | 0.0298 | 0.0415 | 0.0705 |
| syntheticdocqa_artificial_intelligence | 0.0070 | 0.0090 | 0.0144 | 0.0349 |
| syntheticdocqa_energy | 0.0064 | 0.0091 | 0.0161 | 0.0381 |
| syntheticdocqa_government_reports | 0.0077 | 0.0099 | 0.0176 | 0.0375 |
| syntheticdocqa_healthcare_industry | 0.0109 | 0.0140 | 0.0224 | 0.0510 |
| tabfquad | 0.0138 | 0.0213 | 0.0352 | 0.0885 |
| tatdqa | 0.0062 | 0.0097 | 0.0160 | 0.0470 |

Monotone in all 7 subsets; s4 range 0.035–0.089 with the real-scan subset (shiftproject) and the small-glyph crops (tabfquad) harshest. The compound's MS-SSIM ladder is the steepest and most regular in the grid (0.816/0.690/0.538/0.388, std ≤ 0.042) because the pixel-wise transfer + noise is page-independent; its low absolute SSIM (0.39 at s1 single-scale) is the documented noise saturation, not disorder.

## 7. Per-type verdicts

Bias applied as specified: the visual QA gate already fixed and re-verified the known problems; ADJUST is reserved for defects the numbers demonstrate (inverted/flat ladders, failed trend tests). No such defect exists in the grid.

| type | verdict | evidence |
|---|---|---|
| bad_photocopy | **LOCK** | monotone; p=1.5e-06; OCR-mild by design, MS-SSIM ladder strong (0.971→0.825); side-pin working (VISUAL_QA §3) |
| brightness | **LOCK** | monotone; p=1.5e-04; intrinsically gentlest photometric s4 (white-page saturation, documented) |
| contrast | **LOCK** | post-fix even ladder (s4=0.1); monotone; p=6.1e-10; no s3→s4 cliff |
| defocus_blur | **LOCK** | textbook ladder 0.025→0.788; p≈6e-162; 99.4% pages strictly monotone |
| dim_scan | **LOCK** | monotone in all 7 subsets; p=2.3e-24; steepest MS-SSIM ladder; compound behaves as designed |
| ink_bleed | **LOCK** | post-fix s1 no longer null (ΔCER 0.0114); monotone; p≈3e-79; large subset variance documented (§6) |
| jpeg_compression | **LOCK** | post-fix {25,15,10,7} gives 4 distinct rungs; monotone; p=4.4e-21 |
| motion_blur | **LOCK** | ladder 0.021→0.859; p≈5e-114; 96% pages strictly monotone |
| perspective | **LOCK** | monotone mean ladder, p≈6e-43; low strict page monotonicity is per-severity jitter redraw (§3 note 1), population ladder decisive |
| pixelate | **LOCK** | monotone ΔCER; p=3.1e-29; known s1↔s2 MS-SSIM wobble (power-of-two) does not affect ΔCER ordering |
| resolution_loss | **LOCK** | monotone; p=4.2e-24; tabfquad ~2x harsher at s4, documented limitation |
| rotation | **LOCK** | strongest geometric ladder 0.224→0.685; p≈3e-113; docTR not rotation-robust, ΔCER fully validates the angle ladder |
| shadow_lighting | **LOCK** | post-pin monotone in both covariates; p=4.9e-07; OCR-mild / visually-strong profile like bad_photocopy |

**13/13 LOCK. No ADJUST proposals; no re-runs required.**

## 8. Lock decision

**LOCKED — 2026-07-02.** All 13 corruption types (12 core + the `dim_scan` compound) are locked: severity parameters are FINAL as implemented in `src/docrobust/corruptions/` at this commit, released as **taxonomy version 1.0** (`configs/taxonomy.yaml`, `locked: 2026-07-02`). Basis: 13/13 monotone mean delta-CER severity ladders with Holm-adjusted trend p < 0.001 for every type (§2–§3, §7), and the visual QA gate passed (`docs/calibration/VISUAL_QA.md`). Any future change to severity parameters (or to the taxonomy itself) requires a taxonomy version bump.

## Appendix A — exact reproduction commands

All commands from the repo root (`docrobust/`), Windows PowerShell, using the repo venv.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$PY = ".\.venv\Scripts\python.exe"

# 1. The calibration grid (produces docs/calibration/calibration_raw.jsonl,
#    ocr_clean.jsonl, calibration_table.csv). Resume-safe / append-only;
#    ~1-3 h full run. Canonical derive_seed seeding => bit-identical rows.
& $PY scripts\run_calibration.py

# Single-type re-run (700 rows, ~35 min), if a verdict had required it:
#   & $PY scripts\run_calibration.py --types <type>

# 2. Cost estimate only (no OCR): & $PY scripts\run_calibration.py --estimate-only
```

The analyses in this report are pure post-processing of `calibration_raw.jsonl` (no re-rendering, no OCR). Self-contained recipe used for §§2–6 (dogfoods the eval stack):

```python
# run with .venv\Scripts\python.exe; reads docs/calibration/calibration_raw.jsonl
import json, numpy as np
from collections import defaultdict
from docrobust.eval.bootstrap import severity_trend, holm_correction

data = defaultdict(lambda: defaultdict(dict))  # type -> sev -> qid -> row
for line in open(r"docs\calibration\calibration_raw.jsonl", encoding="utf-8"):
    r = json.loads(line)
    data[r["corruption"]][r["severity"]][f"{r['subset']}/{r['image_id']}"] = r

types, SEV = sorted(data), (1, 2, 3, 4)
res = {t: severity_trend({s: {q: data[t][s][q]["cer"] for q in data[t][s]}
                          for s in SEV}) for t in types}          # trend table (section 3)
holm = dict(zip(types, holm_correction([res[t].p_value for t in types])))
for t in types:                                                    # ladder + monotonicity (section 2)
    qids = sorted(data[t][1])
    C = np.array([ [data[t][s][q]["cer"] for q in qids] for s in SEV])
    mono_frac = np.mean(np.all(np.diff(C, axis=0) >= 0, axis=0))   # strict; >= -0.005 for tolerant
    means, stds = C.mean(axis=1), C.std(axis=1)                    # ddof=0, matches calibration_table.csv
# band table (section 4): per severity, min/median/max over the 13 type means.
# subset tables (section 6): group qids by prefix before "/" and average per subset.
```

Analysis scratch scripts (not part of the repo) were executed on 2026-07-02 against the frozen `calibration_raw.jsonl`; every number in this report is reproducible from the recipe above.
