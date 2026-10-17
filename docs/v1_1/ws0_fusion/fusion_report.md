# Degradis v1.1 WS-0 — PS-0.3 hybrid fusion (visual + Surya OCR rows), zero-GPU analysis

Generated 2026-09-25T23:33:23Z from the frozen store `results/merged_v2` (nothing in the repository was modified; no Hub access). Exploratory analysis; no confirmatory claim. Numbers enter the paper only through canonical v2.

## Method

- **Cells.** Every (subset, condition) where a visual row and `ocr/bm25-surya` both have a stored matrix: the six Surya subsets (arxivqa, docvqa, syntheticdocqa_{artificial_intelligence, government_reports, healthcare_industry}, tatdqa) on the reduced grid (clean + 12 types × s{2,4} = 25 conditions), plus the two tabfquad cells (clean, jpeg_compression s2), reported apart. Visual rows: the visual-10 fleet plus the two reduced-grid rows (Nemotron-3B, Tomoro-8B), which are reported individually and never pooled into fleet means.
- **Per-query pipeline** (the sibling analyses' verified one): corpus orderings by the sorted-docid rule of `scripts/merge_results.py` through the project loader; fp16 matrices cast to float64; ranking with the trec_eval rule of `docrobust.eval.metrics` (score descending, ties by docid descending); nDCG@5 with linear gain and 1/log2(rank+1). Every subset is single-gold rel=1, so the exact rank formula of `examples/quickstart.py` step 4 applies; the generic graded path is implemented and self-tested too.
- **Fusion** of the visual matrix A and the OCR matrix B at the same cell (both components see the same corrupted pages): (1) **RRF**, score = 1/(60+r_A) + 1/(60+r_B) over the full candidate list, with competition (min) ranks so that a block of tied scores (BM25 gives exactly 0 to 1–60% of the pages per query; fp16 ties) shares one rank and the tie order cannot inject docid order into the fused list; a sensitivity variant uses the trec tie-broken ranks instead. (2) **min–max score fusion**, per query (s−min)/(max−min) over all candidate pages for each system, then the equal-weight mean (BM25 scores live on an unbounded scale, cosine/MaxSim scores on others; min–max puts them on [0,1] per query; a constant row would map to 0 — none occurred). Fused float64 scores are ranked with the same trec rule.
- **Statistics.** Per (system, subset, condition) mean nDCG@5; R = corrupted/clean within (system, subset); fleet mean with equal weight over the visual-10 rows × six subsets (balanced), the OCR row averaged over the six subsets. Differences R_fused − R_visual and R_fused − max(R_visual, R_ocr) (max of the fleet means per condition; a stricter per-(model, subset)-cell max is in the JSON); "all corrupted" = mean over the 24 corrupted conditions. Per-query bootstrap, B = 2000, seed 20260925, queries resampled with replacement within subset (stratified), every statistic recomputed per resample, percentile 95% CIs. No multiplicity correction (exploratory grid; the four pre-named contrasts are defocus s4, motion s4, ink_bleed s4, all-corrupted).

## Verification

| subset | queries × pages | conditions | visual rows | unfused cells checked | max \|recomputed mean − stored nDCG@5\| | exact-zero cells | project-function cross-check (vectors, max diff) |
|---|---|---|---|---|---|---|---|
| arxivqa | 500 × 500 | 25 | 12 | 350 | 0.0e+00 | 350/350 | 54, 0.0e+00 |
| docvqa | 500 × 500 | 25 | 12 | 350 | 0.0e+00 | 350/350 | 54, 0.0e+00 |
| syntheticdocqa_artificial_intelligence | 100 × 968 | 25 | 12 | 350 | 0.0e+00 | 350/350 | 54, 0.0e+00 |
| syntheticdocqa_government_reports | 100 × 972 | 25 | 12 | 350 | 0.0e+00 | 350/350 | 54, 0.0e+00 |
| syntheticdocqa_healthcare_industry | 100 × 965 | 25 | 12 | 350 | 0.0e+00 | 350/350 | 54, 0.0e+00 |
| tatdqa | 1663 × 277 | 25 | 12 | 350 | 0.0e+00 | 350/350 | 54, 0.0e+00 |
| tabfquad | 280 × 70 | 2 | 12 | 28 | 0.0e+00 | 28/28 | 18, 0.0e+00 |

Totals: 2128 unfused (visual-alone and OCR-alone) cells, every one with a store row (0 without); max deviation of the recomputed mean from the stored `metrics.ndcg@5` = **0.0e+00** (2128 exactly zero). On 342 sample per-query vectors (visual, OCR and all fused variants at clean, defocus s4 and motion s2 for ColPali and DSE) the vectorized evaluator agrees with `docrobust.eval.metrics.ndcg_at_k` to 0.0e+00. Rank conventions were self-tested against brute force and `scipy.stats.rankdata(method='min')`. Verification PASSED.

## Results — six-subset panel, fleet means over the visual-10 rows

### Fused with Surya->BM25 (primary)

**Table R — relative robustness R (fleet mean, visual-10 × six subsets) by type × severity.** Δ columns: R_fused − R_visual with per-query bootstrap 95% CI.

| type | sev | R_visual | R_ocr | R_RRF | R_minmax | ΔR RRF − visual | ΔR minmax − visual |
|---|---|---|---|---|---|---|---|
| defocus_blur | s2 | 0.989 | 0.987 | 0.992 | 0.988 | +0.003 [-0.002, +0.009] | -0.001 [-0.007, +0.004] |
| defocus_blur | s4 | 0.602 | 0.364 | 0.483 | 0.496 | -0.119 [-0.141, -0.097] | -0.106 [-0.127, -0.085] |
| motion_blur | s2 | 0.992 | 0.997 | 0.986 | 0.988 | -0.005 [-0.012, +0.001] | -0.003 [-0.009, +0.003] |
| motion_blur | s4 | 0.819 | 0.624 | 0.660 | 0.717 | -0.159 [-0.181, -0.136] | -0.102 [-0.120, -0.082] |
| ink_bleed | s2 | 0.998 | 1.023 | 0.996 | 1.000 | -0.002 [-0.006, +0.002] | +0.002 [-0.002, +0.006] |
| ink_bleed | s4 | 0.892 | 0.949 | 0.879 | 0.913 | -0.013 [-0.027, +0.000] | +0.020 [+0.009, +0.032] |
| bad_photocopy | s2 | 1.000 | 1.004 | 1.004 | 1.000 | +0.004 [+0.001, +0.008] | +0.000 [-0.003, +0.004] |
| bad_photocopy | s4 | 0.999 | 1.008 | 0.996 | 0.998 | -0.003 [-0.007, +0.001] | -0.001 [-0.005, +0.003] |
| brightness | s2 | 0.996 | 1.003 | 1.001 | 0.998 | +0.004 [+0.001, +0.008] | +0.002 [-0.002, +0.006] |
| brightness | s4 | 0.981 | 0.996 | 0.989 | 0.990 | +0.008 [+0.002, +0.014] | +0.009 [+0.004, +0.014] |
| contrast | s2 | 0.996 | 1.010 | 0.990 | 0.998 | -0.005 [-0.010, -0.000] | +0.002 [-0.003, +0.006] |
| contrast | s4 | 0.978 | 1.014 | 0.989 | 0.992 | +0.011 [+0.005, +0.016] | +0.014 [+0.009, +0.019] |
| jpeg_compression | s2 | 0.999 | 1.009 | 0.997 | 0.997 | -0.002 [-0.006, +0.001] | -0.002 [-0.005, +0.001] |
| jpeg_compression | s4 | 0.996 | 1.010 | 0.998 | 1.000 | +0.002 [-0.003, +0.006] | +0.004 [-0.000, +0.008] |
| perspective | s2 | 0.991 | 1.007 | 0.998 | 0.998 | +0.007 [+0.002, +0.011] | +0.007 [+0.002, +0.011] |
| perspective | s4 | 0.981 | 1.000 | 0.994 | 0.992 | +0.013 [+0.007, +0.019] | +0.011 [+0.006, +0.017] |
| pixelate | s2 | 0.999 | 1.010 | 1.001 | 1.004 | +0.002 [-0.002, +0.006] | +0.005 [+0.001, +0.009] |
| pixelate | s4 | 0.976 | 0.983 | 0.973 | 0.981 | -0.003 [-0.011, +0.004] | +0.005 [-0.003, +0.012] |
| resolution_loss | s2 | 1.000 | 1.012 | 0.999 | 1.002 | -0.001 [-0.006, +0.003] | +0.002 [-0.002, +0.006] |
| resolution_loss | s4 | 0.986 | 0.994 | 0.985 | 0.983 | -0.001 [-0.007, +0.005] | -0.003 [-0.009, +0.003] |
| rotation | s2 | 0.994 | 1.010 | 1.000 | 1.004 | +0.006 [+0.001, +0.011] | +0.010 [+0.005, +0.015] |
| rotation | s4 | 0.975 | 0.988 | 0.978 | 0.979 | +0.003 [-0.005, +0.011] | +0.004 [-0.003, +0.011] |
| shadow_lighting | s2 | 1.001 | 1.010 | 0.999 | 0.999 | -0.001 [-0.005, +0.002] | -0.002 [-0.005, +0.002] |
| shadow_lighting | s4 | 0.999 | 1.011 | 0.999 | 0.998 | +0.001 [-0.004, +0.005] | -0.000 [-0.004, +0.004] |
| **mean, 24 corrupted** | | 0.964 | 0.959 | 0.954 | 0.959 | -0.010 [-0.014, -0.007] | -0.005 [-0.008, -0.002] |

**Table B — R_fused − max(R_visual, R_ocr) (better component at the fleet level per condition) and the stricter per-(model, subset)-cell version; 95% CIs.**

| type | sev | better component | RRF − best | minmax − best | RRF − best (per cell) | minmax − best (per cell) |
|---|---|---|---|---|---|---|
| defocus_blur | s2 | visual | +0.003 [-0.008, +0.008] | -0.001 [-0.012, +0.003] | -0.005 [-0.013, -0.001] | -0.010 [-0.018, -0.005] |
| defocus_blur | s4 | visual | -0.119 [-0.141, -0.097] | -0.106 [-0.127, -0.085] | -0.127 [-0.149, -0.107] | -0.115 [-0.135, -0.095] |
| motion_blur | s2 | OCR | -0.011 [-0.023, -0.003] | -0.008 [-0.021, -0.000] | -0.017 [-0.030, -0.009] | -0.014 [-0.027, -0.007] |
| motion_blur | s4 | visual | -0.159 [-0.181, -0.136] | -0.102 [-0.120, -0.082] | -0.176 [-0.197, -0.156] | -0.119 [-0.136, -0.102] |
| ink_bleed | s2 | OCR | -0.027 [-0.039, -0.016] | -0.023 [-0.035, -0.012] | -0.030 [-0.043, -0.020] | -0.026 [-0.039, -0.016] |
| ink_bleed | s4 | OCR | -0.070 [-0.096, -0.048] | -0.036 [-0.062, -0.013] | -0.103 [-0.130, -0.082] | -0.070 [-0.097, -0.048] |
| bad_photocopy | s2 | OCR | -0.000 [-0.009, +0.005] | -0.004 [-0.012, +0.002] | -0.004 [-0.013, +0.002] | -0.008 [-0.016, -0.002] |
| bad_photocopy | s4 | OCR | -0.012 [-0.022, -0.003] | -0.010 [-0.020, -0.002] | -0.015 [-0.026, -0.008] | -0.013 [-0.024, -0.006] |
| brightness | s2 | OCR | -0.003 [-0.012, +0.005] | -0.005 [-0.014, +0.003] | -0.005 [-0.015, +0.000] | -0.007 [-0.017, -0.002] |
| brightness | s4 | OCR | -0.008 [-0.019, +0.003] | -0.007 [-0.018, +0.005] | -0.011 [-0.022, -0.002] | -0.010 [-0.022, -0.001] |
| contrast | s2 | OCR | -0.020 [-0.032, -0.009] | -0.013 [-0.025, -0.002] | -0.022 [-0.034, -0.012] | -0.014 [-0.027, -0.005] |
| contrast | s4 | OCR | -0.025 [-0.037, -0.015] | -0.022 [-0.033, -0.012] | -0.027 [-0.039, -0.018] | -0.024 [-0.035, -0.015] |
| jpeg_compression | s2 | OCR | -0.013 [-0.021, -0.005] | -0.012 [-0.021, -0.004] | -0.016 [-0.025, -0.010] | -0.015 [-0.025, -0.009] |
| jpeg_compression | s4 | OCR | -0.012 [-0.022, -0.003] | -0.010 [-0.021, -0.001] | -0.016 [-0.026, -0.008] | -0.014 [-0.024, -0.006] |
| perspective | s2 | OCR | -0.009 [-0.019, -0.001] | -0.009 [-0.018, -0.000] | -0.010 [-0.021, -0.004] | -0.010 [-0.020, -0.004] |
| perspective | s4 | OCR | -0.006 [-0.017, +0.004] | -0.008 [-0.018, +0.003] | -0.008 [-0.021, -0.002] | -0.010 [-0.022, -0.004] |
| pixelate | s2 | OCR | -0.010 [-0.019, -0.002] | -0.006 [-0.016, +0.002] | -0.012 [-0.022, -0.005] | -0.009 [-0.019, -0.001] |
| pixelate | s4 | OCR | -0.010 [-0.024, -0.000] | -0.002 [-0.016, +0.007] | -0.022 [-0.037, -0.012] | -0.014 [-0.028, -0.004] |
| resolution_loss | s2 | OCR | -0.013 [-0.023, -0.005] | -0.010 [-0.019, -0.002] | -0.016 [-0.026, -0.009] | -0.013 [-0.022, -0.005] |
| resolution_loss | s4 | OCR | -0.010 [-0.023, +0.000] | -0.011 [-0.025, -0.001] | -0.015 [-0.029, -0.007] | -0.017 [-0.031, -0.009] |
| rotation | s2 | OCR | -0.010 [-0.021, -0.001] | -0.006 [-0.018, +0.004] | -0.013 [-0.025, -0.005] | -0.010 [-0.022, -0.001] |
| rotation | s4 | OCR | -0.010 [-0.024, +0.002] | -0.009 [-0.023, +0.004] | -0.022 [-0.037, -0.012] | -0.021 [-0.036, -0.011] |
| shadow_lighting | s2 | OCR | -0.010 [-0.020, -0.002] | -0.011 [-0.020, -0.002] | -0.014 [-0.024, -0.006] | -0.014 [-0.024, -0.007] |
| shadow_lighting | s4 | OCR | -0.012 [-0.024, -0.001] | -0.013 [-0.025, -0.002] | -0.015 [-0.027, -0.006] | -0.016 [-0.028, -0.006] |
| **mean, 24 corrupted** | | | -0.024 [-0.031, -0.019] | -0.019 [-0.026, -0.013] | -0.030 [-0.038, -0.025] | -0.025 [-0.032, -0.020] |

**Table A — absolute nDCG@5 (fleet mean): do the fused systems keep the visual fleet's quality?** Δ columns: fused − visual (95% CI).

| condition | visual | OCR | RRF | minmax | Δ RRF − visual | Δ minmax − visual |
|---|---|---|---|---|---|---|
| clean | 0.832 | 0.649 | 0.772 | 0.775 | -0.060 [-0.067, -0.053] | -0.057 [-0.064, -0.050] |
| defocus_blur_s2 | 0.824 | 0.646 | 0.767 | 0.767 | -0.056 [-0.064, -0.049] | -0.056 [-0.064, -0.049] |
| defocus_blur_s4 | 0.516 | 0.241 | 0.383 | 0.396 | -0.133 [-0.153, -0.114] | -0.120 [-0.138, -0.101] |
| motion_blur_s2 | 0.825 | 0.646 | 0.763 | 0.768 | -0.062 [-0.070, -0.054] | -0.058 [-0.066, -0.050] |
| motion_blur_s4 | 0.693 | 0.417 | 0.527 | 0.573 | -0.166 [-0.185, -0.146] | -0.119 [-0.135, -0.102] |
| ink_bleed_s2 | 0.831 | 0.655 | 0.770 | 0.775 | -0.061 [-0.069, -0.054] | -0.056 [-0.063, -0.049] |
| ink_bleed_s4 | 0.750 | 0.597 | 0.689 | 0.713 | -0.061 [-0.072, -0.050] | -0.037 [-0.047, -0.028] |
| bad_photocopy_s2 | 0.832 | 0.650 | 0.774 | 0.775 | -0.057 [-0.065, -0.051] | -0.057 [-0.064, -0.050] |
| bad_photocopy_s4 | 0.831 | 0.650 | 0.769 | 0.773 | -0.062 [-0.070, -0.055] | -0.058 [-0.066, -0.051] |
| brightness_s2 | 0.829 | 0.650 | 0.772 | 0.774 | -0.057 [-0.064, -0.050] | -0.055 [-0.063, -0.048] |
| brightness_s4 | 0.820 | 0.647 | 0.766 | 0.769 | -0.055 [-0.063, -0.048] | -0.051 [-0.059, -0.044] |
| contrast_s2 | 0.828 | 0.652 | 0.766 | 0.773 | -0.063 [-0.070, -0.055] | -0.055 [-0.063, -0.048] |
| contrast_s4 | 0.816 | 0.654 | 0.765 | 0.770 | -0.051 [-0.059, -0.044] | -0.046 [-0.053, -0.039] |
| jpeg_compression_s2 | 0.831 | 0.651 | 0.769 | 0.773 | -0.062 [-0.069, -0.054] | -0.058 [-0.066, -0.051] |
| jpeg_compression_s4 | 0.829 | 0.651 | 0.771 | 0.775 | -0.058 [-0.066, -0.051] | -0.055 [-0.062, -0.048] |
| perspective_s2 | 0.825 | 0.651 | 0.770 | 0.773 | -0.055 [-0.062, -0.048] | -0.052 [-0.060, -0.046] |
| perspective_s4 | 0.817 | 0.647 | 0.767 | 0.769 | -0.050 [-0.057, -0.043] | -0.048 [-0.055, -0.041] |
| pixelate_s2 | 0.831 | 0.652 | 0.772 | 0.777 | -0.058 [-0.066, -0.051] | -0.054 [-0.061, -0.047] |
| pixelate_s4 | 0.814 | 0.639 | 0.755 | 0.762 | -0.060 [-0.067, -0.052] | -0.052 [-0.060, -0.045] |
| resolution_loss_s2 | 0.832 | 0.652 | 0.771 | 0.776 | -0.060 [-0.068, -0.053] | -0.055 [-0.063, -0.049] |
| resolution_loss_s4 | 0.822 | 0.646 | 0.763 | 0.764 | -0.059 [-0.066, -0.052] | -0.057 [-0.065, -0.050] |
| rotation_s2 | 0.827 | 0.651 | 0.771 | 0.777 | -0.056 [-0.064, -0.049] | -0.051 [-0.058, -0.044] |
| rotation_s4 | 0.813 | 0.637 | 0.757 | 0.760 | -0.056 [-0.064, -0.049] | -0.053 [-0.061, -0.046] |
| shadow_lighting_s2 | 0.832 | 0.652 | 0.771 | 0.774 | -0.061 [-0.068, -0.053] | -0.058 [-0.065, -0.051] |
| shadow_lighting_s4 | 0.830 | 0.652 | 0.771 | 0.774 | -0.059 [-0.066, -0.052] | -0.057 [-0.065, -0.050] |
| **mean, 24 corrupted** | 0.804 | 0.620 | 0.738 | 0.745 | -0.066 [-0.072, -0.059] | -0.059 [-0.066, -0.053] |

Clean absolute gap visual − OCR = 0.182 nDCG@5. Fused − OCR at clean: RRF +0.122 [+0.114, +0.132], min–max +0.125 [+0.116, +0.135] (shares of the gap: 0.67 and 0.69).

**Table C — the four pre-named contrasts (fleet-mean differences, 95% CIs).**

| contrast | RRF: ΔR vs visual | RRF: ΔR vs best | minmax: ΔR vs visual | minmax: ΔR vs best | RRF: ΔnDCG vs visual | minmax: ΔnDCG vs visual |
|---|---|---|---|---|---|---|
| defocus_blur_s4 | -0.119 [-0.141, -0.097] | -0.119 [-0.141, -0.097] | -0.106 [-0.127, -0.085] | -0.106 [-0.127, -0.085] | -0.133 [-0.153, -0.114] | -0.120 [-0.138, -0.101] |
| motion_blur_s4 | -0.159 [-0.181, -0.136] | -0.159 [-0.181, -0.136] | -0.102 [-0.120, -0.082] | -0.102 [-0.120, -0.082] | -0.166 [-0.185, -0.146] | -0.119 [-0.135, -0.102] |
| ink_bleed_s4 | -0.013 [-0.027, +0.000] | -0.070 [-0.096, -0.048] | +0.020 [+0.009, +0.032] | -0.036 [-0.062, -0.013] | -0.061 [-0.072, -0.050] | -0.037 [-0.047, -0.028] |
| mean over 24 corrupted | -0.010 [-0.014, -0.007] | -0.024 [-0.031, -0.019] | -0.005 [-0.008, -0.002] | -0.019 [-0.026, -0.013] | -0.066 [-0.072, -0.059] | -0.059 [-0.066, -0.053] |

**Table M — per visual row (macro over the six subsets): R_visual / R_RRF / R_minmax at the three s4 cells and the mean over the 24 corrupted conditions.**

| row | defocus s4 | motion s4 | ink_bleed s4 | mean 24 corrupted | clean nDCG@5 visual / RRF / minmax |
|---|---|---|---|---|---|
| GME-2B | 0.659 / 0.502 / 0.509 | 0.919 / 0.692 / 0.753 | 0.930 / 0.897 / 0.924 | 0.973 / 0.958 / 0.961 | 0.832 / 0.774 / 0.782 |
| ColModernVBERT | 0.289 / 0.351 / 0.397 | 0.475 / 0.527 / 0.599 | 0.800 / 0.848 / 0.883 | 0.926 / 0.939 / 0.948 | 0.811 / 0.768 / 0.756 |
| DSE-2B | 0.631 / 0.500 / 0.493 | 0.919 / 0.694 / 0.744 | 0.948 / 0.904 / 0.936 | 0.973 / 0.959 / 0.964 | 0.828 / 0.772 / 0.770 |
| Ops-ColQwen3-4B | 0.651 / 0.495 / 0.517 | 0.930 / 0.685 / 0.778 | 0.938 / 0.892 / 0.932 | 0.975 / 0.957 / 0.965 | 0.886 / 0.786 / 0.789 |
| ColPali-1.3 | 0.669 / 0.505 / 0.526 | 0.677 / 0.614 / 0.669 | 0.831 / 0.859 / 0.895 | 0.946 / 0.946 / 0.953 | 0.829 / 0.768 / 0.772 |
| ColQwen2 | 0.708 / 0.508 / 0.529 | 0.930 / 0.681 / 0.761 | 0.909 / 0.881 / 0.908 | 0.981 / 0.959 / 0.962 | 0.861 / 0.780 / 0.801 |
| ColQwen2.5 | 0.575 / 0.481 / 0.498 | 0.806 / 0.665 / 0.721 | 0.855 / 0.861 / 0.898 | 0.961 / 0.955 / 0.959 | 0.863 / 0.782 / 0.800 |
| Qwen3-VL-Emb-2B | 0.633 / 0.518 / 0.509 | 0.904 / 0.701 / 0.729 | 0.950 / 0.900 / 0.931 | 0.979 / 0.959 / 0.960 | 0.741 / 0.747 / 0.742 |
| Jina-v4 multi | 0.611 / 0.490 / 0.494 | 0.822 / 0.669 / 0.719 | 0.879 / 0.877 / 0.913 | 0.966 / 0.955 / 0.960 | 0.859 / 0.776 / 0.776 |
| Jina-v4 single | 0.596 / 0.485 / 0.485 | 0.807 / 0.669 / 0.699 | 0.883 / 0.874 / 0.909 | 0.961 / 0.949 / 0.957 | 0.806 / 0.763 / 0.758 |
| Nemotron-3B (reduced) | 0.811 / 0.541 / 0.585 | 0.933 / 0.692 / 0.781 | 0.964 / 0.897 / 0.947 | 0.985 / 0.956 / 0.967 | 0.882 / 0.787 / 0.801 |
| Tomoro-8B (reduced) | 0.653 / 0.504 / 0.515 | 0.949 / 0.698 / 0.782 | 0.963 / 0.903 / 0.939 | 0.982 / 0.963 / 0.966 | 0.877 / 0.779 / 0.790 |

**Table S — per subset (fleet mean over visual-10 within subset): R at defocus s4 and motion s4, visual / OCR / RRF / minmax.**

| subset | clean nDCG@5 visual / OCR / RRF / minmax | defocus s4 R visual / OCR / RRF / minmax | motion s4 R visual / OCR / RRF / minmax | ink_bleed s4 R visual / OCR / RRF / minmax |
|---|---|---|---|---|
| arxivqa | 0.843 / 0.228 / 0.621 / 0.592 | 0.721 / 0.528 / 0.646 / 0.600 | 0.798 / 0.721 / 0.605 / 0.684 | 0.929 / 1.309 / 0.838 / 0.968 |
| docvqa | 0.521 / 0.350 / 0.443 / 0.463 | 0.552 / 0.249 / 0.397 / 0.410 | 0.752 / 0.475 / 0.559 / 0.604 | 0.859 / 0.785 / 0.837 / 0.860 |
| syntheticdocqa_artificial_intelligence | 0.976 / 0.956 / 0.979 / 0.977 | 0.692 / 0.424 / 0.549 / 0.589 | 0.906 / 0.693 / 0.744 / 0.837 | 0.948 / 0.913 / 0.954 / 0.957 |
| syntheticdocqa_government_reports | 0.951 / 0.873 / 0.933 / 0.933 | 0.727 / 0.493 / 0.587 / 0.638 | 0.924 / 0.767 / 0.811 / 0.863 | 0.951 / 0.950 / 0.945 / 0.963 |
| syntheticdocqa_healthcare_industry | 0.973 / 0.917 / 0.968 / 0.973 | 0.647 / 0.358 / 0.494 / 0.522 | 0.862 / 0.625 / 0.714 / 0.746 | 0.937 / 0.899 / 0.921 / 0.932 |
| tatdqa | 0.724 / 0.572 / 0.687 / 0.710 | 0.275 / 0.131 / 0.226 / 0.216 | 0.672 / 0.465 / 0.526 / 0.569 | 0.730 / 0.838 / 0.782 / 0.797 |

### Fused with Surya->BGE-M3 (secondary)

**Table R — relative robustness R (fleet mean, visual-10 × six subsets) by type × severity.** Δ columns: R_fused − R_visual with per-query bootstrap 95% CI.

| type | sev | R_visual | R_ocr | R_RRF | R_minmax | ΔR RRF − visual | ΔR minmax − visual |
|---|---|---|---|---|---|---|---|
| defocus_blur | s2 | 0.989 | 1.001 | 0.989 | 0.990 | -0.000 [-0.009, +0.008] | +0.001 [-0.004, +0.006] |
| defocus_blur | s4 | 0.602 | 0.337 | 0.453 | 0.550 | -0.149 [-0.172, -0.126] | -0.052 [-0.066, -0.039] |
| motion_blur | s2 | 0.992 | 0.995 | 0.990 | 0.992 | -0.001 [-0.010, +0.007] | +0.000 [-0.004, +0.005] |
| motion_blur | s4 | 0.819 | 0.556 | 0.653 | 0.757 | -0.166 [-0.189, -0.143] | -0.062 [-0.077, -0.048] |
| ink_bleed | s2 | 0.998 | 1.006 | 1.000 | 0.998 | +0.002 [-0.006, +0.010] | -0.000 [-0.005, +0.004] |
| ink_bleed | s4 | 0.892 | 0.893 | 0.891 | 0.899 | -0.002 [-0.015, +0.012] | +0.006 [-0.002, +0.015] |
| bad_photocopy | s2 | 1.000 | 0.998 | 1.001 | 0.999 | +0.001 [-0.005, +0.006] | -0.001 [-0.004, +0.003] |
| bad_photocopy | s4 | 0.999 | 1.006 | 1.002 | 0.999 | +0.002 [-0.004, +0.009] | -0.001 [-0.004, +0.003] |
| brightness | s2 | 0.996 | 1.005 | 1.000 | 0.995 | +0.004 [-0.003, +0.011] | -0.001 [-0.005, +0.003] |
| brightness | s4 | 0.981 | 0.989 | 0.984 | 0.982 | +0.004 [-0.005, +0.011] | +0.002 [-0.003, +0.006] |
| contrast | s2 | 0.996 | 0.991 | 0.989 | 0.995 | -0.007 [-0.015, +0.001] | -0.001 [-0.005, +0.003] |
| contrast | s4 | 0.978 | 0.993 | 0.986 | 0.986 | +0.008 [-0.000, +0.017] | +0.008 [+0.003, +0.013] |
| jpeg_compression | s2 | 0.999 | 1.007 | 1.002 | 0.999 | +0.003 [-0.004, +0.010] | +0.000 [-0.004, +0.004] |
| jpeg_compression | s4 | 0.996 | 0.998 | 0.999 | 1.000 | +0.003 [-0.004, +0.010] | +0.004 [-0.000, +0.008] |
| perspective | s2 | 0.991 | 1.013 | 0.998 | 0.995 | +0.007 [-0.002, +0.015] | +0.004 [-0.000, +0.008] |
| perspective | s4 | 0.981 | 1.006 | 0.991 | 0.987 | +0.011 [+0.001, +0.020] | +0.006 [+0.001, +0.011] |
| pixelate | s2 | 0.999 | 1.010 | 0.999 | 0.999 | +0.001 [-0.006, +0.007] | +0.000 [-0.003, +0.004] |
| pixelate | s4 | 0.976 | 0.987 | 0.976 | 0.975 | +0.000 [-0.010, +0.009] | -0.001 [-0.007, +0.004] |
| resolution_loss | s2 | 1.000 | 1.007 | 1.004 | 1.003 | +0.004 [-0.003, +0.011] | +0.003 [-0.000, +0.007] |
| resolution_loss | s4 | 0.986 | 0.989 | 0.991 | 0.985 | +0.005 [-0.005, +0.015] | -0.001 [-0.007, +0.004] |
| rotation | s2 | 0.994 | 1.011 | 1.002 | 0.993 | +0.008 [+0.000, +0.017] | -0.001 [-0.006, +0.003] |
| rotation | s4 | 0.975 | 0.987 | 0.984 | 0.975 | +0.009 [-0.000, +0.019] | +0.000 [-0.006, +0.006] |
| shadow_lighting | s2 | 1.001 | 1.005 | 0.999 | 1.000 | -0.001 [-0.008, +0.005] | -0.001 [-0.005, +0.002] |
| shadow_lighting | s4 | 0.999 | 0.992 | 0.992 | 0.995 | -0.006 [-0.013, +0.001] | -0.003 [-0.007, +0.001] |
| **mean, 24 corrupted** | | 0.964 | 0.949 | 0.953 | 0.960 | -0.011 [-0.016, -0.005] | -0.004 [-0.007, -0.001] |

**Table B — R_fused − max(R_visual, R_ocr) (better component at the fleet level per condition) and the stricter per-(model, subset)-cell version; 95% CIs.**

| type | sev | better component | RRF − best | minmax − best | RRF − best (per cell) | minmax − best (per cell) |
|---|---|---|---|---|---|---|
| defocus_blur | s2 | OCR | -0.012 [-0.026, -0.000] | -0.011 [-0.025, +0.002] | -0.017 [-0.030, -0.009] | -0.015 [-0.029, -0.008] |
| defocus_blur | s4 | visual | -0.149 [-0.172, -0.126] | -0.052 [-0.066, -0.039] | -0.154 [-0.176, -0.134] | -0.057 [-0.072, -0.046] |
| motion_blur | s2 | OCR | -0.005 [-0.018, +0.003] | -0.003 [-0.017, +0.003] | -0.010 [-0.023, -0.004] | -0.009 [-0.022, -0.004] |
| motion_blur | s4 | visual | -0.166 [-0.189, -0.143] | -0.062 [-0.077, -0.048] | -0.176 [-0.199, -0.155] | -0.073 [-0.087, -0.060] |
| ink_bleed | s2 | OCR | -0.005 [-0.016, +0.004] | -0.008 [-0.020, +0.001] | -0.011 [-0.022, -0.003] | -0.013 [-0.025, -0.006] |
| ink_bleed | s4 | OCR | -0.002 [-0.019, +0.007] | +0.006 [-0.013, +0.012] | -0.035 [-0.050, -0.026] | -0.027 [-0.040, -0.021] |
| bad_photocopy | s2 | visual | +0.001 [-0.007, +0.005] | -0.001 [-0.008, +0.002] | -0.003 [-0.012, +0.001] | -0.004 [-0.013, -0.001] |
| bad_photocopy | s4 | OCR | -0.004 [-0.015, +0.005] | -0.007 [-0.019, +0.000] | -0.007 [-0.019, -0.001] | -0.010 [-0.022, -0.004] |
| brightness | s2 | OCR | -0.005 [-0.015, +0.004] | -0.010 [-0.021, -0.001] | -0.010 [-0.021, -0.003] | -0.015 [-0.025, -0.008] |
| brightness | s4 | OCR | -0.005 [-0.017, +0.005] | -0.007 [-0.019, +0.003] | -0.014 [-0.026, -0.006] | -0.016 [-0.028, -0.009] |
| contrast | s2 | visual | -0.007 [-0.015, -0.000] | -0.001 [-0.007, +0.003] | -0.013 [-0.024, -0.006] | -0.007 [-0.016, -0.002] |
| contrast | s4 | OCR | -0.007 [-0.018, +0.005] | -0.007 [-0.020, +0.004] | -0.012 [-0.024, -0.005] | -0.012 [-0.024, -0.006] |
| jpeg_compression | s2 | OCR | -0.006 [-0.016, +0.003] | -0.008 [-0.019, +0.000] | -0.011 [-0.022, -0.004] | -0.014 [-0.025, -0.007] |
| jpeg_compression | s4 | OCR | +0.001 [-0.010, +0.007] | +0.002 [-0.010, +0.006] | -0.007 [-0.018, -0.001] | -0.006 [-0.017, -0.001] |
| perspective | s2 | OCR | -0.015 [-0.027, -0.003] | -0.018 [-0.031, -0.004] | -0.019 [-0.032, -0.009] | -0.021 [-0.035, -0.012] |
| perspective | s4 | OCR | -0.014 [-0.027, -0.002] | -0.019 [-0.032, -0.005] | -0.017 [-0.031, -0.008] | -0.021 [-0.035, -0.012] |
| pixelate | s2 | OCR | -0.011 [-0.022, -0.001] | -0.011 [-0.023, -0.000] | -0.014 [-0.026, -0.007] | -0.014 [-0.026, -0.007] |
| pixelate | s4 | OCR | -0.011 [-0.025, +0.000] | -0.012 [-0.027, -0.001] | -0.015 [-0.030, -0.010] | -0.017 [-0.032, -0.012] |
| resolution_loss | s2 | OCR | -0.003 [-0.015, +0.006] | -0.004 [-0.016, +0.005] | -0.008 [-0.020, -0.001] | -0.009 [-0.021, -0.002] |
| resolution_loss | s4 | OCR | +0.002 [-0.012, +0.010] | -0.005 [-0.020, +0.002] | -0.005 [-0.020, +0.002] | -0.012 [-0.026, -0.007] |
| rotation | s2 | OCR | -0.008 [-0.021, +0.004] | -0.018 [-0.033, -0.005] | -0.011 [-0.024, -0.002] | -0.020 [-0.035, -0.012] |
| rotation | s4 | OCR | -0.002 [-0.017, +0.010] | -0.012 [-0.027, +0.001] | -0.007 [-0.023, -0.000] | -0.016 [-0.033, -0.010] |
| shadow_lighting | s2 | OCR | -0.006 [-0.015, +0.001] | -0.006 [-0.016, +0.001] | -0.011 [-0.021, -0.005] | -0.010 [-0.020, -0.005] |
| shadow_lighting | s4 | visual | -0.006 [-0.014, +0.000] | -0.003 [-0.009, +0.001] | -0.008 [-0.019, -0.004] | -0.005 [-0.015, -0.003] |
| **mean, 24 corrupted** | | | -0.019 [-0.026, -0.013] | -0.011 [-0.019, -0.006] | -0.025 [-0.033, -0.021] | -0.018 [-0.026, -0.015] |

**Table A — absolute nDCG@5 (fleet mean): do the fused systems keep the visual fleet's quality?** Δ columns: fused − visual (95% CI).

| condition | visual | OCR | RRF | minmax | Δ RRF − visual | Δ minmax − visual |
|---|---|---|---|---|---|---|
| clean | 0.832 | 0.629 | 0.730 | 0.795 | -0.101 [-0.111, -0.092] | -0.037 [-0.042, -0.032] |
| defocus_blur_s4 | 0.516 | 0.225 | 0.347 | 0.454 | -0.169 [-0.188, -0.149] | -0.062 [-0.074, -0.051] |
| motion_blur_s4 | 0.693 | 0.372 | 0.493 | 0.615 | -0.200 [-0.220, -0.180] | -0.077 [-0.090, -0.065] |
| ink_bleed_s4 | 0.750 | 0.577 | 0.665 | 0.726 | -0.085 [-0.095, -0.074] | -0.024 [-0.031, -0.017] |
| **mean, 24 corrupted** | 0.804 | 0.598 | 0.699 | 0.766 | -0.105 [-0.114, -0.097] | -0.038 [-0.043, -0.034] |

Clean absolute gap visual − OCR = 0.203 nDCG@5. Fused − OCR at clean: RRF +0.101 [+0.092, +0.112], min–max +0.166 [+0.153, +0.180] (shares of the gap: 0.50 and 0.82).

**Table C — the four pre-named contrasts (fleet-mean differences, 95% CIs).**

| contrast | RRF: ΔR vs visual | RRF: ΔR vs best | minmax: ΔR vs visual | minmax: ΔR vs best | RRF: ΔnDCG vs visual | minmax: ΔnDCG vs visual |
|---|---|---|---|---|---|---|
| defocus_blur_s4 | -0.149 [-0.172, -0.126] | -0.149 [-0.172, -0.126] | -0.052 [-0.066, -0.039] | -0.052 [-0.066, -0.039] | -0.169 [-0.188, -0.149] | -0.062 [-0.074, -0.051] |
| motion_blur_s4 | -0.166 [-0.189, -0.143] | -0.166 [-0.189, -0.143] | -0.062 [-0.077, -0.048] | -0.062 [-0.077, -0.048] | -0.200 [-0.220, -0.180] | -0.077 [-0.090, -0.065] |
| ink_bleed_s4 | -0.002 [-0.015, +0.012] | -0.002 [-0.019, +0.007] | +0.006 [-0.002, +0.015] | +0.006 [-0.013, +0.012] | -0.085 [-0.095, -0.074] | -0.024 [-0.031, -0.017] |
| mean over 24 corrupted | -0.011 [-0.016, -0.005] | -0.019 [-0.026, -0.013] | -0.004 [-0.007, -0.001] | -0.011 [-0.019, -0.006] | -0.105 [-0.114, -0.097] | -0.038 [-0.043, -0.034] |

### Sensitivity — RRF with trec tie-broken ranks instead of competition ranks

| OCR row | contrast | ΔR vs visual, competition ranks (primary) | ΔR vs visual, trec-rule ranks | ΔnDCG vs visual, primary | ΔnDCG vs visual, trec-rule |
|---|---|---|---|---|---|
| Surya->BM25 | defocus_blur_s4 | -0.119 [-0.141, -0.097] | -0.122 [-0.144, -0.100] | -0.133 [-0.153, -0.114] | -0.137 [-0.157, -0.118] |
| Surya->BM25 | motion_blur_s4 | -0.159 [-0.181, -0.136] | -0.158 [-0.180, -0.135] | -0.166 [-0.185, -0.146] | -0.167 [-0.186, -0.147] |
| Surya->BM25 | ink_bleed_s4 | -0.013 [-0.027, +0.000] | -0.009 [-0.023, +0.005] | -0.061 [-0.072, -0.050] | -0.061 [-0.072, -0.050] |
| Surya->BM25 | mean over 24 corrupted | -0.010 [-0.014, -0.007] | -0.010 [-0.014, -0.007] | -0.066 [-0.072, -0.059] | -0.069 [-0.075, -0.062] |
| Surya->BGE-M3 | defocus_blur_s4 | -0.149 [-0.172, -0.126] | -0.140 [-0.163, -0.117] | -0.169 [-0.188, -0.149] | -0.163 [-0.181, -0.143] |
| Surya->BGE-M3 | motion_blur_s4 | -0.166 [-0.189, -0.143] | -0.160 [-0.184, -0.137] | -0.200 [-0.220, -0.180] | -0.196 [-0.216, -0.176] |
| Surya->BGE-M3 | ink_bleed_s4 | -0.002 [-0.015, +0.012] | -0.001 [-0.014, +0.012] | -0.085 [-0.095, -0.074] | -0.084 [-0.095, -0.073] |
| Surya->BGE-M3 | mean over 24 corrupted | -0.011 [-0.016, -0.005] | -0.011 [-0.016, -0.005] | -0.105 [-0.114, -0.097] | -0.104 [-0.113, -0.096] |

### The two tabfquad cells (clean + jpeg_compression s2; not in the fleet means)

| OCR row | variant | clean nDCG@5 visual / OCR / fused | R jpeg s2 visual / OCR / fused | ΔR fused − visual (CI) | ΔnDCG clean fused − visual (CI) |
|---|---|---|---|---|---|
| Surya->BM25 | RRF (k=60) | 0.905 / 0.580 / 0.775 | 1.003 / 1.002 / 1.004 | +0.002 [-0.006, +0.010] | -0.130 [-0.162, -0.099] |
| Surya->BM25 | min-max | 0.905 / 0.580 / 0.820 | 1.003 / 1.002 / 1.003 | +0.001 [-0.004, +0.006] | -0.085 [-0.107, -0.064] |
| Surya->BGE-M3 | RRF (k=60) | 0.905 / 0.894 / 0.921 | 1.003 / 1.004 / 0.996 | -0.007 [-0.015, +0.001] | +0.016 [+0.005, +0.027] |
| Surya->BGE-M3 | min-max | 0.905 / 0.894 / 0.935 | 1.003 / 1.004 / 0.999 | -0.003 [-0.010, +0.003] | +0.030 [+0.021, +0.039] |

## Outcome against the PS-0.3 prediction

Prediction: fusion is at least as robust as the better component under blur (where the transcript fails first) and closes part of the absolute-quality gap. Point estimates and CIs (fleet level, Surya→BM25 primary):

| variant | cell | better component | R_fused − R_best (CI) | holds at the point | CI excludes 0 |
|---|---|---|---|---|---|
| Surya->BM25 · RRF (k=60) | defocus_blur_s2 | visual | +0.003 [-0.008, +0.008] | yes | no |
| Surya->BM25 · RRF (k=60) | defocus_blur_s4 | visual | -0.119 [-0.141, -0.097] | no | yes |
| Surya->BM25 · RRF (k=60) | motion_blur_s2 | ocr | -0.011 [-0.023, -0.003] | no | yes |
| Surya->BM25 · RRF (k=60) | motion_blur_s4 | visual | -0.159 [-0.181, -0.136] | no | yes |
| Surya->BM25 · min-max | defocus_blur_s2 | visual | -0.001 [-0.012, +0.003] | no | no |
| Surya->BM25 · min-max | defocus_blur_s4 | visual | -0.106 [-0.127, -0.085] | no | yes |
| Surya->BM25 · min-max | motion_blur_s2 | ocr | -0.008 [-0.021, -0.000] | no | yes |
| Surya->BM25 · min-max | motion_blur_s4 | visual | -0.102 [-0.120, -0.082] | no | yes |
| Surya->BGE-M3 · RRF (k=60) | defocus_blur_s2 | ocr | -0.012 [-0.026, -0.000] | no | yes |
| Surya->BGE-M3 · RRF (k=60) | defocus_blur_s4 | visual | -0.149 [-0.172, -0.126] | no | yes |
| Surya->BGE-M3 · RRF (k=60) | motion_blur_s2 | ocr | -0.005 [-0.018, +0.003] | no | no |
| Surya->BGE-M3 · RRF (k=60) | motion_blur_s4 | visual | -0.166 [-0.189, -0.143] | no | yes |
| Surya->BGE-M3 · min-max | defocus_blur_s2 | ocr | -0.011 [-0.025, +0.002] | no | no |
| Surya->BGE-M3 · min-max | defocus_blur_s4 | visual | -0.052 [-0.066, -0.039] | no | yes |
| Surya->BGE-M3 · min-max | motion_blur_s2 | ocr | -0.003 [-0.017, +0.003] | no | no |
| Surya->BGE-M3 · min-max | motion_blur_s4 | visual | -0.062 [-0.077, -0.048] | no | yes |

## Reading

Bolting the Surya→BM25 transcript onto a visual retriever with untuned, equal-weight fusion does not buy robustness: at severe blur the fused systems keep less of their clean score than the visual fleet alone (defocus s4 R 0.48–0.50 against 0.60, motion s4 0.66–0.72 against 0.82, every CI far from zero), because half of the fused evidence now comes from a transcript that has already collapsed (R_ocr 0.36 and 0.62), so the PS-0.3 prediction fails under blur for both fusion rules and both Surya rows. In absolute terms fusion lands between its components — about two thirds of the way up from the OCR row to the visual fleet at clean (0.77 against 0.65 and 0.83) — so it closes most of the OCR row's quality gap but never reaches, let alone exceeds, the visual fleet (−0.06 nDCG@5 at clean and on average over the corrupted cells), the only rows that gain being the weakest ones (ColModernVBERT becomes more robust at every reported cell, defocus s4 R 0.29 → 0.35/0.40, while giving up clean quality; Qwen3-VL-Embedding-2B, the lowest clean visual row, gains 0.006 clean nDCG with RRF). Away from blur the fused rows sit within ±0.015 R of the visual fleet, min–max is consistently the gentler rule (a peaked visual score distribution can outvote a flat or spuriously peaked OCR one, whereas RRF gives the failing component's arbitrary top ranks full weight), and the dense Surya→BGE-M3 partner fuses better than BM25 (min–max: clean −0.037, defocus s4 ΔR −0.052 [−0.066, −0.039], ink_bleed s4 a tie with the better component, +0.006 [−0.013, +0.012]), but the ordering visual alone ≥ fused ≥ OCR alone under blur holds in every configuration, including the trec-tie-rule sensitivity variant (all shifts ≤ 0.01).

**Outcome against the prediction.** The robustness half fails: at defocus s4 and motion s4 the better component is the visual fleet and both fused variants fall short of it by 0.05–0.17 R with CIs excluding zero (Surya→BM25: RRF −0.119 [−0.141, −0.097] and −0.159 [−0.181, −0.136]; min–max −0.106 [−0.127, −0.085] and −0.102 [−0.120, −0.082]; Surya→BGE-M3 min–max −0.052 and −0.062). The gap-closing half holds only relative to the OCR row (0.67–0.82 of the clean gap is recovered), not relative to the visual fleet, which the fused systems never reach at any cell. Averaged over the 24 corrupted conditions the fused systems are 0.005–0.011 R less robust than the visual fleet and 0.011–0.024 R below the better component at each condition (CIs exclude zero), and 0.04–0.10 nDCG@5 below it in absolute terms.

_Interpretation, not a claim:_ under index-time blur the transcript loses the gold page first (the OCR row's R is the lowest of the three at both blur cells), and an untuned equal-weight combination cannot down-weight a partner that has failed; a hybrid that re-weights by transcript confidence, or a tuned weight favouring the visual side, is not part of this analysis and is not evaluated here.

## Caveats

- The Surya panel is the reduced grid (clean + s2/s4) on six subsets (plus two tabfquad cells); the fleet means here are not the paper's ten-subset, 49-condition visual-10 means, and the tabfquad cells are excluded from them to keep the panel balanced.
- Fusing a lexical (or dense text) system with a visual retriever is a standard hybrid-retrieval baseline, not a contribution; it is reported as a descriptive robustness reading of the frozen matrices.
- BM25 scores are unbounded and query-dependent while the visual scores are cosine or MaxSim sums; that is why score fusion uses per-query min–max normalization, and why RRF (rank-only) is the primary comparison. Fusion weights were not tuned (equal weights, k = 60); a tuned hybrid could look different in either direction.
- RRF is computed over the full candidate list with competition ranks; BM25 gives exactly zero to a large share of pages (up to ~60% per query on arxivqa clean), so the choice of tie convention matters — the trec-rule variant is shown as a sensitivity check.
- Both components are corrupted at the same cell; the fused system's clean reference is the fusion of the two clean matrices, so R_fused is a within-system ratio like every other R in the store. Fusion is composed from persisted scores; the BM25 corpus statistics are those of the stored run (no recompute), exactly as the matrices were scored.
- Exploratory: per-query bootstrap CIs, no multiplicity correction, two OCR rows × two fusion variants × 25 cells; the four pre-named contrasts are the ones to read, the rest is context.

## Files

`fusion_results.json` (all numbers, per model, per subset, per (model, subset) R, CIs), `cells_<subset>.npz/json` (per-query nDCG@5 for every system and cell + verification), `common_fusion.py`, `compute_fusion_cells.py`, `aggregate_fusion.py`, `peek_matrices.py`.
