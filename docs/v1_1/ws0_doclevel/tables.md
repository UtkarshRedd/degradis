### T1. Document structure per subset (corpus_manifest.csv)

| subset | pages | documents | multi-page docs | % pages in multi-page docs | pages/doc median (max) | queries | queries with gold in a multi-page doc | queries with >1 gold page | (query, doc) pairs with >1 gold page |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| arxivqa | 500 | 500 | 0 | 0.0 | 1 (1) | 500 | 0 | 0 | 0 |
| docvqa | 500 | 500 | 0 | 0.0 | 1 (1) | 500 | 0 | 0 | 0 |
| infovqa | 500 | 500 | 0 | 0.0 | 1 (1) | 500 | 0 | 0 | 0 |
| shiftproject | 1000 | 5 | 5 | 100.0 | 172 (333) | 100 | 100 | 0 | 0 |
| syntheticdocqa_artificial_intelligence | 968 | 79 | 64 | 98.5 | 4 (126) | 100 | 100 | 0 | 0 |
| syntheticdocqa_energy | 977 | 87 | 79 | 99.2 | 5 (109) | 100 | 100 | 0 | 0 |
| syntheticdocqa_government_reports | 972 | 93 | 85 | 99.2 | 8 (54) | 100 | 100 | 0 | 0 |
| syntheticdocqa_healthcare_industry | 965 | 85 | 77 | 99.2 | 6 (120) | 100 | 100 | 0 | 0 |
| tabfquad | 70 | 70 | 0 | 0.0 | 1 (1) | 280 | 0 | 0 | 0 |
| tatdqa | 277 | 277 | 0 | 0.0 | 1 (1) | 1663 | 0 | 0 | 0 |

### T2. Verification of the stored page-level metrics (results.jsonl) from the fp16 matrices

| subset | cells (matrices) | verified vs store | max dev nDCG@5 | max dev recall@1 | max dev MRR | cells > 1e-6 (nDCG@5) | reindexed sidecars | doc-level cross-check cells / max dev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shiftproject | 594 | 594 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 5 | 41 / 0.0e+00 |
| syntheticdocqa_artificial_intelligence | 639 | 639 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 45 / 0.0e+00 |
| syntheticdocqa_energy | 587 | 587 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 39 / 0.0e+00 |
| syntheticdocqa_government_reports | 590 | 590 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 42 / 0.0e+00 |
| syntheticdocqa_healthcare_industry | 590 | 590 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 42 / 0.0e+00 |
| tabfquad | 593 | 593 | 0.0e+00 | 0.0e+00 | 4.4e-06 | 0 | 0 | 41 / 0.0e+00 |
| tatdqa | 639 | 639 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 45 / 0.0e+00 |

### T2b. Single-page subsets: document level == page level (identity check)

| subset | variant | max |doc - page| per query-cell | query-cells differing | max |mean diff| |
|---|---|---:|---:|---:|
| tabfquad | max | 6.9e-02 | 1 | 2.5e-04 |
| tabfquad | top2 | 6.9e-02 | 1 | 2.5e-04 |
| tabfquad | nosib | 6.9e-02 | 1 | 2.5e-04 |
| tatdqa | max | 0.0e+00 | 0 | 0.0e+00 |
| tatdqa | top2 | 0.0e+00 | 0 | 0.0e+00 |
| tatdqa | nosib | 0.0e+00 | 0 | 0.0e+00 |

### T3. Clean ceilings, visual-10 fleet mean (page vs document level)

| subset | pages -> documents | clean page nDCG@5 | clean doc nDCG@5 (max) | clean page recall@1 | clean doc recall@1 (max) |
|---|---:|---:|---:|---:|---:|
| shiftproject | 1000 -> 5 | 0.831 | 0.975 | 0.713 | 0.937 |
| syntheticdocqa_artificial_intelligence | 968 -> 79 | 0.976 | 0.996 | 0.946 | 0.990 |
| syntheticdocqa_energy | 977 -> 87 | 0.936 | 0.981 | 0.902 | 0.967 |
| syntheticdocqa_government_reports | 972 -> 93 | 0.951 | 0.991 | 0.897 | 0.976 |
| syntheticdocqa_healthcare_industry | 965 -> 85 | 0.973 | 0.995 | 0.939 | 0.988 |

### T4. Damaging types: visual-10 fleet mean, macro over the 4 synthetic subsets (nDCG@5-based R)

| type | s | R_page | R_doc (max) | gap = R_doc - R_page | 95% CI (per-query bootstrap) | frac resamples gap>0 | models gap>0 | R_doc (top2) | gap top2 | R_doc (nosib control) | sibling part | pool part |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| defocus_blur | 1 | 1.000 | 0.999 | -0.001 | [-0.003, +0.002] | 0.247 | 6/10 | 0.997 | -0.003 | 0.999 | -0.000 | -0.001 |
| defocus_blur | 2 | 0.998 | 0.999 | +0.001 | [-0.002, +0.004] | 0.777 | 5/10 | 0.996 | -0.001 | 0.999 | -0.001 | +0.002 |
| defocus_blur | 3 | 0.977 | 0.990 | +0.013 | [+0.008, +0.018] | 1.000 | 9/10 | 0.989 | +0.013 | 0.985 | +0.005 | +0.008 |
| defocus_blur | 4 | 0.687 | 0.847 | +0.160 | [+0.139, +0.183] | 1.000 | 10/10 | 0.849 | +0.162 | 0.749 | +0.098 | +0.062 |
| motion_blur | 1 | 0.999 | 1.000 | +0.001 | [-0.002, +0.003] | 0.703 | 6/10 | 0.998 | -0.001 | 1.000 | -0.000 | +0.001 |
| motion_blur | 2 | 0.996 | 0.999 | +0.003 | [+0.000, +0.006] | 0.989 | 6/10 | 0.998 | +0.002 | 0.999 | -0.000 | +0.003 |
| motion_blur | 3 | 0.993 | 0.997 | +0.004 | [+0.000, +0.007] | 0.975 | 5/10 | 0.996 | +0.003 | 0.996 | +0.001 | +0.002 |
| motion_blur | 4 | 0.896 | 0.961 | +0.065 | [+0.054, +0.077] | 1.000 | 9/10 | 0.961 | +0.065 | 0.921 | +0.040 | +0.025 |
| ink_bleed | 1 | 1.002 | 1.001 | -0.001 | [-0.003, +0.001] | 0.151 | 6/10 | 0.999 | -0.003 | 1.001 | -0.000 | -0.001 |
| ink_bleed | 2 | 1.001 | 1.001 | +0.000 | [-0.002, +0.002] | 0.485 | 4/10 | 0.999 | -0.002 | 1.001 | -0.000 | +0.000 |
| ink_bleed | 3 | 0.998 | 1.000 | +0.001 | [-0.001, +0.004] | 0.852 | 4/10 | 0.998 | -0.001 | 1.000 | -0.000 | +0.002 |
| ink_bleed | 4 | 0.947 | 0.986 | +0.039 | [+0.029, +0.050] | 1.000 | 10/10 | 0.983 | +0.036 | 0.972 | +0.014 | +0.025 |
| bad_photocopy | 1 | 1.002 | 1.002 | -0.001 | [-0.003, +0.001] | 0.167 | 5/10 | 1.000 | -0.002 | 1.003 | -0.001 | +0.000 |
| bad_photocopy | 2 | 1.002 | 1.002 | -0.001 | [-0.003, +0.001] | 0.199 | 5/10 | 1.000 | -0.002 | 1.003 | -0.001 | +0.000 |
| bad_photocopy | 3 | 1.003 | 1.002 | -0.001 | [-0.003, +0.001] | 0.224 | 3/10 | 1.000 | -0.003 | 1.003 | -0.001 | +0.000 |
| bad_photocopy | 4 | 1.003 | 1.002 | -0.001 | [-0.004, +0.001] | 0.155 | 5/10 | 1.000 | -0.003 | 1.003 | -0.001 | -0.000 |

### T5. All 12 types at s2 and s4: visual-10 fleet mean, macro over the 4 synthetic subsets

| type | R_page s2 | R_doc s2 | gap s2 [CI] | R_page s4 | R_doc s4 | gap s4 [CI] |
|---|---:|---:|---|---:|---:|---|
| bad_photocopy | 1.002 | 1.002 | -0.001 [-0.003, +0.001] | 1.003 | 1.002 | -0.001 [-0.004, +0.001] |
| brightness | 0.999 | 1.000 | +0.001 [-0.001, +0.003] | 1.000 | 1.000 | -0.000 [-0.003, +0.002] |
| contrast | 0.999 | 1.001 | +0.002 [-0.001, +0.004] | 0.996 | 0.999 | +0.003 [+0.000, +0.006] |
| defocus_blur | 0.998 | 0.999 | +0.001 [-0.002, +0.004] | 0.687 | 0.847 | +0.160 [+0.139, +0.183] |
| ink_bleed | 1.001 | 1.001 | +0.000 [-0.002, +0.002] | 0.947 | 0.986 | +0.039 [+0.029, +0.050] |
| jpeg_compression | 1.002 | 1.001 | -0.001 [-0.002, +0.001] | 1.001 | 1.000 | -0.000 [-0.002, +0.002] |
| motion_blur | 0.996 | 0.999 | +0.003 [+0.000, +0.006] | 0.896 | 0.961 | +0.065 [+0.054, +0.077] |
| perspective | 0.997 | 1.000 | +0.003 [+0.000, +0.006] | 0.990 | 0.996 | +0.006 [+0.003, +0.009] |
| pixelate | 1.000 | 1.000 | +0.000 [-0.002, +0.002] | 0.994 | 0.999 | +0.004 [+0.001, +0.008] |
| resolution_loss | 1.000 | 1.000 | +0.000 [-0.002, +0.002] | 0.997 | 0.998 | +0.001 [-0.001, +0.004] |
| rotation | 0.999 | 1.000 | +0.001 [-0.002, +0.003] | 0.991 | 0.996 | +0.005 [+0.001, +0.009] |
| shadow_lighting | 1.001 | 1.001 | -0.000 [-0.003, +0.002] | 1.002 | 1.002 | +0.000 [-0.002, +0.002] |

### T6. Per-subset visual-10 fleet gap (R_doc(max) - R_page, nDCG@5) with per-query bootstrap CIs, damaging types s2-s4

| type | s | shiftproject | synth_artificial_intelligence | synth_energy | synth_government_reports | synth_healthcare_industry |
|---|---:|---|---|---|---|---|
| defocus_blur | 2 | +0.015 [+0.000, +0.029] (5-doc pool; recall@1 gap +0.024) | +0.001 [-0.004, +0.007] | +0.003 [-0.004, +0.009] | -0.001 [-0.006, +0.005] | +0.001 [-0.002, +0.004] |
| defocus_blur | 3 | +0.078 [+0.051, +0.106] (5-doc pool; recall@1 gap +0.088) | +0.007 [+0.002, +0.013] | +0.009 [-0.004, +0.021] | +0.015 [+0.007, +0.024] | +0.020 [+0.009, +0.033] |
| defocus_blur | 4 | +0.507 [+0.450, +0.564] (5-doc pool; recall@1 gap +0.456) | +0.160 [+0.121, +0.199] | +0.171 [+0.122, +0.222] | +0.121 [+0.092, +0.153] | +0.188 [+0.140, +0.245] |
| motion_blur | 2 | +0.016 [+0.001, +0.030] (5-doc pool; recall@1 gap +0.030) | +0.002 [-0.002, +0.006] | +0.007 [+0.002, +0.013] | +0.001 [-0.005, +0.008] | +0.002 [-0.002, +0.006] |
| motion_blur | 3 | +0.036 [+0.018, +0.055] (5-doc pool; recall@1 gap +0.044) | +0.003 [-0.002, +0.009] | +0.004 [-0.006, +0.013] | -0.002 [-0.009, +0.004] | +0.008 [+0.002, +0.014] |
| motion_blur | 4 | +0.219 [+0.181, +0.259] (5-doc pool; recall@1 gap +0.224) | +0.048 [+0.033, +0.064] | +0.062 [+0.039, +0.090] | +0.040 [+0.026, +0.054] | +0.111 [+0.078, +0.146] |
| ink_bleed | 2 | +0.013 [+0.002, +0.025] (5-doc pool; recall@1 gap +0.022) | +0.000 [-0.004, +0.004] | +0.002 [-0.004, +0.007] | -0.003 [-0.008, +0.002] | +0.001 [-0.003, +0.004] |
| ink_bleed | 3 | +0.032 [+0.015, +0.049] (5-doc pool; recall@1 gap +0.046) | -0.001 [-0.005, +0.002] | +0.001 [-0.005, +0.007] | +0.002 [-0.004, +0.009] | +0.004 [-0.000, +0.008] |
| ink_bleed | 4 | +0.194 [+0.150, +0.241] (5-doc pool; recall@1 gap +0.215) | +0.027 [+0.015, +0.041] | +0.034 [+0.014, +0.056] | +0.038 [+0.020, +0.060] | +0.056 [+0.032, +0.085] |
| bad_photocopy | 2 | +0.004 [-0.007, +0.015] (5-doc pool; recall@1 gap +0.012) | -0.002 [-0.006, +0.001] | -0.000 [-0.006, +0.004] | -0.001 [-0.004, +0.001] | +0.001 [-0.002, +0.003] |
| bad_photocopy | 3 | +0.001 [-0.009, +0.012] (5-doc pool; recall@1 gap +0.013) | -0.003 [-0.007, +0.001] | +0.002 [-0.004, +0.007] | -0.002 [-0.005, +0.001] | +0.000 [-0.003, +0.003] |
| bad_photocopy | 4 | +0.008 [-0.004, +0.019] (5-doc pool; recall@1 gap +0.018) | -0.005 [-0.010, -0.001] | +0.003 [-0.003, +0.009] | -0.002 [-0.007, +0.002] | +0.000 [-0.004, +0.003] |

### T7. Per-system R_page vs R_doc(max) at s4, macro over the synthetic subsets where the system has the cell

| system | n subsets | defocus_blur s4: R_page / R_doc / gap | motion_blur s4: R_page / R_doc / gap | ink_bleed s4: R_page / R_doc / gap | bad_photocopy s4: R_page / R_doc / gap |
|---|---:|---|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct (visual-10) | 4 | 0.747 / 0.906 / +0.158 | 0.971 / 0.994 / +0.023 | 0.977 / 0.992 / +0.015 | 1.000 / 0.999 / -0.001 |
| ModernVBERT/colmodernvbert (visual-10) | 4 | 0.301 / 0.537 / +0.236 | 0.564 / 0.795 / +0.230 | 0.871 / 0.957 / +0.086 | 1.003 / 0.998 / -0.005 |
| MrLight/dse-qwen2-2b-mrl-v1 (visual-10) | 4 | 0.744 / 0.893 / +0.150 | 0.995 / 0.995 / -0.001 | 0.996 / 1.001 / +0.005 | 1.000 / 1.000 / +0.000 |
| OpenSearch-AI/Ops-Colqwen3-4B (visual-10) | 4 | 0.740 / 0.878 / +0.138 | 0.974 / 0.998 / +0.025 | 0.987 / 0.999 / +0.012 | 0.998 / 1.000 / +0.002 |
| Qwen/Qwen3-VL-Embedding-2B (visual-10) | 4 | 0.737 / 0.854 / +0.118 | 0.978 / 0.989 / +0.012 | 0.992 / 0.997 / +0.005 | 1.022 / 1.016 / -0.006 |
| jinaai/jina-embeddings-v4#multi (visual-10) | 4 | 0.709 / 0.866 / +0.157 | 0.923 / 0.977 / +0.054 | 0.946 / 0.988 / +0.041 | 0.996 / 0.999 / +0.003 |
| jinaai/jina-embeddings-v4#single (visual-10) | 4 | 0.693 / 0.883 / +0.189 | 0.909 / 0.976 / +0.067 | 0.942 / 0.991 / +0.049 | 0.998 / 1.001 / +0.002 |
| vidore/colpali-v1.3 (visual-10) | 4 | 0.767 / 0.902 / +0.134 | 0.758 / 0.914 / +0.156 | 0.879 / 0.964 / +0.085 | 1.006 / 1.004 / -0.003 |
| vidore/colqwen2-v1.0 (visual-10) | 4 | 0.800 / 0.916 / +0.116 | 0.983 / 0.996 / +0.013 | 0.961 / 0.993 / +0.032 | 1.003 / 1.000 / -0.003 |
| vidore/colqwen2.5-v0.2 (visual-10) | 4 | 0.633 / 0.838 / +0.205 | 0.905 / 0.978 / +0.073 | 0.918 / 0.977 / +0.059 | 0.999 / 1.000 / +0.001 |
| TomoroAI/tomoro-colqwen3-embed-8b | 4 | 0.739 / 0.886 / +0.147 | 0.991 / 0.998 / +0.007 | 1.000 / 0.998 / -0.002 | 1.003 / 1.001 / -0.002 |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | 4 | 0.871 / 0.956 / +0.085 | 0.974 / 0.998 / +0.024 | 0.986 / 0.998 / +0.012 | 0.997 / 1.000 / +0.003 |
| ocr/bge-m3-surya | 3 | 0.380 / 0.507 / +0.127 | 0.643 / 0.867 / +0.224 | 0.956 / 0.986 / +0.030 | 1.000 / 1.001 / +0.001 |
| ocr/bm25-surya | 3 | 0.425 / 0.556 / +0.131 | 0.695 / 0.874 / +0.180 | 0.921 / 0.970 / +0.049 | 0.998 / 1.000 / +0.001 |
| ocr/bm25-tesseract | 2 | 0.025 / 0.098 / +0.073 | 0.024 / 0.094 / +0.070 | 0.350 / 0.567 / +0.216 | 0.900 / 0.981 / +0.081 |

### T8. Mechanism at defocus_blur:4 (and the other damaging types at s4), visual-10 pooled over the 4 synthetic subsets

| condition | selection | n (query x model) | rescued at doc level (max) | rescued under nosib control | rescued (top2) | doc max from a sibling, among rescued | best sibling outranks gold, among rescued | best sibling in page top-5, among rescued | mean / median best-sibling page rank (rescued) | mean best-sibling rank (not rescued) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| defocus_blur:2 | gold_page_out_of_top5 | 55 | 81.8% | 67.3% | 80.0% | 93.3% | 93.3% | 88.9% | 19.6 / 1 | 111.1 |
| defocus_blur:2 | dropped_from_top5_vs_clean | 15 | 86.7% | 86.7% | 66.7% | 76.9% | 76.9% | 76.9% | 63.5 / 1 | 398.5 |
| defocus_blur:3 | gold_page_out_of_top5 | 102 | 79.4% | 52.0% | 86.3% | 96.3% | 96.3% | 90.1% | 3.9 / 1 | 44.6 |
| defocus_blur:3 | dropped_from_top5_vs_clean | 62 | 75.8% | 46.8% | 85.5% | 95.7% | 95.7% | 89.4% | 5.0 / 1 | 46.8 |
| defocus_blur:4 | gold_page_out_of_top5 | 1059 | 64.6% | 25.1% | 67.0% | 96.3% | 96.3% | 88.7% | 4.4 / 1 | 84.7 |
| defocus_blur:4 | dropped_from_top5_vs_clean | 1011 | 64.2% | 24.2% | 66.6% | 96.1% | 96.1% | 88.8% | 4.6 / 1 | 84.6 |
| motion_blur:2 | gold_page_out_of_top5 | 50 | 86.0% | 72.0% | 90.0% | 95.3% | 95.3% | 90.7% | 9.7 / 1 | 34.9 |
| motion_blur:2 | dropped_from_top5_vs_clean | 6 | 100.0% | 83.3% | 100.0% | 100.0% | 100.0% | 100.0% | 1.2 / 1 | nan |
| motion_blur:3 | gold_page_out_of_top5 | 65 | 83.1% | 58.5% | 93.8% | 92.6% | 92.6% | 83.3% | 15.9 / 1 | 27.2 |
| motion_blur:3 | dropped_from_top5_vs_clean | 21 | 81.0% | 47.6% | 95.2% | 94.1% | 94.1% | 82.4% | 41.6 / 1 | 10.8 |
| motion_blur:4 | gold_page_out_of_top5 | 374 | 78.6% | 30.2% | 81.8% | 97.3% | 97.3% | 90.8% | 2.6 / 1 | 85.8 |
| motion_blur:4 | dropped_from_top5_vs_clean | 334 | 78.1% | 27.8% | 80.8% | 97.3% | 97.3% | 91.6% | 2.6 / 1 | 85.6 |
| ink_bleed:2 | gold_page_out_of_top5 | 46 | 87.0% | 67.4% | 89.1% | 97.5% | 97.5% | 90.0% | 3.1 / 1 | 105.2 |
| ink_bleed:2 | dropped_from_top5_vs_clean | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.4 / 1 | nan |
| ink_bleed:3 | gold_page_out_of_top5 | 53 | 86.8% | 69.8% | 94.3% | 97.8% | 97.8% | 93.5% | 2.2 / 1 | 98.3 |
| ink_bleed:3 | dropped_from_top5_vs_clean | 11 | 100.0% | 90.9% | 100.0% | 90.9% | 90.9% | 90.9% | 2.7 / 1 | nan |
| ink_bleed:4 | gold_page_out_of_top5 | 179 | 83.2% | 55.9% | 88.8% | 98.0% | 98.0% | 91.9% | 2.6 / 1 | 74.3 |
| ink_bleed:4 | dropped_from_top5_vs_clean | 136 | 86.0% | 55.1% | 89.0% | 97.4% | 97.4% | 92.3% | 2.8 / 1 | 76.4 |
| bad_photocopy:2 | gold_page_out_of_top5 | 46 | 91.3% | 73.9% | 89.1% | 95.2% | 95.2% | 90.5% | 10.2 / 1 | 63.2 |
| bad_photocopy:2 | dropped_from_top5_vs_clean | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.2 / 1 | nan |
| bad_photocopy:3 | gold_page_out_of_top5 | 45 | 91.1% | 75.6% | 93.3% | 95.1% | 95.1% | 90.2% | 10.1 / 1 | 49.5 |
| bad_photocopy:3 | dropped_from_top5_vs_clean | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.0 / 1 | nan |
| bad_photocopy:4 | gold_page_out_of_top5 | 45 | 93.3% | 77.8% | 93.3% | 100.0% | 100.0% | 92.9% | 2.0 / 1 | 67.3 |
| bad_photocopy:4 | dropped_from_top5_vs_clean | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.0 / 1 | nan |

### T8b. Mechanism at defocus_blur:4 per synthetic subset (visual-10 pooled), selection = gold page out of page top-5

| subset | n | rescued (max) | rescued (nosib) | sibling carries among rescued | mean best-sibling rank (rescued) |
|---|---:|---:|---:|---:|---:|
| syntheticdocqa_artificial_intelligence | 247 | 70.4% | 25.5% | 94.3% | 4.5 |
| syntheticdocqa_energy | 286 | 67.5% | 31.5% | 99.5% | 2.5 |
| syntheticdocqa_government_reports | 220 | 51.4% | 20.9% | 95.6% | 4.0 |
| syntheticdocqa_healthcare_industry | 306 | 66.7% | 21.9% | 95.6% | 6.5 |

### T8c. Mechanism at defocus_blur:4 per system (macro-free: pooled over the synthetic subsets the system covers), selection = gold page out of page top-5

| system | n | rescued (max) | rescued (nosib) | sibling carries among rescued | mean best-sibling rank (rescued) | frac sib-carries, all queries (clean -> s4) |
|---|---:|---:|---:|---:|---:|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | 79 | 79.7% | 41.8% | 93.7% | 8.6 | 0.04 -> 0.30 |
| ModernVBERT/colmodernvbert | 257 | 44.0% | 4.7% | 99.1% | 3.8 | 0.08 -> 0.62 |
| MrLight/dse-qwen2-2b-mrl-v1 | 91 | 74.7% | 36.3% | 95.6% | 3.3 | 0.07 -> 0.30 |
| OpenSearch-AI/Ops-Colqwen3-4B | 75 | 72.0% | 22.7% | 96.3% | 5.6 | 0.02 -> 0.27 |
| Qwen/Qwen3-VL-Embedding-2B | 93 | 63.4% | 29.0% | 93.2% | 7.3 | 0.12 -> 0.32 |
| jinaai/jina-embeddings-v4#multi | 95 | 66.3% | 23.2% | 95.2% | 3.5 | 0.05 -> 0.32 |
| jinaai/jina-embeddings-v4#single | 107 | 75.7% | 35.5% | 96.3% | 3.3 | 0.10 -> 0.35 |
| vidore/colpali-v1.3 | 72 | 73.6% | 34.7% | 96.2% | 2.4 | 0.05 -> 0.26 |
| vidore/colqwen2-v1.0 | 71 | 74.6% | 35.2% | 98.1% | 3.4 | 0.04 -> 0.23 |
| vidore/colqwen2.5-v0.2 | 119 | 64.7% | 28.6% | 97.4% | 4.1 | 0.06 -> 0.41 |
| TomoroAI/tomoro-colqwen3-embed-8b | 84 | 70.2% | 27.4% | 98.3% | 2.2 | 0.05 -> 0.29 |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | 32 | 87.5% | 50.0% | 89.3% | 3.3 | 0.02 -> 0.16 |
| ocr/bge-m3-surya | 178 | 37.1% | 7.3% | 93.9% | 6.3 | 0.16 -> 0.58 |
| ocr/bm25-surya | 164 | 33.5% | 4.9% | 98.2% | 3.9 | 0.14 -> 0.53 |
| ocr/bm25-tesseract | 194 | 12.9% | 0.0% | 100.0% | 6.1 | 0.10 -> 0.74 |

### T9. shiftproject (5 documents, 1,000 pages): visual-10 fleet R at page vs document level, damaging types

| type | s | R_page nDCG@5 | R_doc nDCG@5 (max; floor 0.387 at the doc level) | R_page recall@1 | R_doc recall@1 (max) | R_page MRR | R_doc MRR (max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| defocus_blur | 2 | 0.985 | 1.000 | 0.978 | 1.002 | 0.983 | 1.000 |
| defocus_blur | 3 | 0.913 | 0.990 | 0.889 | 0.977 | 0.908 | 0.987 |
| defocus_blur | 4 | 0.392 | 0.899 | 0.309 | 0.765 | 0.394 | 0.863 |
| motion_blur | 2 | 0.986 | 1.002 | 0.978 | 1.008 | 0.983 | 1.003 |
| motion_blur | 3 | 0.957 | 0.993 | 0.940 | 0.984 | 0.956 | 0.991 |
| motion_blur | 4 | 0.753 | 0.972 | 0.713 | 0.937 | 0.753 | 0.962 |
| ink_bleed | 2 | 0.988 | 1.001 | 0.983 | 1.005 | 0.987 | 1.001 |
| ink_bleed | 3 | 0.968 | 1.000 | 0.955 | 1.002 | 0.965 | 1.000 |
| ink_bleed | 4 | 0.778 | 0.972 | 0.720 | 0.934 | 0.772 | 0.963 |
| bad_photocopy | 2 | 0.997 | 1.001 | 0.993 | 1.006 | 0.999 | 1.002 |
| bad_photocopy | 3 | 1.001 | 1.003 | 0.997 | 1.010 | 0.999 | 1.004 |
| bad_photocopy | 4 | 0.995 | 1.003 | 0.990 | 1.009 | 0.995 | 1.004 |
