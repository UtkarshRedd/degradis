# DRY RUN ON SYNTHETIC COVARIATES — NOT DATA

The covariate below is seeded random noise per gold page. This file only shows that the analysis code runs end to end on the real frozen per-query scores. No number here is a result.

Generated 2026-09-26T06:10:55+00:00; covariate file sha256 None.

Slopes are nDCG@5 loss points (x100) per unit of covariate (per doubling of type size for log2 covariates). Loss = clean - corrupted, so a negative slope on type size means smaller type loses more.

## log2_median_h_tiled — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -0.71 [-1.93, +0.58]; equal-subset macro -1.04 [-2.22, +0.20]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.10 [-0.53, +0.37] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +0.63 [-3.29, +4.56] | 0.935 |
| docvqa | -1.00 [-3.81, +1.92] | 0.898 |
| infovqa | -0.82 [-4.94, +3.34] | 0.848 |
| shiftproject | +1.85 [-2.32, +6.59] | 0.913 |
| syntheticdocqa_artificial_intelligence | +0.28 [-1.44, +2.23] | 0.984 |
| syntheticdocqa_energy | -1.75 [-3.78, +0.29] | 0.979 |
| syntheticdocqa_government_reports | +2.38 [-1.57, +7.40] | 0.972 |
| syntheticdocqa_healthcare_industry | -4.49 [-9.08, -1.12] | 0.971 |
| tabfquad | -8.11 [-14.69, -1.76] | 0.803 |
| tatdqa | +0.67 [-1.13, +2.53] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope +2.31 [-0.10, +4.74]; equal-subset macro +1.35 [-2.08, +4.97]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.13 [-0.42, +0.53] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +3.44 [-3.45, +10.14] | 0.721 |
| docvqa | -1.89 [-8.58, +5.36] | 0.552 |
| infovqa | +0.94 [-5.93, +7.71] | 0.635 |
| shiftproject | +7.81 [-4.87, +22.87] | 0.392 |
| syntheticdocqa_artificial_intelligence | +8.97 [-1.59, +21.69] | 0.692 |
| syntheticdocqa_energy | -1.66 [-14.12, +11.21] | 0.682 |
| syntheticdocqa_government_reports | +7.26 [-7.65, +22.55] | 0.727 |
| syntheticdocqa_healthcare_industry | -15.83 [-34.42, -0.41] | 0.647 |
| tabfquad | -0.83 [-8.78, +7.05] | 0.214 |
| tatdqa | +5.27 [+1.62, +8.92] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | -1.01 [-2.88, +0.87] | +3.76 [+0.30, +7.18] |
| ModernVBERT/colmodernvbert | +0.70 [-2.31, +3.88] | +0.21 [-3.32, +3.73] |
| MrLight/dse-qwen2-2b-mrl-v1 | -1.78 [-3.63, +0.14] | -0.01 [-3.40, +3.37] |
| OpenSearch-AI/Ops-Colqwen3-4B | -2.13 [-4.00, -0.41] | +5.08 [+1.81, +8.28] |
| Qwen/Qwen3-VL-Embedding-2B | +0.06 [-1.97, +2.15] | +2.72 [-0.64, +6.01] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | +1.45 [-1.56, +4.80] |
| jinaai/jina-embeddings-v4#multi | -0.64 [-2.82, +1.52] | +3.85 [+0.65, +7.12] |
| jinaai/jina-embeddings-v4#single | -0.23 [-2.35, +1.91] | +4.21 [+0.70, +7.68] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -2.13 [-5.20, +0.91] |
| ocr/bge-m3-surya | - | -2.88 [-6.71, +1.11] |
| ocr/bm25-surya | - | -0.71 [-4.48, +3.25] |
| ocr/bm25-tesseract | +4.19 [-0.52, +8.54] | +1.07 [-3.48, +5.22] |
| vidore/colpali-v1.3 | -0.56 [-2.65, +1.44] | +1.33 [-2.12, +4.92] |
| vidore/colqwen2-v1.0 | -0.55 [-2.31, +1.29] | +0.92 [-2.29, +4.21] |
| vidore/colqwen2.5-v0.2 | -0.91 [-3.03, +1.28] | +0.99 [-2.32, +4.44] |

## log2_median_h_tiled — page-cluster bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -0.71 [-2.55, +1.12]; equal-subset macro -1.04 [-2.69, +0.47]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.10 [-0.53, +0.45] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +0.63 [-3.31, +4.20] | 0.935 |
| docvqa | -1.00 [-4.02, +2.15] | 0.898 |
| infovqa | -0.82 [-4.99, +3.58] | 0.848 |
| shiftproject | +1.85 [-2.51, +6.46] | 0.913 |
| syntheticdocqa_artificial_intelligence | +0.28 [-1.48, +2.12] | 0.984 |
| syntheticdocqa_energy | -1.75 [-3.91, +0.60] | 0.979 |
| syntheticdocqa_government_reports | +2.38 [-1.27, +7.43] | 0.972 |
| syntheticdocqa_healthcare_industry | -4.49 [-11.93, -0.32] | 0.971 |
| tabfquad | -8.11 [-21.33, +2.77] | 0.803 |
| tatdqa | +0.67 [-2.65, +3.99] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope +2.31 [-1.35, +5.86]; equal-subset macro +1.35 [-2.97, +5.43]
- P1: 0/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.13 [-0.47, +0.58] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +3.44 [-3.77, +9.66] | 0.721 |
| docvqa | -1.89 [-8.62, +5.00] | 0.552 |
| infovqa | +0.94 [-5.97, +7.93] | 0.635 |
| shiftproject | +7.81 [-5.34, +22.34] | 0.392 |
| syntheticdocqa_artificial_intelligence | +8.97 [-3.99, +22.13] | 0.692 |
| syntheticdocqa_energy | -1.66 [-15.60, +13.20] | 0.682 |
| syntheticdocqa_government_reports | +7.26 [-9.72, +25.45] | 0.727 |
| syntheticdocqa_healthcare_industry | -15.83 [-41.89, +2.74] | 0.647 |
| tabfquad | -0.83 [-16.09, +12.77] | 0.214 |
| tatdqa | +5.27 [-2.01, +12.10] | 0.275 |

## share_lt12_tiled — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -14.80 [-26.68, -1.97]; equal-subset macro -6.34 [-20.30, +10.58]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.20 [-0.30, +0.55] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -2.71 [-35.74, +33.29] | 0.935 |
| docvqa | +31.34 [+0.81, +68.13] | 0.898 |
| infovqa | -37.72 [-93.80, +22.39] | 0.848 |
| shiftproject | +35.54 [-42.01, +139.13] | 0.913 |
| syntheticdocqa_artificial_intelligence | -5.58 [-18.34, +7.28] | 0.984 |
| syntheticdocqa_energy | +4.99 [-26.36, +48.76] | 0.979 |
| syntheticdocqa_government_reports | +21.20 [-30.51, +98.82] | 0.972 |
| syntheticdocqa_healthcare_industry | -20.61 [-52.05, +7.29] | 0.971 |
| tabfquad | -71.35 [-122.98, -7.81] | 0.803 |
| tatdqa | -18.49 [-34.96, -1.80] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope -71.57 [-99.69, -42.84]; equal-subset macro -40.89 [-83.98, +4.05]
- P1: 2/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.40 [-0.63, +0.30] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -82.18 [-156.90, -11.18] | 0.721 |
| docvqa | +25.89 [-64.54, +126.92] | 0.552 |
| infovqa | -53.26 [-135.97, +45.76] | 0.635 |
| shiftproject | +29.06 [-148.88, +176.54] | 0.392 |
| syntheticdocqa_artificial_intelligence | -73.64 [-169.82, +31.13] | 0.692 |
| syntheticdocqa_energy | +3.28 [-170.70, +238.98] | 0.682 |
| syntheticdocqa_government_reports | -118.79 [-269.74, +46.89] | 0.727 |
| syntheticdocqa_healthcare_industry | +41.96 [-169.26, +235.87] | 0.647 |
| tabfquad | -74.15 [-162.79, +19.05] | 0.214 |
| tatdqa | -107.05 [-149.42, -63.34] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | +3.85 [-18.96, +29.29] | -96.31 [-136.44, -56.82] |
| ModernVBERT/colmodernvbert | -26.83 [-63.79, +10.73] | -55.31 [-96.22, -11.39] |
| MrLight/dse-qwen2-2b-mrl-v1 | -17.28 [-38.58, +5.80] | -83.20 [-125.51, -41.00] |
| OpenSearch-AI/Ops-Colqwen3-4B | -6.20 [-27.93, +16.20] | -61.22 [-100.10, -20.94] |
| Qwen/Qwen3-VL-Embedding-2B | -31.54 [-54.98, -7.14] | -90.98 [-131.53, -51.50] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | -69.31 [-109.87, -29.45] |
| jinaai/jina-embeddings-v4#multi | -24.49 [-46.99, -1.20] | -68.20 [-110.28, -27.27] |
| jinaai/jina-embeddings-v4#single | -10.51 [-34.08, +13.33] | -83.34 [-122.95, -42.00] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -60.55 [-95.76, -24.23] |
| ocr/bge-m3-surya | - | -99.60 [-143.15, -55.38] |
| ocr/bm25-surya | - | -110.04 [-155.38, -62.07] |
| ocr/bm25-tesseract | -73.32 [-123.59, -21.35] | -49.57 [-97.24, -2.98] |
| vidore/colpali-v1.3 | -21.68 [-45.37, +2.89] | -61.27 [-100.34, -20.34] |
| vidore/colqwen2-v1.0 | -4.70 [-23.93, +15.05] | -66.83 [-105.75, -25.13] |
| vidore/colqwen2.5-v0.2 | -8.62 [-32.75, +15.11] | -49.04 [-89.45, -7.53] |

## median_h_px_tiled — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -0.71 [-1.93, +0.58]; equal-subset macro -1.04 [-2.22, +0.20]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.10 [-0.53, +0.37] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +0.63 [-3.29, +4.56] | 0.935 |
| docvqa | -1.00 [-3.81, +1.92] | 0.898 |
| infovqa | -0.82 [-4.94, +3.34] | 0.848 |
| shiftproject | +1.85 [-2.32, +6.59] | 0.913 |
| syntheticdocqa_artificial_intelligence | +0.28 [-1.44, +2.23] | 0.984 |
| syntheticdocqa_energy | -1.75 [-3.78, +0.29] | 0.979 |
| syntheticdocqa_government_reports | +2.38 [-1.57, +7.40] | 0.972 |
| syntheticdocqa_healthcare_industry | -4.49 [-9.08, -1.12] | 0.971 |
| tabfquad | -8.11 [-14.69, -1.76] | 0.803 |
| tatdqa | +0.67 [-1.13, +2.53] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope +2.31 [-0.10, +4.74]; equal-subset macro +1.35 [-2.08, +4.97]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.13 [-0.42, +0.53] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +3.44 [-3.45, +10.14] | 0.721 |
| docvqa | -1.89 [-8.58, +5.36] | 0.552 |
| infovqa | +0.94 [-5.93, +7.71] | 0.635 |
| shiftproject | +7.81 [-4.87, +22.87] | 0.392 |
| syntheticdocqa_artificial_intelligence | +8.97 [-1.59, +21.69] | 0.692 |
| syntheticdocqa_energy | -1.66 [-14.12, +11.21] | 0.682 |
| syntheticdocqa_government_reports | +7.26 [-7.65, +22.55] | 0.727 |
| syntheticdocqa_healthcare_industry | -15.83 [-34.42, -0.41] | 0.647 |
| tabfquad | -0.83 [-8.78, +7.05] | 0.214 |
| tatdqa | +5.27 [+1.62, +8.92] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | -1.01 [-2.88, +0.87] | +3.76 [+0.30, +7.18] |
| ModernVBERT/colmodernvbert | +0.70 [-2.31, +3.88] | +0.21 [-3.32, +3.73] |
| MrLight/dse-qwen2-2b-mrl-v1 | -1.78 [-3.63, +0.14] | -0.01 [-3.40, +3.37] |
| OpenSearch-AI/Ops-Colqwen3-4B | -2.13 [-4.00, -0.41] | +5.08 [+1.81, +8.28] |
| Qwen/Qwen3-VL-Embedding-2B | +0.06 [-1.97, +2.15] | +2.72 [-0.64, +6.01] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | +1.45 [-1.56, +4.80] |
| jinaai/jina-embeddings-v4#multi | -0.64 [-2.82, +1.52] | +3.85 [+0.65, +7.12] |
| jinaai/jina-embeddings-v4#single | -0.23 [-2.35, +1.91] | +4.21 [+0.70, +7.68] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -2.13 [-5.20, +0.91] |
| ocr/bge-m3-surya | - | -2.88 [-6.71, +1.11] |
| ocr/bm25-surya | - | -0.71 [-4.48, +3.25] |
| ocr/bm25-tesseract | +4.19 [-0.52, +8.54] | +1.07 [-3.48, +5.22] |
| vidore/colpali-v1.3 | -0.56 [-2.65, +1.44] | +1.33 [-2.12, +4.92] |
| vidore/colqwen2-v1.0 | -0.55 [-2.31, +1.29] | +0.92 [-2.29, +4.21] |
| vidore/colqwen2.5-v0.2 | -0.91 [-3.03, +1.28] | +0.99 [-2.32, +4.44] |

## log2_median_h_page — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -0.71 [-1.93, +0.58]; equal-subset macro -1.04 [-2.22, +0.20]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.10 [-0.53, +0.37] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +0.63 [-3.29, +4.56] | 0.935 |
| docvqa | -1.00 [-3.81, +1.92] | 0.898 |
| infovqa | -0.82 [-4.94, +3.34] | 0.848 |
| shiftproject | +1.85 [-2.32, +6.59] | 0.913 |
| syntheticdocqa_artificial_intelligence | +0.28 [-1.44, +2.23] | 0.984 |
| syntheticdocqa_energy | -1.75 [-3.78, +0.29] | 0.979 |
| syntheticdocqa_government_reports | +2.38 [-1.57, +7.40] | 0.972 |
| syntheticdocqa_healthcare_industry | -4.49 [-9.08, -1.12] | 0.971 |
| tabfquad | -8.11 [-14.69, -1.76] | 0.803 |
| tatdqa | +0.67 [-1.13, +2.53] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope +2.31 [-0.10, +4.74]; equal-subset macro +1.35 [-2.08, +4.97]
- P1: 1/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.13 [-0.42, +0.53] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +3.44 [-3.45, +10.14] | 0.721 |
| docvqa | -1.89 [-8.58, +5.36] | 0.552 |
| infovqa | +0.94 [-5.93, +7.71] | 0.635 |
| shiftproject | +7.81 [-4.87, +22.87] | 0.392 |
| syntheticdocqa_artificial_intelligence | +8.97 [-1.59, +21.69] | 0.692 |
| syntheticdocqa_energy | -1.66 [-14.12, +11.21] | 0.682 |
| syntheticdocqa_government_reports | +7.26 [-7.65, +22.55] | 0.727 |
| syntheticdocqa_healthcare_industry | -15.83 [-34.42, -0.41] | 0.647 |
| tabfquad | -0.83 [-8.78, +7.05] | 0.214 |
| tatdqa | +5.27 [+1.62, +8.92] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | -1.01 [-2.88, +0.87] | +3.76 [+0.30, +7.18] |
| ModernVBERT/colmodernvbert | +0.70 [-2.31, +3.88] | +0.21 [-3.32, +3.73] |
| MrLight/dse-qwen2-2b-mrl-v1 | -1.78 [-3.63, +0.14] | -0.01 [-3.40, +3.37] |
| OpenSearch-AI/Ops-Colqwen3-4B | -2.13 [-4.00, -0.41] | +5.08 [+1.81, +8.28] |
| Qwen/Qwen3-VL-Embedding-2B | +0.06 [-1.97, +2.15] | +2.72 [-0.64, +6.01] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | +1.45 [-1.56, +4.80] |
| jinaai/jina-embeddings-v4#multi | -0.64 [-2.82, +1.52] | +3.85 [+0.65, +7.12] |
| jinaai/jina-embeddings-v4#single | -0.23 [-2.35, +1.91] | +4.21 [+0.70, +7.68] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -2.13 [-5.20, +0.91] |
| ocr/bge-m3-surya | - | -2.88 [-6.71, +1.11] |
| ocr/bm25-surya | - | -0.71 [-4.48, +3.25] |
| ocr/bm25-tesseract | +4.19 [-0.52, +8.54] | +1.07 [-3.48, +5.22] |
| vidore/colpali-v1.3 | -0.56 [-2.65, +1.44] | +1.33 [-2.12, +4.92] |
| vidore/colqwen2-v1.0 | -0.55 [-2.31, +1.29] | +0.92 [-2.29, +4.21] |
| vidore/colqwen2.5-v0.2 | -0.91 [-3.03, +1.28] | +0.99 [-2.32, +4.44] |

