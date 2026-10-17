# PS-0.4 fine-glyph covariate — results

Generated 2026-09-26T15:04:26+00:00; covariate file sha256 bcc500b8e9777e91c70d073e22dd59caaae507900f14d95eee2ed64a7a99913d.

Slopes are nDCG@5 loss points (x100) per unit of covariate (per doubling of type size for log2 covariates). Loss = clean - corrupted, so a negative slope on type size means smaller type loses more.

## log2_median_h_tiled — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -12.63 [-14.83, -10.77]; equal-subset macro -16.48 [-20.86, -13.07]
- P1: 8/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.75 [+0.38, +0.87] over 9 subsets -> holds (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -8.59 [-12.03, -5.47] | 0.935 |
| docvqa | -5.71 [-11.84, -1.04] | 0.898 |
| infovqa | -17.12 [-21.25, -13.69] | 0.848 |
| shiftproject | -30.35 [-62.22, -2.24] | 0.913 |
| syntheticdocqa_artificial_intelligence | -3.64 [-8.55, -0.50] | 0.984 |
| syntheticdocqa_energy | -4.59 [-10.92, +1.63] | 0.979 |
| syntheticdocqa_government_reports | -5.20 [-19.08, -0.80] | 0.972 |
| syntheticdocqa_healthcare_industry | -3.55 [-11.37, -0.29] | 0.971 |
| tabfquad | -59.78 [-76.97, -43.74] | 0.803 |
| tatdqa | -26.31 [-34.74, -18.05] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope -32.92 [-36.41, -29.60]; equal-subset macro -52.04 [-65.75, -44.63]
- P1: 9/9 subsets negative with CI excluding 0 -> holds
- P2: Spearman rho(slope, R) = +0.23 [-0.35, +0.42] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -27.33 [-31.95, -22.81] | 0.721 |
| docvqa | -17.51 [-26.26, -10.05] | 0.552 |
| infovqa | -31.81 [-37.34, -27.02] | 0.635 |
| shiftproject | -70.64 [-141.17, -7.80] | 0.392 |
| syntheticdocqa_artificial_intelligence | -59.38 [-97.96, -38.82] | 0.692 |
| syntheticdocqa_energy | -70.65 [-102.02, -45.64] | 0.682 |
| syntheticdocqa_government_reports | -49.04 [-122.15, -26.52] | 0.727 |
| syntheticdocqa_healthcare_industry | -24.85 [-79.46, -1.61] | 0.647 |
| tabfquad | -90.72 [-105.97, -76.14] | 0.214 |
| tatdqa | -78.53 [-89.89, -66.16] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | -7.63 [-10.32, -5.17] | -31.63 [-35.96, -27.53] |
| ModernVBERT/colmodernvbert | -22.96 [-26.81, -19.41] | -31.43 [-35.75, -26.94] |
| MrLight/dse-qwen2-2b-mrl-v1 | -9.79 [-12.52, -7.16] | -29.77 [-34.18, -25.84] |
| OpenSearch-AI/Ops-Colqwen3-4B | -12.70 [-15.39, -10.26] | -37.94 [-42.34, -33.63] |
| Qwen/Qwen3-VL-Embedding-2B | -9.16 [-12.01, -6.57] | -27.99 [-32.23, -24.22] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | -33.58 [-37.33, -30.14] |
| jinaai/jina-embeddings-v4#multi | -12.47 [-15.71, -9.69] | -32.80 [-37.37, -28.46] |
| jinaai/jina-embeddings-v4#single | -12.38 [-15.24, -9.79] | -35.58 [-39.89, -31.69] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -26.00 [-30.01, -22.44] |
| ocr/bge-m3-surya | - | -24.36 [-29.48, -19.14] |
| ocr/bm25-surya | - | -20.28 [-25.03, -15.63] |
| ocr/bm25-tesseract | -29.69 [-42.92, -15.54] | -10.95 [-24.31, +2.98] |
| vidore/colpali-v1.3 | -12.40 [-15.64, -9.21] | -31.66 [-35.98, -27.50] |
| vidore/colqwen2-v1.0 | -11.35 [-14.08, -9.00] | -34.55 [-38.80, -30.53] |
| vidore/colqwen2.5-v0.2 | -15.42 [-18.52, -12.76] | -35.88 [-40.14, -31.85] |

## log2_median_h_tiled — page-cluster bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -12.63 [-15.23, -10.25]; equal-subset macro -16.48 [-21.35, -11.98]
- P1: 7/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.75 [+0.37, +0.87] over 9 subsets -> holds (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -8.59 [-11.90, -5.49] | 0.935 |
| docvqa | -5.71 [-11.53, -1.00] | 0.898 |
| infovqa | -17.12 [-21.49, -13.69] | 0.848 |
| shiftproject | -30.35 [-61.54, -3.56] | 0.913 |
| syntheticdocqa_artificial_intelligence | -3.64 [-8.85, -0.09] | 0.984 |
| syntheticdocqa_energy | -4.59 [-11.91, +1.94] | 0.979 |
| syntheticdocqa_government_reports | -5.20 [-19.23, -0.94] | 0.972 |
| syntheticdocqa_healthcare_industry | -3.55 [-15.20, +0.45] | 0.971 |
| tabfquad | -59.78 [-91.19, -31.23] | 0.803 |
| tatdqa | -26.31 [-43.16, -11.04] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope -32.92 [-36.84, -28.91]; equal-subset macro -52.04 [-68.17, -43.89]
- P1: 8/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.23 [-0.35, +0.42] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -27.33 [-32.07, -22.80] | 0.721 |
| docvqa | -17.51 [-26.22, -10.38] | 0.552 |
| infovqa | -31.81 [-37.33, -27.33] | 0.635 |
| shiftproject | -70.64 [-138.51, -7.13] | 0.392 |
| syntheticdocqa_artificial_intelligence | -59.38 [-103.41, -36.50] | 0.692 |
| syntheticdocqa_energy | -70.65 [-110.77, -44.07] | 0.682 |
| syntheticdocqa_government_reports | -49.04 [-125.37, -27.11] | 0.727 |
| syntheticdocqa_healthcare_industry | -24.85 [-97.88, +3.38] | 0.647 |
| tabfquad | -90.72 [-117.47, -61.82] | 0.214 |
| tatdqa | -78.53 [-100.40, -56.94] | 0.275 |

## share_lt12_tiled — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope +33.70 [+20.36, +50.01]; equal-subset macro +72.81 [+5.09, +136.18]
- P1: 3/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.63 [-0.82, -0.35] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +21.74 [+0.28, +48.68] | 0.935 |
| docvqa | -17.01 [-54.82, -1.07] | 0.898 |
| infovqa | +47.04 [+25.91, +73.79] | 0.848 |
| shiftproject | +188.24 [-97.94, +674.81] | 0.913 |
| syntheticdocqa_artificial_intelligence | -13.66 [-101.28, +92.34] | 0.984 |
| syntheticdocqa_energy | -24.50 [-77.12, -2.45] | 0.979 |
| syntheticdocqa_government_reports | -65.71 [-471.24, -27.91] | 0.972 |
| syntheticdocqa_healthcare_industry | -54.53 [-121.04, +219.09] | 0.971 |
| tabfquad | -206.16 [-515.59, +172.39] | 0.803 |
| tatdqa | +852.63 [+596.85, +1015.79] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope +40.90 [+21.60, +60.89]; equal-subset macro -8.82 [-313.24, +267.15]
- P1: 2/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = -0.42 [-0.77, -0.17] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | +14.30 [-21.15, +46.85] | 0.721 |
| docvqa | -76.94 [-139.52, -32.05] | 0.552 |
| infovqa | +79.40 [+52.94, +113.37] | 0.635 |
| shiftproject | -24.04 [-696.14, +743.40] | 0.392 |
| syntheticdocqa_artificial_intelligence | +245.72 [-799.30, +412.61] | 0.692 |
| syntheticdocqa_energy | -140.71 [-483.33, +55.02] | 0.682 |
| syntheticdocqa_government_reports | -534.93 [-3133.83, -353.46] | 0.727 |
| syntheticdocqa_healthcare_industry | -300.14 [-785.82, +2819.82] | 0.647 |
| tabfquad | +115.31 [-483.82, +617.67] | 0.214 |
| tatdqa | +533.82 [+352.75, +853.17] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | +24.75 [+8.60, +43.95] | +35.42 [+11.56, +61.29] |
| ModernVBERT/colmodernvbert | +44.26 [+19.64, +69.75] | +51.29 [+25.49, +76.50] |
| MrLight/dse-qwen2-2b-mrl-v1 | +22.74 [+1.99, +45.21] | +37.71 [+11.03, +63.88] |
| OpenSearch-AI/Ops-Colqwen3-4B | +31.30 [+13.51, +51.73] | +40.36 [+16.28, +66.43] |
| Qwen/Qwen3-VL-Embedding-2B | +35.26 [+16.80, +56.82] | +50.41 [+23.93, +76.49] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | +33.73 [+10.24, +62.21] |
| jinaai/jina-embeddings-v4#multi | +38.97 [+15.57, +63.20] | +38.55 [+9.10, +68.07] |
| jinaai/jina-embeddings-v4#single | +43.92 [+19.76, +67.69] | +59.69 [+32.46, +86.60] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | +29.09 [+9.78, +53.84] |
| ocr/bge-m3-surya | - | -18.43 [-56.68, +19.35] |
| ocr/bm25-surya | - | -32.07 [-57.49, -8.02] |
| ocr/bm25-tesseract | -16.31 [-226.06, +286.13] | -61.26 [-292.06, +338.47] |
| vidore/colpali-v1.3 | +20.29 [+2.59, +40.31] | +32.33 [+5.36, +59.28] |
| vidore/colqwen2-v1.0 | +34.76 [+16.31, +57.55] | +26.36 [+0.70, +57.81] |
| vidore/colqwen2.5-v0.2 | +40.77 [+18.24, +66.11] | +36.88 [+9.27, +64.80] |

## median_h_px_tiled — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -0.42 [-0.52, -0.35]; equal-subset macro -0.89 [-1.19, -0.69]
- P1: 7/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.62 [+0.28, +0.82] over 9 subsets -> holds (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -0.29 [-0.41, -0.19] | 0.935 |
| docvqa | -0.19 [-0.42, -0.04] | 0.898 |
| infovqa | -0.72 [-1.06, -0.50] | 0.848 |
| shiftproject | -1.95 [-3.95, -0.13] | 0.913 |
| syntheticdocqa_artificial_intelligence | -0.18 [-0.53, -0.04] | 0.984 |
| syntheticdocqa_energy | -0.24 [-0.58, +0.07] | 0.979 |
| syntheticdocqa_government_reports | -0.16 [-1.16, -0.03] | 0.972 |
| syntheticdocqa_healthcare_industry | -0.06 [-0.36, +0.01] | 0.971 |
| tabfquad | -3.44 [-4.61, -2.44] | 0.803 |
| tatdqa | -1.71 [-2.28, -1.17] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope -1.22 [-1.44, -1.04]; equal-subset macro -2.76 [-3.77, -2.37]
- P1: 8/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.33 [-0.20, +0.52] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -1.04 [-1.24, -0.86] | 0.721 |
| docvqa | -0.71 [-1.13, -0.45] | 0.552 |
| infovqa | -1.41 [-2.00, -1.06] | 0.635 |
| shiftproject | -4.89 [-9.03, -0.88] | 0.392 |
| syntheticdocqa_artificial_intelligence | -2.97 [-6.19, -1.84] | 0.692 |
| syntheticdocqa_energy | -3.52 [-6.05, -2.25] | 0.682 |
| syntheticdocqa_government_reports | -1.49 [-7.35, -0.81] | 0.727 |
| syntheticdocqa_healthcare_industry | -0.30 [-3.11, +0.30] | 0.647 |
| tabfquad | -5.73 [-6.65, -4.88] | 0.214 |
| tatdqa | -5.50 [-6.28, -4.66] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | -0.24 [-0.35, -0.15] | -1.15 [-1.38, -0.94] |
| ModernVBERT/colmodernvbert | -0.82 [-0.99, -0.66] | -1.25 [-1.50, -1.00] |
| MrLight/dse-qwen2-2b-mrl-v1 | -0.33 [-0.44, -0.23] | -1.08 [-1.31, -0.88] |
| OpenSearch-AI/Ops-Colqwen3-4B | -0.42 [-0.54, -0.33] | -1.37 [-1.63, -1.14] |
| Qwen/Qwen3-VL-Embedding-2B | -0.30 [-0.41, -0.20] | -1.04 [-1.25, -0.86] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | -1.26 [-1.44, -1.09] |
| jinaai/jina-embeddings-v4#multi | -0.39 [-0.53, -0.28] | -1.23 [-1.49, -1.01] |
| jinaai/jina-embeddings-v4#single | -0.42 [-0.54, -0.33] | -1.34 [-1.58, -1.13] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -0.89 [-1.08, -0.72] |
| ocr/bge-m3-surya | - | -1.00 [-1.22, -0.78] |
| ocr/bm25-surya | - | -0.80 [-1.01, -0.59] |
| ocr/bm25-tesseract | -2.14 [-2.97, -1.21] | -0.84 [-1.71, +0.11] |
| vidore/colpali-v1.3 | -0.41 [-0.55, -0.27] | -1.16 [-1.40, -0.95] |
| vidore/colqwen2-v1.0 | -0.37 [-0.47, -0.28] | -1.25 [-1.48, -1.06] |
| vidore/colqwen2.5-v0.2 | -0.51 [-0.63, -0.41] | -1.37 [-1.61, -1.16] |

## log2_median_h_page — per-query bootstrap (B = 2000)

### defocus_blur:3 (visual-10 fleet)

- pooled FE slope -12.69 [-14.73, -10.82]; equal-subset macro -21.77 [-27.39, -16.52]
- P1: 9/9 subsets negative with CI excluding 0 -> holds
- P2: Spearman rho(slope, R) = +0.70 [+0.27, +0.83] over 9 subsets -> holds (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -10.38 [-14.44, -6.57] | 0.935 |
| docvqa | -5.95 [-13.68, -0.01] | 0.898 |
| infovqa | -12.28 [-14.73, -9.84] | 0.848 |
| shiftproject | -65.64 [-108.24, -17.19] | 0.913 |
| syntheticdocqa_artificial_intelligence | -4.08 [-9.60, -0.03] | 0.984 |
| syntheticdocqa_energy | -6.85 [-13.93, -0.42] | 0.979 |
| syntheticdocqa_government_reports | -5.04 [-27.47, -1.45] | 0.972 |
| syntheticdocqa_healthcare_industry | -4.75 [-15.90, -0.23] | 0.971 |
| tabfquad | -59.06 [-71.84, -45.64] | 0.803 |
| tatdqa | -43.71 [-56.30, -31.65] | 0.883 |

### defocus_blur:4 (visual-10 fleet)

- pooled FE slope -27.20 [-29.74, -24.79]; equal-subset macro -64.02 [-86.03, -55.57]
- P1: 8/9 subsets negative with CI excluding 0 -> fails
- P2: Spearman rho(slope, R) = +0.20 [-0.17, +0.37] over 9 subsets -> fails (threshold 0.6)

| subset | fleet slope [95% CI] | fleet R |
|---|---|---:|
| arxivqa | -31.24 [-35.71, -27.10] | 0.721 |
| docvqa | -17.39 [-26.85, -9.35] | 0.552 |
| infovqa | -20.77 [-23.68, -17.78] | 0.635 |
| shiftproject | -151.46 [-240.73, -84.63] | 0.392 |
| syntheticdocqa_artificial_intelligence | -65.70 [-111.46, -39.93] | 0.692 |
| syntheticdocqa_energy | -85.29 [-132.67, -56.09] | 0.682 |
| syntheticdocqa_government_reports | -48.37 [-194.00, -25.99] | 0.727 |
| syntheticdocqa_healthcare_industry | -27.25 [-89.22, +0.13] | 0.647 |
| tabfquad | -81.70 [-97.63, -67.26] | 0.214 |
| tatdqa | -111.01 [-128.74, -93.00] | 0.275 |

#### Per system (pooled FE slope, loss points per unit)

| system | defocus_blur:3 | defocus_blur:4 |
|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | -7.97 [-10.42, -5.69] | -25.52 [-28.76, -22.43] |
| ModernVBERT/colmodernvbert | -23.30 [-26.27, -20.38] | -28.40 [-31.80, -24.96] |
| MrLight/dse-qwen2-2b-mrl-v1 | -10.80 [-13.27, -8.39] | -26.78 [-29.90, -23.70] |
| OpenSearch-AI/Ops-Colqwen3-4B | -12.37 [-14.80, -10.07] | -30.44 [-33.67, -27.40] |
| Qwen/Qwen3-VL-Embedding-2B | -9.60 [-12.03, -7.18] | -22.01 [-25.08, -19.04] |
| TomoroAI/tomoro-colqwen3-embed-8b | - | -27.93 [-30.99, -24.86] |
| jinaai/jina-embeddings-v4#multi | -11.61 [-14.57, -8.81] | -26.52 [-30.06, -22.91] |
| jinaai/jina-embeddings-v4#single | -12.47 [-15.14, -10.03] | -28.60 [-31.78, -25.38] |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | - | -20.07 [-22.94, -17.27] |
| ocr/bge-m3-surya | - | -26.18 [-31.72, -20.58] |
| ocr/bm25-surya | - | -19.30 [-24.28, -14.34] |
| ocr/bm25-tesseract | -32.31 [-50.54, -12.58] | -13.34 [-30.54, +3.77] |
| vidore/colpali-v1.3 | -10.29 [-13.44, -7.20] | -23.97 [-27.59, -20.38] |
| vidore/colqwen2-v1.0 | -12.23 [-14.87, -9.86] | -29.80 [-33.06, -26.66] |
| vidore/colqwen2.5-v0.2 | -16.24 [-18.99, -13.65] | -29.98 [-33.18, -26.80] |

