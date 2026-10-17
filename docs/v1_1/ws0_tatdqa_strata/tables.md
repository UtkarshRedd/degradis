### Fleet-mean R (visual-10) by stratum, four damaging types, s1-s4

| type | stratum | n | s1 | s2 | s3 | s4 |
|---|---|---:|---:|---:|---:|---:|
| defocus_blur | table | 736 | 0.993 | 0.979 | 0.882 | 0.276 |
| defocus_blur | text | 381 | 0.998 | 0.991 | 0.913 | 0.293 |
| defocus_blur | table-text | 546 | 0.993 | 0.980 | 0.862 | 0.260 |
| defocus_blur | all | 1663 | 0.994 | 0.982 | 0.883 | 0.275 |
| motion_blur | table | 736 | 0.998 | 0.992 | 0.950 | 0.640 |
| motion_blur | text | 381 | 1.002 | 0.995 | 0.964 | 0.711 |
| motion_blur | table-text | 546 | 0.994 | 0.981 | 0.942 | 0.689 |
| motion_blur | all | 1663 | 0.998 | 0.989 | 0.950 | 0.672 |
| ink_bleed | table | 736 | 1.000 | 0.995 | 0.964 | 0.708 |
| ink_bleed | text | 381 | 1.006 | 0.999 | 0.977 | 0.761 |
| ink_bleed | table-text | 546 | 1.000 | 0.994 | 0.958 | 0.739 |
| ink_bleed | all | 1663 | 1.001 | 0.995 | 0.965 | 0.730 |
| bad_photocopy | table | 736 | 0.999 | 0.997 | 0.996 | 0.995 |
| bad_photocopy | text | 381 | 1.006 | 1.008 | 1.006 | 1.004 |
| bad_photocopy | table-text | 546 | 0.999 | 0.998 | 0.999 | 0.991 |
| bad_photocopy | all | 1663 | 1.001 | 1.000 | 0.999 | 0.996 |

### Fleet-mean nDCG@5 loss in points (visual-10) by stratum, four damaging types, s1-s4

| type | stratum | s1 | s2 | s3 | s4 |
|---|---|---:|---:|---:|---:|
| defocus_blur | table | -0.5 | -1.4 | -8.3 | -51.9 |
| defocus_blur | text | -0.1 | -0.7 | -6.6 | -52.5 |
| defocus_blur | table-text | -0.4 | -1.4 | -9.7 | -53.5 |
| defocus_blur | all | -0.4 | -1.3 | -8.4 | -52.5 |
| motion_blur | table | -0.1 | -0.5 | -3.5 | -25.7 |
| motion_blur | text | +0.2 | -0.4 | -2.7 | -22.0 |
| motion_blur | table-text | -0.4 | -1.3 | -4.2 | -22.6 |
| motion_blur | all | -0.1 | -0.8 | -3.5 | -23.8 |
| ink_bleed | table | -0.0 | -0.4 | -2.6 | -21.1 |
| ink_bleed | text | +0.4 | -0.0 | -1.8 | -18.2 |
| ink_bleed | table-text | +0.1 | -0.4 | -3.0 | -19.0 |
| ink_bleed | all | +0.1 | -0.3 | -2.5 | -19.7 |
| bad_photocopy | table | -0.1 | -0.2 | -0.3 | -0.4 |
| bad_photocopy | text | +0.4 | +0.6 | +0.4 | +0.3 |
| bad_photocopy | table-text | -0.0 | -0.2 | -0.0 | -0.6 |
| bad_photocopy | all | +0.0 | -0.0 | -0.0 | -0.3 |

### Fleet-mean nDCG@5 (visual-10), clean, by stratum

| stratum | n | fleet-mean nDCG@5 (clean) |
|---|---:|---:|
| table | 736 | 0.7157 |
| text | 381 | 0.7409 |
| table-text | 546 | 0.7244 |
| all | 1663 | 0.7244 |

### Stratum contrast dR = R_table - R_text (fleet-mean, visual-10), bootstrap 95% CI

| condition | R_table | R_text | R_table-text | dR | 95% CI (per-query) | 95% CI (page-cluster) | perm p | primary |
|---|---:|---:|---:|---:|---|---|---:|---|
| defocus_blur:1 | 0.993 | 0.998 | 0.993 | -0.006 | [-0.015, +0.003] | [-0.016, +0.004] | 0.2454 |  |
| defocus_blur:2 | 0.979 | 0.991 | 0.980 | -0.012 | [-0.022, -0.001] | [-0.023, +0.001] | 0.0440 | yes |
| defocus_blur:3 | 0.882 | 0.913 | 0.862 | -0.031 | [-0.051, -0.011] | [-0.054, -0.010] | 0.0030 | yes |
| defocus_blur:4 | 0.276 | 0.293 | 0.260 | -0.017 | [-0.057, +0.023] | [-0.060, +0.027] | 0.4133 | yes |
| motion_blur:1 | 0.998 | 1.002 | 0.994 | -0.004 | [-0.014, +0.005] | [-0.015, +0.007] | 0.4083 |  |
| motion_blur:2 | 0.992 | 0.995 | 0.981 | -0.003 | [-0.013, +0.007] | [-0.014, +0.008] | 0.5567 |  |
| motion_blur:3 | 0.950 | 0.964 | 0.942 | -0.015 | [-0.029, -0.000] | [-0.029, +0.000] | 0.0420 |  |
| motion_blur:4 | 0.640 | 0.711 | 0.689 | -0.071 | [-0.103, -0.038] | [-0.108, -0.033] | 0.0005 | yes |
| ink_bleed:1 | 1.000 | 1.006 | 1.000 | -0.007 | [-0.015, +0.002] | [-0.016, +0.003] | 0.1409 |  |
| ink_bleed:2 | 0.995 | 0.999 | 0.994 | -0.005 | [-0.014, +0.006] | [-0.015, +0.006] | 0.3473 |  |
| ink_bleed:3 | 0.964 | 0.977 | 0.958 | -0.013 | [-0.025, +0.001] | [-0.027, +0.002] | 0.0505 |  |
| ink_bleed:4 | 0.708 | 0.761 | 0.739 | -0.053 | [-0.093, -0.015] | [-0.097, -0.007] | 0.0080 |  |
| bad_photocopy:1 | 0.999 | 1.006 | 0.999 | -0.007 | [-0.015, +0.001] | [-0.016, +0.001] | 0.0580 |  |
| bad_photocopy:2 | 0.997 | 1.008 | 0.998 | -0.011 | [-0.019, -0.003] | [-0.019, -0.003] | 0.0050 |  |
| bad_photocopy:3 | 0.996 | 1.006 | 0.999 | -0.010 | [-0.018, -0.002] | [-0.018, -0.001] | 0.0275 |  |
| bad_photocopy:4 | 0.995 | 1.004 | 0.991 | -0.009 | [-0.018, -0.001] | [-0.019, -0.000] | 0.0360 |  |

Definition sensitivity (damaging types): max |mean-of-R - ratio-of-means| = 0.0077 for R, 0.0088 for dR.
R('all') vs store relative_robustness_ndcg5: 624 cells, max |dev| = 0.0e+00.

### Per-system within-stratum R at defocus_blur:3 and motion_blur:4 (table / text / table-text)

| system | clean all | defocus s3 table | defocus s3 text | defocus s3 t-t | motion s4 table | motion s4 text | motion s4 t-t |
|---|---:|---:|---:|---:|---:|---:|---:|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | 0.707 | 0.883 | 0.952 | 0.879 | 0.862 | 0.929 | 0.867 |
| ModernVBERT/colmodernvbert | 0.725 | 0.558 | 0.560 | 0.520 | 0.172 | 0.182 | 0.262 |
| MrLight/dse-qwen2-2b-mrl-v1 | 0.687 | 0.929 | 0.984 | 0.924 | 0.863 | 1.011 | 0.934 |
| OpenSearch-AI/Ops-Colqwen3-4B | 0.816 | 0.931 | 0.948 | 0.922 | 0.819 | 0.898 | 0.876 |
| Qwen/Qwen3-VL-Embedding-2B | 0.586 | 0.898 | 0.948 | 0.828 | 0.806 | 0.911 | 0.859 |
| TomoroAI/tomoro-colqwen3-embed-8b | 0.803 | - | - | - | 0.846 | 0.957 | 0.876 |
| jinaai/jina-embeddings-v4#multi | 0.774 | 0.913 | 0.936 | 0.896 | 0.547 | 0.602 | 0.627 |
| jinaai/jina-embeddings-v4#single | 0.644 | 0.886 | 0.927 | 0.877 | 0.619 | 0.643 | 0.667 |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | 0.803 | - | - | - | 0.811 | 0.909 | 0.842 |
| ocr/bge-m3-surya | 0.366 | - | - | - | 0.391 | 0.500 | 0.403 |
| ocr/bm25-surya | 0.572 | - | - | - | 0.375 | 0.544 | 0.511 |
| ocr/bm25-tesseract | 0.569 | 0.045 | 0.037 | 0.028 | 0.030 | 0.001 | 0.023 |
| vidore/colpali-v1.3 | 0.703 | 0.921 | 0.922 | 0.908 | 0.349 | 0.402 | 0.334 |
| vidore/colqwen2-v1.0 | 0.805 | 0.969 | 1.005 | 0.984 | 0.826 | 0.896 | 0.867 |
| vidore/colqwen2.5-v0.2 | 0.796 | 0.932 | 0.950 | 0.885 | 0.536 | 0.633 | 0.594 |

### Fleet-mean R (visual-10) by stratum, all 12 types at s4 (and s2)

| type | s2 table | s2 text | s2 t-t | s4 table | s4 text | s4 t-t |
|---|---:|---:|---:|---:|---:|---:|
| bad_photocopy | 0.997 | 1.008 | 0.998 | 0.995 | 1.004 | 0.991 |
| brightness | 0.993 | 1.008 | 0.996 | 0.983 | 0.993 | 0.984 |
| contrast | 0.996 | 1.003 | 0.999 | 0.947 | 0.959 | 0.958 |
| defocus_blur | 0.979 | 0.991 | 0.980 | 0.276 | 0.293 | 0.260 |
| ink_bleed | 0.995 | 0.999 | 0.994 | 0.708 | 0.761 | 0.739 |
| jpeg_compression | 0.989 | 1.009 | 1.000 | 0.994 | 1.005 | 0.997 |
| motion_blur | 0.992 | 0.995 | 0.981 | 0.640 | 0.711 | 0.689 |
| perspective | 0.981 | 0.997 | 0.984 | 0.951 | 0.966 | 0.947 |
| pixelate | 0.994 | 1.000 | 0.997 | 0.936 | 0.958 | 0.943 |
| resolution_loss | 0.998 | 0.999 | 0.999 | 0.960 | 0.976 | 0.963 |
| rotation | 0.979 | 0.990 | 0.979 | 0.921 | 0.956 | 0.914 |
| shadow_lighting | 0.999 | 1.003 | 1.004 | 0.999 | 1.001 | 1.001 |
