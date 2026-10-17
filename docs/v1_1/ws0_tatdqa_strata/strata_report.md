# tatdqa element-evidence strata (WS-0 / PS-0.1) — zero-GPU analysis from the frozen store

Date: 2026-09-25. Repository files untouched; store `results/merged_v2` read only. All outputs in this directory.
Numbers below come from `strata_results.json` (built by `aggregate_strata.py`); nothing is hand-typed except the reading.

## 1. Upstream annotations (public downloads, pinned)

| file | source | bytes | sha256 | licence | used for |
|---|---|---:|---|---|---|
| `tatdqa_dataset_test_gold.json` | HF `next-tat/TAT-DQA` @ `bc46208b22f0bfe47152c98fd0938d238ce868c2` (`/resolve/<rev>/tatdqa_dataset_test_gold.json`) | 1,229,595 | `e6758315b839203a72e05f8849ce4d56fc8d6d7c34dc0240352769014807f5da` | CC BY 4.0 (dataset card + GitHub README) | doc uid / page / question uid + text / answer_type |
| `tatdqa_dataset_dev.json` | same repo/revision | 1,210,555 | `07395642f317754ed22bd8330525af7c1e15b7189efdf046cd0a257fc3178fcb` | CC BY 4.0 | schema check only (also no `answer_from`) |
| `tatdqa_docs_test.zip` | same repo/revision | 173,931,848 | `83c3baf38102fe5b17041efe41ea770912e6afa32eb603fece5337318259ffc8` | CC BY 4.0 | schema check only (see below) |
| `tatqa_dataset_test_gold.json` | GitHub `NExTplusplus/TAT-QA` @ `870accc41953dcde885aabeb963d94aabdc0fbc3`, `dataset_raw/` (raw.githubusercontent.com) | 2,167,546 | `c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597` | CC BY 4.0 (README "License") | **`answer_from` labels** |
| `tatqa_dataset_dev.json` | same commit | 1,637,431 | `8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5` | CC BY 4.0 | uid-uniqueness check |
| `tatqa_dataset_train.json` | same commit | 12,845,647 | `2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69` | CC BY 4.0 | uid-uniqueness check |

**A finding about the labels.** The TAT-DQA files (test gold and dev) carry no `answer_from` field at all
(question keys: `uid, order, question, answer, derivation, answer_type, scale, req_comparison, facts, block_mapping`).
`block_mapping` points into the converted-document JSON shipped in `tatdqa_docs_test.zip`, but those blocks are
line-level `{bbox, uuid, text, words, order}` records with no table/text type (each table row is its own one-line
block), so an evidence type could only be *inferred* heuristically from them. The clean source is TAT-QA, the
text-modality parent dataset by the same authors, whose released test gold (Jan 2024) carries `answer_from` in
{table, text, table-text} for every question. TAT-QA test gold and TAT-DQA test gold are the same split: 277
contexts / 1,663 questions each, **every TAT-DQA question uid is present in TAT-QA test gold (1,663/1,663), none in
TAT-QA dev/train, and TAT-QA `table.uid` equals TAT-DQA `doc.uid` for all 1,663.** The stratum label is therefore
the upstream authors' own `answer_from` for the identical question, joined by uid (no text matching at this step).
The ViDoRe `tatdqa_test` subset is the TAT-DQA test split in full (277 pages, 1,663 queries).

## 2. Join to the local corpus (`data_cache/corpora/tatdqa`)

* Local: `queries.jsonl` 1,663 qids; `qrels.jsonl` exactly one gold page per query (rel = 1), 277 pages. The gold
  `image_id` encodes the upstream doc uid and page (`atasets_tatdqa_test_<uid>_pdf_pg<N>_<hash>`).
* Join key: **(doc uid, page, exact question text)** → **1,663 / 1,663 matched (100.0%)**; the normalized-text
  fallback was never needed; **0 unmatched**.
* Text-only diagnostics (what PS-0.1's "exact question text" join alone would do): 1,637 rows have a unique text;
  **26 rows (9 distinct texts; 17 extra rows — tatdqa's "17 duplicate texts") would be ambiguous**, 2 of them with
  candidates carrying different labels ("What does the table show?" ×10, "Which years does the table show?" ×2,
  "What was the interest expense in 2019?" ×2, ...). The (uid, page) component resolves all 26; every duplicate keeps
  its own qid and its own label.
* Strata: **table 736 (44.3%), text 381 (22.9%), table-text 546 (32.8%)**; pages hosting each stratum: 227 / 201 / 177
  (pages carry queries of several strata). Stratum × answer_type: table = 471 arithmetic / 171 span / 83 multi-span /
  11 count; text = 349 span / 21 multi-span / 11 arithmetic; table-text = 217 arithmetic / 194 span / 106 multi-span /
  29 count.

## 3. Per-query nDCG@5 pipeline and verification

`compute_per_query.py` uses the project's own machinery only: `docrobust.retrieval.corpus.load_dataset_dir`, the
sorted-docid rule of `scripts/merge_results.py` (`OrderResolver`; identical to `examples/quickstart.py` step 2), the
sidecar orderings checked equal to the rule for every cell (all 639 sidecars carry
`column_order_provenance = resolved_sorted_docids`), `matrices.run_from_matrix` (fp16 → float64) and
`docrobust.eval.metrics.ndcg_at_k(run, qrels, 5)` (trec_eval semantics: score desc, docid-desc ties).

* Cells: 639 = 15 systems with tatdqa rows (10 × 49 conditions + 5 × 25 conditions: Tomoro, Nemotron, bge-m3-surya,
  bm25-surya have clean + 12 types × {s2, s4}).
* **Verification: mean of per-query nDCG@5 vs stored `metrics.ndcg@5`: max |deviation| = 0.0 over 639 cells**
  (all bit-identical; tolerance 1e-6). **R over all queries vs stored `relative_robustness_ndcg5`: max |deviation| =
  0.0 over 624 corrupted cells.** Runtime 180 s, matrices loaded one at a time.

## 4. Definitions

* Stratum mean `m(sys, cond, S)` = mean over queries in S of nDCG@5; `n` = stratum size (736 / 381 / 546).
* Within-stratum `R(sys, cond, S) = m(sys, cond, S) / m(sys, clean, S)`.
* Fleet = visual-10 (`VIS10` of `build_canonical.py`); **fleet-mean R = mean over the 10 systems of R** (the paper's
  league convention). The ratio-of-fleet-means alternative differs by ≤ 0.0077 in R and ≤ 0.0088 in ΔR across all
  damaging-type cells (`definition_sensitivity`).
* Contrast ΔR = fleet-mean R(table) − fleet-mean R(text). Bootstrap: queries resampled with replacement within each
  stratum (sizes kept), the same resample reused for clean/corrupted and for all 10 systems (paired); **B = 2,000,
  seed 20260925**, percentile 95% CI. Secondary: a page-cluster bootstrap (277 pages resampled, all their queries kept)
  and a two-sided label-permutation p (stratum labels shuffled among the 1,117 table+text queries, 2,000 permutations).
  Primary contrasts per PS-0.1: defocus s2/s3/s4 and motion s4; the other 12 damaging-type cells are reported as
  secondary, uncorrected.

## 5. Headline numbers (fleet-mean, visual-10)

| condition | R_table | R_text | R_table-text | ΔR = table − text | 95% CI per-query | 95% CI page-cluster | perm p |
|---|---:|---:|---:|---:|---|---|---:|
| defocus_blur s2 (primary) | 0.979 | 0.991 | 0.980 | −0.012 | [−0.022, −0.001] | [−0.023, +0.001] | 0.044 |
| defocus_blur s3 (primary) | 0.882 | 0.913 | 0.862 | −0.031 | [−0.051, −0.011] | [−0.054, −0.010] | 0.003 |
| defocus_blur s4 (primary) | 0.276 | 0.293 | 0.260 | −0.017 | [−0.057, +0.023] | [−0.060, +0.027] | 0.41 |
| motion_blur s4 (primary) | 0.640 | 0.711 | 0.689 | −0.071 | [−0.103, −0.038] | [−0.108, −0.033] | 0.0005 |
| ink_bleed s4 | 0.708 | 0.761 | 0.739 | −0.053 | [−0.093, −0.015] | [−0.097, −0.007] | 0.008 |
| bad_photocopy s2 / s3 / s4 | 0.997 / 0.996 / 0.995 | 1.008 / 1.006 / 1.004 | 0.998 / 0.999 / 0.991 | −0.011 / −0.010 / −0.009 | all exclude 0 | s4 touches 0 | 0.005 / 0.028 / 0.036 |

Clean fleet-mean nDCG@5 by stratum: table 0.716, text 0.741, table-text 0.724 (all 0.724). ΔR is negative (table
worse) in all 16 damaging-type cells; every non-damaging type at s4 also shows R_text ≥ R_table (rotation 0.956 vs
0.921, pixelate 0.958 vs 0.936, perspective 0.966 vs 0.951; full table appended).

## 6. Reading (plain language)

1. On tatdqa, queries whose evidence is a table cell lose more retrieval quality than queries answered from running
   text under every damaging corruption once the damage is moderate: at defocus s3 the visual fleet keeps 88% of its
   clean nDCG@5 on table queries but 91% on text queries; at motion-blur s4 it keeps 64% vs 71%; at ink-bleed s4 70.8% vs
   76.1% — differences of 3–7 points of R whose 95% intervals exclude zero.
2. The gap is absent at s1–s2 (|ΔR| ≤ 0.012; the defocus s2 interval only just excludes zero and the page-cluster
   interval touches it) and it disappears again at defocus s4, where both strata collapse to R ≈ 0.28, so the stratum
   effect is a mid-severity phenomenon: small numerals in table cells become illegible before body text does, and at
   the harshest blur nothing is legible for either.
3. Table-text queries track the table stratum (sometimes worse, 0.862 at defocus s3), the OCR rows show the same
   direction with a wider gap (Surya→BM25 at motion s4: table 0.38 vs text 0.54), and the stratum differences are small
   next to the between-type and between-system spreads (e.g. ColModernVBERT at motion s4 is R = 0.17 / 0.18 / 0.26 for
   table / text / table-text while GME is 0.86 / 0.93 / 0.87), so evidence type modulates the loss but does not reorder
   the robustness picture.

## 7. Caveats (explicit)

* **Label provenance.** TAT-DQA's own files have no `answer_from`; the label is TAT-QA's `answer_from` for the identical
  question (uid-joined, same doc uid). It marks where the *answer's* evidence sits in TAT-QA's table/paragraph
  decomposition of the page; a retriever may key on other page content (titles, row labels, header words), so the
  stratum is a proxy for the evidence element, not a measurement of which pixels the retriever used. The WS-0 plan's
  "join by question text" was replaced by a uid join for the label and a (uid, page, text) join for the local qids —
  a strictly less ambiguous mapping (PS-0.1 wording should be updated to say so).
* **table-text** is kept as a third stratum and excluded from the primary contrast; its own contrast vs text is in
  `strata_results.json` (`bootstrap.contrasts[*].dR_tabletext_minus_text`).
* **Duplicate texts.** 9 texts / 26 rows / 17 extra rows; all resolved by (uid, page); each keeps its qid. A pure
  text join would have been ambiguous for those 26 rows (2 with conflicting candidate labels).
* **Dependence.** 1,663 queries sit on 277 pages and a page's corruption draw is common to all its queries; the
  per-query CI is the main statistic, the page-cluster CI is the sensitivity check (slightly wider; it moves
  defocus s2 to just crossing zero, [−0.023, +0.001], and bad_photocopy s4 to touching it, and leaves the defocus s3,
  motion s4 and ink_bleed s4 conclusions unchanged).
* **Multiplicity.** Four primary contrasts (PS-0.1) plus 12 secondary damaging-type cells and the 12-type table; no
  correction applied; secondary cells are flagged as such in the JSON (`primary: false`).
* **Baselines differ by stratum** (clean 0.716 table vs 0.741 text); R is within-stratum so this does not enter ΔR,
  but the absolute-points table (appended) should be read alongside R.
* **R slightly > 1 for text** at bad_photocopy/ink_bleed s1–s2 (1.006–1.008) is within noise, not a benefit.
* **25-condition rows** (Tomoro, Nemotron, bge-m3-surya, bm25-surya) have no s1/s3 cells; the fleet numbers use the
  visual-10 only, all of which have the full 49 conditions. bm25-tesseract collapses to R ≈ 0.03 under blur in every
  stratum, so strata are indistinguishable there.
* `tatdqa_docs_test.zip` (174 MB) was downloaded only to inspect the block schema; it is not needed to reproduce the
  labels and can be deleted.

## 8. Files in this directory

* `compute_per_query.py` → `per_query_ndcg5.npz` (639 × 1,663 float64), `cells.json`, `verification.json`, `compute_per_query.log`
* `build_strata.py` → `query_strata.json` (per qid: text, image_id, doc uid, page, TAT-DQA question uid, answer_from, answer_type, match method), `join_report.json`
* `aggregate_strata.py` → `strata_results.json` (per system × condition × stratum means / n / R / Δpts; fleet visual-10 per condition; ladders for all 12 types; bootstrap block), `tables.md`
* `inspect_upstream.py`, `inspect_tatqa.py` (schema and overlap checks); `upstream/` (downloaded files + `.sha256` lists)

---

# Appendix: generated tables (`tables.md`)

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
