# Degradis v1.1 — WS-0 "Document-level protocol": does page redundancy buffer corruption damage?

Zero-GPU analysis from the frozen v1.0 store (`results/merged_v2`, fp16 matrices + `results.jsonl`) and the
exported corpora (`data_cache/corpora/<subset>/corpus_manifest.csv`, `queries.jsonl`, `qrels.jsonl`).
Read-only on the repository; nothing written outside this directory; no Hub access. Generated 2026-09-25.

Scripts (this directory): `common.py` (helpers, exact trec_eval ranking), `doc_structure.py` (step 1),
`compute_cells.py --subset S` (steps 2–4 raw, per subset), `aggregate.py` (steps 3–5, bootstrap, tables),
`extract_numbers.py` / `peek_dev.py` (inspection). Outputs: `doc_structure.json`, `cells_<subset>.npz/.json`
(per-query arrays for every cell), `doclevel_results.json` (everything below, per system / subset / condition),
`tables.md` (all tables), this report.

## 1. Question and short answer

**Question.** When a whole corpus is corrupted, does a retriever that only has to find the right *document*
(any of its pages) lose less than one that has to find the right *page*? I.e. is R_doc = nDCG@5_doc(corrupted)/nDCG@5_doc(clean)
above R_page for the same system and condition ("buffering gap" = R_doc − R_page)?

**Answer.** Yes, but only where damage exists, and it is not "evidence redundancy" in the naive sense.
On the four SyntheticDocQA subsets (the only ones with a non-degenerate multi-page structure, 79–93 documents each)
the visual-10 fleet-mean gap is **+0.160 [95% CI +0.139, +0.183] at defocus_blur s4** (R_page 0.687 → R_doc 0.847),
**+0.065 [+0.054, +0.077] at motion_blur s4**, **+0.039 [+0.029, +0.050] at ink_bleed s4**; every one of the ten
systems has a positive gap at defocus s4 (per-model CIs all exclude 0). At s2 the gaps are ≤ +0.003 and their CIs
include 0; at s3 only defocus is measurable (+0.013 [+0.008, +0.018]). bad_photocopy causes no page-level damage on
these subsets (R_page ≈ 1.003), so no buffering can exist or be measured there (gap −0.001 [−0.004, +0.001]).

**Mechanism.** At defocus s4, of the 1,059 (query × visual-10 system) cases whose gold page falls out of the
page-level top 5, **64.6% still have their document in the document-level top 5**. In **96.3%** of those rescues the
document's score comes from a *sibling* page, not the gold page (the best sibling page ranks at mean 4.4, median 1,
in the page ranking; 88.7% of rescues have a sibling inside the page top 5). Under a control in which the gold document
is represented by its gold page only, only **25.1%** would be rescued — that residual is the "pool collapse" effect
(the many competitor pages above the gold page belong to few documents). Decomposing the fleet gap at defocus s4:
**+0.098 from sibling carry, +0.062 from pool collapse.** So the buffering is real but it is *topical*: strong blur
destroys the glyph-level evidence that identifies the page, while the coarse layout/topic signal shared by pages of the
same PDF survives and a sibling page takes over the document. The sibling does not carry the answer; it carries the topic.

## 2. Method

**Document key.** `image_filename` with a trailing `/page_N.jpg` stripped (shiftproject, syntheticdocqa_*: the source
PDF path); `image_filename` itself otherwise (tatdqa: the PDF path with a separate `page` column; docvqa: the document
id; tabfquad / infovqa / arxivqa: one unique file per page, empty `page`). Pages group into documents by this key.

**Page level.** Scores are the persisted fp16 values cast to float64 (the store's published-number contract); ranking
with exact trec_eval semantics (score descending, ties by docid descending), nDCG@5 with linear gain, recall@1 and RR;
orderings from the sorted-docid rule of `scripts/merge_results.py` (the project loader `load_dataset_dir` + case-sensitive
sort), checked against every sidecar.

**Document level.** score(doc) = **max** over its pages (main protocol); variant **top2** = sum of its two best pages
(single-page document: its only score); control **nosib** = the gold document represented by its gold page only while
competitors stay max-pooled (isolates the pool-collapse part of the gap). Document qrels: a document is relevant iff any
of its pages is relevant (rel = max page rel). Same trec rule over documents sorted by key (ties by key descending).
Metrics: nDCG@5, recall@1 (trec set semantics), RR — identical definitions to the page level.

**R, gap, fleet, macro.** R = ratio of subset means, corrupted/clean (`docrobust.eval.robustness.relative_robustness`),
per (system, subset, condition) at each level; gap = R_doc − R_page; fleet = mean over the visual-10 systems
(`build_canonical.VIS10`); macro = equal-weight mean over the four synthetic subsets (project convention: never
query-pooled). All 15 systems present in the store are computed (visual-10, Nemotron and Tomoro on 25 conditions,
`ocr/bm25-tesseract` (49 conditions, 2 synthetic subsets), `ocr/bm25-surya` and `ocr/bge-m3-surya` (25 conditions,
3 synthetic subsets), `vidore/colSmol-256M` (5 conditions, shiftproject only)).

**Bootstrap.** Per-query paired bootstrap: 2,000 resamples of the queries with replacement *within each subset*
(seed `[20260925, subset_index]`, `numpy.random.default_rng`), the **same resample** applied to clean and corrupted,
page and document, and every system; statistic = visual-10 mean of (R_doc − R_page) per subset, macro CI from the
per-resample subset means; percentile 2.5 / 97.5. Per-model CIs use the same resamples.

**Verification.** For every (model, subset, condition) matrix touched (4,232 cells over the seven plan subsets), the
page-level nDCG@5 / recall@1 / MRR recomputed here were compared with `results.jsonl`; the document-level implementation
was additionally re-derived with `docrobust.eval.metrics` (dict-based, pytrec_eval-parity) on 295 sampled cells
(clean, defocus_blur s4, bad_photocopy s2 for every system).

## 3. Document structure per subset (step 1)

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

Findings against the plan's expectations:

- **shiftproject** is five PDFs (333 / 207 / 172 / 167 / 121 pages). A five-document pool makes document-level nDCG@5
  degenerate (every document is always in the top 5; floor 1/log2(6) = 0.387), so shiftproject is reported separately
  with recall@1 and MRR as the informative document-level metrics (section 5.6) and is **excluded from the macro and the
  headline CIs**.
- The **four SyntheticDocQA subsets** are genuinely multi-page: 79–93 PDFs, median 4–8 pages per PDF in the corpus,
  heavy-tailed (the largest PDF holds 54–126 of the ~970 pages; 8–15 singleton PDFs per subset). **All 100 queries per
  subset have their gold page inside a multi-page document** (no singleton gold documents), so no query is structurally
  unable to be buffered.
- **tatdqa is single-page in this corpus**: 277 PDFs each contributing exactly one page (the `page` column is 1 or 2, the
  PDF paths are all distinct). **tabfquad** is 70 distinct files with an empty `page` field. Both contradict the plan's
  "multi-page" expectation; document level ≡ page level for them (identity check in section 4).
- docvqa (500 distinct document ids), infovqa (500 URLs) and arxivqa (500 figure files; 497 distinct arXiv ids, figures
  are not pages) are single-page, as expected.
- No query anywhere has more than one gold page, hence no document holds two gold pages of the same query
  (`n_queries_multi_gold_pages` = 0 in every subset); document qrels are one relevant document per query.

## 4. Verification (step 2)

| subset | cells (matrices) | verified vs store | max dev nDCG@5 | max dev recall@1 | max dev MRR | cells > 1e-6 (nDCG@5) | reindexed sidecars | doc-level cross-check cells / max dev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shiftproject | 594 | 594 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 5 | 41 / 0.0e+00 |
| syntheticdocqa_artificial_intelligence | 639 | 639 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 45 / 0.0e+00 |
| syntheticdocqa_energy | 587 | 587 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 39 / 0.0e+00 |
| syntheticdocqa_government_reports | 590 | 590 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 42 / 0.0e+00 |
| syntheticdocqa_healthcare_industry | 590 | 590 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 42 / 0.0e+00 |
| tabfquad | 593 | 593 | 0.0e+00 | 0.0e+00 | 4.4e-06 | 0 | 0 | 41 / 0.0e+00 |
| tatdqa | 639 | 639 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0 | 0 | 45 / 0.0e+00 |

- **All 4,232 stored `metrics.ndcg@5` values are reproduced bit-exactly (max deviation 0.0)**, as are recall@1 and, in
  4,231 cells, MRR. Every store row has a matrix and every matrix a store row.
- The single MRR deviation (4.4e-6, `ocr/bm25-surya` × tabfquad × jpeg_compression:2, a runner-produced `source=shard`
  row, not a merge-recomputed one) equals one query moving one rank at depth ≈ 28 — a BM25 tie broken differently at full
  depth. It does not touch nDCG@5 or recall@1.
- The five `vidore/colSmol-256M` shiftproject matrices (2026-07-02 gate run) carry a sidecar whose docid order is the
  run's own, not the sorted rule; the id sets equal the corpus, so they were reindexed by id (as
  `build_registered._canonical_matrix` does) and then reproduce the stored rows exactly.
- Single-page identity check: tatdqa document level == page level exactly for every query and cell. tabfquad differs in
  one query-cell by 0.069 (rank 3 ↔ 4), an fp16 score tie broken by the document key instead of the image id — the only
  way the two levels can differ when every document has one page.

## 5. Results (step 3)

### 5.1 Clean ceilings (visual-10 fleet mean)

| subset | pages -> documents | clean page nDCG@5 | clean doc nDCG@5 (max) | clean page recall@1 | clean doc recall@1 (max) |
|---|---:|---:|---:|---:|---:|
| shiftproject | 1000 -> 5 | 0.831 | 0.975 | 0.713 | 0.937 |
| syntheticdocqa_artificial_intelligence | 968 -> 79 | 0.976 | 0.996 | 0.946 | 0.990 |
| syntheticdocqa_energy | 977 -> 87 | 0.936 | 0.981 | 0.902 | 0.967 |
| syntheticdocqa_government_reports | 972 -> 93 | 0.951 | 0.991 | 0.897 | 0.976 |
| syntheticdocqa_healthcare_industry | 965 -> 85 | 0.973 | 0.995 | 0.939 | 0.988 |

The document task is easier and nearly saturated when clean (macro 0.991 vs 0.959 at page level), which is why R is
compared as a ratio and why the mechanism analysis (section 6) is needed to separate a smaller pool from redundancy.

### 5.2 Damaging types, visual-10 fleet mean, macro over the four synthetic subsets (nDCG@5-based R)

| type | s | R_page | R_doc (max) | gap = R_doc − R_page | 95% CI (per-query bootstrap) | resamples gap>0 | models gap>0 | R_doc (top2) | gap top2 | R_doc (nosib control) | sibling part | pool part |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| defocus_blur | 1 | 1.000 | 0.999 | −0.001 | [−0.003, +0.002] | 0.247 | 6/10 | 0.997 | −0.003 | 0.999 | −0.000 | −0.001 |
| defocus_blur | 2 | 0.998 | 0.999 | +0.001 | [−0.002, +0.004] | 0.777 | 5/10 | 0.996 | −0.001 | 0.999 | −0.001 | +0.002 |
| defocus_blur | 3 | 0.977 | 0.990 | +0.013 | [+0.008, +0.018] | 1.000 | 9/10 | 0.989 | +0.013 | 0.985 | +0.005 | +0.008 |
| defocus_blur | 4 | 0.687 | 0.847 | **+0.160** | **[+0.139, +0.183]** | 1.000 | 10/10 | 0.849 | +0.162 | 0.749 | +0.098 | +0.062 |
| motion_blur | 1 | 0.999 | 1.000 | +0.001 | [−0.002, +0.003] | 0.703 | 6/10 | 0.998 | −0.001 | 1.000 | −0.000 | +0.001 |
| motion_blur | 2 | 0.996 | 0.999 | +0.003 | [+0.000, +0.006] | 0.989 | 6/10 | 0.998 | +0.002 | 0.999 | −0.000 | +0.003 |
| motion_blur | 3 | 0.993 | 0.997 | +0.004 | [+0.000, +0.007] | 0.975 | 5/10 | 0.996 | +0.003 | 0.996 | +0.001 | +0.002 |
| motion_blur | 4 | 0.896 | 0.961 | **+0.065** | **[+0.054, +0.077]** | 1.000 | 9/10 | 0.961 | +0.065 | 0.921 | +0.040 | +0.025 |
| ink_bleed | 1 | 1.002 | 1.001 | −0.001 | [−0.003, +0.001] | 0.151 | 6/10 | 0.999 | −0.003 | 1.001 | −0.000 | −0.001 |
| ink_bleed | 2 | 1.001 | 1.001 | +0.000 | [−0.002, +0.002] | 0.485 | 4/10 | 0.999 | −0.002 | 1.001 | −0.000 | +0.000 |
| ink_bleed | 3 | 0.998 | 1.000 | +0.001 | [−0.001, +0.004] | 0.852 | 4/10 | 0.998 | −0.001 | 1.000 | −0.000 | +0.002 |
| ink_bleed | 4 | 0.947 | 0.986 | **+0.039** | **[+0.029, +0.050]** | 1.000 | 10/10 | 0.983 | +0.036 | 0.972 | +0.014 | +0.025 |
| bad_photocopy | 1 | 1.002 | 1.002 | −0.001 | [−0.003, +0.001] | 0.167 | 5/10 | 1.000 | −0.002 | 1.003 | −0.001 | +0.000 |
| bad_photocopy | 2 | 1.002 | 1.002 | −0.001 | [−0.003, +0.001] | 0.199 | 5/10 | 1.000 | −0.002 | 1.003 | −0.001 | +0.000 |
| bad_photocopy | 3 | 1.003 | 1.002 | −0.001 | [−0.003, +0.001] | 0.224 | 3/10 | 1.000 | −0.003 | 1.003 | −0.001 | +0.000 |
| bad_photocopy | 4 | 1.003 | 1.002 | −0.001 | [−0.004, +0.001] | 0.155 | 5/10 | 1.000 | −0.003 | 1.003 | −0.001 | −0.000 |

"sibling part" = R_doc(max) − R_doc(nosib); "pool part" = R_doc(nosib) − R_page; they add up to the gap.
Per-model CIs (macro over the four subsets, same resamples): at defocus s4 all 10 systems have CIs above 0
(gaps +0.116 ColQwen2 … +0.236 ColModernVBERT); motion s4 8/10 (DSE −0.001 [−0.012, +0.011] and Qwen3-VL-Emb
+0.012 [−0.004, +0.027] include 0); ink s4 8/10 (DSE, Qwen3-VL-Emb include 0); defocus s3 4/10 above 0, 1/10 below
(Qwen3-VL-Emb −0.012 [−0.024, −0.000]); bad_photocopy s4 0/10 above 0. The top-2 variant tracks max within ±0.003
everywhere. Absolute fleet nDCG@5 at defocus s4: page 0.659 vs document 0.840 (clean 0.959 / 0.991).

### 5.3 All twelve types at s2 and s4 (fleet mean, macro over the four synthetic subsets)

| type | R_page s2 | R_doc s2 | gap s2 [CI] | R_page s4 | R_doc s4 | gap s4 [CI] |
|---|---:|---:|---|---:|---:|---|
| bad_photocopy | 1.002 | 1.002 | −0.001 [−0.003, +0.001] | 1.003 | 1.002 | −0.001 [−0.004, +0.001] |
| brightness | 0.999 | 1.000 | +0.001 [−0.001, +0.003] | 1.000 | 1.000 | −0.000 [−0.003, +0.002] |
| contrast | 0.999 | 1.001 | +0.002 [−0.001, +0.004] | 0.996 | 0.999 | +0.003 [+0.000, +0.006] |
| defocus_blur | 0.998 | 0.999 | +0.001 [−0.002, +0.004] | 0.687 | 0.847 | +0.160 [+0.139, +0.183] |
| ink_bleed | 1.001 | 1.001 | +0.000 [−0.002, +0.002] | 0.947 | 0.986 | +0.039 [+0.029, +0.050] |
| jpeg_compression | 1.002 | 1.001 | −0.001 [−0.002, +0.001] | 1.001 | 1.000 | −0.000 [−0.002, +0.002] |
| motion_blur | 0.996 | 0.999 | +0.003 [+0.000, +0.006] | 0.896 | 0.961 | +0.065 [+0.054, +0.077] |
| perspective | 0.997 | 1.000 | +0.003 [+0.000, +0.006] | 0.990 | 0.996 | +0.006 [+0.003, +0.009] |
| pixelate | 1.000 | 1.000 | +0.000 [−0.002, +0.002] | 0.994 | 0.999 | +0.004 [+0.001, +0.008] |
| resolution_loss | 1.000 | 1.000 | +0.000 [−0.002, +0.002] | 0.997 | 0.998 | +0.001 [−0.001, +0.004] |
| rotation | 0.999 | 1.000 | +0.001 [−0.002, +0.003] | 0.991 | 0.996 | +0.005 [+0.001, +0.009] |
| shadow_lighting | 1.001 | 1.001 | −0.000 [−0.003, +0.002] | 1.002 | 1.002 | +0.000 [−0.002, +0.002] |

The gap scales with the page-level loss: it is essentially the loss the page protocol shows that the document protocol
hides. The full per-system × condition × subset grid (all 15 systems, all three document variants, recall@1 and RR
as well) is in `doclevel_results.json` (`per_cell`, `fleet_vis10`, `bootstrap`, `per_system_macro_synthetic`).

### 5.4 Per-subset fleet gap (nDCG@5, R_doc(max) − R_page), damaging types s2–s4

| type | s | shiftproject (5-doc pool) | synth_ai | synth_energy | synth_gov | synth_health |
|---|---:|---|---|---|---|---|
| defocus_blur | 2 | +0.015 [+0.000, +0.029] | +0.001 [−0.004, +0.007] | +0.003 [−0.004, +0.009] | −0.001 [−0.006, +0.005] | +0.001 [−0.002, +0.004] |
| defocus_blur | 3 | +0.078 [+0.051, +0.106] | +0.007 [+0.002, +0.013] | +0.009 [−0.004, +0.021] | +0.015 [+0.007, +0.024] | +0.020 [+0.009, +0.033] |
| defocus_blur | 4 | +0.507 [+0.450, +0.564] | +0.160 [+0.121, +0.199] | +0.171 [+0.122, +0.222] | +0.121 [+0.092, +0.153] | +0.188 [+0.140, +0.245] |
| motion_blur | 2 | +0.016 [+0.001, +0.030] | +0.002 [−0.002, +0.006] | +0.007 [+0.002, +0.013] | +0.001 [−0.005, +0.008] | +0.002 [−0.002, +0.006] |
| motion_blur | 3 | +0.036 [+0.018, +0.055] | +0.003 [−0.002, +0.009] | +0.004 [−0.006, +0.013] | −0.002 [−0.009, +0.004] | +0.008 [+0.002, +0.014] |
| motion_blur | 4 | +0.219 [+0.181, +0.259] | +0.048 [+0.033, +0.064] | +0.062 [+0.039, +0.090] | +0.040 [+0.026, +0.054] | +0.111 [+0.078, +0.146] |
| ink_bleed | 2 | +0.013 [+0.002, +0.025] | +0.000 [−0.004, +0.004] | +0.002 [−0.004, +0.007] | −0.003 [−0.008, +0.002] | +0.001 [−0.003, +0.004] |
| ink_bleed | 3 | +0.032 [+0.015, +0.049] | −0.001 [−0.005, +0.002] | +0.001 [−0.005, +0.007] | +0.002 [−0.004, +0.009] | +0.004 [−0.000, +0.008] |
| ink_bleed | 4 | +0.194 [+0.150, +0.241] | +0.027 [+0.015, +0.041] | +0.034 [+0.014, +0.056] | +0.038 [+0.020, +0.060] | +0.056 [+0.032, +0.085] |
| bad_photocopy | 2 | +0.004 [−0.007, +0.015] | −0.002 [−0.006, +0.001] | −0.000 [−0.006, +0.004] | −0.001 [−0.004, +0.001] | +0.001 [−0.002, +0.003] |
| bad_photocopy | 3 | +0.001 [−0.009, +0.012] | −0.003 [−0.007, +0.001] | +0.002 [−0.004, +0.007] | −0.002 [−0.005, +0.001] | +0.000 [−0.003, +0.003] |
| bad_photocopy | 4 | +0.008 [−0.004, +0.019] | −0.005 [−0.010, −0.001] | +0.003 [−0.003, +0.009] | −0.002 [−0.007, +0.002] | +0.000 [−0.004, +0.003] |

The sign and ordering are the same in all four synthetic subsets; the shiftproject nDCG@5 column is inflated by the
five-document floor and is shown for completeness only (see 5.6).

### 5.5 Per system at s4 (R_page / R_doc(max) / gap; macro over the synthetic subsets where the system has the cell)

| system | n subsets | defocus_blur s4 | motion_blur s4 | ink_bleed s4 | bad_photocopy s4 |
|---|---:|---|---|---|---|
| Alibaba-NLP/gme-Qwen2-VL-2B-Instruct | 4 | 0.747 / 0.906 / +0.158 | 0.971 / 0.994 / +0.023 | 0.977 / 0.992 / +0.015 | 1.000 / 0.999 / −0.001 |
| ModernVBERT/colmodernvbert | 4 | 0.301 / 0.537 / +0.236 | 0.564 / 0.795 / +0.230 | 0.871 / 0.957 / +0.086 | 1.003 / 0.998 / −0.005 |
| MrLight/dse-qwen2-2b-mrl-v1 | 4 | 0.744 / 0.893 / +0.150 | 0.995 / 0.995 / −0.001 | 0.996 / 1.001 / +0.005 | 1.000 / 1.000 / +0.000 |
| OpenSearch-AI/Ops-Colqwen3-4B | 4 | 0.740 / 0.878 / +0.138 | 0.974 / 0.998 / +0.025 | 0.987 / 0.999 / +0.012 | 0.998 / 1.000 / +0.002 |
| Qwen/Qwen3-VL-Embedding-2B | 4 | 0.737 / 0.854 / +0.118 | 0.978 / 0.989 / +0.012 | 0.992 / 0.997 / +0.005 | 1.022 / 1.016 / −0.006 |
| jinaai/jina-embeddings-v4#multi | 4 | 0.709 / 0.866 / +0.157 | 0.923 / 0.977 / +0.054 | 0.946 / 0.988 / +0.041 | 0.996 / 0.999 / +0.003 |
| jinaai/jina-embeddings-v4#single | 4 | 0.693 / 0.883 / +0.189 | 0.909 / 0.976 / +0.067 | 0.942 / 0.991 / +0.049 | 0.998 / 1.001 / +0.002 |
| vidore/colpali-v1.3 | 4 | 0.767 / 0.902 / +0.134 | 0.758 / 0.914 / +0.156 | 0.879 / 0.964 / +0.085 | 1.006 / 1.004 / −0.003 |
| vidore/colqwen2-v1.0 | 4 | 0.800 / 0.916 / +0.116 | 0.983 / 0.996 / +0.013 | 0.961 / 0.993 / +0.032 | 1.003 / 1.000 / −0.003 |
| vidore/colqwen2.5-v0.2 | 4 | 0.633 / 0.838 / +0.205 | 0.905 / 0.978 / +0.073 | 0.918 / 0.977 / +0.059 | 0.999 / 1.000 / +0.001 |
| TomoroAI/tomoro-colqwen3-embed-8b | 4 | 0.739 / 0.886 / +0.147 | 0.991 / 0.998 / +0.007 | 1.000 / 0.998 / −0.002 | 1.003 / 1.001 / −0.002 |
| nvidia/llama-nemotron-colembed-vl-3b-v2 | 4 | 0.871 / 0.956 / +0.085 | 0.974 / 0.998 / +0.024 | 0.986 / 0.998 / +0.012 | 0.997 / 1.000 / +0.003 |
| ocr/bge-m3-surya | 3 | 0.380 / 0.507 / +0.127 | 0.643 / 0.867 / +0.224 | 0.956 / 0.986 / +0.030 | 1.000 / 1.001 / +0.001 |
| ocr/bm25-surya | 3 | 0.425 / 0.556 / +0.131 | 0.695 / 0.874 / +0.180 | 0.921 / 0.970 / +0.049 | 0.998 / 1.000 / +0.001 |
| ocr/bm25-tesseract | 2 | 0.025 / 0.098 / +0.073 | 0.024 / 0.094 / +0.070 | 0.350 / 0.567 / +0.216 | 0.900 / 0.981 / +0.081 |

The gap is largest for the systems that lose most (ColModernVBERT, ColQwen2.5, the OCR pipelines under motion blur),
i.e. the document protocol compresses the fleet's robustness spread: at defocus s4 the visual-10 R_page range is
0.301–0.800 (0.499 wide) and the R_doc range 0.537–0.916 (0.379 wide). The document protocol does not change the
ordering much (ColModernVBERT last, ColQwen2 / Nemotron first at both levels) but it hides roughly half of the loss.

### 5.6 shiftproject (5 documents, 1,000 pages; visual-10 fleet)

| type | s | R_page nDCG@5 | R_doc nDCG@5 (floor 0.387/0.975 = 0.40) | R_page recall@1 | R_doc recall@1 | R_page MRR | R_doc MRR |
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

With five reports of 121–333 pages each, "which report" survives even severe blur (recall@1 R 0.31 → 0.77 at defocus
s4): the top-ranked page is still from the right report in 72% of the queries (clean 94%) while it is the right page in
only 22% (clean 71%). This is the topical-survival effect in its purest form, and it is a pool of five.

## 6. Mechanism (step 4)

Visual-10 pooled over the four synthetic subsets, (query × system) cases. "Rescued" = gold document in the document top 5
(max pooling). "nosib control" = the gold document scored by its gold page only.

| condition | selection | n | rescued (max) | rescued (nosib) | rescued (top2) | doc max from a sibling, among rescued | best sibling in page top-5, among rescued | best-sibling page rank, rescued: mean / median | best-sibling rank, not rescued |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| defocus_blur:2 | gold page out of page top-5 | 55 | 81.8% | 67.3% | 80.0% | 93.3% | 88.9% | 19.6 / 1 | 111.1 |
| defocus_blur:3 | gold page out of page top-5 | 102 | 79.4% | 52.0% | 86.3% | 96.3% | 90.1% | 3.9 / 1 | 44.6 |
| **defocus_blur:4** | **gold page out of page top-5** | **1059** | **64.6%** | **25.1%** | 67.0% | **96.3%** | 88.7% | **4.4 / 1** | 84.7 |
| defocus_blur:4 | dropped from top-5 vs clean | 1011 | 64.2% | 24.2% | 66.6% | 96.1% | 88.8% | 4.6 / 1 | 84.6 |
| motion_blur:4 | gold page out of page top-5 | 374 | 78.6% | 30.2% | 81.8% | 97.3% | 90.8% | 2.6 / 1 | 85.8 |
| ink_bleed:4 | gold page out of page top-5 | 179 | 83.2% | 55.9% | 88.8% | 98.0% | 91.9% | 2.6 / 1 | 74.3 |
| bad_photocopy:4 | gold page out of page top-5 | 45 | 93.3% | 77.8% | 93.3% | 100.0% | 92.9% | 2.0 / 1 | 67.3 |

Per subset at defocus s4 (gold page out of page top-5): rescued 70.4% / 67.5% / 51.4% / 66.7% (ai / energy / gov /
health), nosib 25.5% / 31.5% / 20.9% / 21.9%, sibling carries 94.3% / 99.5% / 95.6% / 95.6%, mean best-sibling rank
4.5 / 2.5 / 4.0 / 6.5. Per system (defocus s4, pooled over the subsets the system covers): rescued 44% (ColModernVBERT,
n=257) to 80% (GME, n=79) for the visual-10, 87.5% for Nemotron (n=32), 13–37% for the OCR pipelines; sibling carry is
89–100% for every system; the share of *all* queries whose document max comes from a sibling rises from 0.02–0.12 when
clean to 0.16–0.62 at defocus s4 (0.74 for Tesseract→BM25).

Reading: (1) buffering occurs, and it is mostly (≈ 61% of the gap at defocus s4) carried by sibling pages that
*outrank* the blurred gold page — in 96% of rescues the sibling is the document's best page, and it typically sits at
page rank 1; (2) the remaining ≈ 39% is pool collapse — competitors above the gold page come from few large PDFs, so the
document rank is better than the page rank even without any sibling help (25% of drop-outs are rescued under the nosib
control); (3) the sibling that carries the document is *not* a second copy of the evidence: no query has two gold pages,
and the sibling wins because blur removes the glyph-level signal that distinguishes the gold page from its topical
neighbours while the shared layout/topic signal of the same PDF survives. Where the gold page's document is not rescued,
the best sibling sits at rank ≈ 85, i.e. the whole document has become invisible, not just the page. Buffering is
therefore a property of the *evaluation unit*, not evidence redundancy: the page-level protocol measures whether the
evidence is still findable; the document-level protocol measures whether the topic is.

## 7. Caveats

- **Pool sizes.** Document-level retrieval ranks 79–93 documents instead of 965–977 pages (shiftproject: 5 instead of
  1,000). The clean document ceiling is 0.991 (nDCG@5) and R is a ratio of near-saturated means; the nosib control and the
  mechanism counts are what separate redundancy from the smaller pool, and they attribute ≈ 40% of the defocus-s4 gap to
  the pool alone.
- **Heavy-tailed documents.** One PDF holds 54–126 of the ~970 pages in each synthetic subset; pool collapse is driven
  by these large PDFs (their many pages fill the page top ranks but count once at document level). Results are specific
  to this corpus composition.
- **Only one structurally multi-page family is available.** tatdqa and tabfquad are single-page in the exported corpus
  (contrary to the plan row), shiftproject is a five-document pool; the CIs rest on 4 × 100 queries. Every synthetic query
  has its gold page in a multi-page document, so the "documents that are only one page" caveat is empty here — but it
  also means the gap cannot be contrasted against singleton-gold queries within the same subset.
- **Queries are page-generated** (SyntheticDocQA: questions generated from one page) and typically name the topic of the
  PDF; topical siblings are therefore natural distractors and natural rescuers. Real user queries with document-level
  intent could behave differently.
- **bad_photocopy** produces no page-level loss on the synthetic subsets (R_page ≈ 1.00 at every severity), so its
  "damaging" status from the other subsets cannot be examined here; the document protocol has nothing to buffer.
- **Variants.** top2 (sum of the two best pages) tracks max within ±0.003; it structurally penalizes one-page documents,
  irrelevant here because no gold document is a singleton. nosib is a *control*, not a protocol.
- **Ties.** fp16 scores tie occasionally; ranks follow trec_eval (ties by id descending), at document level by the
  document key. Single-page tabfquad shows one such tie flipping a rank.
- **Coverage.** Nemotron and Tomoro have s2/s4 only; OCR rows cover 2–3 of the synthetic subsets; colSmol only
  shiftproject. Fleet numbers use the visual-10 exclusively; per-system macros state their subset count.
- **Not covered.** The plan's "mixed-ρ within documents" (only a fraction of a document's pages corrupted) needs new
  matrices, or — for the embedding-scored visual-10, whose page scores are independent of other pages — an exact
  composition of clean and corrupted columns per page (the H3 machinery of `build_registered.py`); BM25 is not
  composable this way (corpus-level IDF). This is a natural zero-GPU follow-up for the visual fleet.

## 8. Files

- `doclevel_results.json` — meta (rules, seed), `doc_structure`, `verification` (per subset, incl. reindexed cells and
  the docrobust.eval cross-check), `single_page_identity_check`, `per_cell` (every system × subset × condition: page and
  document means for max/top2/nosib, R, gaps, recall@1 and RR variants), `fleet_vis10`, `bootstrap` (fleet and per-model
  CIs), `macro_synthetic_fleet`, `per_system_macro_synthetic`, `mechanism` (every system × condition), `mechanism_fleet_vis10`,
  `clean_ceiling`.
- `tables.md` — all tables (T1–T9) as generated.
- `doc_structure.json`, `cells_<subset>.npz/.json` (per-query arrays: page/doc nDCG@5, recall@1, RR for the three
  variants, gold page rank, gold document ranks, best-sibling rank, sibling-carries flag, scores), `run_tatdqa.log`.
- Scripts: `common.py`, `doc_structure.py`, `compute_cells.py`, `aggregate.py`, `extract_numbers.py`, `peek_dev.py`.
