# Degradis Data Licensing, Provenance, and Takedown Policy

Degradis was developed under the working name **docrobust**; the Python package and the code
identifiers keep that name. This document is the authority for the tier structure; the
subset registry (`src/docrobust/data/registry.py`) mirrors it exactly and is tested against
it. Contact for every question below: **utkarsh.lal.official1@gmail.com**.

## 1. Principles

1. **Tag vs. rights.** The Hugging Face license tags on the upstream `vidore/*` repositories
   cover ILLUIN Technology's *compilations* (queries, qrels, packaging), not necessarily the
   underlying page images. Degradis therefore does not claim that anything is "safely
   redistributable" by virtue of a tag. It redistributes corrupted derivatives **only under
   the same terms and precedent as the upstream ViDoRe releases**, inherits each upstream
   license tag verbatim rather than relicensing, and documents the full provenance chain
   (original publisher → ViDoRe repository @ pinned revision → Degradis corruption-code
   version) in every dataset card.
2. **Three tiers, decided per source.** A one-time provenance audit per subset (dated card
   snapshots in `audit/2026-07-01/`; re-runnable drift check `scripts/license_audit.py`)
   is the standing gate. Any subset whose provenance does not support redistribution on the
   ViDoRe-precedent basis is *loader-only*: the transform ships, the pixels do not. Any
   source whose terms forbid redistribution in any form is *eval-only*: IDs and scores only.
3. **Determinism makes the loader tier as reproducible as the shipped tier.** Every
   corrupted image is a pure function of its coordinates: per-image seed = first 8 bytes of
   SHA-256(`dataset|image_id|corruption|severity`), pinned upstream revisions, pinned
   corruption-code and taxonomy versions, and a checksum over the *decoded* pixel array.
   Published scores reference the tuple (upstream revision, corruption-code version,
   taxonomy version).
4. **Figures.** Qualitative figures in the paper, README and datasheet use only shiftproject
   pages (with The Shift Project attribution and an explicit synthetic-degradation
   disclaimer, per their reuse terms). No tabfquad crop (loader-only since 2026-09-25),
   UCSF / tobacco, arXiv-figure or web-crawled page material appears as a figure anywhere
   in released artifacts.
5. **Loader-tier corrupted images are never redistributed** — not in the dataset
   repository, the archival deposit, figures, examples, tests or QA sheets.

## 2. Tier table

Counts are export-verified at the pinned revisions (deduplicated unique pages; queries with
non-null text). Pinned revisions are the 40-hex upstream commits in the registry (first 7
shown).

| Subset key | Upstream repo @ revision | Inherited tag | Tier | Pages | Queries | Basis for the tier decision |
|---|---|---|---|---|---|---|
| `shiftproject` | `vidore/shiftproject_test` @ 6e6223b | mit | **redistributable** | 1,000 | 100 | The Shift Project reports via ViDoRe; Shift Project reuse terms require attribution and no distortion of their content, so every derivative card and figure labels the pages as synthetic degradations for robustness research, never as originals; report covers may embed third-party stock imagery |
| `tatdqa` | `vidore/tatdqa_test` @ b46fea4 | cc-by-4.0 | **redistributable** | 277 | 1,663 | CC-BY-4.0; redistributed with the modification notice required by §3(a)(1)(B) (registry flag `modification_notice_required`) |
| `tabfquad` | `vidore/tabfquad_test_subsampled` @ 16c8e63 | mit | loader-only | 70 | 280 | the MIT tag covers the TabFQuAD/ViDoRe compilation; the French table images are crops from unnamed source documents, so per-image rights could not be established — moved from redistributable to loader-only 2026-09-25 (the ground that put infovqa and syntheticDocQA in this tier); its 2026-07-02 checksum manifest ships as a loader-tier manifest, its corrupted images are not redistributed |
| `syntheticdocqa_artificial_intelligence` | `vidore/syntheticDocQA_artificial_intelligence_test` @ 5694fec | mit | loader-only | 968 | 100 | MIT tag covers ILLUIN's synthetic *queries*; pages are web-crawled topical PDFs with unknown per-image rights (demoted 2026-07-02) |
| `syntheticdocqa_energy` | `vidore/syntheticDocQA_energy_test` @ a2f2f35 | mit | loader-only | 977 | 100 | same |
| `syntheticdocqa_government_reports` | `vidore/syntheticDocQA_government_reports_test` @ 91cf665 | mit | loader-only | 972 | 100 | same |
| `syntheticdocqa_healthcare_industry` | `vidore/syntheticDocQA_healthcare_industry_test` @ d973f3d | mit | loader-only | 965 | 100 | same |
| `docvqa` | `vidore/docvqa_test_subsampled` @ 49bf8f1 | mit | loader-only | 500 | 500 | tag covers the compilation; page images are under UCSF Industry Documents Library terms |
| `infovqa` | `vidore/infovqa_test_subsampled` @ f793e83 | mit | loader-only | 500 | 500 | web-scraped infographics ("collected from the Internet"), unknown per-image rights; no opt-out flags on the live card at audit |
| `arxivqa` | `vidore/arxivqa_test_subsampled` @ b8a1068 | cc-by-sa-4.0 | loader-only | 500 | 500 | the CC-BY-SA tag conflicts with the actual rights of the arXiv figures the subset is built from (no upstream license filtering); loader-only on tag-vs-rights grounds, **not** a copyleft shard — share-alike never touches the sibling subsets |
| `vidore_v3_finance_en` | `vidore/vidore_v3_finance_en` @ 7f432c1 | cc-by-4.0 | loader-only (v1.1) | 2,942 | 309 | FY2024 10-Ks; pages are publicly available SEC filings, whose licensing the upstream card says is inherited from their publishers (`audit/2026-09-25/vidore__vidore_v3_finance_en.card.md`); the tag covers ILLUIN's queries, graded qrels and labels; nothing redistributed |
| `realmmrag_finslides` | `ibm-research/REAL-MM-RAG_FinSlides` @ a4fafbf | cdla-permissive-2.0 | loader-only (v1.1) | 2,280 | 1,052 | 65 IBM earnings decks; no redistribution restriction on the card; no page image is redistributed; the text of the 228 queries in the real slide families ships with their answers under the card's CDLA-Permissive-2.0 (Section 3.1) |
| `template_collapse_v1_1` | — generated: `docs/v1_1/ws_c/gen_families.py` `ws_c_gen-1.0.0`, seed 20260926, pixels pinned (031db6d) | cc-by-4.0 (Degradis data artefact, 3.1; PS-C leaves CC-BY-4.0 vs MIT to the project) | **redistributable** (v1.1) | 1,600 | 4,800 × 2 phrasings | synthetic pages authored by Degradis: fictitious entities and figures, footer disclaimer, no third-party content; rendered in the DejaVu fonts shipped with matplotlib (Bitstream Vera / DejaVu licence permits rendering; no font file is redistributed) |
| `rvl_cdip` | — (no HF pin) | non-redistributable | eval-only | 400,000 (plan) | — | RVL-CDIP / IIT-CDIP under UCSF Industry Documents Library terms; IDs + scores only |
| `tobacco3482` | — (no HF pin) | non-redistributable | eval-only | 3,482 (plan) | — | UCSF Industry Documents Library terms; IDs + scores only |

Totals for the v1.0 corruption grid: 10 HF-backed subsets, 6,729 unique pages, 3,943 queries;
2 redistributable / 8 loader-only / 2 eval-only (3 / 7 / 2 until tabfquad moved to
loader-only on 2026-09-25). The redistributable tier is 1,277 pages × 48 conditions =
61,296 JPEG-q85 images (24,335,431,774 bytes = 22.7 GiB). The v1.0 build (2026-07-02)
covered the three subsets then redistributable — 1,347 pages × 48 conditions = 64,656
images (23.1 GB), zero generation failures, bit-identical regeneration verified on a
deterministic 30-sample check; tabfquad's 3,360 of them are not redistributed since
2026-09-25. tatdqa alone is ≈42 % of all queries, which is why every reported mean is
macro-averaged with equal subset weight.

v1.1 hard split (`grid="v1.1"`, never pooled with the v1.0 macro): 2 subsets, 5,222 pages, 1,361 queries.
v1.1 generated split (`grid="v1.1"`, WS-C / PS-C): `template_collapse_v1_1`, 1,600 pages, 4,800 queries in two
phrasings (9,600 query rows); registered with a generated-source pin (generator version, seed schedule, font
SHA-256s, pixel-manifest SHA-256) instead of an upstream revision.

**Dataset-card obligations per redistributed subset** (generated from the registry by the
release tooling so card and code cannot drift): the provenance chain; the inherited tag;
intended use ("research benchmark for evaluation"); the statement that images are modified
derivatives — with the CC-BY-4.0 §3(a)(1)(B) modification notice for tatdqa and the Shift
Project attribution plus synthetic-degradation disclaimer for shiftproject; and disclosure of
LLM-generated queries where applicable (shiftproject's queries were generated upstream with
an LLM per the ColPali paper; the loader-tier syntheticDocQA subsets likewise carry
LLM-generated queries).

## 3. Per-component licenses

### 3.1 Degradis-authored artifacts

| Component | License |
|---|---|
| Source code (`src/`, `scripts/`, `tests/`, `docs/paper/*.py`) | MIT (`LICENSE`) |
| Vendored corruption functions in `src/docrobust/corruptions/vendored_ic.py` | Apache-2.0 — adapted from `imagecorruptions` (Rusak & Bringmann), itself derived from the ImageNet-C functions (Hendrycks & Dietterich); attribution in `NOTICE` and in the file header. The weather corruptions that required bundled image assets were removed, so no third-party image asset ships |
| Image-tiling functions in `docs/v1_1/labels/label_evidence.py` (`_closest_ratio`, `dynamic_preprocess`) | MIT, Copyright (c) 2023 OpenGVLab: adapted from the example code on the InternVL2.5-8B model card; notice in `NOTICE`, license text in `LICENSES/MIT-OpenGVLab.txt`. The rest of the file is Degradis code under the repository license. The file carries no header for this, because its SHA-256 is recorded with the labels it produced |
| Data artifacts: calibration table, band table, calibration raw rows, manifests, fp16 score matrices, frozen result store, canonical numbers | CC-BY-4.0 (attribution: cite the Degradis paper or dataset), unless a row inherits a stricter upstream term — none of these artifacts contains page pixels; the shard manifests and matrix sidecars carry image IDs, seeds, checksums and scores only |
| Evidence (answer-location) labels of infovqa and D2 (`realmmrag_finslides`) (`docs/v1_1/labels/frozen/`: query ids and label names only) | CC-BY-4.0, like the data artifacts above. The labels are outputs of the vision-language model InternVL2.5-8B (Section 3.3), run by `docs/v1_1/labels/label_evidence.py`; the model itself is not redistributed |
| Look-alike pages (`template_collapse_v1_1`: 1,600 generated pages and their 4,800 queries, each in two phrasings) | CC-BY-4.0 (registry tag `cc-by-4.0`). Generated by `docs/v1_1/ws_c/gen_families.py` (`ws_c_gen-1.0.0`, master seed 20260926): fictitious entities and figures, a footer disclaimer, no third-party content; rendered in the DejaVu fonts shipped with matplotlib, no font file redistributed |
| Real slide families (`docs/v1_1/ws_c/real_template/real_template_families.json`, `finslides_template_pairs.jsonl`): which FinSlides pages are near-identical siblings, and the 228 queries on them | The families, page pairs and statistics: CC-BY-4.0, like the data artifacts above. The query texts and answers are copied from `ibm-research/REAL-MM-RAG_FinSlides` @ a4fafbf and stay under its CDLA-Permissive-2.0 (agreement text in `LICENSES/CDLA-Permissive-2.0.txt`, notice in `NOTICE`). No page image ships |
| Taxonomy config, datasheet, documentation | MIT (repository license) |
| Leaderboard code: the page, the submission check and its tools (`leaderboard/`, `.github/`) | MIT (repository license) |
| Leaderboard entries (`leaderboard/submissions/`) and the page's generated data | CC-BY-4.0, like the data artifacts above. A pull request that adds an entry releases its result rows under this license |
| Redistributed corrupted page images | inherited upstream tag per subset (Section 2): MIT or CC-BY-4.0; never relicensed |

### 3.2 Runtime dependencies that touch pixels or numbers (exact pins in `pyproject.toml` and the lockfiles)

| Package | License | Role |
|---|---|---|
| numpy, scipy, scikit-image, numba | BSD | array math, statistics, vendored ImageNet-C internals, Augraphy noise kernels |
| opencv-python | Apache-2.0 | geometric warps, filters, JPEG decode |
| Pillow | HPND / MIT-CMU | JPEG encode, image coercion |
| Augraphy | MIT | scan-physical family (ink bleed, shadow / lighting, bad photocopy) |
| datasets (Hugging Face) | Apache-2.0 | pinned-revision upstream access |
| pytrec_eval-terrier | MIT | reference IR evaluator (parity-tested against the numpy metrics) |
| jiwer | Apache-2.0 | CER for the calibration covariates |
| pyyaml | MIT | taxonomy config |
| torch, transformers, peft, accelerate, tokenizers, safetensors, colpali-engine, sentence-transformers | BSD-3 / Apache-2.0 / MIT | retrieval harness (retrieval extra and lockfiles) |
| bm25s | MIT | sparse lexical scoring for the OCR → BM25 rows and the retr-mCE anchor |

### 3.3 OCR engines, the held-out calibrator and the labelling model

| Engine | Role in Degradis | License | Handling |
|---|---|---|---|
| **Surya** (`surya-ocr` 0.17.1) | primary strong-engine OCR for the Surya → BM25 and Surya → BGE-M3 rows | code **GPL-3.0** at the pinned 0.17.1 (later 0.20.x releases moved to Apache-2.0); model weights under a modified **AI Pubs OpenRAIL-M** license, which permits research use, benchmarking and score publication | Surya is **never vendored, imported by, or linked into** the `docrobust` package. It runs in its own isolated environment (it pins Pillow < 11, incompatible with the pinned stack) purely to fill a text-extraction cache; the harness then scores from the cache. No Surya code or weights ship in any Degradis artifact; the GPL therefore governs only the separately installed engine, not this MIT repository |
| **Tesseract** (via `pytesseract`) | deliberately weak OCR engine for the Tesseract → BM25 row and the retr-mCE normalizing anchor | Apache-2.0 | system binary; only the English language pack was installed, including on the two French subsets (disclosed in the paper) |
| **docTR** (`python-doctr` 1.0.1) | held-out calibrator: the ΔCER covariate behind every severity ladder and the legibility analysis; never a baseline row | Apache-2.0 | not a package dependency (lazy import; the calibration backend raises `OCRUnavailable` if absent); exact torch / doctr versions belong in any reproduction note for `docs/calibration/calibration_raw.jsonl` |
| **BGE-M3** (`BAAI/bge-m3` @ 5617a9f) | dense text retriever over Surya transcripts | MIT (ungated) | loaded via sentence-transformers |
| **InternVL2.5-8B** (`OpenGVLab/InternVL2_5-8B` @ e9e4c0d) | labelling model: assigned the answer-location (evidence) labels of infovqa and D2 (Section 3.1); never a baseline row | MIT on the model card, which adds that the model uses the pre-trained internlm2_5-7b-chat as a component, licensed under Apache-2.0 | not a package dependency; not gated on the Hub; no weights of it ship in any Degradis artifact |

## 4. Evaluated model licenses (evaluation vs. release)

Every row in the roster is **inference-only**: Degradis publishes scores, never weights,
embeddings or fine-tuned derivatives. Score publication was verified permissible for every
checkpoint at the dated audit (2026-07-02; Nemotron and Tomoro 2026-07-08):

| Row | Checkpoint | License class | Notes |
|---|---|---|---|
| ColPali v1.3 | `vidore/colpali-v1.3` | Gemma terms (base) / adapters MIT | Gemma terms bind contractually through the inherited license; the checkpoint was not HF-gated at audit; evaluation-only |
| ColQwen2 | `vidore/colqwen2-v1.0` | Apache-2.0 base (Qwen2-VL-2B) / adapters MIT | permissive |
| ColQwen2.5 | `vidore/colqwen2.5-v0.2` | Qwen Research License (base Qwen2.5-VL-3B) / adapters MIT | any fine-tuned artifact from this base would be research-use-only or withheld |
| ColModernVBERT | `ModernVBERT/colmodernvbert` | MIT | permissive |
| jina-embeddings-v4 (both readouts) | `jinaai/jina-embeddings-v4` | Qwen-Research-derived | evaluation and score publication permitted; no fine-tuning |
| Ops-Colqwen3-4B | `OpenSearch-AI/Ops-Colqwen3-4B` | Apache-2.0 | permissive |
| Qwen3-VL-Embedding-2B | `Qwen/Qwen3-VL-Embedding-2B` | Apache-2.0 | permissive |
| DSE | `MrLight/dse-qwen2-2b-mrl-v1` | Apache-2.0 (base and checkpoint card) | permissive |
| GME | `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` | custom "Built with GME" terms (card metadata tag apache-2.0) | evaluation and score publication |
| Nemotron-ColEmbed-v2 | `nvidia/llama-nemotron-colembed-vl-3b-v2` | NVIDIA Non-Commercial (ungated) | no anti-benchmarking clause: evaluation and score publication permitted; no fine-tuning or derivatives |
| Nemotron's backbone (not a result row) | `meta-llama/Llama-3.2-3B` (language model) with the `google/siglip2-giant-opt-patch16-384` vision encoder, inside the Nemotron checkpoint (`src/docrobust/retrieval/nemo_colembed.py`) | the base models' own licences (Meta's Llama 3.2 terms for the language model) | reached only through NVIDIA's checkpoint; Degradis ships no weights and changes neither licence |
| Tomoro-ColQwen3-8B | `TomoroAI/tomoro-colqwen3-embed-8b` | Apache-2.0 | reduced-grid reference row |
| ColSmol-256M (pilot, outside all aggregates) | `vidore/colSmol-256M` | MIT | five retained pilot cells |

**Licences of outputs.** CC-BY-4.0 covers Degradis's own measurements: the score matrices,
the result stores and the numbers file (`docs/paper/canonical_numbers.json`). Each model's
own licence still governs that model. Degradis does not relicense any model or any upstream
data.

**Derivative policy.** No fine-tuning or derivative release from NVIDIA-NC-, Gemma- or
Qwen-Research-termed models. Should the v1.1 roadmap's corruption-augmented recovery
experiment release adapters, they are restricted to permissively licensed bases —
ColModernVBERT (MIT) and ColQwen2 (Apache-2.0 base Qwen2-VL-2B-Instruct); anything derived
from a Qwen-Research-licensed base is research-use-only with explicit disclosure, or
withheld. Embedding caches stay private and ephemeral.

## 5. Provenance and ethics statement

The pages and queries of the ViDoRe V1 and financial subsets are inherited from public
benchmarks at pinned revisions. The 1,600 look-alike pages and their queries are generated by
Degradis (`docs/v1_1/ws_c/gen_families.py`). The answer-location labels of infovqa and D2
were assigned by the vision-language model InternVL2.5-8B (Section 3.3); tatdqa and D1
(`vidore_v3_finance_en`) use upstream labels. The only new human annotation is the author's own hand check, a
self-review: 400 of those model-assigned labels (200 per subset) and 200 queries (100
look-alike queries and 100 queries of the real slide families built from D2). No other human
data was collected. Otherwise, Degradis adds synthetic pixel corruptions, seeds, checksums
and scores. Two disclosures follow from the sources: (i) the docvqa pages (and the
eval-only RVL-CDIP / Tobacco3482 flank) come from the UCSF Industry Documents Library and,
as historical business documents, may carry names of their original authors and
recipients — those images are never redistributed by Degradis, and the opt-out route in
Section 6 serves data-subject requests on the same terms as rights-holder requests; (ii) the
shiftproject and syntheticDocQA queries were generated upstream with an LLM (disclosed on the
dataset cards). Compute for the matrix run was rented GPU time; no proprietary data or
private corpora were used.

## 6. Takedown / opt-out policy

Contact: **utkarsh.lal.official1@gmail.com**. A request can cover any released item: page
images, text rows (for example OCR text), queries, answers or identifiers. If an upstream
rights holder or a data subject requests removal of such an item:

1. **Promptly on receipt (target: days)** — the item is taken down on every host that
   serves it, ahead of any re-release:
   - **Hugging Face dataset repository:** the affected files are deleted (or rewritten
     without the item) and the repository history is squashed again, so older revisions
     stop serving them.
   - **Code repository:** the item is removed in a new commit, the history is rewritten so
     older commits no longer hold it, and the code host is asked to purge its cached copies.
   - **Archive (Zenodo):** the files of a published Zenodo record cannot be changed. So
     where an archive holds a copy, the takedown there is a new version without the item,
     plus a request to Zenodo to restrict the old version.

   Copies that others downloaded, cloned or forked before the takedown are outside the
   maintainer's control.
2. **Within ~30 days** — (a) a versioned re-release records the removal (version bump,
   changelog entry); (b) affected aggregate scores are re-reported from the cached score
   matrices; (c) superseded numbers are marked rather than silently
   mutated.
3. Upstream opt-outs (a `vidore/*` or original-source removal) are honored on the same
   terms; because consumption is by pinned commit SHA, an upstream change is detected rather
   than silently inherited.

## 7. Maintenance of this policy

This policy is versioned with the repository. Tier changes require a dated audit entry under
`audit/` and a registry change (the registry test fails otherwise); a demotion never mutates
already-published numbers — the affected cells stay in the frozen store, labelled with the
version tuple they were computed under, and are re-reported if their images are withdrawn.
