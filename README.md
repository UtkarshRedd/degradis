# Degradis

[![Leaderboard site](https://github.com/utkarsh-lal/degradis/actions/workflows/leaderboard-pages.yml/badge.svg)](https://github.com/utkarsh-lal/degradis/actions/workflows/leaderboard-pages.yml)
[![Leaderboard](https://img.shields.io/website?url=https%3A%2F%2Futkarsh-lal.github.io%2Fdegradis%2F&label=leaderboard&up_message=online&down_message=offline)](https://utkarsh-lal.github.io/degradis/)
[![Dataset](https://img.shields.io/badge/dataset-Hugging%20Face-1b4f8a)](https://huggingface.co/datasets/utkarsh-lal/degradis)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24406003.svg)](https://doi.org/10.5281/zenodo.24406003)
[![License](https://img.shields.io/badge/license-MIT%20code%20%C2%B7%20CC%20BY%204.0%20data-1b4f8a)](LICENSING.md)

**A severity-controlled, OCR-calibrated corruption-robustness benchmark for visual
document retrieval.**

Degradis corrupts the *indexed page images* of ten ViDoRe V1 subsets with 12 corruption
types (five families) at four calibrated severities, and evaluates visual document
retrievers (ColPali / ColQwen family, DSE, GME, jina-embeddings-v4, Qwen3-VL retrievers,
Nemotron-ColEmbed, Tomoro-ColQwen3) head-to-head with OCR pipelines on identical
corruptions. Every severity ladder is validated against a held-out OCR engine's
character-error rate, every corrupted image regenerates from a published
seed and checksum (bit-identically within a platform class; see the loader-tier note), and every published number is recomputable from persisted fp16 score
matrices.

> Degradis was developed under the working name **docrobust**. The Python package, the
> import path (`docrobust.*`), the CLI scripts and some internal identifiers keep that
> working name.
>
> **Release links.** Dataset repository: [`utkarsh-lal/degradis`](https://huggingface.co/datasets/utkarsh-lal/degradis) on Hugging Face. Code
> repository: <https://github.com/utkarsh-lal/degradis>. Archival deposit (score files, manifests, code snapshot):
> [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003) on Zenodo. The paper is on arXiv; its link is added here when arXiv announces it.
> **Leaderboard:** <https://utkarsh-lal.github.io/degradis/>. To add a model, see
> [CONTRIBUTING.md](CONTRIBUTING.md).

Public contact: **utkarsh.lal.official1@gmail.com** (questions, additions, takedown and
opt-out requests — see [Takedown and opt-out](#takedown-and-opt-out)).

---

## What is in the release

| Component | Size / count | Where |
|---|---|---|
| Corruption taxonomy v1.0 (locked 2026-07-02) | 12 core types × 5 families × 4 severities = 48 corrupted conditions + clean; one locked compound type (`dim_scan`) excluded from all core aggregates | `configs/taxonomy.yaml` |
| Corpus (pinned upstream revisions) | 10 ViDoRe V1 subsets, 6,729 unique pages, 3,943 queries | `src/docrobust/data/registry.py` |
| Redistributable corrupted images | 2 subsets (shiftproject, tatdqa): 1,277 pages × 48 conditions = 61,296 JPEG-q85 images, 22.7 GiB, with per-subset `manifest.jsonl` | [`utkarsh-lal/degradis`](https://huggingface.co/datasets/utkarsh-lal/degradis) |
| Deterministic loader + `verify` CLI | regenerates any cell of any subset from its clean page; exits nonzero on mismatch | `src/docrobust/data/loader.py`, `scripts/verify.py` |
| Calibration table + band table | 175 real pages × 13 types × 4 severities = 9,100 held-out docTR ΔCER / SSIM / MS-SSIM measurements; 52 condition aggregates; cross-type band table | `docs/calibration/` |
| Frozen result store | 5,952 (model, subset, condition) rows with full metrics; merge report | `results/merged_v2/` |
| fp16 score matrices | full query × document score matrix per cell, 1.9 GB for ViDoRe V1 and 15 GB for the financial and look-alike pages, JSON sidecars with provenance stamps | DOI-archived mirror [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003) |
| Canonical numbers | every number in the paper, derived from the frozen store with SHA-256 provenance | `docs/paper/canonical_numbers.json` |
| Retrieval harness | 15 result rows (12 visual rows from 11 checkpoints + 3 OCR rows), pinned revisions, persist-first scoring | `src/docrobust/retrieval/` |
| Datasheet, licensing, citation | Gebru et al. datasheet; tiered licensing with takedown; CFF citation | `docs/DATASHEET.md`, `LICENSING.md`, `CITATION.cff` |

Headline measurements (details and scope qualifiers in the paper): retrieval loss tracks
OCR-measured legibility, and at equal legibility, smaller pixel change does not protect retrieval
(pooled *r* = −0.574 over 4,800 full-grid cells);
defocus blur costs a 44.6 % mean relative nDCG@5 drop at severity 4 while nine of twelve
types cost under 5 %; the OCR-versus-visual verdict is a property of the OCR engine, not the
paradigm; corrupting the gold page costs the ten-system visual fleet 2.6 nDCG points more
than corrupting distractors.

**Query protocol.** Degradis keeps every query row of the upstream test splits, including duplicate query texts (docvqa 49, tatdqa 17, infovqa 6 surplus copies); qrels are per query row. The ViDoRe leaderboard evaluator merges identical query texts, so Degradis clean scores on docvqa run below leaderboard values for the same model.

---

## Quickstart

Five steps: install → verify a shard → load one condition → score one model on one subset
→ recompute one league from the frozen store. Steps 1–3 and 5
need no GPU; step 4 wants a 24 GB GPU (every row fits) — only its smallest row is a
realistic CPU smoke. A single end-to-end script covering all five ships as
`examples/quickstart.py`.

**Data prerequisites.** The repository carries the code, the frozen result store and the
calibration tables; three inputs are fetched or built once and live under `data_cache/` and
`results/merged_v2/` by default:

| Input | Needed by | How to get it |
|---|---|---|
| Corrupted shards + `manifest.jsonl` (redistributable tier) | steps 2–4; `quickstart.py` (manifest required, JPEGs optional) | `hf download utkarsh-lal/degradis --repo-type dataset --local-dir data_cache/shards_v1` (step 2) |
| Clean pages, `queries.jsonl`, `qrels.jsonl`, `corpus_manifest.csv` per subset | steps 2–5; `quickstart.py` | `python scripts/export_corpus.py --subsets <subset> --out-root data_cache/corpora` — exports from the pinned upstream revision (network, once per subset) |
| fp16 score matrices (1.9 GB, not in git) | step 5's bit-exact recompute; `quickstart.py` steps 2–4 | download the `matrices_merged_v2__part*.tar` files from the DOI-archived deposit [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003) and unpack each at the repository root (`tar -xf <file>`); the files land in `results/merged_v2/matrices/` |

`examples/quickstart.py` reads the same three locations; point it elsewhere with
`--store / --corpora-dir / --shards-dir` or the environment variables `DEGRADIS_STORE` (the
directory holding `results.jsonl` + `matrices/`), `DEGRADIS_CORPORA` and `DEGRADIS_SHARDS`.
Its preflight names every missing input and exits 2.

### 1. Install from the lockfile

```bash
git clone https://github.com/utkarsh-lal/degradis degradis && cd degradis
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --no-deps -r requirements-default.lock   # exact pins, no resolver (see below)
python -m pip install --no-deps -e .
python -m pytest -q -m "not slow"                                # 1,045 of 1,064 tests; CPU only, no downloads
```

`--no-deps` is not optional: each lockfile is a complete `pip freeze` closure, and
colpali-engine 0.3.17 declares `torch<2.12.0` against the validated torch 2.12.1, so a
resolver-driven `pip install -r requirements-default.lock` stops with `ResolutionImpossible`.
`pip check` afterwards reports exactly the three documented deviations
(`docs/ENVIRONMENTS.md` §2.3 and §3). The test dependencies (`pytest==9.1.1`, `pluggy`,
`iniconfig`, `pygments`) are pinned in a delimited block at the end of both lockfiles, so
nothing else needs installing before `pytest`.

`-m "not slow"` is the release gate: 1,045 tests, no GPU, no downloads, about 10 minutes on a
laptop CPU. The shard-building tests need 40 GB of free disk (a safety check of the shard
builder). Two tests skip: one when the Tesseract binary is absent, one that reads a private
outreach file. One
(`tests/test_hf_channel.py::TestPodBootstrapScript::test_code_archive_ships_lf_clean_shell_scripts`)
runs `git archive HEAD`, so run the suite from a git checkout rather than an unpacked source
tarball. The 19 `slow` tests load real checkpoints (DSE, GME, Qwen3-VL-Embedding, ColPali,
ColModernVBERT, jina-v4, Ops-Colqwen3, Tomoro, Nemotron, ColSmol, BGE-M3) or real OCR engines
(docTR, Tesseract, Surya) and run three 20-seed crash sweeps; the full `python -m pytest -q`
(1,064 tests) therefore needs Hub access — multi-GB downloads on a fresh machine — and took
about 21 minutes on a laptop CPU with the weights already cached.

Two environments are provided, because two checkpoints are broken under the pinned
transformers 5.x stack (details in the paper's *validity incidents*):

| Lockfile | Stack | Rows |
|---|---|---|
| `requirements-default.lock` | transformers 5.12.1, colpali-engine 0.3.17, torch 2.12.1 (CPU wheels; cu126/cu130 substitution rule in `docs/ENVIRONMENTS.md` §1) | every row except the two below |
| `requirements-legacy4x.lock` | transformers 4.57.3, the same torch pair, the colpali-engine key-mapping repair (no colpali-engine) | jina-embeddings-v4 (both readouts), Tomoro-ColQwen3-8B |

Only the corruption / calibration / evaluation stack is needed to regenerate images and
recompute numbers; it installs on its own with `pip install -e ".[dev]"` (exact pins live in
`pyproject.toml`; Python ≥ 3.12). The Surya OCR engine is deliberately outside both
lockfiles (it pins an incompatible Pillow); OCR rows are scored from a text cache that an
isolated Surya environment fills.

### 2. Fetch a released shard and verify it

```bash
# the redistributable tier (two subsets); the manifest is the artifact of record
# (`hf` is the huggingface_hub CLI; both lockfiles provide it)
hf download utkarsh-lal/degradis --repo-type dataset --local-dir data_cache/shards_v1

# export the matching clean pages at the pinned upstream revision (one-time, network)
python scripts/export_corpus.py --subsets tatdqa --out-root data_cache/corpora

# regenerate a deterministic sample of cells from the clean pages and compare
# decoded-pixel checksums + seeds against the manifest (exit 0 = bit-identical)
python scripts/verify.py --manifest data_cache/shards_v1/tatdqa/manifest.jsonl \
    --images-dir data_cache/corpora/tatdqa --sample 256
# PASS: 256 of 13296 manifest rows regenerated bit-identically (pixel checksums + seeds match).
```

Checksums are over the *decoded* pixel array, not the JPEG bytes, so verification survives
encoder and platform differences; `file_sha256` in the manifest separately guards the bytes
in transit. Omit `--sample` to verify every row.

The two financial subsets and the look-alike pages have no per-image manifest. Their check is one digest per
condition in the result rows: rebuild the images, which writes a local manifest, and compare it with the store.

```bash
python scripts/export_corpus.py --subsets vidore_v3_finance_en --out-root data_cache/corpora
python scripts/build_shards.py --pages-dir data_cache/corpora/vidore_v3_finance_en --subset vidore_v3_finance_en     --out-dir data_cache/shards_local --jpeg-quality 85 --corruptions brightness --severities 1
python scripts/verify_condition_digests.py --store results/v1_1/results.jsonl     --manifest data_cache/shards_local/vidore_v3_finance_en/manifest.jsonl
# PASS: 1 of 1 conditions match the store.
```

The digest also covers the JPEG bytes. On a machine of another class, a mismatch confined to bad photocopy, defocus
blur, motion blur and shadow lighting is a platform difference, and the tool says so.

### 3. Load one condition

**Redistributable tier** — read the released JPEGs, manifest-verified:

```python
from docrobust.retrieval.corpus import ShardSource, load_dataset_dir, load_shard_page_array

ds = load_dataset_dir("data_cache/corpora", "tatdqa")          # clean pages, queries, qrels
shard = ShardSource("data_cache/shards_v1", "tatdqa")
pages = shard.condition_pages("defocus_blur", 4, [p.image_id for p in ds.pages])
image = load_shard_page_array(pages[0])                        # RGB uint8 (H, W, 3); sha256-checked
```

**Loader tier** (the eight v1.0 subsets whose page images are never redistributed, tabfquad
among them since 2026-09-25, plus the two v1.1 subsets) — regenerate
the cell from the clean page with the same seed scheme; the output is bit-identical within a
platform class (same OpenCV/NumPy build and CPU vector paths). Across classes, `bad_photocopy`,
`defocus_blur`, `motion_blur` and `shadow_lighting` can differ by at most one gray level on some
pages (19 of the 336 condition digests regenerated on both RTX-4090- and RTX-5090-class hosts
differed in the v1.0 build; a Windows host forms a third class, which also moves
`shadow_lighting`). The downloadable images were built on that Windows host.
`docrobust-verify` names that case when it sees it:

```python
from docrobust.data.loader import corrupt_page
from docrobust.retrieval.corpus import load_dataset_dir, load_page_array

ds = load_dataset_dir("data_cache/corpora", "docvqa")          # exported at the pinned revision
page = ds.pages[0]
image, entry = corrupt_page("docvqa", page.image_id, load_page_array(page), "defocus_blur", 4)
# entry.seed = first 8 bytes of SHA-256("docvqa|<image_id>|defocus_blur|4");
# entry.checksum = decoded-pixel checksum (SHA-256 over a shape/dtype header + the array bytes)
```

Condition spelling everywhere: `clean` or `<corruption>:<severity>` with severity in 1–4;
type names are the keys in `configs/taxonomy.yaml`.

### 4. Score one model on one subset

```bash
python scripts/run_matrix.py --plan                              # rows, counts, no model load

# GPU (24 GB): a 2B-parameter row, three conditions of one subset
python scripts/run_matrix.py --models dse --subsets tatdqa \
    --shards-dir data_cache/shards_v1 \
    --conditions clean defocus_blur:2 defocus_blur:4

# CPU smoke: the 250M-parameter row on 8 pages / 32 queries -- 4 min 34 s on a laptop CPU
# (16-core Core Ultra 9, weights cached; clean nDCG@5 0.896, defocus_blur:4 0.516).
# tabfquad is loader-tier since 2026-09-25 (the download has its manifest, not its JPEGs),
# so build the one condition the smoke reads into a separate local shard root first
python scripts/build_shards.py --pages-dir data_cache/corpora/tabfquad --subset tabfquad \
    --out-dir data_cache/shards_local --corruptions defocus_blur --severities 4 --jpeg-quality 85
python scripts/run_matrix.py --models colmodernvbert --subsets tabfquad \
    --shards-dir data_cache/shards_local --conditions clean defocus_blur:4 \
    --max-pages 8 --device cpu
```

Per condition the harness persists the full fp16 query × document score matrix *first*
(`results/matrices/<model>/<subset>/<condition>.npz` + JSON sidecar), then computes
nDCG@5/10, Recall@1/5/10 and MRR *from the persisted values* and appends a row to
`results/results.jsonl` stamped with the version tuple (upstream revision, corruption-code
version, taxonomy version, model revision, stack versions) and an execution stamp.
`--max-pages N` truncates the corpus and drops the queries whose gold pages fell out (smoke
runs only — such numbers are not comparable to the store). The 2B-parameter rows are GPU
work: on the same laptop CPU, DSE was still embedding its first 30 tabfquad pages after
21 minutes at 10–12 GB RSS. `--models` takes the row keys printed by `--plan` (`colqwen2`,
`dse`, `gme`, `jina-v4-multi`, `ocr_bm25_tesseract`, …). A neural row
whose clean nDCG@5 falls below 0.15 fails the `clean_sanity` gate — integrity checks do not
certify validity, so the harness checks both.

### 5. Recompute one league from the frozen store

Relative robustness *R* = nDCG@5(corrupted) / nDCG@5(clean), macro-averaged with equal
subset weight, for the ten full-grid visual rows (scope V10):

```python
import collections, json
from docrobust.eval import macro_average, relative_robustness

rows = [json.loads(l) for l in open("results/merged_v2/results.jsonl", encoding="utf-8")]
nd = {(r["model_id"], r["subset"], r["condition"]): r["metrics"]["ndcg@5"] for r in rows}
V10 = ["Qwen/Qwen3-VL-Embedding-2B", "MrLight/dse-qwen2-2b-mrl-v1", "vidore/colqwen2-v1.0",
       "OpenSearch-AI/Ops-Colqwen3-4B", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
       "jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single",
       "vidore/colqwen2.5-v0.2", "vidore/colpali-v1.3", "ModernVBERT/colmodernvbert"]
for model in V10:
    per_subset = collections.defaultdict(list)
    for (m, subset, cond), v in nd.items():
        if m == model and cond != "clean":
            per_subset[subset].append(relative_robustness(v, nd[(m, subset, "clean")]))
    _, mean_R = macro_average({s: sum(v) / len(v) for s, v in per_subset.items()})
    print(f"{mean_R:.4f}  {model}")
```

This reproduces the paper's league column (0.987 Qwen3-VL-Embedding-2B … 0.947
ColModernVBERT) to the rounding in `docs/paper/canonical_numbers.json`. Any metric at any
cutoff is recomputable from a persisted matrix, bit-exactly against its store row:

```python
from docrobust.eval import ndcg_at_k
from docrobust.retrieval.corpus import load_dataset_dir
from docrobust.retrieval.matrices import Condition, load_run

run = load_run("results/merged_v2/matrices", "MrLight/dse-qwen2-2b-mrl-v1",
               "shiftproject", Condition.parse("defocus_blur:4"))
_, ndcg5 = ndcg_at_k(run, load_dataset_dir("data_cache/corpora", "shiftproject").qrels, 5)
```

The paper's other analyses — per-type ladders, retr-mCE against the Tesseract→BM25 anchor,
paired bootstrap / permutation statistics, the gold-vs-distractor (H3) recomposition and
mixed-ρ dose curves — all read these matrices and never touch a GPU
(`docrobust.eval.bootstrap`, `docrobust.eval.robustness`, `docs/paper/build_canonical.py`,
`docs/paper/build_registered.py`).

### Adding a retriever

Implement the `Retriever` protocol (`docrobust.retrieval.base`: `model_id`, `scoring` in
`{"maxsim", "dot"}`, `embed_queries`, `embed_pages` returning CPU float16 tensors with padding
already trimmed) and add a `MODEL_SPECS` entry (checkpoint id, pinned revision, embedding
type, grid, license note) to a wrapper module listed in `docrobust.retrieval.models`. The
driver, persistence, stamping and the merge tool's coverage check pick the row up unchanged.
`examples/quickstart_retriever.py` is a copy-me template (a toy CPU retriever that runs the
real runner end to end; pass it with `--wrapper-modules` for a one-off run). See the
*maintenance policy* below for how additions are versioned.

### Adding a corruption type

Subclass `Corruption` (`docrobust.corruptions.base`): a `CorruptionSpec` (name, one of the
five families or `compound`, description; leave `provisional=True`) and one method,
`apply(image, severity, rng)`, that returns an RGB uint8 array of the original shape for
severities 1–4 and draws randomness only from `rng` (the per-image seed is SHA-256 of
`dataset|image_id|corruption|severity`, which is what makes the pixels regenerable anywhere).
Register the instance with `base.register(...)` in a family module imported by
`docrobust.corruptions` and list the name under its family in `configs/taxonomy.yaml`; the
taxonomy gate (`tests/test_taxonomy.py`) holds the registry and the YAML equal, pins the
12-core / 13-total counts and the taxonomy version, and refuses provisional types, so those
pins move with the addition (`src/docrobust/corruptions/compression.py` is the shortest module
to copy). A type enters the core grid only with its own held-out-ΔCER ladder:
`python scripts/run_calibration.py --types <name>` (docTR on the 175-page calibration panel,
about 35 minutes; docTR is a dev-venv install, not a package dependency), then the trend
recipe in `docs/calibration/CALIBRATION_REPORT.md` (per-page `severity_trend` plus
`holm_correction` from `docrobust.eval.bootstrap`; the bar is a monotone mean ladder with a
Holm-adjusted trend p < 0.05) and the visual-QA strips (`scripts/make_strips.py`, rubric in
`docs/calibration/VISUAL_QA.md`). Passing flips `provisional=False`, adds a row to
`docs/calibration/type_severity_dcer.csv`, recomputes `docs/calibration/band_table.csv` (both
are exported by hand from the recipe; `n_types` and the extremes change) and bumps the
taxonomy to `1.1` in `configs/taxonomy.yaml` and `TAXONOMY_VERSION`
(`docrobust.retrieval.matrices`). Shards then come from
`scripts/build_shards.py --corruptions <name> --jpeg-quality 85` (pass the quality: the
shipped derivatives are q85) and verify with `docrobust-verify`; the matrix driver and the
merge tool enumerate the grid from the registry and need no change, and existing cells are
never recomputed. `examples/quickstart_corruption.py` is a copy-me template (a toy type that
checks the contract, determinism and a descriptive SSIM ladder on a synthetic page, CPU only).

### Adding a subset or another script

A subset is a `SubsetSpec` entry in `_SUBSET_LIST` (`docrobust.data.registry`): key, HF
repository, tier (`redistributable`, `loader_only` or `eval_only`, mirrored from
`LICENSING.md`, which is the authority), the upstream licence tag and the note recording the
tag-versus-rights analysis, exact query and unique-page counts, the pinned 40-hex revision
(also in `_PINNED_REVISIONS`) and whether a modification notice is required. Run
`python scripts/license_audit.py --out-dir audit/<date>` first (it checks the live tags
against the registry and never writes to it), record the rights basis in `LICENSING.md` and
`docs/DATASHEET.md`, and update `tests/test_data.py`, which pins the entry count, the tier
split and the v1.0 6,729 / 3,943 totals. Then `scripts/export_corpus.py --subsets <key>`
(test split at the pinned revision, deduplicated pages, `queries.jsonl`, `qrels.jsonl`),
`scripts/build_shards.py --subset <key> --jpeg-quality 85` (`scripts/pod_build_shards.sh`
for loader-tier pages, which are generated on private compute and never redistributed) and
`docrobust-verify`; add 25 of its pages to the calibration panel
(`data_cache/calibration_pages/manifest.csv`) and re-run `scripts/run_calibration.py` so
the band table covers it. Matrix and merge default to the v1.0 grid; `grid="v1.1"` subsets
need `--grid` or `--subsets`, and a new upstream schema needs an `export_corpus.py` adapter.
Another *script* is a larger step than another subset: the held-out calibrator (docTR) and
the installed Tesseract pack read Latin script, and the published ladders and bands are
validated on Latin-script pages only. A non-Latin subset therefore needs its own held-out
engine, any object with `name` and `read_text(image) -> str` (the `OCRBackend` protocol in
`docrobust.calibration.covariates`, accepted unchanged by `delta_cer` and the calibration
runner), kept out of the evaluated OCR baselines, and a fresh ladder and band table computed
on pages of that script; the v1.0 bands must not be reused for it.

---

## System roster

The frozen store (`results/merged_v2/results.jsonl`, 5,952 rows, SHA-256
`a39d03b2…adea9`) holds 16 model rows: the paper's **15 result rows** — 12 visual rows from
11 checkpoints plus 3 OCR reference rows — and one retained pilot row that sits outside every
aggregate. *Full* grid = clean + 12 types × 4 severities on all 10 subsets (490 cells);
*reduced* = clean + severities {2, 4} (250 cells). Revisions are the pinned 40-hex checkpoint
commits (first 7 shown).

| Row | Checkpoint @ revision | Backbone (size) | Vectors | Grid | Cells | License class |
|---|---|---|---|---|---|---|
| ColPali v1.3 | `vidore/colpali-v1.3` @ 1b5c892 | PaliGemma-3B | multi | full | 490 | Gemma terms / adapters MIT |
| ColQwen2 | `vidore/colqwen2-v1.0` @ 83a0134 | Qwen2-VL-2B | multi | full | 490 | Apache-2.0 / adapters MIT |
| ColQwen2.5 | `vidore/colqwen2.5-v0.2` @ 6f6fcdf | Qwen2.5-VL-3B | multi | full | 490 | Qwen Research (base) / adapters MIT |
| ColModernVBERT | `ModernVBERT/colmodernvbert` @ 810a3ed | ModernVBERT (250M) | multi | full | 490 | MIT |
| jina-v4 (multi readout) | `jinaai/jina-embeddings-v4` @ 853c867 | Qwen2.5-VL-3B | multi | full | 490 | Qwen-Research-derived |
| jina-v4 (single readout) | same checkpoint, same encode pass | Qwen2.5-VL-3B | single | full | 490 | Qwen-Research-derived |
| Ops-Colqwen3-4B | `OpenSearch-AI/Ops-Colqwen3-4B` @ e9046ac | Qwen3-VL (4B) | multi | full | 490 | Apache-2.0 |
| Qwen3-VL-Embedding-2B | `Qwen/Qwen3-VL-Embedding-2B` @ 9f2f7e7 | Qwen3-VL (2B) | single | full | 490 | Apache-2.0 |
| DSE | `MrLight/dse-qwen2-2b-mrl-v1` @ 3fde446 | Qwen2-VL-2B | single | full | 490 | Apache-2.0 |
| GME | `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` @ 9cfa641 | Qwen2-VL-2B | single | full | 490 | GME terms |
| Nemotron-ColEmbed-v2 | `nvidia/llama-nemotron-colembed-vl-3b-v2` @ 9907f8f | Llama-based (3B) | multi | reduced | 250 | NVIDIA Non-Commercial |
| Tomoro-ColQwen3-8B | `TomoroAI/tomoro-colqwen3-embed-8b` @ 4965843 | Qwen3-based (8B) | multi | reduced | 250 | Apache-2.0 |
| Tesseract → BM25 | `ocr/bm25-tesseract` | — (sparse, 0 params) | text | full ladder, 5 subsets (T5) | 243 | Tesseract Apache-2.0; bm25s MIT |
| Surya → BM25 | `ocr/bm25-surya` | — (sparse, 0 params) | text | reduced, 6 subsets + 2 tabfquad cells (S6) | 152 | Surya code GPL-3.0, weights OpenRAIL-M; bm25s MIT |
| Surya → BGE-M3 | `ocr/bge-m3-surya` (`BAAI/bge-m3` @ 5617a9f) | BGE-M3 (0.6B, text) | dense | reduced (S6) | 152 | BGE-M3 MIT; Surya as above |
| ColSmol-256M *(pilot)* | `vidore/colSmol-256M` | 256M (SmolVLM family) | multi | 5 pilot cells | 5 | MIT — retained in the store, excluded from every aggregate |

Backbone generation is a designed axis: a matched Qwen2-VL-2B triplet (ColQwen2 multi vs.
DSE and GME single), jina-v4's two readouts of one checkpoint (the strictest architecture
control), and a Qwen3-VL pair (size-confounded, directional only). The three OCR rows form a
small factorial: engine swap at fixed BM25 isolates transcription quality, retriever swap at
fixed Surya isolates the retrieval mechanism; Tesseract → BM25 doubles as the retr-mCE
denominator. All rows are inference-only; the per-row license notes are in each wrapper
module's `MODEL_SPECS` and summarized in `LICENSING.md`.

---

## Artifact map

| Artifact | Path | Notes |
|---|---|---|
| Frozen result store | `results/merged_v2/results.jsonl` | 5,952 rows; nDCG@5/10, Recall@1/5/10, MRR; `origin`, `versions`, `execution` stamps per row |
| Merge report | `results/merged_v2/merge_report.json` | row/matrix collapse and coverage accounting for the freeze: 3,824 rows in → 5,952 out, 2,174 rows synthesized from persisted matrices, 0 conflicts |
| Duplicate-cell accounting | `docs/paper/raw/merge_v2_dedup_report.json` | the 193 cells that had more than one persisted matrix copy (`dup_count`; per-cell copies, winner rule and nDCG@5 drift, max 0.0082) and the 297 surplus matrices pruned; mirrored as `dup_disclosure.duplicate_cells` in `canonical_numbers.json` |
| fp16 score matrices | `results/merged_v2/matrices/<model>/<subset>/<condition>.{npz,json}`; `results/v1_1/matrices/` for the financial and look-alike pages; `results/v1_1_jpeg_control/matrices/` for the clean-JPEG control | 1.9 GB, 15 GB and 0.4 GB; not tracked in git — download from the DOI-archived mirror [`10.5281/zenodo.24406003`](https://doi.org/10.5281/zenodo.24406003) (archives of at most 0.3 GB, named by store and, for the 15 GB store, by system; `archive_index.tsv` in the deposit lists which archive holds each file) |
| Canonical numbers | `docs/paper/canonical_numbers.json` | every paper number, with the store's SHA-256; builders `docs/paper/build_canonical.py`, `build_registered.py`; `mediation_numbers.json`; `template_collapse_pilot.json` |
| Calibration table | `docs/calibration/calibration_table.csv` | 52 (type, severity) aggregates over 175 pages: SSIM, MS-SSIM, held-out docTR ΔCER (mean, std, n) |
| Calibration raw rows | `docs/calibration/calibration_raw.jsonl` | 9,100 page-level rows (subset, image_id, type, severity, covariates, engine) — per-subset bands derive from these |
| Band table | `docs/calibration/type_severity_dcer.csv` (held-out ΔCER of every type at every severity — the table the paper calls the band table) and `docs/calibration/band_table.csv` (its per-severity spread); narrative in `docs/calibration/CALIBRATION_REPORT.md` §4 | spread of the 13 type-mean ΔCERs at each nominal severity (min / median / max / IQR; ~136–265× at fixed severity; 31/156 type pairs invert) — the instrument for any cross-type comparison |
| Taxonomy (locked v1.0) | `configs/taxonomy.yaml` | names, families, severity parameters; `tests/test_taxonomy.py` asserts code ↔ config identity |
| Subset registry | `src/docrobust/data/registry.py` | tiers, inherited license tags, pinned upstream revisions, export-verified counts |
| Shard manifests | `utkarsh-lal/degradis/<subset>/manifest.jsonl` (the two subsets shipped as images), `utkarsh-lal/degradis/manifests/<subset>/manifest.jsonl` (the eight code-only ViDoRe V1 subsets) | one row per cell: `seed`, decoded-pixel `checksum`, `file_sha256`, `bytes`, `path`. The financial subsets and the look-alike pages have no per-image manifest: their check is one digest per condition in the result rows (`scripts/verify_condition_digests.py`) |
| License audit snapshots | `audit/2026-07-01/` | dated upstream-card snapshots behind the tier decisions; re-run `scripts/license_audit.py` for drift |
| Provenance notes | `docs/RESULTS_PROVENANCE.md` | the chain from upstream page to published number and what verifies each link |
| Paper source | `docs/paper/latex/main_long.tex` | 11 figures under `docs/paper/latex/figures/` (`fig_*.pdf`, each with the CSV of what it plots, built by `docs/paper/make_figures_v11.py`) |
| Datasheet | `docs/DATASHEET.md` | motivation, composition, collection, preprocessing, uses, distribution, maintenance |

Every published score references the tuple *(upstream HF revision, corruption-code version,
taxonomy version)*; the frozen artifacts carry corruption-code version `0.1.0` and taxonomy
`1.0`.

---

## Data tiers and licensing (summary)

Reuse is graded to the actual per-source rights, subset by subset. Upstream Hugging Face
tags cover the ViDoRe *compilations* (queries, qrels, packaging), not necessarily the page
images, so Degradis inherits each tag verbatim, documents the provenance chain, and only
redistributes where the ViDoRe precedent supports it. Full text, per-component licenses and
the rationale for every demotion: [`LICENSING.md`](LICENSING.md).

| Tier | Subsets | What ships | License |
|---|---|---|---|
| **Redistributable** (2) | shiftproject (1,000 pages / 100 queries), tatdqa (277 / 1,663) | corrupted JPEG-q85 derivatives + manifests on [`utkarsh-lal/degradis`](https://huggingface.co/datasets/utkarsh-lal/degradis) | inherited: MIT (shiftproject), CC-BY-4.0 with the required modification notice (tatdqa); ShiftProject attribution + synthetic-degradation disclaimer |
| **Redistributable, generated** (1) | template_collapse_v1_1, the look-alike pages (1,600 pages in 200 families of eight / 4,800 queries, each in two phrasings) | the generated pages and their queries; generator `docs/v1_1/ws_c/gen_families.py` with its seeds and pixel-checksum pin; corrupted versions regenerate with the loader | CC-BY-4.0 (Degradis-authored: fictitious entities and figures, no third-party content) |
| **Loader-only** (8) | tabfquad (70 / 280; table crops from unnamed sources, per-image rights not established — moved here 2026-09-25, keeps its checksum manifest), syntheticdocqa_{artificial_intelligence, energy, government_reports, healthcare_industry}, docvqa, infovqa, arxivqa | the transform only: corruption code + deterministic loader; pixels regenerate from the pinned upstream pages | upstream tags cover compilations, not images (e.g. arxivqa's CC-BY-SA tag vs. arXiv-figure rights) — never redistributed |
| **Loader-only, financial pages** (2) | vidore_v3_finance_en (D1: 2,942 / 309), realmmrag_finslides (D2: 2,280 / 1,052) — the hard split | the transform only, as for the eight subsets above: pixels regenerate from the pinned upstream pages | inherited: CC-BY-4.0 on ILLUIN's queries and qrels (D1; its pages are publicly available SEC filings, whose licensing the upstream card leaves with their publishers); CDLA-Permissive-2.0 (D2) — no page image is redistributed; the text of 228 D2 queries and their answers ships with the real slide families under that license (`NOTICE`) |
| **Eval-only** (2) | rvl_cdip, tobacco3482 (real-degradation external-validity flank, planned) | IDs + scores, never images | UCSF Industry Documents Library terms |
| Code | this repository | loader, corruption code, calibration, evaluation, harness | MIT (`LICENSE`); vendored ImageNet-C / imagecorruptions functions Apache-2.0 (`NOTICE`) |

100 % of the benchmark regenerates from published seeds (bit-identically within a platform class):
two ViDoRe V1 subsets as direct downloads, the other eight through the verified loader, the two
financial subsets through the same loader, and the corrupted look-alike pages from their shipped
clean pages. Loader-tier corrupted images are never redistributed in any
Degradis artifact, figure or example.

---

## Takedown and opt-out

Contact **utkarsh.lal.official1@gmail.com**. A request can cover any released item: page
images, text rows, queries, answers or identifiers. If an upstream rights holder or a data
subject asks for an item to be removed, it is taken down **promptly on receipt (target:
days)** on every host that serves it:

- **Hugging Face dataset repository:** the affected files are deleted (or rewritten without
  the item) and the repository history is squashed again, so older revisions stop serving them.
- **Code repository:** the item is removed in a new commit, the history is rewritten so older
  commits no longer hold it, and the code host is asked to purge its cached copies.
- **Archive (Zenodo):** the files of a published record cannot be changed. So where an
  archive holds a copy, the takedown there is a new version without the item, plus a request
  to Zenodo to restrict the old version.

Copies that others downloaded or forked before the takedown are outside the maintainer's
control. Within about 30 days a versioned re-release records the removal (version bump +
changelog), affected aggregates are re-reported from the cached score matrices, and superseded
numbers are marked rather than silently mutated. Upstream opt-outs are honored on the same
terms, and the same route serves data-subject requests. Full policy: [`LICENSING.md`](LICENSING.md)
section 6.

**Human data.** The pages and queries of the ViDoRe V1 and financial subsets are inherited
from public benchmarks. The 1,600 look-alike pages and their queries are generated by
Degradis. The answer-location labels of infovqa and D2 were assigned by the vision-language
model InternVL2.5-8B. The only new human annotation is the author's own hand check (a
self-review) of 400 of those labels (200 per subset) and of 200 queries (100 look-alike
queries and 100 queries of the real slide families built from D2). No other human data was
collected.

---

## Maintenance and versioning

- **Semantic versioning, three coupled versions.** The dataset release (`v1.0.0` — git tag
  and dataset revision), the corruption code (`docrobust.__version__`, stamped as
  `corruption_code_version`) and the taxonomy (`configs/taxonomy.yaml`, `1.0`). Published
  numbers always name the tuple they were computed under, so a later release never changes
  what an earlier number meant.
- **What forces a bump.** Any change to a corruption's parameters, the seed scheme or the
  pixel checksum definition is a taxonomy bump (`1.0` → `1.1`) and a new dataset release;
  regeneration under the old tuple keeps verifying against the old manifests. Adding a
  corruption type or a model row is a registry / taxonomy entry plus a minor version bump;
  existing cells are never recomputed or overwritten (the merge tool treats a changed value
  as a hard conflict, never as an update). Takedown removals are a patch or minor re-release
  with a changelog entry.
- **Additions.** New retrievers follow *Adding a retriever* above and are merged with the
  same persist-first, coverage-checked, `clean_sanity`-gated path; new corruption types must
  ship a held-out-ΔCER calibration ladder before entering the core grid (*Adding a corruption
  type*); new subsets and scripts follow *Adding a subset or another script*. Pull requests and
  email are both fine.
- **Survivable core.** The DOI-archived deposit holds the frozen store, the fp16 matrices,
  the manifests, the calibration and band tables and a code snapshot. The redistributable
  shards are on the dataset repository; where an archive holds a copy of them as well, that
  copy is listed in its record. Together with the pinned upstream revisions this is enough to
  regenerate every image and recompute every number without the maintainer. If an upstream
  `vidore/*` repository disappears, the pins make that detectable (they stop resolving)
  rather than silently corrupting.
- **Environment drift.** The two lockfiles are the reproduction contract; drift in upstream
  packages is tracked by re-running the test suite and `scripts/license_audit.py` on each
  release.

---

## Roadmap

- Retrieval evaluation of the locked compound `dim_scan` condition (generation ships now;
  its matrices do not).
- **Done (reported in the paper, Sect. 5.6):** the fleet-wide template-collapse extension:
  all 15 rows, OCR baselines, and an element-targeted stratum (table cell, figure, body
  text), on the 1,600 generated look-alike pages, with the tests H6 and H7 (the
  pilot covers one single- and one multi-vector model).
- Corruption-augmented recovery: adapter
  fine-tuning on corrupted views against a mandatory clean-tuning control, scored on seen vs.
  held-out corruption families and in- vs. out-of-corpus pages, with adapters restricted to
  permissively licensed bases.
- The JPEG-q85 encoding-shift check on the calibration bands (bands are measured on
  pre-encode arrays).

---

## Repository layout

```
src/docrobust/
  corruptions/   # taxonomy registry; vendored + patched ImageNet-C functions; Augraphy wrappers;
                 # seed derivation and decoded-pixel checksums
  calibration/   # SSIM / MS-SSIM + held-out OCR ΔCER covariates -> calibration table
  data/          # subset registry (tiers, pinned revisions), deterministic loader, shard builder
  eval/          # nDCG / Recall / MRR (trec_eval parity), relative robustness R, retr-mCE,
                 # paired bootstrap, Holm, severity-trend tests
  retrieval/     # Retriever protocol, MaxSim / dot scoring, corpus + shard sources,
                 # fp16 score-matrix persistence, segment-safe runner, model wrappers, OCR rows
  cloud/         # rented-GPU run tooling used for the matrix run (not needed to use the benchmark)
  viz/           # corruption QA contact sheets
configs/taxonomy.yaml            # locked v1.0
scripts/                         # verify.py, export_corpus.py, build_shards.py, run_matrix.py,
                                 # run_retrieval.py, merge_results.py, run_calibration.py,
                                 # license_audit.py, make_qa_sheet.py, ...
docs/                            # RESULTS_PROVENANCE.md, DATASHEET.md, calibration/, paper/
results/merged_v2/               # frozen store + merge report (matrices via the archival mirror)
examples/quickstart.py           # the quickstart above, end to end
leaderboard/                     # the leaderboard page, its submission check and the entries
tests/                           # 1,064 tests across 31 files (1,045 in the "not slow" gate)
```

Running the tests: `python -m pytest -q -m "not slow"` is the gate (1,045 tests, CPU only, no
downloads, from a git checkout; one Tesseract-dependent test skips when the binary is absent).
The 19 `slow` tests — real-checkpoint and real-OCR-engine loads plus the three 20-seed crash
sweeps — are the difference to the full `python -m pytest -q` (1,064 tests, Hub access needed);
see quickstart step 1.

---

## How to cite

Please cite the paper and the dataset release; `CITATION.cff` carries the same metadata in
machine-readable form (GitHub's *Cite this repository* reads it).

```bibtex
@misc{lal2026degradis,
  author       = {Lal, Utkarsh and Hegde, Anusha and Chikkankod, Arjun Vinayak},
  title        = {Degradis: A Severity-Controlled Corruption-Robustness Benchmark for
                  Visual Document Retrieval},
  year         = {2026},
  howpublished = {arXiv preprint},
  note         = {Data and code: doi:10.5281/zenodo.24406003}
}
```

Please also credit the upstream sources the corpus inherits: the ViDoRe benchmark (ILLUIN
Technology), TAT-DQA, TabFQuAD, and The Shift Project (whose report pages appear only as
clearly labelled synthetic degradations for robustness research, never as originals).
Vendored-code attribution is in `NOTICE`.
