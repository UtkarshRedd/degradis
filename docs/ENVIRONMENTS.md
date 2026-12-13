# Degradis environments

Degradis (repository package `docrobust`) was evaluated in **two retrieval environments plus
one isolated OCR-extraction environment**. The two retrieval environments are shipped as exact
lockfiles at the repository root; the extraction environment is documented here (its pins are
incompatible with the corruption stack and it never hosts `docrobust` code).

| Environment | Lockfile | Defining pins | Pod location | Result rows it produced |
|---|---|---|---|---|
| `default` | `requirements-default.lock` (87 recipe packages + 3 test-only pins, Section 1 *Test dependencies*) | torch 2.12.1 / torchvision 0.27.1, transformers 5.12.1, colpali-engine 0.3.17 (`--no-deps`), peft 0.19.1, accelerate 1.14.0, tokenizers 0.22.2, safetensors 0.8.0, sentence-transformers 5.6.0, bm25s 0.3.9, pytesseract 0.3.13, plus the pinned corruption/data stack | `/workspace/venvs/main` | 12 of 15: ColPali v1.3, ColQwen2, ColQwen2.5, ColModernVBERT, Ops-Colqwen3-4B, Qwen3-VL-Embedding-2B, DSE, GME, Nemotron ColEmbed 3B v2, OCR-BM25 (Tesseract), and the cache-only *scoring* of OCR-BM25 (Surya) and OCR-dense BGE-M3 (Surya) |
| `legacy4x` | `requirements-legacy4x.lock` (76 recipe packages + 4 test-only pins, Section 1 *Test dependencies*) | same torch pair, transformers 4.57.3, peft/accelerate/tokenizers/safetensors as above, huggingface-hub 0.36.2 (<1.0, required by transformers 4.57.3), **no colpali-engine** | `/workspace/venvs/legacy4x` | 3 of 15: jina-embeddings-v4 `#multi`, jina-embeddings-v4 `#single`, Tomoro-ColQwen3-8B |
| `surya` (extraction only) | none (see Appendix A) | surya-ocr 0.17.1 + transformers 4.57.3 co-pin; inherits the pod image's torch | `/workspace/venvs/surya` | no result rows; pre-populates the OCR text cache (`data_cache/ocr_text/surya/...`) that the two Surya rows score from in `default` |

Every published cell carries the environment in its stamps: `versions.transformers` is `5.12.1`
for every `default` row and `4.57.3` for every `legacy4x` row; `versions.colpali_engine` is
`0.3.17` in `default` and absent (`null`) in `legacy4x`; `versions.torch` records the exact CUDA
build (`2.12.1+cu126` or `2.12.1+cu130`).

---

## 1. Installing an environment

Both lockfiles are complete transitive closures produced by `pip freeze`. Install them **with
`--no-deps`** (no resolver): two packages in the validated stack declare bounds that the pods
deliberately overrode (Section 2.3), so a resolver-driven install of the same set would refuse.

```bash
# Linux / macOS
python -m venv .venv-default
.venv-default/bin/python -m pip install --upgrade pip
.venv-default/bin/python -m pip install --no-deps -r requirements-default.lock
.venv-default/bin/python -m pip install --no-deps -e .

python -m venv .venv-legacy4x
.venv-legacy4x/bin/python -m pip install --upgrade pip
.venv-legacy4x/bin/python -m pip install --no-deps -r requirements-legacy4x.lock
.venv-legacy4x/bin/python -m pip install --no-deps -e .
```

On Windows replace `.venv-*/bin/python` with `.venv-*\Scripts\python`.

**Test dependencies.** Both lockfiles end with a delimited `TEST DEPENDENCIES` block, appended
2026-09-12: `iniconfig==2.3.0`, `pluggy==1.6.0`, `pytest==9.1.1` (the `dev` extra of
`pyproject.toml`), plus `Pygments==2.20.0` in `legacy4x` only (the `default` recipe already pins
it; `packaging` and `colorama`, pytest's other requirements on this platform, are recipe pins in
both files). They are not part of the pod recipe and produced no result row; the versions are the
ones the clean-checkout verification of 2026-09-06 installed by hand, so that the `--no-deps`
lockfile install is followed directly by `python -m pytest`. The release gate is
`python -m pytest -q -m "not slow"` (1,045 of the 1,064 collected tests; CPU-only, no downloads; run
it from a git checkout because one test invokes `git archive HEAD`). The 19 `slow` tests load real
checkpoints or OCR engines and need Hub access.

**GPU builds.** The lockfiles pin the CPU wheels (`torch==2.12.1+cpu`, `torchvision==0.27.1+cpu`,
served by the `--extra-index-url https://download.pytorch.org/whl/cpu` line inside each file) so
that they resolve on any machine. The pods ran the *same versions* as CUDA builds, selected by GPU
generation exactly as `scripts/matrix_pod.sh` does (`compute_cap >= 12` -> cu130, else cu126):

| Pod GPU | torch / torchvision build | Index |
|---|---|---|
| RTX 4090 (compute capability 8.9) | `2.12.1+cu126` / `0.27.1+cu126` | `https://download.pytorch.org/whl/cu126` |
| RTX 5090 (compute capability 12.0, Blackwell) | `2.12.1+cu130` / `0.27.1+cu130` | `https://download.pytorch.org/whl/cu130` |

To reproduce a GPU environment, edit the two torch lines and the index line of the lockfile
accordingly (cu126 wheels carry no sm_120 kernels: on Blackwell they fail at the first kernel
launch). On Linux the CUDA wheels additionally pull the `nvidia-*-cu12`/`-cu13` runtime wheels and
`triton`; these are platform-conditional dependencies of the torch wheel and are therefore **not
listed** in the lockfiles (Section 2.4). `torchaudio` must stay absent (Section 2.5).

**System packages.** The OCR-BM25 (Tesseract) row needs the Tesseract binary; the pods used the
Ubuntu 22.04 apt package (`tesseract 4.1.1`, from every pod log). Surya extraction is a separate
environment (Appendix A).

**Probes.** After installing, this is the check the pods ran before scoring (CUDA assertion
omitted; it applies only on a GPU host):

```python
import docrobust, docrobust.corruptions                      # import docrobust before torch on Windows
import transformers, torch
assert transformers.__version__ in ("5.12.1", "4.57.3")      # 5.12.1 = default, 4.57.3 = legacy4x
assert torch.__version__.split("+")[0] == "2.12.1"
try:
    import torchaudio                                         # must be ABSENT (fleet contract)
except ImportError:
    pass
else:
    raise SystemExit("torchaudio importable - not the validated configuration")
from docrobust.retrieval.colpali_family import base_key_mapping_fix, assert_base_norm_loaded
```

In `default` additionally `import colpali_engine, sentence_transformers, bm25s, pytesseract` and
confirm the key-mapping repair engages on the affected classes:
`base_key_mapping_fix(colpali_engine.models.ColQwen2)` returns a mapping containing
`^model\.embed_tokens` and `^model\.norm`, while `base_key_mapping_fix(colpali_engine.models.ColPali)`
returns `None`. (`python -m pytest tests/test_multi_vector_v2.py -k BaseKeyMappingFix` runs the
same checks; pytest comes from the lockfile's test block above.)

---

## 2. How the lockfiles were derived

### 2.1 Sources

The recipes are the pod scripts that built every environment that produced a published number:

* `scripts/matrix_pod.sh` step 2 — the pinned corruption/data stack installed into the pod's system
  Python (identical pins to `scripts/pod_build_shards.sh`), `augraphy==8.2.6 --no-deps`, and
  `docrobust` installed `--no-deps -e`;
* `scripts/matrix_pod.sh` step 3a — the `main` venv (`--system-site-packages`): the pinned torch
  pair first, then `colpali-engine==0.3.17 --no-deps`, then `transformers==5.12.1 peft==0.19.1
  accelerate==1.14.0 tokenizers==0.22.2 safetensors==0.8.0`, then the wrapper extras
  `MATRIX_WRAPPER_PIP` (default `sentence-transformers==5.6.0 bm25s==0.3.9 pytesseract`);
* `scripts/matrix_pod.sh` step 3a2 — the `legacy4x` venv: the same torch pair, then
  `transformers==4.57.3 peft==0.19.1 accelerate==1.14.0 tokenizers==0.22.2 safetensors==0.8.0`;
  no colpali-engine; `docrobust` reached through the system site-packages;
* `scripts/matrix_pod.sh` step 3b — the `surya` venv (Appendix A);
* `scripts/pod_bootstrap.sh` — `hf_xet` and `hf_transfer` installed into the system Python before
  any hub work (they are visible to both venvs), plus runtime hub settings that are environment
  variables rather than packages (`HF_HOME=/workspace/hf`, `HF_HUB_DOWNLOAD_TIMEOUT=60`,
  `HF_HUB_ETAG_TIMEOUT=30`, `HF_XET_HIGH_PERFORMANCE=1`);
* `pyproject.toml` — the same top-level pins as the recipe (`dependencies` and the `retrieval`
  extra), which the pods bypassed with `--no-deps` for the reasons in Section 2.3.

### 2.2 Build procedure (2026-09-07)

For each environment a fresh venv was created on the build machine (CPython 3.12.3, Windows 11,
pip 26.2.1) and the recipe steps above were executed **in the pods' order** (system stack ->
`augraphy --no-deps` -> hub extras -> torch pair from the CPU index -> [`colpali-engine --no-deps`]
-> transformers/peft/accelerate/tokenizers/safetensors -> [wrapper extras] -> `docrobust --no-deps -e`),
then `pip freeze --exclude-editable` produced the package list (the recipe part of each file; the
`TEST DEPENDENCIES` block at the end is a later append, Section 1). Each lockfile was afterwards
installed into a *second* fresh venv with `pip install --no-deps -r <lock>` and probed
(Section 3).

The recipe leaves the transitive closure and a few top-level names unpinned (`pyyaml`, `jiwer`,
`pytesseract`, `hf_xet`, `hf_transfer`). The pods resolved those in July 2026 and their resolution
was never captured (all pod `pip` calls ran with `-q`). To keep the lock in the same era rather
than whatever PyPI serves today, the build used the development machine's venv of 2026-07-01/02 —
the environment on which every retrieval wrapper was quality-validated before the fleet ran — as a
pip *constraints* file for every package present there. Packages absent from that venv resolved
fresh on 2026-09-07:

* `default`: `opencv-python-headless==4.13.0.92` (recipe pin), `pytesseract==0.3.13`,
  `hf_transfer==0.1.9`;
* `legacy4x`: the same two unpinned names plus `huggingface_hub==0.36.2` (the newest release
  satisfying transformers 4.57.3's `<1.0` bound; `datasets==5.0.0` accepts `>=0.25,<2.0`).

`setuptools==70.2.0` appears in both lockfiles because it is a runtime requirement of the stack on
this interpreter and was pinned by the constraints; it is harmless to leave in place.

### 2.3 Why `--no-deps` (declared bounds the validated stack overrides)

| Package | Declared requirement | Installed | Why it is overridden |
|---|---|---|---|
| colpali-engine 0.3.17 | `torch<2.12.0,>=2.2.0` | torch 2.12.1 | Every retrieval row was quality-validated on torch 2.12.1 (the fleet's `torch` pin exists because the pod image shipped an unvalidated March-2025 nightly); colpali-engine works unchanged on 2.12.1 (CUDA forward + full test suite, 2026-07-02). `pyproject.toml` records the same contract. |
| colpali-engine 0.3.17 | `transformers<6.0.0,>=5.3.0` | 5.12.1 (`default`) | Satisfied in `default`; it is one reason colpali-engine is **not** part of `legacy4x`. |
| augraphy 8.2.6 | `opencv-python>=4.5.1.48` (non-headless) | opencv-python-headless 4.13.0.92 | The pods install the headless build (server images have no GUI libraries). Same version, same `cv2` module; only the GUI bindings differ. |
| docrobust 0.1.0 (`pyproject.toml`) | `opencv-python==4.13.0.92` | opencv-python-headless 4.13.0.92 | Same as above: the pods installed `docrobust` with `--no-deps`, so the pyproject name never applied there. `pip check` reports it (Section 3). |
| docrobust 0.1.0 (`pyproject.toml`) | `requires-python >= 3.12` | CPython 3.11.11 on the pods | Installed with `--ignore-requires-python`; the package ran on 3.11.11 for every published row (Section 2.4). |

### 2.4 What the lockfiles cannot carry (recorded, not guessed)

1. **Interpreter.** The pods ran **CPython 3.11.11** (image `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`;
   `[matrix] python: Python 3.11.11` in every pod log, `execution.python` on every pod row). The
   build machine has only CPython 3.12.3, so the lockfiles are a **3.12 resolution**. Top-level pins
   are identical; the one recipe-level consequence is `scipy`: the recipe selects `1.17.0` on
   Python < 3.12 and `1.18.0` otherwise, so the pods' system stack held `scipy==1.17.0` while the
   lockfiles (and `pyproject.toml`, and the development machine that generated the released
   Tier-1 shards) hold `1.18.0`. A Python-3.11 Linux host would be needed to produce a byte-level
   pod-identical freeze; none was available for this build.
2. **CUDA runtime wheels.** On Linux the cu126/cu130 torch wheels depend on `nvidia-*` runtime
   wheels and `triton`; Windows wheels do not, so the freeze does not list them. They are pulled
   automatically when the GPU torch lines are substituted (Section 1).
3. **Torch build tag.** `+cpu` in the lockfiles; `+cu126` (RTX 4090) / `+cu130` (RTX 5090) on the
   pods (Section 1). Versions are identical.
4. **The pod image's own torch.** The pod venvs were `--system-site-packages` over the image's
   Python, whose torch was a nightly (`2.8.0.dev20250319+cu128`). The `main` and `legacy4x` venvs
   shadowed it with the pinned 2.12.1 (asserted by their build probes); the system Python (shard
   generation, corruption stack) and the `surya` venv kept the image torch. That nightly is not
   resolvable from public indexes today and is not part of either lockfile.
5. **Transitive versions.** The pods' July-2026 transitive resolution was not recorded; the lock's
   closure is the development-machine constraint set of the same fortnight (Section 2.2).
6. **Binary tools.** `tesseract 4.1.1` (apt, Ubuntu 22.04) is outside pip.

### 2.5 torchaudio is deliberately absent

transformers 5.12.1 eagerly imports `torchaudio` when it is importable; the image's torchaudio was
built against the nightly torch ABI and crashed the pinned venv (fleet incident 2026-07-09). No
torchaudio build exists for torch 2.12.1 (its versioning decoupled from torch), so the fleet ran
**torchaudio-free**: the system copy was uninstalled, nothing in the stack imports it, and every
venv probe asserted it stays un-importable. The lockfiles reproduce that state; do not add it.

---

## 3. Verification record (2026-09-07)

Both lockfiles were installed into fresh venvs (CPython 3.12.3, pip 26.2.1) with
`pip install --no-deps -r <lock>` followed by `pip install --no-deps -e .`, and probed with the
checks of Section 1 (CUDA assertion excluded — CPU host).

| Check | `default` | `legacy4x` |
|---|---|---|
| `pip install --no-deps -r <lock>` into a fresh venv | OK, installed set identical to the lock's recipe part (87 packages; the test block was appended later, Section 1) | OK, installed set identical to the lock's recipe part (76 packages; same note) |
| `pip install --no-deps -e .` (docrobust 0.1.0) | OK | OK |
| `import docrobust`, `docrobust.corruptions`, `docrobust.retrieval.{colpali_family,matrices,runner}` | OK | OK |
| corruption/data stack imports (augraphy, cv2, datasets, numpy, skimage, scipy, numba, PIL, pytrec_eval, jiwer, yaml) | OK: numpy 2.4.6, cv2 4.13.0, scikit-image 0.26.0, scipy 1.18.0, numba 0.65.1, pillow 12.3.0, augraphy 8.2.6, datasets 5.0.0 | OK (same versions) |
| `transformers.__version__` assert | 5.12.1 | 4.57.3 |
| torch / torchvision pin | 2.12.1+cpu / 0.27.1+cpu | 2.12.1+cpu / 0.27.1+cpu |
| `torchaudio` un-importable | OK | OK |
| peft / accelerate / tokenizers / safetensors | 0.19.1 / 1.14.0 / 0.22.2 / 0.8.0 | 0.19.1 / 1.14.0 / 0.22.2 / 0.8.0 |
| huggingface-hub | 1.21.0 (>= 1.5 as transformers 5.12.1 requires) | 0.36.2 (< 1.0 as transformers 4.57.3 requires) |
| colpali-engine key-mapping repair (`base_key_mapping_fix`) | OK on the exact 0.3.17 mapping dialect **and** on the real `colpali_engine.models.ColQwen2` / `ColQwen2_5` classes (adds `^model\.embed_tokens`, `^model\.norm`); `None` for `ColPali`; `assert_base_norm_loaded` present | OK on the 0.3.17 mapping dialect (docrobust code); `assert_base_norm_loaded` present |
| colpali-engine distribution | 0.3.17 | absent, as on the pod |
| wrapper extras (sentence-transformers / bm25s / pytesseract) | 5.6.0 / 0.3.9 / 0.3.13 | not part of this environment |

With `pytest==9.1.1` added afterwards (outside the lock at that date; since 2026-09-12 it is the
lockfiles' appended test block, Section 1), the repository's own
`tests/test_multi_vector_v2.py::TestBaseKeyMappingFix` passed in both venvs: 6/6 in `default`
(including the real-class gate on `ColQwen2`/`ColQwen2_5` vs `ColPali`/`ColModernVBert`), 5 passed
+ 1 skipped in `legacy4x` (the real-class test skips because colpali-engine is absent, as on the pod).

The CUDA kernel probe of the pod scripts (`torch.cuda.is_available()` plus a one-op kernel launch)
was not run: the verification host has no GPU and the lockfiles pin CPU wheels. It remains the
first thing to run after substituting the GPU torch lines on a GPU host.

`pip check` after a lockfile install reports exactly the deliberate deviations of Section 2.3 and
nothing else:

```
# default
augraphy 8.2.6 requires opencv-python, which is not installed.
docrobust 0.1.0 requires opencv-python, which is not installed.
colpali-engine 0.3.17 has requirement torch<2.12.0,>=2.2.0, but you have torch 2.12.1+cpu.
# legacy4x
augraphy 8.2.6 requires opencv-python, which is not installed.
docrobust 0.1.0 requires opencv-python, which is not installed.
```

---

## 4. Which pod runs used which environment

Source: the execution/version stamps on the rows of the frozen store `results/merged_v2/results.jsonl`
(3,778 of its 5,952 cells carry pod stamps; 2,174 cells were *synthesized from persisted matrices*
at merge time and carry the recompute's stamp instead — their pod stamps live on the pod-side
sidecars inside the per-run tarballs of the staging repo, `_ops/runs/<run>/results/`; 5 ColSmol
pilot rows were produced on the development machine and are excluded from every aggregate), the
per-run `results/results.jsonl` and `run_log_tail.txt` files pushed by the pods, and
`results/merged_v2/merge_report.json`.

| Run | Stamped window (UTC) | GPU | torch build | Environment(s) built and used | Code commit | Stamped cells in the frozen store (row: n) | Matrices contributed to the merge |
|---|---|---|---|---|---|---|---|
| `matrix-w16-p2` | 2026-07-10 -> 2026-07-13 | RTX 4090 | 2.12.1+cu126 | `default`; `surya` venv for extraction | `8129018` | ColModernVBERT 488; DSE 147; Nemotron 25; OCR-dense BGE-M3 (Surya) 52; OCR-BM25 (Surya) 52 | 762 |
| `matrix-w16-p3` | 2026-07-15 | RTX 4090 | 2.12.1+cu126 | `default` | `8129018` | ColPali v1.3 286 | 1,222 |
| `matrix-w16-p4` | 2026-07-16 | RTX 5090 | 2.12.1+cu130 | `default`; `surya` venv for extraction | `3a7c300` | Ops-Colqwen3-4B 152; OCR-dense BGE-M3 (Surya) 25; OCR-BM25 (Surya) 25 | 1,027 |
| `matrix-w16-p5` | 2026-07-16 -> 2026-07-17 | RTX 4090 | 2.12.1+cu126 | `default` | `3a7c300` | DSE 147; Nemotron 100 | 247 |
| `matrix-w16-p6` | 2026-07-21 -> 2026-07-22 | RTX 5090 | 2.12.1+cu130 | `default` | `3a7c300` | Qwen3-VL-Embedding-2B 490 | 488 |
| `matrix-w16-p1` | 2026-07-22 (final segment of a run launched 2026-07-10 and restarted with a reordered assignment) | RTX 5090 | 2.12.1+cu130 | `default`; `surya` venv for extraction | `3a7c300` | ColQwen2.5 488; OCR-dense BGE-M3 (Surya) 25; OCR-BM25 (Surya) 25 | 953 |
| `mx-dimscan-p1` | 2026-07-21 | RTX 5090 | 2.12.1+cu130 | `default` | `95e288f` | the 2-cell tabfquad smoke slice (clean + jpeg s2) for GME, ColModernVBERT, DSE, Ops-Colqwen3-4B, ColPali v1.3, ColQwen2, ColQwen2.5, Nemotron (16 cells); the run was cancelled — `dim_scan` deferred to v1.1 | 23 (16 contributed) |
| `mx-legacy-p1` | 2026-07-21 -> 2026-07-24 | RTX 5090 | 2.12.1+cu130 | **`legacy4x`** (transformers 4.57.3; the `main` and `surya` venvs were also built but produced no rows) | `3a7c300` | jina-v4 `#multi` 490; jina-v4 `#single` 490; Tomoro-ColQwen3-8B 250 | 1,230 |
| `matrix-w11-p5` | superseded run | — | — | `default` | — | 0 unique cells (its 9 rows were all duplicates of later runs) | 0 |

Cells whose rows were synthesized from matrices (GME 488, ColQwen2 488, ColPali v1.3 202, DSE 194,
Ops-Colqwen3-4B 336, Nemotron 123, OCR-BM25 (Tesseract) 243, the remaining 50 + 50 Surya-row cells)
belong to the `default` environment: their systems were assigned to `default` units only, every
stamped cell of the same systems reports transformers 5.12.1 / colpali-engine 0.3.17, and the
`legacy4x` venv was built on exactly one pod (`mx-legacy-p1`), whose rows are all stamped 4.57.3.
Earlier fleets (`matrix-w6` ... `matrix-w15`, `mx-colqwen`) contributed no cells to the frozen
store; their runs were superseded before phase 2 or de-duplicated away.

All pod runs: Python 3.11.11; the surya load probe (predictor build + a one-page recognition pass)
passed on every pod that built the `surya` venv; `tesseract 4.1.1` on every pod.

---

## Appendix A. The `surya` extraction environment (no lockfile)

Recipe (`scripts/matrix_pod.sh` step 3b): `python -m venv --system-site-packages /workspace/venvs/surya`,
then `pip install surya-ocr==0.17.1 transformers==4.57.3`. Only Surya's own dependency set is
installed — never `docrobust`, never the transformers-5 stack — because surya-ocr 0.17.1 hard-pins
`pillow<11` and `opencv-python-headless==4.11.0.86`, which conflict with the corruption stack's
`pillow==12.3.0` / `opencv 4.13.0.92`; transformers is co-pinned to 4.57.3 because 0.17.1 declares
`transformers>=4.56.1` with no upper bound and 5.x breaks `SuryaDecoderConfig`. The venv inherited
the pod image's torch (`2.8.0.dev20250319+cu128`, a nightly that is not re-resolvable from public
indexes). Extraction runs as a separate process and communicates with `docrobust` only through the
JSONL text cache (`src/docrobust/retrieval/ocr_baselines.py`, which also records the Surya weight
pins and the GPL-3.0-code / OpenRAIL-M-weights licensing rationale for the isolation). Batch sizes
came from the pod environment (`RECOGNITION_BATCH_SIZE`, `DETECTOR_BATCH_SIZE`).

Documentation-grade resolution of the same two pins on 2026-09-07 (CPython 3.12.3, Windows, with
`torch==2.8.0+cpu` from the CPU index standing in for the image nightly; import probe passed:
transformers 4.57.3, pillow 10.4.0, cv2 4.11.0). Transitive versions here are *today's* — the pod
resolution of July 2026 was not captured:

```
annotated-types==0.8.0  certifi==2026.7.22  cfgv==3.5.0  charset-normalizer==3.5.1  click==8.5.0
colorama==0.4.6  distlib==0.4.3  einops==0.8.2  filelock==3.32.3  filetype==1.2.0  fsspec==2026.7.0
huggingface_hub==0.36.2  identify==2.6.19  idna==3.19  Jinja2==3.1.6  MarkupSafe==3.0.3  mpmath==1.3.0
networkx==3.6.1  nodeenv==1.10.0  numpy==2.5.3  opencv-python-headless==4.11.0.86  packaging==26.3
pillow==10.4.0  platformdirs==4.11.7  pre_commit==4.6.2  pydantic==2.13.5  pydantic-settings==2.15.0
pydantic_core==2.46.5  pypdfium2==4.30.0  python-discovery==1.6.0  python-dotenv==1.2.3  PyYAML==6.0.3
regex==2026.9.3  requests==2.34.2  safetensors==0.8.0  setuptools==78.1.0  surya-ocr==0.17.1
sympy==1.14.0  tokenizers==0.22.2  torch==2.8.0+cpu  tqdm==4.70.0  transformers==4.57.3
typing-inspection==0.4.4  typing_extensions==4.16.0  urllib3==2.7.0  virtualenv==21.7.8
```

## Appendix B. Regenerating the lockfiles

Re-run the recipe steps of Section 2.2 in a fresh venv (ideally CPython 3.11 on Linux to remove the
interpreter caveat of Section 2.4), `pip freeze --exclude-editable`, keep the header and the
appended `TEST DEPENDENCIES` block of the existing file, and re-run the Section 1 probes plus `pip
check` in a second fresh venv before replacing a lockfile. Any change to a *top-level* pin is an
environment change and must be reflected in the execution stamps of new results, not silently
absorbed into an existing lockfile.
