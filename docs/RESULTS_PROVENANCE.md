# Results Provenance — the full chain from upstream page to published number

Source document for the paper's provenance appendix. Every claim below is
grounded in the code as of the W6 fleet launch; file paths are repo-relative.
The companion policy tool is `scripts/merge_results.py`; the environment/build
side of reproducibility is `docs/ENVIRONMENTS.md`.

**The invariant:** every published number is traceable to WHO computed it
(pod/run/host), WITH WHAT (code commit, model revision, stack versions), ON
WHAT (exact corrupted pixels, upstream page revision), and WHEN (per-condition
UTC bounds) — and each link of that chain has a mechanical check that detects
tampering or drift.

## 0. The chain

```
upstream HF page @ pinned revision            (registry pin, W4 audit)
  -> SHA-256 seed                             (derive_seed, taxonomy-locked)
    -> corrupted q85 JPEG + manifest row      (build_shard; released artifact)
      -> embedding                            (model @ pinned revision; execution stamp)
        -> fp16 score matrix + JSON sidecar   (persist-FIRST; atomic writes)
          -> metrics                          (recomputed FROM the fp16 values)
            -> merged results.jsonl           (dedup/conflict policy, 5 pods)
              -> aggregate tables / bootstrap (deterministic seeds, matrices-only)
```

Each section below states, for one link: **where the artifact lives**, **what
verifies it**, and **what would detect tampering or drift**.

## 1. Upstream page @ pinned revision

- **Artifact.** The 10 HF-backed ViDoRe subsets, pinned to 40-hex upstream
  commit SHAs in `src/docrobust/data/registry.py` (`_PINNED_REVISIONS`, pinned
  2026-07-01 from `audit/2026-07-01/audit_summary.json`). Local corpora are
  exported at exactly those revisions by `scripts/export_corpus.py`
  (deduplicated by `(image_filename, page)` with bit-identical pixel checksums
  enforced within every dedup group; counts in the registry docstring are
  export-verified EXACT). The two eval-only placeholders (`rvl_cdip`,
  `tobacco3482`) have no pin and are outside the corruption matrix.
- **Verified by.** A registry-level assertion that every audited repo carries
  its pinned revision (module-load `assert` in `registry.py`);
  `corpus.load_dataset_dir` reads the export's `meta.json` `hf_revision` and
  falls back to the registry pin, and the runner stamps it as
  `upstream_revision` on every results row (`versions` block) and matrix
  sidecar.
- **Tamper/drift detection.** A re-export at the pinned SHA reproduces the
  same deduplicated pages (bit-identical pixel checksums); a row claiming a
  different `upstream_revision` is visibly inconsistent with the registry, and
  upstream force-pushes cannot silently change pixels because consumption is
  by commit SHA, never by branch head.

## 2. SHA-256 seed

- **Artifact.** No stored artifact — a pure function.
  `docrobust.corruptions.base.derive_seed(dataset, image_id, corruption,
  severity)` = first 8 bytes of `SHA-256("{dataset}|{image_id}|{corruption}|{severity}")`
  as a 64-bit int. The scheme is taxonomy-locked: it "must never change across
  versions without a taxonomy version bump" (`TAXONOMY_VERSION = "1.0"`,
  locked 2026-07-02; `CORRUPTION_CODE_VERSION = "0.1.0"`), and both versions
  are stamped on every manifest row, results row, and matrix sidecar.
- **Verified by.** The seed is recorded per image in every shard manifest row
  and recomputed during `scripts/verify.py` regeneration (below); unit tests
  cover determinism (`tests/test_corruptions_*`).
- **Tamper/drift detection.** Any change to the seeding scheme or corruption
  code changes the recomputed seeds/checksums, so `verify.py` fails against a
  manifest built under the old scheme unless the taxonomy/code version bump
  makes the change explicit.

## 3. Corrupted JPEG (released artifact) + manifest checksum

- **Artifact.** `docrobust.data.build.build_shard` writes, per Tier-1 subset,
  `<subset>/<corruption>/s<severity>/<image_id>.jpg` (quality-85 JPEG) plus
  `<subset>/manifest.jsonl` with one row per cell: `seed` (from link 2),
  `checksum` (SHA-256 of the DECODED pixel array, `pixel_checksum` — encoder-
  and platform-independent by design), and `file_sha256` (the released bytes).
  Released on the Hugging Face dataset `utkarsh-lal/degradis` (loader-only-tier
  subsets are never redistributed — their pixels are regenerated on the fly by
  `docrobust.data.loader.corrupt_page` under the same seeds).
- **Verified by.** The `docrobust-verify` CLI (`scripts/verify.py`):
  regenerates sampled manifest rows from clean source pages through the
  deterministic loader (`loader.verify_entries`) and compares recomputed
  pixel checksum + seed against the manifest (exit 0 only on bit-identical
  regeneration). The Tier-1 build passed a 30-sample regeneration check
  (64,656 images, zero failures).
  `scripts/upload_release.py --verify` additionally spot-checks the uploaded
  tree against local bytes.
- **Tamper/drift detection.** A modified released JPEG fails `file_sha256` at
  consumption time (link 4); a manifest edited to match a modified JPEG fails
  `verify.py` regeneration (the pixels no longer regenerate from the clean
  page + seed); a corruption-code change that alters outputs fails
  regeneration too, unless the version stamps are bumped.

## 4. Embedding (model @ pinned revision, execution stamp)

- **Artifact.** Embeddings are deliberately EPHEMERAL (streamed, scored,
  discarded — `runner.py` module docstring); what persists is their provenance
  on the matrix/row. Model checkpoints are pinned per result row in the
  wrapper modules' `MODEL_SPECS` (`revision` = 40-hex HF SHA; aggregated by
  `src/docrobust/retrieval/models.py`); the actually-loaded revision is
  re-stamped as `versions.model_revision` (`runner._versions_block`, via each
  wrapper's `loaded_revision`).
- **Verified by.** Benchmark-canonical runs consume the RELEASED JPEGs
  through `corpus.ShardSource`: per condition, `condition_pages` checks every
  needed `image_id` exists in the manifest BEFORE any encode work, and
  `load_shard_page_array` checks each file's `file_sha256` before decoding.
  The consumed cells are digested into `shard.seed_checksum_sha256`
  (`corpus.shard_lineage`: SHA-256 over one `image_id\tseed\tchecksum\t
  file_sha256` line per page in embedded docid order) and stamped on the row
  and sidecar — anyone holding the released manifest can re-derive it
  (`tests/test_retrieval.py::TestShardConsumption::
  test_lineage_digest_recomputable_from_manifest`). WHO/WHERE/WHEN comes from
  the `execution` block (glossary in section 8) on every row and sidecar.
- **Tamper/drift detection.** Wrong or stale shard bytes fail the sha256
  check loudly; a matrix computed from on-the-fly pixels can never be passed
  off as shard-canonical (the `source` stamp is checked on reuse and mixing
  sources is a hard error — `runner.evaluate_group`); a swapped model
  checkpoint shows up as a different `model_revision`; an unattributable code
  state shows up as `git_commit = "...+dirty"` / `"unknown+dirty"` rather
  than a clean SHA.

## 5. fp16 score matrix + metadata sidecar

- **Artifact.** Per `(model, subset, condition)`:
  `results/matrices/<model_slug>/<subset_key>/<condition_slug>.npz` (the FULL
  query x doc score matrix, float16) + `.json` sidecar (`qids`, `docids`,
  `metadata`) — `src/docrobust/retrieval/matrices.py`. Metadata carries:
  model id, condition, corruption-code + taxonomy versions, upstream revision,
  scoring kind, `source` (`shard` / `on_the_fly` / `clean_corpus`), the shard
  lineage block (link 4), `shared_encode_with` for dual-write rows, and the
  `execution` stamp. Writes are atomic (tmp + `os.replace`); scores are
  validated finite and fp16-overflow-checked before persisting.
- **Verified by.** `save_score_matrix` rejects shape/duplicate-id/overflow
  problems at write time; `load_score_matrix` re-checks shape-vs-sidecar on
  read; the runner refuses to reuse a persisted matrix whose qid/docid
  ordering or `source` disagrees with the current run. Determinism of the
  whole embed-score-persist path is tested end to end
  (`TestRunner::test_deterministic_matrices`: two independent runs produce
  bit-identical matrices).
- **Tamper/drift detection.** The merge tool's matrix content hash (SHA-256
  over fp16 score bytes + shape/dtype + qid/docid orderings,
  `merge_results.matrix_content_hash`) makes any score or ordering edit
  visible whenever two copies of a cell exist (5-pod overlap, store re-merge);
  a truncated write is impossible by construction (atomic replace).

## 6. Metrics (recomputable bit-exactly from the matrices)

- **Artifact.** The `metrics` object (nDCG@5/10, Recall@1/5/10, MRR) on each
  results row, plus `relative_robustness_ndcg5`.
- **Verified by.** The published-number contract (`matrices.py` docstring):
  the runner PERSISTS the fp16 matrix FIRST and then computes metrics FROM the
  persisted fp16 values (`mat.run_from_matrix` -> `runner._metric_row`), so
  re-deriving metrics from the released matrices reproduces the published
  numbers bit-exactly. The recomputation path is verified by
  `tests/test_retrieval.py::TestMatrices::test_run_from_matrix_matches_fp16_values`
  and `TestRunner::test_end_to_end_metrics_and_artifacts`; the first real rows
  (ColSmol x shiftproject) were verified the same way, and the W5-prime pod validation
  (`results/pod_validation.json`) exercised the same persist-then-score path
  on GPU.
- **Tamper/drift detection.** Anyone can recompute every metric at any cutoff
  from the released matrices with `docrobust.eval.metrics` and diff against
  `results.jsonl`; an edited metric value no longer matches its own matrix.
  (Note the honest limitation in section 10: this recomputation needs the
  qrels from the corpus export and is not yet automated inside the merge
  tool.)

## 7. Merged results (5-pod fleet -> canonical store)

- **Artifact.** The canonical `results/results.jsonl` + `results/matrices/`
  tree, produced by `scripts/merge_results.py` from the pods' HF-channel run
  outputs (`_ops/runs/<run>/results/...`, downloaded locally), plus
  `results/merge_report.json`.
- **Verified by / policy.** Section 9 (multi-pod merge policy). The merge
  report records rows in/out/collapsed/conflicts, a per-pod contribution
  table keyed by the execution stamps, rows-without-matrices /
  matrices-without-rows, and the coverage matrix against the expected plan
  (registry subsets x `MODEL_SPECS` grids); `--check-coverage` exits nonzero
  until every expected cell is complete.
- **Tamper/drift detection.** The canonical store is itself an implicit merge
  input, so a later merge can never silently overwrite an existing number: a
  changed value surfaces as a hard conflict listing both execution stamps.

## 8. Aggregate tables / bootstrap

- **Artifact.** Paper tables, retr-mCE, CIs and significance tests.
- **Verified by.** `docrobust.eval.bootstrap` (paired bootstrap, Holm
  correction, severity-trend tests, mCE bootstrap CIs) operates ONLY on the
  persisted matrices/per-query values — never on a GPU — and is deterministic
  given `seed` (single `np.random.default_rng`, fixed RNG consumption order,
  subsets in sorted-name order; macro-average convention, tested in
  `tests/test_bootstrap.py`).
- **Tamper/drift detection.** Re-running the aggregation from the merged
  matrices with the published seed reproduces every table value exactly; there
  is no nondeterministic step between matrix and table.

## 9. Execution-stamp field glossary and multi-pod merge policy

### 9.1 Execution stamp

Emitted by `docrobust.retrieval.matrices.execution_stamp()`; present as the
`execution` object on every results row (`runner.evaluate_group`) and every
matrix sidecar (`save_score_matrix` stamps an ambient one even for callers
that do not pass condition bounds, so no artifact is ever unattributed). All
keys are additive to the pre-existing row/sidecar schema.

| field | meaning | source | local value |
|---|---|---|---|
| `git_commit` | commit of the RUNNING code | `DOCROBUST_CODE_COMMIT` env verbatim (pod bootstrap sets it from the shipped code-tarball hash); else `git rev-parse HEAD`, suffixed `+dirty` when the tree has local modifications; else the `"unknown+dirty"` marker | HEAD sha (possibly `+dirty`) |
| `gpu_name` | CUDA device the condition was embedded on | `torch.cuda.get_device_name` when CUDA is available | `None` on CPU |
| `pod_id` | RunPod pod identity | `RUNPOD_POD_ID` env | `None` |
| `run_name` | HF-channel run directory (`_ops/runs/<run>/`) | `DOCROBUST_HF_RUN` env | `None` |
| `hostname` | machine name | `socket.gethostname()` | laptop name |
| `python` | interpreter version | `platform.python_version()` | e.g. `3.12.3` |
| `started_utc` | UTC ISO instant the condition's processing began | runner, per condition | set |
| `finished_utc` | UTC ISO instant the artifact was finalized (row build / matrix save) | runner / `save_score_matrix` | set |

Semantics worth stating in the appendix: env vars are re-read per stamp
(segmented pod processes may relaunch under a new run); rows for REUSED
matrices are never re-appended to `results.jsonl`, so every persisted row's
stamp describes the process that actually embedded its condition, while the
reused matrix keeps its original stamp in its sidecar; `git_commit` can never
silently claim a clean commit — an unprovable state is marked `+dirty` /
`unknown+dirty`.

### 9.2 Multi-pod merge policy (`scripts/merge_results.py`)

- **Dedup key:** `(model_id, subset, condition)` — one published number per
  key. (`model_id` is the row identity: the jina-v4 pair persists as
  `jinaai/jina-embeddings-v4#multi` / `#single`, so the two readouts never
  collide.)
- **Identical duplicates** — nDCG@5 within `1e-9` AND identical matrix
  content hash (SHA-256 over fp16 score bytes + shape/dtype + qid/docid
  orderings, container-independent) — collapse silently; the collapse is
  counted per input in the merge report.
- **Conflicting duplicates** — nDCG@5 differs beyond `1e-9`, or the matrix
  hashes differ (even with equal metrics) — are a HARD ERROR: both sides'
  execution stamps are printed, nothing is written to the canonical store,
  exit 1. A conflict is never resolved by silently picking one side.
- **Unverified collapses** — metrics agree but a matrix is missing on one
  side — collapse too but are counted separately
  (`rows_collapsed_unverified`), so the report shows exactly which numbers
  lack the bit-level check.
- **The store defends itself:** the existing canonical `results/` store is an
  implicit first input (re-merges are idempotent; disagreements with the
  store are conflicts).
- **Coverage:** the expected plan is derived from
  `retrieval.models.load_specs()` grids (full = clean + 12 core x 4 = 49;
  reduced = clean + 12 x {2,4} = 25; `ocr_bm25_tesseract` stays full as the
  retr-mCE denominator) over the 10 HF-backed registry subsets;
  `--check-coverage` exits 4 while any expected `(row x subset)` cell is
  incomplete. Rows outside the evaluated matrix (e.g. W5 gate models) are kept and
  flagged, never counted as coverage.
- **Partial-kill artifacts:** a matrix without a results row (pod killed
  between matrix persist and row append) is merged and reported
  (`matrices_without_rows`) — the row is recomputable from the fp16 scores;
  a row without a matrix is reported (`rows_without_matrices`) as a
  verification gap.

## 10. Known gaps (honest list, W6 launch state)

1. **Row-vs-matrix recomputation is not automated.** Metrics are bit-exactly
   recomputable from the matrices (link 6), but recomputing nDCG needs the
   qrels from the corpus export, which the pods' run dirs do not carry; the
   merge tool therefore cross-checks duplicate rows and duplicate matrices,
   not each single row against its own matrix. A post-merge audit script that
   loads the local corpora and re-derives every `metrics` object would close
   this.
2. **Stamps are self-reported, not attested.** `gpu_name`, `hostname`,
   `pod_id` and `DOCROBUST_CODE_COMMIT` are whatever the executing process
   says; there is no cryptographic attestation binding the stamp to the
   hardware or to the exact code bytes that ran. `git_commit` from the pod
   trusts the bootstrap's tarball-hash export.
3. **Pre-provenance rows.** Rows written before the execution stamp landed
   (the W5 ColSmol smoke rows in `results/results.jsonl`) carry `versions` +
   `ts` but no `execution` block; the merge tool falls back to those fields
   when reporting conflicts against them.
4. **Single-copy cells are hash-unverified by the merge.** The matrix content
   hash only detects tampering when two copies of a cell exist (pod overlap or
   store re-merge). Cells computed by exactly one pod rest on the sidecar +
   shard-lineage stamps and on recomputation (gap 1).
5. **Eval-only subsets** (`rvl_cdip`, `tobacco3482`) have no pinned upstream
   revision or corpus export; their provenance story (IDs + scores only)
   starts at link 4 and is out of scope for the corruption matrix.

### 10.1 2026-07-09 addendum: integrity is not validity (the jina smoke catch)

The matrix-w7 smoke run demonstrated the boundary of this document's chain:
`jina-embeddings-v4` pushed rows in which **every provenance link held** —
parseable rows, pod-distinct execution stamps, finite metrics, and nDCG@5
recomputed bit-exactly from the pushed fp16 matrices against local qrels —
while the *values themselves* were the random-guessing rate (clean tabfquad
nDCG@5 0.0395 vs ~0.95 on the public leaderboard; a vision-side embedding
degeneracy in the jina encode path, reproduced locally on the validated
stack). Consequence baked into
the protocol: `fleet.py --verify-smoke` now carries a **value-sanity check**
(`clean_sanity`: any neural row's clean nDCG@5 under 0.15 fails the gate as
NEAR-RANDOM; `ocr_*` rows exempt; corrupted-condition scores never floored).
Provenance verifies that numbers were *faithfully recorded*; the smoke value
gate is the complementary check that they were *worth recording*.
