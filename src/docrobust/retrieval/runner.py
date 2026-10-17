"""Retrieval evaluation runner: embed -> score -> persist -> metrics.

Pipeline per METHODS section 4.8 (stream-embed, score immediately, persist the
full query x doc score matrix, discard embeddings):

1. queries are embedded ONCE per model (ViDoRe queries are text-only; corpus
   corruption never touches them);
2. per condition, corpus pages come from ONE of two sources, stamped on every
   results row and matrix ("source" key):
     - "shard" (benchmark-canonical): with a ShardSource, corrupted conditions
       decode the pre-built released q85 JPEGs (data_cache/shards_v1 layout).
       These are the pixels users evaluate on, and skipping on-the-fly
       corruption kills its +63-180% wall-clock tax (W5 gate). Consumption is
       manifest-verified per condition (all ids present, file sha256 checked)
       and the manifest's seed/checksum lineage digest is recorded;
     - "on_the_fly" (fallback, no ShardSource): pages are loaded clean from
       the exported corpus and corrupted via docrobust.data.loader.corrupt_page
       (canonical derive_seed(subset|image_id|corruption|severity) seeding);
   clean conditions always read the exported corpus PNGs ("clean_corpus").
   A persisted matrix computed under one source is never silently reused
   under the other (loud error; --overwrite or a fresh matrices dir);
3. the float32 score matrix is cast to float16 and PERSISTED FIRST; metrics
   (nDCG@5/10, Recall@1/5/10, MRR) are then computed from the fp16 values, so
   published numbers are bit-reproducible from the released matrices;
4. one JSON row per (model, subset, condition) is appended to
   results/results.jsonl. Every row AND matrix sidecar carries an
   ``execution`` block (matrices.execution_stamp: code commit via
   DOCROBUST_CODE_COMMIT / git, gpu_name, RUNPOD_POD_ID, DOCROBUST_HF_RUN,
   hostname, python, per-condition started/finished UTC) so any published
   number is traceable to WHO computed it, WITH WHAT, ON WHAT, WHEN
   (docs/RESULTS_PROVENANCE.md; scripts/merge_results.py relies on these
   stamps to attribute multi-pod duplicates).

SEGMENT-SAFETY NOTE (embedding-model leak budget). The W2-3 calibration run
was killed by a native-side memory leak (docTR 1.0.1 + torch 2.12.1: ~185 MB
commit per predictor call, gc-immune) and had to be re-run as --max-rows
segments under a restart loop. Embedding models may leak the same way, so this
runner is structured for segmented execution: ``max_conditions`` bounds how
many conditions are EMBEDDED in one process, and completed conditions are
skipped on restart because their persisted matrices act as checkpoints
(resume-safe by construction). A driver loop can therefore call the CLI
repeatedly with --max-conditions 1 until every condition's matrix exists,
restarting the process (and freeing any leaked native memory) between
segments.

GROUPED DUAL-WRITE (shared-encoder result rows, saves ~17-31 GPU-h on jina).
Some checkpoints produce SEVERAL result rows from one forward pass —
jina-embeddings-v4 emits a 128-d/token late-interaction view and a 2048-d
dense view together (``multi_vector_v2.JinaEmbeddingsV4Wrapper``, MODEL_SPECS
``encode_group='jina-v4'``). :func:`evaluate_group` runs such a group in ONE
pass per condition: per corpus batch the images are loaded/corrupted once and
handed to every view in order, so the wrapper's most-recent-batch dual cache
serves the companion view without a second forward; both score matrices (each
under its own ``matrices/<model_slug>/...`` tree, with per-row metadata and
result rows) are then persisted from that single pass.

Driver call pattern (the grid agent wires this; run_matrix.py is NOT changed
here): detect rows sharing a spec ``encode_group`` tag, build the shared views
with the spec's ``group_loader`` (e.g. ``load_jina_v4_dual``), and evaluate
them together::

    from docrobust.retrieval.multi_vector_v2 import load_jina_v4_dual

    views = load_jina_v4_dual()  # {"jina-v4-multi": view, "jina-v4-single": view}
    reports = evaluate_group(
        dataset,
        [views["jina-v4-multi"], views["jina-v4-single"]],
        conditions,
        matrices_dir=matrices_dir,
        results_path=results_path,
        batch_size=8,
    )

Group resume semantics: a condition is DONE only when every row's matrix
exists. A partial state (e.g. killed between the two matrix writes) resumes
correctly: persisted matrices stay untouched (checkpoint contract, same as
standalone runs), the condition is re-encoded ONCE, and only the missing
matrices are written from the fresh pass. ``max_conditions`` counts encode
passes (conditions), not matrices, so a grouped condition costs one budget
unit.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from docrobust.data.loader import corrupt_page
from docrobust.eval import metrics as eval_metrics
from docrobust.eval.robustness import relative_robustness
from docrobust.retrieval import matrices as mat
from docrobust.retrieval.base import Retriever, score_matrix
from docrobust.retrieval.corpus import (
    CorpusPage,
    RetrievalDataset,
    ShardPage,
    ShardSource,
    load_page_array,
    load_shard_page_array,
    shard_lineage,
)
from docrobust.retrieval.matrices import CLEAN, Condition

Run = dict[str, dict[str, float]]


@dataclass
class ConditionResult:
    condition: Condition
    row: dict[str, Any]
    reused_matrix: bool


@dataclass
class EvaluateReport:
    model_id: str
    subset_key: str
    results: list[ConditionResult] = field(default_factory=list)
    skipped_conditions: list[str] = field(default_factory=list)  # budget-exhausted
    n_queries_dropped: int = 0


def _restrict(
    dataset: RetrievalDataset, max_pages: int | None
) -> tuple[list[CorpusPage], dict[str, str], dict[str, dict[str, int]], int]:
    """Truncate the corpus and drop queries whose gold pages all fell out.

    With the full corpus nothing is dropped; in --max-pages smoke mode this
    keeps nDCG/Recall interpretable instead of zero-flooring gold-less queries.
    """
    pages = dataset.pages if max_pages is None else dataset.pages[:max_pages]
    docids = {p.image_id for p in pages}
    qrels = {
        qid: kept
        for qid, docs in dataset.qrels.items()
        if (kept := {d: r for d, r in docs.items() if d in docids})
    }
    queries = {qid: text for qid, text in dataset.queries.items() if qid in qrels}
    dropped = len(dataset.queries) - len(queries)
    return list(pages), queries, qrels, dropped


def _metric_row(run: Run, qrels: dict[str, dict[str, int]], n_docs: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in (5, 10):
        _, out[f"ndcg@{k}"] = eval_metrics.ndcg_at_k(run, qrels, k)
    for k in (1, 5, 10):
        _, out[f"recall@{k}"] = eval_metrics.recall_at_k(run, qrels, k)
    _, out["mrr"] = eval_metrics.mrr_at_k(run, qrels, n_docs)  # full depth == recip_rank
    return out


def _versions_block(retriever: Retriever, upstream_revision: str | None) -> dict[str, Any]:
    from importlib import metadata as ilmd

    def _v(pkg: str) -> str | None:
        try:
            return ilmd.version(pkg)
        except ilmd.PackageNotFoundError:
            return None

    return {
        "corruption_code_version": mat.CORRUPTION_CODE_VERSION,
        "taxonomy_version": mat.TAXONOMY_VERSION,
        "upstream_revision": upstream_revision,
        "model_revision": getattr(retriever, "loaded_revision", None),
        "torch": _v("torch"),
        "transformers": _v("transformers"),
        "colpali_engine": _v("colpali-engine"),
    }


def _cuda_peak_gb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 2**30, 3)
    except Exception:
        return None


def _cuda_reset_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _load_condition_page(subset_key: str, page: CorpusPage, condition: Condition):
    """Clean page, or the page corrupted on the fly (no-ShardSource fallback)."""
    arr = load_page_array(page)
    if not condition.is_clean:
        arr, _ = corrupt_page(
            subset_key, page.image_id, arr, condition.corruption, condition.severity
        )
    return arr


def _lazy(fn, *args):
    """Zero-arg loader (ocr_baselines ImageLike: invoked only on a cache miss)."""

    def load():
        return fn(*args)

    return load


def _embed_condition(
    retrievers: Sequence[Retriever],
    subset_key: str,
    pages: Sequence[CorpusPage],
    condition: Condition,
    batch_size: int,
    shard_pages: Sequence[ShardPage] | None = None,
) -> tuple[dict[str, list], float]:
    """Embed the (possibly corrupted) corpus; returns ({model_id: embs}, seconds).

    With ``shard_pages`` (same order as ``pages``) the pre-built released
    JPEGs are decoded (sha256-verified) instead of corrupting on the fly.

    Every corpus batch is loaded/corrupted ONCE and offered to each retriever
    IN ORDER: a shared-encoder group (jina-v4 views over one wrapper) pays a
    single underlying forward per batch — the companion view is served from
    the wrapper's most-recent-batch dual cache (multi_vector_v2 docstring).

    LAZY PAGES (v1.1 campaign, 2026-09-26): when EVERY retriever declares
    ``accepts_lazy_images = True`` (the OCR pipeline rows: their text cache
    invokes zero-arg callables only on cache misses, ocr_baselines
    ``ImageLike``), the batch holds loaders instead of decoded arrays. The
    BM25 rows need the whole condition corpus in ONE call; decoded, that is
    ~33 GB for D1's 2,942 pages at 1700x2200 - beyond a Community pod's
    ~38 GiB cgroup once the process overhead is added. A loader decodes the
    same bytes with the same verification, so texts and scores are unchanged.
    """
    embeddings: dict[str, list] = {r.model_id: [] for r in retrievers}
    lazy = bool(retrievers) and all(getattr(r, "accepts_lazy_images", False) for r in retrievers)
    t0 = time.perf_counter()
    for start in range(0, len(pages), batch_size):
        images = []
        if shard_pages is not None:
            for shard_page in shard_pages[start : start + batch_size]:
                if lazy:
                    images.append(_lazy(load_shard_page_array, shard_page))
                else:
                    images.append(load_shard_page_array(shard_page))
        else:
            for page in pages[start : start + batch_size]:
                if lazy:
                    images.append(_lazy(_load_condition_page, subset_key, page, condition))
                else:
                    images.append(_load_condition_page(subset_key, page, condition))
        for retriever in retrievers:
            embeddings[retriever.model_id].extend(
                retriever.embed_pages(images, batch_size=batch_size)
            )
    return embeddings, time.perf_counter() - t0


def _expected_source(condition: Condition, shard_source: ShardSource | None) -> str:
    """Which page-loading path a condition uses this run (stamped everywhere)."""
    if condition.is_clean:
        return "clean_corpus"
    return "shard" if shard_source is not None else "on_the_fly"


def evaluate(
    dataset: RetrievalDataset,
    retriever: Retriever,
    conditions: Sequence[Condition],
    *,
    matrices_dir: Path | str,
    results_path: Path | str | None,
    batch_size: int = 4,
    query_batch_size: int = 16,
    max_pages: int | None = None,
    max_conditions: int | None = None,
    overwrite: bool = False,
    progress: bool = False,
    shard_source: ShardSource | None = None,
) -> EvaluateReport:
    """Evaluate one (model, subset) over a list of conditions.

    Persists one fp16 score matrix per condition under ``matrices_dir`` and
    appends one JSON row per NEWLY COMPUTED condition to ``results_path``
    (already-persisted conditions are reloaded for metrics/R but not
    re-appended). ``max_conditions`` caps the number of conditions embedded in
    this process (segment-safety, module docstring); the remainder is listed
    in ``EvaluateReport.skipped_conditions``.

    With ``shard_source``, corrupted conditions read the pre-built released
    JPEGs (benchmark-canonical; manifest-verified per condition) instead of
    corrupting on the fly; clean still reads the exported corpus. Every row
    and matrix is stamped with the producing source, and a persisted matrix
    from the other source is refused rather than silently reused.

    This is the single-row spelling of :func:`evaluate_group` (a group of
    one); result rows sharing an encode pass (MODEL_SPECS ``encode_group``,
    e.g. the two jina-v4 views) should be run through ``evaluate_group``
    instead so one forward pass writes every row's matrix.
    """
    return evaluate_group(
        dataset,
        [retriever],
        conditions,
        matrices_dir=matrices_dir,
        results_path=results_path,
        batch_size=batch_size,
        query_batch_size=query_batch_size,
        max_pages=max_pages,
        max_conditions=max_conditions,
        overwrite=overwrite,
        progress=progress,
        shard_source=shard_source,
    )[0]


def evaluate_group(
    dataset: RetrievalDataset,
    retrievers: Sequence[Retriever],
    conditions: Sequence[Condition],
    *,
    matrices_dir: Path | str,
    results_path: Path | str | None,
    batch_size: int = 4,
    query_batch_size: int = 16,
    max_pages: int | None = None,
    max_conditions: int | None = None,
    overwrite: bool = False,
    progress: bool = False,
    shard_source: ShardSource | None = None,
) -> list[EvaluateReport]:
    """Evaluate several result rows sharing ONE encoder over the same conditions.

    Returns one :class:`EvaluateReport` per retriever, in input order. All of
    :func:`evaluate`'s semantics (persist-first fp16 metrics, source stamping,
    shard verification, resume-from-persisted-matrices) hold per row, plus:

    - ONE ENCODE PASS PER CONDITION: per corpus batch the images are loaded /
      corrupted once and handed to every retriever in order. Views over a
      shared dual-readout encoder (``JinaEmbeddingsV4Wrapper.multi`` /
      ``.single``) then pay a single forward per batch — the companion view is
      a cache hit — while each row still gets its own score matrix, matrix
      tree, metadata, and results row (module docstring, GROUPED DUAL-WRITE).
    - RESUME: a condition is DONE only when EVERY row's matrix exists. In a
      partial state the persisted matrices are kept (checkpoint contract; use
      ``overwrite`` to force recompute), the condition is re-encoded once, and
      only the missing matrices are written from the fresh pass.
    - BUDGET: ``max_conditions`` counts encode passes (conditions), not
      matrices — a grouped condition costs one unit.
    - TIMING: rows computed in a shared pass all carry that pass's wall-clock
      ``embed_seconds`` / ``pages_per_second`` (marginal cost of a companion
      row is ~0). Do NOT sum these across rows listed in each other's
      ``shared_encode_with`` stamp (results row + matrix metadata).
    """
    if not retrievers:
        raise ValueError("evaluate_group needs at least one retriever")
    model_ids = [r.model_id for r in retrievers]
    if len(set(model_ids)) != len(model_ids):
        raise ValueError(
            f"duplicate model_ids in retriever group {model_ids}: each result row "
            "needs its own matrices tree"
        )

    subset_key = dataset.subset_key
    pages, queries, qrels, n_dropped = _restrict(dataset, max_pages)
    if not queries:
        raise ValueError("no queries with gold pages in the (restricted) corpus")
    qids = sorted(queries)
    docids = [p.image_id for p in pages]

    reports = {
        mid: EvaluateReport(model_id=mid, subset_key=subset_key, n_queries_dropped=n_dropped)
        for mid in model_ids
    }

    # Clean first so relative robustness R is computable for corrupted rows in
    # the same pass; preserve caller order otherwise.
    ordered = sorted(conditions, key=lambda c: not c.is_clean)

    # Queries are embedded lazily, ONCE per retriever, only when a condition
    # actually embeds — a shared-encoder group pays one underlying forward for
    # all its views (same texts -> dual-cache hit for the companions).
    query_embs: dict[str, list] = {}

    def _query_embeddings(retriever: Retriever) -> list:
        if retriever.model_id not in query_embs:
            if progress:
                print(
                    f"[{retriever.model_id}] embedding {len(qids)} queries once ...", flush=True
                )
            query_embs[retriever.model_id] = retriever.embed_queries(
                [queries[q] for q in qids], batch_size=query_batch_size
            )
        return query_embs[retriever.model_id]

    embedded_count = 0
    # Seed R's denominators from previously persisted clean matrices (segmented
    # runs may compute clean and corrupted conditions in different processes).
    clean_ndcg5: dict[str, float] = {}
    if CLEAN not in ordered:
        for mid in model_ids:
            if not mat.matrix_exists(matrices_dir, mid, subset_key, CLEAN):
                continue
            clean_matrix = mat.load_score_matrix(matrices_dir, mid, subset_key, CLEAN)
            if clean_matrix.qids == qids and clean_matrix.docids == docids:
                clean_run = mat.run_from_matrix(clean_matrix)
                clean_ndcg5[mid] = _metric_row(clean_run, qrels, n_docs=len(docids))["ndcg@5"]

    for condition in ordered:
        # Execution provenance: one started stamp per condition (embed +
        # persist + metrics all fall inside these bounds); finished stamps are
        # taken at matrix-save / row-build time (docs/RESULTS_PROVENANCE.md).
        condition_started_utc = datetime.now(timezone.utc).isoformat()
        # Which rows still need this condition's matrix?
        missing = {
            mid: overwrite or not mat.matrix_exists(matrices_dir, mid, subset_key, condition)
            for mid in model_ids
        }
        condition_needs_embed = any(missing.values())
        if (
            condition_needs_embed
            and max_conditions is not None
            and embedded_count >= max_conditions
        ):
            for report in reports.values():
                report.skipped_conditions.append(condition.label)
            continue

        source = _expected_source(condition, shard_source)

        # Validate every already-persisted matrix BEFORE any encode work: a
        # wrong ordering/source must fail loudly, not after a burned GPU pass.
        persisted: dict[str, mat.ScoreMatrix] = {}
        for mid in model_ids:
            if missing[mid]:
                continue
            matrix = mat.load_score_matrix(matrices_dir, mid, subset_key, condition)
            if matrix.qids != qids or matrix.docids != docids:
                raise ValueError(
                    f"persisted matrix for {condition.label!r} ({mid}) has different qid/docid "
                    "ordering than the current corpus — use --overwrite or a fresh matrices dir"
                )
            # Pre-stamp matrices were only ever produced by the fallback path.
            persisted_source = matrix.metadata.get("source") or _expected_source(condition, None)
            if persisted_source != source:
                raise ValueError(
                    f"persisted matrix for {condition.label!r} ({mid}) was computed from source "
                    f"{persisted_source!r} but this run requests {source!r} — shard JPEGs are "
                    "the released artifact and their numbers are benchmark-canonical; use "
                    "--overwrite or a fresh matrices dir instead of mixing sources"
                )
            persisted[mid] = matrix

        shard_block_new: dict[str, Any] | None = None
        embed_seconds: float | None = None
        vram_peak: float | None = None
        fresh: dict[str, mat.ScoreMatrix] = {}
        shared_with: dict[str, list[str]] = {}
        if condition_needs_embed:
            embedding = [r for r in retrievers if missing[r.model_id]]
            embedding_ids = [r.model_id for r in embedding]
            shard_pages = None
            if shard_source is not None and not condition.is_clean:
                # VERIFY against the shard manifest BEFORE embedding: all ids
                # present for this (corruption, severity) or fail loudly.
                shard_pages = shard_source.condition_pages(
                    condition.corruption, condition.severity, [p.image_id for p in pages]
                )
                # Cite the manifest that actually supplied this condition:
                # compound-family conditions (dim_scan) come from the separate
                # extension tree and must reference ITS manifest, not the core
                # one (ShardSource.manifest_rel_for; main-tree conditions keep
                # the exact same spelling as before).
                shard_block_new = shard_lineage(
                    shard_source.manifest_rel_for(condition.corruption, condition.severity),
                    shard_pages,
                )
            for retriever in embedding:
                _query_embeddings(retriever)
            if progress:
                print(
                    f"[{' + '.join(embedding_ids)}] {subset_key}/{condition.label}: embedding "
                    f"{len(pages)} pages (source={source}) ...",
                    flush=True,
                )
            _cuda_reset_peak()
            doc_embs, embed_seconds = _embed_condition(
                embedding, subset_key, pages, condition, batch_size, shard_pages=shard_pages
            )
            # Persist EVERY row's matrix before appending any results row, so a
            # kill mid-condition leaves either matrices-without-rows (rows are
            # recomputable from the persisted fp16 values) or a partial matrix
            # set that the resume path finishes with one fresh pass.
            for retriever in embedding:
                mid = retriever.model_id
                scores = score_matrix(_query_embeddings(retriever), doc_embs[mid], retriever.scoring).numpy()
                doc_embs[mid] = None  # free this view's embeddings promptly
                shared_with[mid] = [m for m in embedding_ids if m != mid]
                extra_metadata: dict[str, Any] = {
                    "scoring": retriever.scoring,
                    "n_pages_embedded": len(pages),
                    "source": source,
                    "execution": mat.execution_stamp(
                        started_utc=condition_started_utc,
                        finished_utc=datetime.now(timezone.utc).isoformat(),
                    ),
                }
                if shared_with[mid]:
                    extra_metadata["shared_encode_with"] = shared_with[mid]
                if shard_block_new is not None:
                    extra_metadata["shard"] = shard_block_new
                mat.save_score_matrix(
                    matrices_dir,
                    model_id=mid,
                    subset_key=subset_key,
                    condition=condition,
                    scores=scores,
                    qids=qids,
                    docids=docids,
                    upstream_revision=dataset.upstream_revision,
                    extra_metadata=extra_metadata,
                )
            del doc_embs
            vram_peak = _cuda_peak_gb()
            for mid in embedding_ids:
                fresh[mid] = mat.load_score_matrix(matrices_dir, mid, subset_key, condition)
            embedded_count += 1

        for retriever in retrievers:
            mid = retriever.model_id
            reused = not missing[mid]
            if reused:
                matrix = persisted[mid]
                shard_block = matrix.metadata.get("shard")
                row_shared = matrix.metadata.get("shared_encode_with")
                row_embed_seconds = None
                row_vram = None
            else:
                matrix = fresh[mid]
                shard_block = shard_block_new
                row_shared = shared_with[mid] or None
                row_embed_seconds = embed_seconds
                row_vram = vram_peak

            # Metrics from the PERSISTED fp16 values (bit-reproducible from release).
            run = mat.run_from_matrix(matrix)
            metric_values = _metric_row(run, qrels, n_docs=len(docids))
            if condition.is_clean:
                clean_ndcg5[mid] = metric_values["ndcg@5"]

            row_ts = datetime.now(timezone.utc).isoformat()
            row: dict[str, Any] = {
                "ts": row_ts,
                "model_id": mid,
                "subset": subset_key,
                "condition": condition.label,
                "corruption": condition.corruption,
                "severity": condition.severity,
                "n_queries": len(qids),
                "n_queries_dropped": n_dropped,
                "n_docs": len(docids),
                "source": source,  # "shard" (canonical) / "on_the_fly" / "clean_corpus"
                "shard": shard_block,  # manifest + seed/checksum lineage digest, or None
                "metrics": metric_values,
                "relative_robustness_ndcg5": (
                    None
                    if condition.is_clean or mid not in clean_ndcg5
                    else relative_robustness(metric_values["ndcg@5"], clean_ndcg5[mid])
                ),
                # Shared-pass rows report the SHARED pass wall-clock (see
                # docstring TIMING note; shared_encode_with marks the partners).
                "embed_seconds": None if row_embed_seconds is None else round(row_embed_seconds, 2),
                "pages_per_second": (
                    None
                    if row_embed_seconds is None or row_embed_seconds <= 0
                    else round(len(pages) / row_embed_seconds, 3)
                ),
                "shared_encode_with": row_shared,
                "vram_peak_gb": row_vram,
                "batch_size": batch_size,
                "scoring": retriever.scoring,
                "versions": _versions_block(retriever, dataset.upstream_revision),
                # WHO/WITH WHAT/ON WHAT/WHEN for THIS process (matrices.
                # execution_stamp). Reused-matrix rows are never re-appended to
                # results.jsonl, so every PERSISTED row's stamp describes the
                # process that actually embedded its condition; the reused
                # matrix keeps its original stamp in the sidecar.
                "execution": mat.execution_stamp(
                    started_utc=condition_started_utc, finished_utc=row_ts
                ),
            }
            if not reused and results_path is not None:
                results_file = Path(results_path)
                results_file.parent.mkdir(parents=True, exist_ok=True)
                with results_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            reports[mid].results.append(
                ConditionResult(condition=condition, row=row, reused_matrix=reused)
            )
            if progress:
                nd5 = metric_values["ndcg@5"]
                speed = row["pages_per_second"]
                print(
                    f"[{mid}] {subset_key}/{condition.label}: nDCG@5={nd5:.4f}"
                    + (f"  ({speed} pages/s)" if speed else "  (reused matrix)"),
                    flush=True,
                )
    return [reports[mid] for mid in model_ids]
