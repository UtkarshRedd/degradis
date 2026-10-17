"""Merge N pods' results.jsonl files + matrices trees into the canonical store.

The 5-pod matrix fleet writes independent ``results.jsonl`` files and
``matrices/`` trees (pushed through the HF channel as
``_ops/runs/<run>/results/...``; downloaded and untarred locally). This tool
merges them LOSSLESSLY into the canonical ``results/`` store:

- DEDUP KEY: ``(model_id, subset, condition)`` — one published number per key.
- IDENTICAL duplicates (nDCG@5 within 1e-9 AND identical matrix content hash)
  collapse silently; the collapse is counted per input in the merge report.
- CONFLICTING duplicates (nDCG@5 differs beyond 1e-9, or the matrix content
  hashes differ) are a HARD ERROR: both rows' execution stamps (who/with
  what/on what/when — matrices.execution_stamp) are printed, nothing is
  written to the canonical results.jsonl, exit 1. A conflict is NEVER
  silently resolved by picking one side.
- Duplicates whose metrics agree but where a matrix is missing on one side
  cannot be hash-verified; they collapse too but are counted separately
  (``rows_collapsed_unverified``) so the report shows exactly which numbers
  lack the bit-level check.

Matrix content hash: SHA-256 over the fp16 score bytes + shape/dtype + the
qid/docid orderings — NOT over the .npz container bytes, so re-compression by
a different zlib/numpy build can never masquerade as a score change (and a
score change can never hide behind identical container framing).

SIDECAR-LESS MATRICES (npz-only segment tarballs; column-order resolution).
The pod segment push (matrix_pod.sh hf_push_segment_results) tars only
``*.npz`` files, so ~all segment-era matrices arrive WITHOUT their .json
sidecar (the sidecars exist on the pod volume but were never pushed). For
these the qid/docid orderings are RESOLVED, not read:

- with a .json sidecar: the sidecar's recorded orderings are authoritative
  (unchanged behavior);
- without one: qids = sorted qids and docids = SORTED docids of the local
  exported corpus (``--corpora-dir``), restricted exactly like the runner
  (queries whose gold pages exist). This is the pod-side truth: the runner
  sorts qids explicitly, and on the Linux pods the page iteration order
  coincides with the case-sensitive sorted docid order (the 2026-07-19 p4
  tarball audit reproduced pod-recorded results.jsonl nDCG@5 to 1e-9 under
  sorted order; the local Windows export order differs on shiftproject and
  infovqa, where recomputation under it produces garbage).

ANCHOR-VALIDATION GATE. Trust in the resolved order is never assumed: for
EVERY kept (model, subset, condition) cell whose matrix order was resolved
by rule AND whose results.jsonl row survived, nDCG@5 is recomputed from the
npz under the resolved order and must match the recorded row within 1e-9.
ANY mismatch aborts the merge (exit 5, nothing written) naming each failing
cell — a wrong order resolution can never silently reach the store. Resolved
cells with no surviving row ("unanchored") are counted and listed in the
report; their provenance class is disclosed on the synthesized artifacts.

Sidecar-less matrices copied into the canonical store get a SYNTHESIZED
sidecar (resolved orderings + ``column_order_provenance`` =
"resolved_sorted_docids" + synthesis stamp), so the store keeps its
npz+json invariant and re-merges hash identically (idempotent).

ROW SYNTHESIS (``--synthesize-rows``). A pod killed between matrix persist
and row append leaves matrices without rows. With this flag, after the
anchor gate passes, every kept matrix lacking a row gets one RECOMPUTED from
the fp16 scores under its (recorded or resolved) ordering: full metric set,
``origin`` block naming the recomputation and the column-order provenance,
and an execution stamp of the merging process marked
``recomputed_from_matrix``. Synthesized rows count toward coverage. Off by
default (existing merges are byte-identical without it).

The canonical store's existing results.jsonl + matrices tree are implicitly
the FIRST input (so re-merging is idempotent and the store can never be
silently overwritten with conflicting numbers); disable with
``--no-include-existing`` for a from-scratch merge into an empty directory.

MERGE REPORT (written to ``<out>/merge_report.json`` + printed): rows
in/out/collapsed/conflicts, per-input (per-pod) contribution table with the
pod_id/run_name sets observed in each input's execution stamps, rows without
matrices / matrices without rows (a pod killed between matrix persist and row
append leaves the latter; the row is recomputable from the matrix), and the
COVERAGE MATRIX: for every expected (result row x subset) cell — derived from
retrieval.models.load_specs() grids (full = clean + 12 core x 4 = 49;
reduced = clean + 12 x {2,4} = 25) over the 10 HF-backed registry subsets —
which conditions are present/missing. ``--check-coverage`` exits 4 if any
expected cell is incomplete (the fleet is not done until it exits 0).

Usage::

    python scripts/merge_results.py RUN_DIR [RUN_DIR ...] [--out results]
        [--check-coverage] [--dim-scan] [--subsets K ...] [--models K ...]
        [--no-include-existing] [--report PATH] [--wrapper-modules M ...]
        [--corpora-dir DIR] [--synthesize-rows]

Each RUN_DIR may be a directory holding ``results.jsonl`` (or
``results/results.jsonl``) and a ``matrices/`` (or ``results/matrices/``)
tree, or a direct path to a ``results.jsonl`` file (sibling ``matrices/``
tree picked up when present).

Exit codes: 0 = merged (coverage complete or not checked); 1 = conflicting
duplicates (nothing written); 2 = usage error; 4 = --check-coverage found
missing expected cells (merge output IS written — the merge itself is valid);
5 = anchor validation failed for a resolved-order matrix (nothing written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from docrobust.data.registry import SUBSETS  # noqa: E402
from docrobust.retrieval import models as model_registry  # noqa: E402
from docrobust.retrieval.matrices import execution_stamp, model_slug  # noqa: E402

EXIT_OK = 0
EXIT_CONFLICT = 1
EXIT_USAGE = 2
EXIT_COVERAGE = 4
EXIT_ANCHOR = 5

REPORT_SCHEMA = "docrobust.merge_report.v1"
NDCG_TOL = 1e-9  # beyond this, two rows for one key are CONFLICTING

# Column-order provenance classes stamped on matrices/rows (paper disclosure).
ORDER_SIDECAR = "sidecar"  # orderings read from the recorded .json sidecar
ORDER_RESOLVED = "resolved_sorted_docids"  # npz-only: sorted qids x sorted docids

DEFAULT_CORPORA_DIR = REPO_ROOT / "data_cache" / "corpora"

_CONDITION_SLUG_RE = re.compile(r"^(?P<name>.+)_s(?P<severity>[1-9]\d*)$")

Key = tuple[str, str, str]  # (model_id, subset, condition label)

# Subsets that can hold matrix cells: the 10 HF-backed registry subsets of the
# v1.0 grid, in registry order (eval-only placeholders have no corpus and no
# expected cells; the v1.1 hard-split subsets, registry ``grid="v1.1"``, are
# selected explicitly with --grid or --subsets and never pooled by default).
DEFAULT_SUBSETS = [
    key for key, spec in SUBSETS.items() if spec.hf_repo is not None and spec.grid == "v1.0"
]
GRID_CHOICES = ("v1.0", "v1.1", "all")  # mirror of scripts/run_matrix.py


def subsets_for_grid(grid: str) -> list[str]:
    """Subset keys with a corpus (HF-backed or generated) of one registry grid ("all" = every grid), registry order."""
    if grid not in GRID_CHOICES:
        raise ValueError(f"unknown grid {grid!r}; expected one of {GRID_CHOICES}")
    return [
        key
        for key, spec in SUBSETS.items()
        if spec.has_corpus and (grid == "all" or spec.grid == grid)
    ]

REDUCED_SEVERITIES = (2, 4)  # mirror of scripts/run_matrix.py (METHODS 4.3)


def _die(message: str) -> SystemExit:
    print(f"error: {message}", file=sys.stderr)
    return SystemExit(EXIT_USAGE)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass
class MatrixRef:
    npz_path: Path
    json_path: Path | None  # None: sidecar-less npz (orderings resolved by rule)
    rel: str  # path relative to the matrices root (copy destination)
    metadata: dict[str, Any]
    order_provenance: str = ORDER_SIDECAR  # ORDER_SIDECAR | ORDER_RESOLVED
    resolved_qids: list[str] | None = None  # set iff order_provenance == ORDER_RESOLVED
    resolved_docids: list[str] | None = None
    _hash: str | None = None

    @property
    def content_hash(self) -> str:
        if self._hash is None:
            if self.json_path is not None:
                self._hash = matrix_content_hash(self.npz_path, self.json_path)
            else:
                self._hash = _content_hash_parts(
                    self.load_scores(), self.resolved_qids, self.resolved_docids
                )
        return self._hash

    def load_scores(self) -> np.ndarray:
        with np.load(self.npz_path) as z:
            scores = z["scores"]
        if self.order_provenance == ORDER_RESOLVED:
            expected = (len(self.resolved_qids), len(self.resolved_docids))
            if scores.shape != expected:
                raise SystemExit(
                    f"error: {self.npz_path}: scores shape {tuple(scores.shape)} does not "
                    f"match the resolved orderings {expected} for "
                    f"{self.metadata.get('model_id')} x {self.metadata.get('subset_key')} x "
                    f"{self.metadata.get('condition')} — a sidecar-less matrix over a "
                    "truncated/differently-shaped corpus cannot be order-resolved; refusing "
                    "to guess"
                )
        return scores

    def orderings(self) -> tuple[list[str], list[str]]:
        """(qids, docids) — recorded (sidecar) or resolved (sorted rule)."""
        if self.json_path is not None:
            sidecar = json.loads(self.json_path.read_text(encoding="utf-8"))
            return sidecar["qids"], sidecar["docids"]
        return list(self.resolved_qids), list(self.resolved_docids)


@dataclass
class MergeInput:
    label: str
    results_path: Path | None
    matrices_root: Path | None
    rows: list[dict[str, Any]] = field(default_factory=list)
    matrices: dict[Key, MatrixRef] = field(default_factory=dict)
    # contribution accounting
    rows_kept: int = 0
    rows_collapsed: int = 0
    matrices_kept: int = 0
    matrices_collapsed: int = 0


def _content_hash_parts(scores: np.ndarray, qids: list[str], docids: list[str]) -> str:
    h = hashlib.sha256()
    h.update(str(scores.dtype).encode("utf-8"))
    h.update(str(scores.shape).encode("utf-8"))
    h.update(np.ascontiguousarray(scores).tobytes())
    h.update(b"\x1e")
    h.update("\x1f".join(qids).encode("utf-8"))
    h.update(b"\x1e")
    h.update("\x1f".join(docids).encode("utf-8"))
    return h.hexdigest()


def matrix_content_hash(npz_path: Path, json_path: Path) -> str:
    """SHA-256 of the score CONTENT (fp16 bytes + shape/dtype + id orderings).

    Deliberately not a hash of the .npz container: identical scores compressed
    by different numpy/zlib builds hash identically, and any score or ordering
    change is guaranteed to change the digest. A sidecar-less matrix hashed
    under its RESOLVED orderings therefore collapses with a sidecar-carrying
    copy of the same computation iff the sidecar records the same orderings.
    """
    with np.load(npz_path) as z:
        scores = z["scores"]
    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    return _content_hash_parts(scores, sidecar["qids"], sidecar["docids"])


# ---------------------------------------------------------------------------
# Column-order resolution for sidecar-less matrices
# ---------------------------------------------------------------------------
class OrderResolver:
    """Resolved orderings + qrels per subset from the local exported corpus.

    Replicates the runner's full-corpus restriction (runner._restrict with
    max_pages=None): qrels are filtered to docids present in the corpus,
    queries to those with at least one surviving gold. Orderings follow the
    RESOLUTION RULE for sidecar-less matrices: qids sorted (the runner always
    sorts), docids SORTED case-sensitively (the pod-side segment-era column
    order, audit-verified against pod-recorded rows to 1e-9).
    """

    def __init__(self, corpora_dir: Path) -> None:
        self.corpora_dir = Path(corpora_dir)
        self._cache: dict[str, tuple[list[str], list[str], dict[str, dict[str, int]]]] = {}

    def _load(self, subset_key: str) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
        if subset_key not in self._cache:
            from docrobust.retrieval.corpus import load_dataset_dir

            try:
                ds = load_dataset_dir(self.corpora_dir, subset_key)
            except Exception as exc:  # noqa: BLE001 — always loud, never guessed
                raise SystemExit(
                    f"error: cannot load the exported corpus for subset {subset_key!r} from "
                    f"{self.corpora_dir} ({exc}); it is required to resolve/validate "
                    "sidecar-less matrix orderings — export it or pass --corpora-dir"
                ) from exc
            docids = sorted(p.image_id for p in ds.pages)
            docset = set(docids)
            qrels = {
                qid: kept
                for qid, docs in ds.qrels.items()
                if (kept := {d: r for d, r in docs.items() if d in docset})
            }
            qids = sorted(q for q in ds.queries if q in qrels)
            self._cache[subset_key] = (qids, docids, qrels)
        return self._cache[subset_key]

    def resolved_ids(self, subset_key: str) -> tuple[list[str], list[str]]:
        qids, docids, _ = self._load(subset_key)
        return qids, docids

    def qrels(self, subset_key: str) -> dict[str, dict[str, int]]:
        return self._load(subset_key)[2]


def parse_condition_slug(slug: str) -> tuple[str, str | None, int | None]:
    """'clean' | '<corruption>_s<N>' -> (label, corruption, severity)."""
    if slug == "clean":
        return "clean", None, None
    match = _CONDITION_SLUG_RE.match(slug)
    if match is None:
        raise ValueError(f"unrecognized condition slug {slug!r}")
    name, severity = match.group("name"), int(match.group("severity"))
    import docrobust.corruptions  # noqa: F401 — registers the taxonomy
    from docrobust.corruptions import base as corr_base

    # control conditions (corruptions/control.py: clean_jpeg) are scored cells
    # too, but never part of a grid (_grid_labels) - only an expected plan names them
    if name not in set(corr_base.core_names()) | {"dim_scan"} | set(corr_base.control_names()):
        raise ValueError(f"condition slug {slug!r} names unknown corruption {name!r}")
    return f"{name}:{severity}", name, severity


def build_slug_map(
    inputs: list["MergeInput"], wrapper_modules: list[str] | None
) -> dict[str, str]:
    """model_slug -> model_id, from observed rows/sidecars + the registry.

    Sidecar-less matrices carry their model identity only in the (lossy)
    directory slug; it is reversed against ids seen in results rows, sidecar
    metadata already indexed, and the model registry (best effort). Ambiguity
    (two distinct ids mapping to one slug) is a hard error.
    """
    slug_map: dict[str, str] = {}

    def add(mid: str) -> None:
        slug = model_slug(mid)
        prev = slug_map.get(slug)
        if prev is not None and prev != mid:
            raise SystemExit(
                f"error: model slug {slug!r} is ambiguous ({prev!r} vs {mid!r}) — cannot "
                "attribute sidecar-less matrices by path"
            )
        slug_map[slug] = mid

    for inp in inputs:
        for row in inp.rows:
            add(row["model_id"])
        for ref in inp.matrices.values():
            add(ref.metadata["model_id"])
    try:
        for spec in model_registry.load_specs(wrapper_modules).values():
            for mid in expected_model_ids(spec):
                add(mid)
    except model_registry.ModelRegistryError:
        pass  # registry unavailable: rows/sidecars must cover the slugs
    return slug_map


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"error: {path}:{lineno}: unparseable results row: {exc}"
                ) from exc
            for field_name in ("model_id", "subset", "condition"):
                if not row.get(field_name):
                    raise SystemExit(
                        f"error: {path}:{lineno}: results row lacks {field_name!r} "
                        "(cannot form the dedup key)"
                    )
            rows.append(row)
    return rows


def _index_matrices(root: Path) -> dict[Key, MatrixRef]:
    """Index every sidecar-carrying matrix under a matrices root by dedup key.

    The key comes from the SIDECAR metadata (authoritative), not from path
    parsing — model slugs are lossy ('/' and ':' both map to '_'-ish forms).
    Sidecar-less npz files are indexed later by :func:`_index_sidecarless`
    (they need the cross-input slug map + the order resolver).
    """
    index: dict[Key, MatrixRef] = {}
    for json_path in sorted(root.rglob("*.json")):
        npz_path = json_path.with_suffix(".npz")
        if not npz_path.exists():
            continue  # sidecar without scores: not a matrix artifact
        try:
            sidecar = json.loads(json_path.read_text(encoding="utf-8"))
            md = sidecar["metadata"]
            key: Key = (md["model_id"], md["subset_key"], md["condition"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise SystemExit(
                f"error: {json_path}: unreadable matrix sidecar ({exc!r})"
            ) from exc
        if key in index:
            raise SystemExit(
                f"error: {root}: two matrices claim the same key {key}: "
                f"{index[key].json_path} and {json_path}"
            )
        index[key] = MatrixRef(
            npz_path=npz_path,
            json_path=json_path,
            rel=json_path.relative_to(root).with_suffix("").as_posix(),
            metadata=md,
        )
    return index


def _index_sidecarless(
    inp: "MergeInput", slug_map: dict[str, str], resolver: OrderResolver
) -> None:
    """Add every npz WITHOUT a .json sibling to ``inp.matrices`` (resolved order).

    Identity comes from the canonical matrices layout
    ``<model_slug>/<subset_key>/<condition_slug>.npz``; anything unparseable,
    an unknown subset/corruption, or an unresolvable model slug is a HARD
    ERROR — a matrix is never silently skipped or mis-attributed.
    """
    root = inp.matrices_root
    if root is None or not root.is_dir():
        return
    for npz_path in sorted(root.rglob("*.npz")):
        if npz_path.with_suffix(".json").exists():
            continue  # sidecar-carrying: already indexed authoritatively
        rel_parts = npz_path.relative_to(root).parts
        if len(rel_parts) != 3:
            raise SystemExit(
                f"error: {npz_path}: sidecar-less npz outside the canonical "
                "<model_slug>/<subset>/<condition>.npz layout — cannot attribute it"
            )
        slug, subset_key, cond_file = rel_parts
        if subset_key not in SUBSETS:
            raise SystemExit(
                f"error: {npz_path}: unknown subset {subset_key!r} in a sidecar-less "
                f"matrix path (known: {sorted(SUBSETS)})"
            )
        try:
            label, corruption, severity = parse_condition_slug(Path(cond_file).stem)
        except ValueError as exc:
            raise SystemExit(f"error: {npz_path}: {exc}") from exc
        model_id = slug_map.get(slug)
        if model_id is None:
            raise SystemExit(
                f"error: {npz_path}: cannot resolve model slug {slug!r} to a model_id "
                "(no results row, sidecar, or registry entry names it)"
            )
        key: Key = (model_id, subset_key, label)
        if key in inp.matrices:
            raise SystemExit(
                f"error: {root}: two matrices claim the same key {key}: "
                f"{inp.matrices[key].npz_path} and {npz_path}"
            )
        qids, docids = resolver.resolved_ids(subset_key)
        mtime = datetime.fromtimestamp(npz_path.stat().st_mtime, tz=timezone.utc)
        inp.matrices[key] = MatrixRef(
            npz_path=npz_path,
            json_path=None,
            rel=npz_path.relative_to(root).with_suffix("").as_posix(),
            metadata={
                "model_id": model_id,
                "subset_key": subset_key,
                "condition": label,
                "corruption": corruption,
                "severity": severity,
                "column_order_provenance": ORDER_RESOLVED,
                "npz_mtime_utc": mtime.isoformat(),
            },
            order_provenance=ORDER_RESOLVED,
            resolved_qids=list(qids),
            resolved_docids=list(docids),
        )


def resolve_input(raw: str) -> tuple[Path | None, Path | None]:
    """(results_path, matrices_root) for one CLI input (dir or .jsonl file)."""
    path = Path(raw)
    if path.is_file():
        results = path
        candidates = [path.parent / "matrices"]
    elif path.is_dir():
        results = next(
            (p for p in (path / "results.jsonl", path / "results" / "results.jsonl") if p.is_file()),
            None,
        )
        candidates = [path / "matrices", path / "results" / "matrices"]
    else:
        raise _die(f"input {raw!r} is neither a directory nor a results.jsonl file")
    matrices_root = next((c for c in candidates if c.is_dir()), None)
    if results is None and matrices_root is None:
        raise _die(
            f"input {raw!r} holds neither a results.jsonl nor a matrices/ tree "
            "(looked for results.jsonl, results/results.jsonl, matrices/, results/matrices/)"
        )
    return results, matrices_root


def load_input(label: str, results_path: Path | None, matrices_root: Path | None) -> MergeInput:
    inp = MergeInput(label=label, results_path=results_path, matrices_root=matrices_root)
    if results_path is not None and results_path.is_file():
        inp.rows = _load_rows(results_path)
    if matrices_root is not None and matrices_root.is_dir():
        inp.matrices = _index_matrices(matrices_root)
    return inp


# ---------------------------------------------------------------------------
# Merge core
# ---------------------------------------------------------------------------
@dataclass
class Conflict:
    key: Key
    kind: str  # "ndcg@5" | "matrix_hash" | "matrix_vs_store"
    detail: str
    kept_from: str
    dup_from: str
    kept_execution: dict[str, Any] | None
    dup_execution: dict[str, Any] | None

    def render(self) -> str:
        def _stamp(stamp: dict[str, Any] | None) -> str:
            if stamp is None:
                return "(no execution stamp — pre-provenance artifact)"
            return json.dumps(stamp, ensure_ascii=False)

        model_id, subset, condition = self.key
        return (
            f"CONFLICT [{self.kind}] {model_id} x {subset} x {condition}: {self.detail}\n"
            f"  kept  ({self.kept_from}): {_stamp(self.kept_execution)}\n"
            f"  other ({self.dup_from}): {_stamp(self.dup_execution)}"
        )


def _row_execution(row: dict[str, Any]) -> dict[str, Any] | None:
    exe = row.get("execution")
    if exe is None:
        # Pre-stamp rows: surface what identity the row does carry.
        fallback = {k: row.get(k) for k in ("ts", "versions") if row.get(k) is not None}
        return fallback or None
    return exe


def _matrix_execution(ref: MatrixRef | None) -> dict[str, Any] | None:
    if ref is None:
        return None
    exe = ref.metadata.get("execution")
    if exe is None:
        fallback = {
            k: ref.metadata.get(k)
            for k in (
                "created_at",
                "upstream_revision",
                "column_order_provenance",
                "npz_mtime_utc",
            )
            if ref.metadata.get(k) is not None
        }
        return fallback or None
    return exe


@dataclass
class MergeState:
    kept_rows: dict[Key, dict[str, Any]] = field(default_factory=dict)
    row_source: dict[Key, str] = field(default_factory=dict)  # key -> input label
    kept_matrices: dict[Key, MatrixRef] = field(default_factory=dict)
    matrix_source: dict[Key, str] = field(default_factory=dict)
    conflicts: list[Conflict] = field(default_factory=list)
    rows_in: int = 0
    rows_collapsed_identical: int = 0
    rows_collapsed_unverified: int = 0
    matrices_in: int = 0
    matrices_collapsed: int = 0
    rows_synthesized: list[Key] = field(default_factory=list)


def _row_key(row: dict[str, Any]) -> Key:
    return (row["model_id"], row["subset"], row["condition"])


def merge_inputs(inputs: list[MergeInput]) -> MergeState:
    state = MergeState()
    matrix_of: dict[Key, dict[str, MatrixRef]] = {}  # key -> {input label: ref}
    for inp in inputs:
        for key, ref in inp.matrices.items():
            matrix_of.setdefault(key, {})[inp.label] = ref

    # --- rows ---
    for inp in inputs:
        for row in inp.rows:
            state.rows_in += 1
            key = _row_key(row)
            if key not in state.kept_rows:
                state.kept_rows[key] = row
                state.row_source[key] = inp.label
                inp.rows_kept += 1
                continue
            kept = state.kept_rows[key]
            kept_label = state.row_source[key]
            # nDCG@5 identity within tolerance.
            kept_ndcg = (kept.get("metrics") or {}).get("ndcg@5")
            dup_ndcg = (row.get("metrics") or {}).get("ndcg@5")
            if (
                kept_ndcg is None
                or dup_ndcg is None
                or abs(float(kept_ndcg) - float(dup_ndcg)) > NDCG_TOL
            ):
                state.conflicts.append(
                    Conflict(
                        key=key,
                        kind="ndcg@5",
                        detail=f"nDCG@5 {kept_ndcg!r} vs {dup_ndcg!r} (tolerance {NDCG_TOL})",
                        kept_from=kept_label,
                        dup_from=inp.label,
                        kept_execution=_row_execution(kept),
                        dup_execution=_row_execution(row),
                    )
                )
                continue
            # Matrix content identity (bit-level), when both sides shipped one.
            kept_ref = matrix_of.get(key, {}).get(kept_label)
            dup_ref = matrix_of.get(key, {}).get(inp.label)
            if kept_ref is not None and dup_ref is not None:
                if kept_ref.content_hash != dup_ref.content_hash:
                    state.conflicts.append(
                        Conflict(
                            key=key,
                            kind="matrix_hash",
                            detail=(
                                f"matrix content hash {kept_ref.content_hash[:16]}... vs "
                                f"{dup_ref.content_hash[:16]}... (metrics agreed — the fp16 "
                                "evidence does not)"
                            ),
                            kept_from=kept_label,
                            dup_from=inp.label,
                            kept_execution=_matrix_execution(kept_ref),
                            dup_execution=_matrix_execution(dup_ref),
                        )
                    )
                    continue
                state.rows_collapsed_identical += 1
            else:
                # Metrics agree but at least one side has no matrix to verify
                # against: collapse, but count it as unverified (report-visible).
                state.rows_collapsed_unverified += 1
            inp.rows_collapsed += 1

    # --- matrices (first-seen wins; every later copy must be bit-identical) ---
    for inp in inputs:
        for key, ref in inp.matrices.items():
            state.matrices_in += 1
            if key not in state.kept_matrices:
                state.kept_matrices[key] = ref
                state.matrix_source[key] = inp.label
                inp.matrices_kept += 1
                continue
            kept_ref = state.kept_matrices[key]
            if kept_ref.content_hash != ref.content_hash:
                state.conflicts.append(
                    Conflict(
                        key=key,
                        kind="matrix_hash",
                        detail=(
                            f"matrix content hash {kept_ref.content_hash[:16]}... vs "
                            f"{ref.content_hash[:16]}..."
                        ),
                        kept_from=state.matrix_source[key],
                        dup_from=inp.label,
                        kept_execution=_matrix_execution(kept_ref),
                        dup_execution=_matrix_execution(ref),
                    )
                )
                continue
            state.matrices_collapsed += 1
            inp.matrices_collapsed += 1
    return state


# ---------------------------------------------------------------------------
# Anchor validation + row synthesis (resolved-order matrices)
# ---------------------------------------------------------------------------
def _recompute_metrics(
    ref: MatrixRef, qrels: dict[str, dict[str, int]]
) -> dict[str, float]:
    """Full metric row from the persisted fp16 scores (runner._metric_row).

    Uses the exact published-number semantics: fp16 scores cast to float64,
    run dict per matrices.run_from_matrix, docrobust.eval.metrics — so a
    recomputed value matching a pod-recorded row within 1e-9 is bit-level
    evidence the orderings are right.
    """
    from docrobust.eval import metrics as eval_metrics

    qids, docids = ref.orderings()
    scores = ref.load_scores().astype(np.float64)
    if scores.shape != (len(qids), len(docids)):
        raise SystemExit(
            f"error: {ref.npz_path}: scores shape {tuple(scores.shape)} != "
            f"({len(qids)}, {len(docids)}) from its orderings"
        )
    run = {qid: dict(zip(docids, scores[i].tolist())) for i, qid in enumerate(qids)}
    out: dict[str, float] = {}
    for k in (5, 10):
        _, out[f"ndcg@{k}"] = eval_metrics.ndcg_at_k(run, qrels, k)
    for k in (1, 5, 10):
        _, out[f"recall@{k}"] = eval_metrics.recall_at_k(run, qrels, k)
    _, out["mrr"] = eval_metrics.mrr_at_k(run, qrels, len(docids))
    return out


def validate_anchors(state: MergeState, resolver: OrderResolver) -> dict[str, Any]:
    """The ANCHOR-VALIDATION gate for resolved-order (sidecar-less) matrices.

    For every kept cell whose matrix order was resolved by rule AND whose
    results.jsonl row survived, recompute nDCG@5 from the npz under the
    resolved order; it must match the recorded row within NDCG_TOL (1e-9).
    Returns the report block; the caller aborts on any failure. Resolved
    cells without a surviving row cannot be anchored and are listed.
    """
    checked = 0
    failures: list[dict[str, Any]] = []
    unanchored: list[Key] = []
    for key in sorted(state.kept_matrices):
        ref = state.kept_matrices[key]
        if ref.order_provenance != ORDER_RESOLVED:
            continue  # recorded sidecar orderings need no rule validation
        row = state.kept_rows.get(key)
        if row is None:
            unanchored.append(key)
            continue
        recorded = (row.get("metrics") or {}).get("ndcg@5")
        recomputed = _recompute_metrics(ref, resolver.qrels(key[1]))["ndcg@5"]
        checked += 1
        if recorded is None or abs(float(recorded) - recomputed) > NDCG_TOL:
            failures.append(
                {
                    "key": list(key),
                    "recorded_ndcg5": recorded,
                    "recomputed_ndcg5": recomputed,
                    "npz_path": str(ref.npz_path),
                    "row_execution": _row_execution(row),
                }
            )
    return {
        "resolved_order_matrices": sum(
            1 for r in state.kept_matrices.values() if r.order_provenance == ORDER_RESOLVED
        ),
        "cells_checked": checked,
        "failures": failures,
        "unanchored_resolved_cells": [list(k) for k in unanchored],
    }


def synthesize_rows(state: MergeState, resolver: OrderResolver) -> None:
    """Recompute a results row for every kept matrix lacking one (--synthesize-rows).

    Runs ONLY after the anchor gate passed. Metrics come from the persisted
    fp16 scores under the matrix's recorded-or-resolved orderings; the row is
    explicitly marked as merge-recomputed (origin block + execution stamp
    flags) with its column-order provenance class, so the paper can disclose
    exactly which published numbers were recovered this way. Clean cells are
    synthesized first so relative robustness R has its denominator.
    """
    from docrobust.eval.robustness import relative_robustness

    missing = [k for k in state.kept_matrices if k not in state.kept_rows]
    # clean before corrupted per (model, subset); deterministic otherwise.
    missing.sort(key=lambda k: (k[0], k[1], k[2] != "clean", k[2]))
    for key in missing:
        model_id, subset_key, label = key
        ref = state.kept_matrices[key]
        metrics = _recompute_metrics(ref, resolver.qrels(subset_key))
        qids, docids = ref.orderings()
        clean_row = state.kept_rows.get((model_id, subset_key, "clean"))
        clean_ndcg5 = (clean_row.get("metrics") or {}).get("ndcg@5") if clean_row else None
        now_iso = datetime.now(timezone.utc).isoformat()
        stamp = execution_stamp(finished_utc=now_iso)
        stamp["recomputed_from_matrix"] = True
        stamp["column_order"] = ref.order_provenance
        row: dict[str, Any] = {
            "ts": now_iso,
            "model_id": model_id,
            "subset": subset_key,
            "condition": label,
            "corruption": ref.metadata.get("corruption"),
            "severity": ref.metadata.get("severity"),
            "n_queries": len(qids),
            "n_queries_dropped": None,
            "n_docs": len(docids),
            "source": ref.metadata.get("source"),
            "shard": ref.metadata.get("shard"),
            "metrics": metrics,
            "relative_robustness_ndcg5": (
                None
                if label == "clean" or clean_ndcg5 is None
                else relative_robustness(metrics["ndcg@5"], float(clean_ndcg5))
            ),
            "embed_seconds": None,
            "pages_per_second": None,
            "shared_encode_with": None,
            "vram_peak_gb": None,
            "batch_size": None,
            "scoring": ref.metadata.get("scoring"),
            "versions": None,
            # Provenance class: this number was RECOMPUTED at merge time from
            # the persisted fp16 matrix, not recorded by the producing pod.
            "origin": {
                "kind": "recomputed_from_matrix",
                "column_order": ref.order_provenance,
                "tool": "scripts/merge_results.py",
                "matrix_execution": _matrix_execution(ref),
            },
            "execution": stamp,
        }
        state.kept_rows[key] = row
        state.row_source[key] = "synthesized:merge"
        state.rows_synthesized.append(key)


# ---------------------------------------------------------------------------
# Coverage (expected plan from the model registry + subset registry)
# ---------------------------------------------------------------------------
def _grid_labels(grid: str, include_dim_scan: bool) -> list[str]:
    """Condition labels for a spec grid ('full' 49 / 'reduced' 25; METHODS 4.3)."""
    import docrobust.corruptions  # noqa: F401 — registers the taxonomy
    from docrobust.corruptions import base as corr_base

    severities = (
        REDUCED_SEVERITIES if grid == "reduced" else tuple(range(1, corr_base.N_SEVERITIES + 1))
    )
    labels = ["clean"]
    for name in corr_base.core_names():
        for severity in severities:
            labels.append(f"{name}:{severity}")
    if include_dim_scan:
        dim_severities = (
            REDUCED_SEVERITIES if grid == "reduced" else tuple(range(1, corr_base.N_SEVERITIES + 1))
        )
        labels.extend(f"dim_scan:{s}" for s in dim_severities)
    return labels


def expected_model_ids(spec: dict[str, Any]) -> list[str]:
    """results.jsonl / matrices model_id(s) a registry row is expected to produce.

    Mode-specific readout rows over a shared checkpoint (the jina-v4 pair:
    'encode_group' + 'modes', embedding_type naming the readout) persist under
    '<model_id>#<mode>' (multi_vector_v2.JinaV4View convention). A true 'dual'
    spec expands to one id per mode. Everything else persists under the spec's
    model_id verbatim.
    """
    mid = spec["model_id"]
    if spec["embedding_type"] == "dual" and spec.get("modes"):
        return [f"{mid}#{mode}" for mode in spec["modes"]]
    if spec.get("encode_group") and spec.get("modes") and spec["embedding_type"] in spec["modes"]:
        return [f"{mid}#{spec['embedding_type']}"]
    return [mid]


def expected_plan(
    *,
    subsets: list[str],
    include_dim_scan: bool,
    models: list[str] | None = None,
    wrapper_modules: list[str] | None = None,
) -> list[dict[str, Any]]:
    """One entry per expected (result row unit, subset) cell."""
    specs = model_registry.load_specs(wrapper_modules)
    if models is not None:
        unknown = [m for m in models if m not in specs]
        if unknown:
            raise _die(f"unknown --models entries {unknown}; known row keys: {sorted(specs)}")
        specs = {k: v for k, v in specs.items() if k in models}
    plan: list[dict[str, Any]] = []
    for key, spec in specs.items():
        labels = _grid_labels(spec.get("grid", "full"), include_dim_scan)
        for model_id in expected_model_ids(spec):
            for subset in subsets:
                plan.append(
                    {
                        "row_key": key,
                        "model_id": model_id,
                        "subset": subset,
                        "expected_conditions": labels,
                    }
                )
    return plan


EXPECTED_PLAN_SCHEMA = "degradis.expected_plan.v1"


def expected_plan_from_file(
    path: Path, wrapper_modules: list[str] | None = None
) -> list[dict[str, Any]]:
    """Coverage expectation from an explicit plan file (v1.1 campaigns).

    ``scripts/campaign_plan.py`` writes ``expected_plan.json`` = the union of
    every pod's phase-2 units: ``{"schema": ..., "rows": {row_key: {subset:
    [condition labels]}}}``. Campaign grids are per (row, subset) and not
    derivable from the registry (reduced visual grid + defocus s3 on D1, the
    OCR condition set), so the fleet is complete exactly when THIS plan is.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != EXPECTED_PLAN_SCHEMA:
        raise _die(f"--expected-plan {path}: schema {payload.get('schema')!r} != {EXPECTED_PLAN_SCHEMA!r}")
    specs = model_registry.load_specs(wrapper_modules)
    plan: list[dict[str, Any]] = []
    for row_key, subsets in (payload.get("rows") or {}).items():
        if row_key not in specs:
            raise _die(f"--expected-plan: unknown row key {row_key!r}; known: {sorted(specs)}")
        for model_id in expected_model_ids(specs[row_key]):
            for subset, labels in subsets.items():
                if subset not in SUBSETS:
                    raise _die(f"--expected-plan: unknown subset {subset!r}")
                plan.append({"row_key": row_key, "model_id": model_id, "subset": subset,
                             "expected_conditions": list(labels)})
    if not plan:
        raise _die(f"--expected-plan {path}: no cells")
    return plan


def coverage_report(state: MergeState, plan: list[dict[str, Any]]) -> dict[str, Any]:
    present: dict[tuple[str, str], set[str]] = {}
    for model_id, subset, condition in state.kept_rows:
        present.setdefault((model_id, subset), set()).add(condition)

    cells = []
    missing_total = 0
    complete_cells = 0
    expected_ids = set()
    for cell in plan:
        expected_ids.add(cell["model_id"])
        have = present.get((cell["model_id"], cell["subset"]), set())
        missing = [c for c in cell["expected_conditions"] if c not in have]
        missing_total += len(missing)
        if not missing:
            complete_cells += 1
        cells.append(
            {
                "row_key": cell["row_key"],
                "model_id": cell["model_id"],
                "subset": cell["subset"],
                "expected": len(cell["expected_conditions"]),
                "present": len(cell["expected_conditions"]) - len(missing),
                "missing": missing,
            }
        )
    unexpected = sorted({mid for mid, _ in present} - expected_ids)
    return {
        "expected_cells": len(cells),
        "complete_cells": complete_cells,
        "incomplete_cells": len(cells) - complete_cells,
        "missing_conditions_total": missing_total,
        "cells": cells,
        "unexpected_model_ids": unexpected,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sorted_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    def sort_key(row: dict[str, Any]):
        return (
            row["model_id"],
            row["subset"],
            row.get("corruption") or "",  # clean (None) first
            row.get("severity") or 0,
            row.get("ts") or "",
        )

    return sorted(rows, key=sort_key)


def _synthesized_sidecar(ref: MatrixRef) -> dict[str, Any]:
    """Store sidecar for a sidecar-less matrix: resolved orderings + provenance.

    Keeps the store's npz+json invariant. The recorded orderings ARE the
    resolved ones, so a later re-merge hashes the store copy identically to a
    fresh sidecar-less copy of the same npz (idempotent), and the provenance
    class stays visible in metadata.column_order_provenance.
    """
    scores = ref.load_scores()
    metadata = dict(ref.metadata)
    metadata.update(
        {
            "scores_dtype": str(scores.dtype),
            "n_queries": len(ref.resolved_qids),
            "n_docs": len(ref.resolved_docids),
            "sidecar_synthesized_by": "scripts/merge_results.py",
            "sidecar_synthesized_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    return {
        "qids": list(ref.resolved_qids),
        "docids": list(ref.resolved_docids),
        "metadata": metadata,
    }


def write_store(state: MergeState, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in _sorted_rows(state.kept_rows.values())]
    _atomic_write_text(out_dir / "results.jsonl", "\n".join(lines) + ("\n" if lines else ""))
    matrices_out = out_dir / "matrices"
    for key, ref in state.kept_matrices.items():
        dest_json = matrices_out / Path(ref.rel + ".json")
        dest_npz = matrices_out / Path(ref.rel + ".npz")
        if dest_npz.exists() and dest_json.exists():
            if dest_npz.resolve() == ref.npz_path.resolve():
                continue  # winner IS the store copy (implicit-existing input)
            if matrix_content_hash(dest_npz, dest_json) == ref.content_hash:
                continue  # already present, bit-identical content
            # A differing store copy would have been an implicit input and
            # therefore a conflict already; reaching here means the store was
            # excluded (--no-include-existing) yet holds different numbers.
            raise SystemExit(
                "error: refusing to overwrite existing store matrix "
                f"{dest_npz} with different content from {ref.npz_path} "
                "(re-run including the existing store so this surfaces as a "
                "regular conflict)"
            )
        dest_npz.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref.npz_path, dest_npz.with_suffix(".npz.tmp"))
        if ref.json_path is not None:
            shutil.copy2(ref.json_path, dest_json.with_suffix(".json.tmp"))
        else:  # sidecar-less input: the store still gets a full sidecar
            dest_json.with_suffix(".json.tmp").write_text(
                json.dumps(_synthesized_sidecar(ref), ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        os.replace(dest_npz.with_suffix(".npz.tmp"), dest_npz)
        os.replace(dest_json.with_suffix(".json.tmp"), dest_json)


def _identity_sets(inp: MergeInput) -> dict[str, list[str | None]]:
    pods: set[str | None] = set()
    runs: set[str | None] = set()
    for row in inp.rows:
        exe = row.get("execution") or {}
        pods.add(exe.get("pod_id"))
        runs.add(exe.get("run_name"))
    return {
        "pod_ids": sorted((p for p in pods if p is not None)) + ([None] if None in pods else []),
        "run_names": sorted((r for r in runs if r is not None)) + ([None] if None in runs else []),
    }


def build_report(
    inputs: list[MergeInput],
    state: MergeState,
    coverage: dict[str, Any] | None,
    anchor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows_without_matrices = sorted(
        list(key) for key in state.kept_rows if key not in state.kept_matrices
    )
    matrices_without_rows = sorted(
        list(key) for key in state.kept_matrices if key not in state.kept_rows
    )
    return {
        "schema": REPORT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [
            {
                "label": inp.label,
                "results_path": str(inp.results_path) if inp.results_path else None,
                "matrices_root": str(inp.matrices_root) if inp.matrices_root else None,
                "rows": len(inp.rows),
                "matrices": len(inp.matrices),
                "rows_contributed": inp.rows_kept,
                "rows_collapsed": inp.rows_collapsed,
                "matrices_contributed": inp.matrices_kept,
                "matrices_collapsed": inp.matrices_collapsed,
                **_identity_sets(inp),
            }
            for inp in inputs
        ],
        "rows_in": state.rows_in,
        "rows_out": len(state.kept_rows),
        "rows_collapsed_identical": state.rows_collapsed_identical,
        "rows_collapsed_unverified": state.rows_collapsed_unverified,
        "matrices_in": state.matrices_in,
        "matrices_out": len(state.kept_matrices),
        "matrices_collapsed": state.matrices_collapsed,
        "conflicts": [
            {
                "key": list(c.key),
                "kind": c.kind,
                "detail": c.detail,
                "kept_from": c.kept_from,
                "dup_from": c.dup_from,
                "kept_execution": c.kept_execution,
                "dup_execution": c.dup_execution,
            }
            for c in state.conflicts
        ],
        "rows_without_matrices": rows_without_matrices,
        "matrices_without_rows": matrices_without_rows,
        "rows_synthesized_from_matrices": [list(k) for k in state.rows_synthesized],
        "anchor_validation": anchor,
        "coverage": coverage,
    }


def print_summary(report: dict[str, Any]) -> None:
    print("=== merge_results summary ===")
    print(
        f"rows: {report['rows_in']} in -> {report['rows_out']} out "
        f"({report['rows_collapsed_identical']} identical collapsed, "
        f"{report['rows_collapsed_unverified']} collapsed without matrix verification, "
        f"{len(report['conflicts'])} conflicts)"
    )
    print(
        f"matrices: {report['matrices_in']} in -> {report['matrices_out']} out "
        f"({report['matrices_collapsed']} identical collapsed)"
    )
    print("per-input contribution:")
    header = (
        f"  {'input':<40} {'rows':>6} {'kept':>6} {'dup':>5} {'mats':>6} "
        f"{'kept':>6} {'dup':>5}  pod_ids / run_names"
    )
    print(header)
    for inp in report["inputs"]:
        ids = ",".join(str(p) for p in inp["pod_ids"]) or "-"
        runs = ",".join(str(r) for r in inp["run_names"]) or "-"
        print(
            f"  {inp['label']:<40} {inp['rows']:>6} {inp['rows_contributed']:>6} "
            f"{inp['rows_collapsed']:>5} {inp['matrices']:>6} "
            f"{inp['matrices_contributed']:>6} {inp['matrices_collapsed']:>5}  {ids} / {runs}"
        )
    if report["rows_without_matrices"]:
        print(f"rows without a merged matrix: {len(report['rows_without_matrices'])}")
    if report["matrices_without_rows"]:
        print(
            f"matrices without a results row (row recomputable from fp16 scores): "
            f"{len(report['matrices_without_rows'])}"
        )
    anchor = report.get("anchor_validation")
    if anchor and anchor["resolved_order_matrices"]:
        print(
            f"column order: {anchor['resolved_order_matrices']} sidecar-less matrices "
            f"resolved via SORTED docids; anchor validation recomputed "
            f"{anchor['cells_checked']} anchored cells (all within {NDCG_TOL}); "
            f"{len(anchor['unanchored_resolved_cells'])} resolved cells have no surviving "
            "row to anchor against (provenance class disclosed on the artifacts)"
        )
    if report["rows_synthesized_from_matrices"]:
        print(
            f"rows synthesized from matrices (--synthesize-rows, merge-recomputed, "
            f"origin-stamped): {len(report['rows_synthesized_from_matrices'])}"
        )
    cov = report.get("coverage")
    if cov:
        print(
            f"coverage: {cov['complete_cells']}/{cov['expected_cells']} (row x subset) cells "
            f"complete; {cov['missing_conditions_total']} expected conditions missing"
        )
        for cell in cov["cells"]:
            if cell["missing"]:
                shown = ", ".join(cell["missing"][:6])
                more = f" (+{len(cell['missing']) - 6} more)" if len(cell["missing"]) > 6 else ""
                print(
                    f"  MISSING {cell['row_key']} [{cell['model_id']}] x {cell['subset']}: "
                    f"{cell['present']}/{cell['expected']} — {shown}{more}"
                )
        if cov["unexpected_model_ids"]:
            print(
                "  outside the expected plan (kept, not counted): "
                + ", ".join(cov["unexpected_model_ids"])
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="pod run dirs (holding results.jsonl + matrices/) or results.jsonl paths",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results",
        help="canonical store directory (default: results/)",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="merge report path (default: <out>/merge_report.json)",
    )
    parser.add_argument(
        "--no-include-existing", action="store_true",
        help="do NOT treat the existing <out> store as an implicit first input",
    )
    parser.add_argument(
        "--check-coverage", action="store_true",
        help="exit 4 if any expected (row x subset) cell is missing conditions",
    )
    parser.add_argument(
        "--dim-scan", action="store_true",
        help="include the dim_scan x severities appendix arm in the expected plan",
    )
    parser.add_argument(
        "--subsets", nargs="+", default=None,
        help="subset keys for the coverage expectation (default: the HF-backed subsets of --grid)",
    )
    parser.add_argument(
        "--grid", choices=GRID_CHOICES, default="v1.0",
        help="registry grid --subsets defaults to: v1.0 (the frozen ten, default), "
        "v1.1 (the PS-D hard split) or all; ignored when --subsets is given",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="registry row keys for the coverage expectation (default: all rows)",
    )
    parser.add_argument(
        "--wrapper-modules", nargs="+", default=None,
        help="override the registry wrapper-module list (testing)",
    )
    parser.add_argument(
        "--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR,
        help="exported corpus root used to resolve/validate sidecar-less matrix "
        "orderings (default: data_cache/corpora)",
    )
    parser.add_argument(
        "--synthesize-rows", action="store_true",
        help="after the anchor gate passes, recompute a results row (origin-stamped) "
        "for every kept matrix that lacks one",
    )
    parser.add_argument(
        "--expected-plan", type=Path, default=None,
        help="coverage expectation from a campaign expected_plan.json (scripts/"
        "campaign_plan.py) instead of the registry grids; --subsets/--grid/--models/"
        "--dim-scan are then ignored for coverage",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.subsets is not None:
        unknown = [s for s in args.subsets if s not in SUBSETS]
        if unknown:
            raise _die(f"unknown --subsets entries {unknown}; known: {sorted(SUBSETS)}")
    subsets = args.subsets if args.subsets is not None else subsets_for_grid(args.grid)

    inputs: list[MergeInput] = []
    out_dir: Path = args.out
    if not args.no_include_existing:
        existing_results = out_dir / "results.jsonl"
        existing_matrices = out_dir / "matrices"
        if existing_results.is_file() or existing_matrices.is_dir():
            inputs.append(
                load_input(
                    f"existing:{out_dir}",
                    existing_results if existing_results.is_file() else None,
                    existing_matrices if existing_matrices.is_dir() else None,
                )
            )
    seen_paths: set[Path] = {p.results_path for p in inputs if p.results_path}
    for raw in args.inputs:
        results_path, matrices_root = resolve_input(raw)
        if results_path is not None and results_path.resolve() in {
            p.resolve() for p in seen_paths
        }:
            continue  # the canonical store passed explicitly AND implicitly
        if results_path is not None:
            seen_paths.add(results_path)
        inputs.append(load_input(raw, results_path, matrices_root))

    # Sidecar-less matrices: attributable only via the cross-input slug map
    # (rows + sidecars + registry), so index them after every input is loaded.
    resolver = OrderResolver(args.corpora_dir)
    slug_map = build_slug_map(inputs, args.wrapper_modules)
    for inp in inputs:
        _index_sidecarless(inp, slug_map, resolver)

    state = merge_inputs(inputs)

    # ANCHOR-VALIDATION GATE (resolved-order matrices vs surviving rows).
    # Skipped when conflicts exist: conflicted keys have no trustworthy single
    # matrix yet, and the conflict abort below takes precedence anyway.
    anchor = None
    if not state.conflicts:
        anchor = validate_anchors(state, resolver)
        if not anchor["failures"] and args.synthesize_rows:
            synthesize_rows(state, resolver)

    coverage = None
    try:
        if args.expected_plan is not None:
            plan = expected_plan_from_file(args.expected_plan, args.wrapper_modules)
        else:
            plan = expected_plan(
                subsets=subsets,
                include_dim_scan=args.dim_scan,
                models=args.models,
                wrapper_modules=args.wrapper_modules,
            )
        coverage = coverage_report(state, plan)
    except model_registry.ModelRegistryError as exc:
        if args.check_coverage:
            raise _die(f"--check-coverage needs the model registry: {exc}")
        print(f"[merge] coverage skipped (registry unavailable): {exc}", file=sys.stderr)

    report = build_report(inputs, state, coverage, anchor)
    report_path = args.report or (out_dir / "merge_report.json")

    if state.conflicts:
        print(
            f"error: {len(state.conflicts)} CONFLICTING duplicate(s) — refusing to merge; "
            "nothing was written to the canonical store. Resolve by inspecting the "
            "execution stamps below (never by deleting a side blindly):",
            file=sys.stderr,
        )
        for conflict in state.conflicts:
            print(conflict.render(), file=sys.stderr)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=1))
        print(f"[merge] conflict report written to {report_path}", file=sys.stderr)
        return EXIT_CONFLICT

    if anchor is not None and anchor["failures"]:
        print(
            f"error: ANCHOR VALIDATION FAILED for {len(anchor['failures'])} resolved-order "
            "cell(s) — the sorted-docid column-order resolution does NOT reproduce the "
            "pod-recorded rows; refusing to merge, nothing was written:",
            file=sys.stderr,
        )
        for failure in anchor["failures"]:
            model_id, subset, condition = failure["key"]
            print(
                f"  ANCHOR MISMATCH {model_id} x {subset} x {condition}: "
                f"recorded nDCG@5={failure['recorded_ndcg5']!r} vs recomputed "
                f"{failure['recomputed_ndcg5']!r} (tolerance {NDCG_TOL}) "
                f"[{failure['npz_path']}]",
                file=sys.stderr,
            )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=1))
        print(f"[merge] anchor-failure report written to {report_path}", file=sys.stderr)
        return EXIT_ANCHOR

    write_store(state, out_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(report_path, json.dumps(report, ensure_ascii=False, indent=1))
    print_summary(report)
    print(f"[merge] canonical store updated: {out_dir} (report: {report_path})")

    if args.check_coverage:
        assert coverage is not None  # _die'd above otherwise
        if coverage["incomplete_cells"]:
            print(
                f"[merge] --check-coverage: {coverage['incomplete_cells']} expected cell(s) "
                f"incomplete ({coverage['missing_conditions_total']} conditions missing) — exit 4",
                file=sys.stderr,
            )
            return EXIT_COVERAGE
        print("[merge] --check-coverage: every expected (row x subset) cell is complete")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
