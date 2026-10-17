"""Score-matrix persistence (METHODS section 4.8).

Per (model, subset, condition) the FULL query x doc score matrix is persisted
as float16 .npz plus a JSON sidecar carrying the qid/docid ordering and the
provenance metadata (model id, condition, corruption-code version, taxonomy
version, upstream HF revision, plus an :func:`execution_stamp` block: code
commit, GPU, pod/run identity, host, python, per-condition UTC timestamps —
docs/RESULTS_PROVENANCE.md). Everything downstream — metric recomputation
at any cutoff, paired bootstrap / permutation statistics, the H3 targeted-vs-
background re-composition — reads these matrices instead of touching a GPU.

Published-number contract: metrics are computed FROM the persisted float16
values (the runner casts to fp16 BEFORE scoring metrics), so anyone re-deriving
numbers from the released matrices reproduces them bit-exactly.

Layout under a matrices root (results/matrices by default):

    <model_slug>/<subset_key>/<condition_slug>.npz   # scores: (nq, nd) float16
    <model_slug>/<subset_key>/<condition_slug>.json  # {"qids", "docids", "metadata"}

where condition_slug is "clean" or "<corruption>_s<severity>" (the CLI's
"corruption:severity" spelling is not filesystem-safe on Windows). Writes are
atomic (tmp file + os.replace) so a killed run never leaves a truncated matrix
that later resumes as if complete.
"""

from __future__ import annotations

import functools
import io
import json
import os
import platform
import socket
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import docrobust
from docrobust.corruptions.base import N_SEVERITIES

TAXONOMY_VERSION = "1.0"  # configs/taxonomy.yaml (LOCKED 2026-07-02)
CORRUPTION_CODE_VERSION = docrobust.__version__  # 0.1.0

Run = dict[str, dict[str, float]]


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """clean (corruption=None) or a (corruption, severity) cell."""

    corruption: str | None
    severity: int | None

    def __post_init__(self) -> None:
        if (self.corruption is None) != (self.severity is None):
            raise ValueError("corruption and severity must both be set, or both None (clean)")
        if self.severity is not None and not 1 <= self.severity <= N_SEVERITIES:
            raise ValueError(f"severity must be in 1..{N_SEVERITIES}, got {self.severity}")

    @property
    def is_clean(self) -> bool:
        return self.corruption is None

    @property
    def label(self) -> str:
        """Human/CLI spelling: 'clean' or 'corruption:severity'."""
        return "clean" if self.is_clean else f"{self.corruption}:{self.severity}"

    @property
    def slug(self) -> str:
        """Filesystem-safe spelling: 'clean' or 'corruption_sN'."""
        return "clean" if self.is_clean else f"{self.corruption}_s{self.severity}"

    @classmethod
    def parse(cls, text: str) -> "Condition":
        """Parse 'clean' or 'corruption:severity' (CLI spelling)."""
        text = text.strip()
        if text == "clean":
            return cls(None, None)
        name, sep, sev = text.partition(":")
        if not sep or not name or not sev:
            raise ValueError(
                f"bad condition {text!r}: expected 'clean' or '<corruption>:<severity>'"
            )
        try:
            severity = int(sev)
        except ValueError:
            raise ValueError(f"bad condition {text!r}: severity must be an integer") from None
        return cls(name, severity)


CLEAN = Condition(None, None)


# ---------------------------------------------------------------------------
# Execution stamp (WHO computed it, WITH WHAT, ON WHAT, WHEN)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _git_commit_fallback() -> str:
    """Commit of the running code from git, cached once per process.

    ``git rev-parse HEAD`` on the repo containing this file, suffixed
    ``+dirty`` when the working tree has local modifications (an honestly
    unattributable state). ``"unknown+dirty"`` when git itself is unavailable
    — e.g. running from an unpacked code tarball WITHOUT the pod bootstrap's
    ``DOCROBUST_CODE_COMMIT`` export — so a stamp can never silently claim a
    clean commit it cannot prove.
    """
    repo_dir = str(Path(__file__).resolve().parent)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir, capture_output=True, text=True, timeout=30,
        )
        if head.returncode != 0 or not head.stdout.strip():
            return "unknown+dirty"
        commit = head.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir, capture_output=True, text=True, timeout=60,
        )
        if status.returncode != 0 or status.stdout.strip():
            return f"{commit}+dirty"
        return commit
    except (OSError, subprocess.SubprocessError):
        return "unknown+dirty"


def _gpu_name() -> str | None:
    """CUDA device name when a GPU is visible; None on CPU-only hosts."""
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(torch.cuda.current_device()))
    except Exception:  # noqa: BLE001 — stamping must never kill a run
        pass
    return None


def execution_stamp(
    *, started_utc: str | None = None, finished_utc: str | None = None
) -> dict[str, Any]:
    """The execution block stamped on every results row and matrix sidecar.

    Answers WHO computed a number, WITH WHAT code, ON WHAT hardware, WHEN:

    - ``git_commit``: ``DOCROBUST_CODE_COMMIT`` env verbatim when set (the pod
      bootstrap exports it from the shipped code-tarball hash), else
      ``git rev-parse HEAD`` (``+dirty``-suffixed on a modified tree), else
      the ``"unknown+dirty"`` marker;
    - ``gpu_name``: ``torch.cuda.get_device_name`` when CUDA is available;
    - ``pod_id``: ``RUNPOD_POD_ID`` env (None locally);
    - ``run_name``: ``DOCROBUST_HF_RUN`` env (the HF-channel run directory
      name; None outside a channel-managed run);
    - ``hostname`` / ``python``: ``socket.gethostname()`` /
      ``platform.python_version()``;
    - ``started_utc`` / ``finished_utc``: per-condition UTC ISO timestamps
      supplied by the caller (the runner passes the condition's wall-clock
      bounds; a bare ``save_score_matrix`` call stamps ``finished_utc`` only).

    Env vars are re-read on every call (segmented pod processes may be
    re-launched under a different run); only the git fallback is cached.
    All keys are ADDITIVE to the existing row/sidecar schema.
    """
    return {
        "git_commit": os.environ.get("DOCROBUST_CODE_COMMIT") or _git_commit_fallback(),
        "gpu_name": _gpu_name(),
        "pod_id": os.environ.get("RUNPOD_POD_ID") or None,
        "run_name": os.environ.get("DOCROBUST_HF_RUN") or None,
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "started_utc": started_utc,
        "finished_utc": finished_utc,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
@dataclass
class ScoreMatrix:
    scores: np.ndarray  # (n_queries, n_docs) float16
    qids: list[str]
    docids: list[str]
    metadata: dict[str, Any]


def model_slug(model_id: str) -> str:
    """Filesystem-safe model directory name ('vidore/colSmol-256M' -> 'vidore__colSmol-256M')."""
    return model_id.replace("/", "__").replace(":", "_")


def matrix_paths(
    matrices_dir: Path | str, model_id: str, subset_key: str, condition: Condition
) -> tuple[Path, Path]:
    base = Path(matrices_dir) / model_slug(model_id) / subset_key / condition.slug
    return base.with_suffix(".npz"), base.with_suffix(".json")


def matrix_exists(
    matrices_dir: Path | str, model_id: str, subset_key: str, condition: Condition
) -> bool:
    npz, sidecar = matrix_paths(matrices_dir, model_id, subset_key, condition)
    return npz.exists() and sidecar.exists()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_score_matrix(
    matrices_dir: Path | str,
    *,
    model_id: str,
    subset_key: str,
    condition: Condition,
    scores: np.ndarray,
    qids: list[str],
    docids: list[str],
    upstream_revision: str | None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Persist one (model, subset, condition) matrix; returns (npz_path, json_path).

    ``scores`` is cast to float16 for storage (values are validated finite
    first, so a silent fp16 overflow cannot corrupt the artifact).
    """
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape != (len(qids), len(docids)):
        raise ValueError(
            f"scores shape {scores.shape} != (n_queries={len(qids)}, n_docs={len(docids)})"
        )
    if len(set(qids)) != len(qids):
        raise ValueError("duplicate qids")
    if len(set(docids)) != len(docids):
        raise ValueError("duplicate docids")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contain non-finite values")
    with np.errstate(over="ignore"):  # overflow is detected and raised below
        fp16 = scores.astype(np.float16)
    if not np.all(np.isfinite(fp16)):
        raise ValueError("scores overflow float16 storage range")

    npz_path, json_path = matrix_paths(matrices_dir, model_id, subset_key, condition)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "model_id": model_id,
        "subset_key": subset_key,
        "condition": condition.label,
        "corruption": condition.corruption,
        "severity": condition.severity,
        "corruption_code_version": CORRUPTION_CODE_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "upstream_revision": upstream_revision,
        "scores_dtype": "float16",
        "n_queries": len(qids),
        "n_docs": len(docids),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra_metadata:
        overlap = set(extra_metadata) & set(metadata)
        if overlap:
            raise ValueError(f"extra_metadata may not override reserved keys: {sorted(overlap)}")
        metadata.update(dict(extra_metadata))
    # Every persisted matrix carries an execution stamp: the runner passes a
    # per-condition one (with started/finished bounds) via extra_metadata;
    # any other caller gets an ambient stamp so no artifact is ever unattributed.
    metadata.setdefault("execution", execution_stamp(finished_utc=metadata["created_at"]))

    buf = io.BytesIO()
    np.savez_compressed(buf, scores=fp16)
    _atomic_write_bytes(npz_path, buf.getvalue())
    sidecar = {"qids": list(qids), "docids": list(docids), "metadata": metadata}
    _atomic_write_bytes(
        json_path, json.dumps(sidecar, ensure_ascii=False, indent=1).encode("utf-8")
    )
    return npz_path, json_path


def load_score_matrix(
    matrices_dir: Path | str, model_id: str, subset_key: str, condition: Condition
) -> ScoreMatrix:
    npz_path, json_path = matrix_paths(matrices_dir, model_id, subset_key, condition)
    with np.load(npz_path) as z:
        scores = z["scores"]
    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    qids, docids = sidecar["qids"], sidecar["docids"]
    if scores.shape != (len(qids), len(docids)):
        raise ValueError(
            f"corrupt matrix {npz_path}: scores shape {scores.shape} != "
            f"({len(qids)}, {len(docids)}) from sidecar"
        )
    return ScoreMatrix(scores=scores, qids=qids, docids=docids, metadata=sidecar["metadata"])


def run_from_matrix(matrix: ScoreMatrix) -> Run:
    """{qid: {docid: float(score)}} for docrobust.eval.metrics."""
    scores = matrix.scores.astype(np.float64)
    return {
        qid: dict(zip(matrix.docids, scores[i].tolist()))
        for i, qid in enumerate(matrix.qids)
    }


def load_run(
    matrices_dir: Path | str, model_id: str, subset_key: str, condition: Condition
) -> Run:
    """Load a persisted matrix directly as an eval-ready run dict."""
    return run_from_matrix(load_score_matrix(matrices_dir, model_id, subset_key, condition))
