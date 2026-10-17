"""Chunked shard builder: corrupt -> JPEG-encode -> manifest, continue-on-error.

Layout under out_dir (all components caller-controlled, path-safe ids required):
    <subset>/<corruption>/s<severity>/<image_id>.jpg
    <subset>/manifest.jsonl   (ManifestEntry fields + encoded byte size + file sha256)
    <subset>/failures.jsonl   (only written when cells failed)

Fault tolerance: per-cell try/except; every failure is recorded and the rest of
the grid still builds; IncompleteBuildError is raised AFTER the full pass if any
cell failed (fail loudly, no silent holes in the matrix).

Encode policy: JPEG q85-90 (ImageNet-C precedent; WEBP inverts on noise types).
Storage protocol is chunked generate -> upload -> delete; a free-disk guard
(BuildConfig.min_free_gb, default 40) aborts before anything is written.

Windows/spawn parallelism: ``max_workers > 1`` uses ProcessPoolExecutor with the
"spawn" context and the TOP-LEVEL ``_build_cell`` worker (picklable by reference;
spawned children re-import this module, which registers the corruption taxonomy
via the loader import chain). Scripts that call build_shard(max_workers>1) MUST
do so under ``if __name__ == "__main__":``. Determinism does not depend on the
worker count: seeding is per-cell (base.apply_corruption) and manifest rows are
written in submission order. Default is serial.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import logging
import multiprocessing as mp
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
from PIL import Image

from docrobust.corruptions import base
from docrobust.data import loader
from docrobust.data.registry import get_subset

_LOG = logging.getLogger(__name__)

#: Pages above this max dimension run IN-PROCESS during parallel builds
#: (matrix-w16 p4 OOM 2026-07-11: concurrent giant-page cells in workers
#: spiked past host RAM). Matches the certified oversized-page band floor.
GIANT_PAGE_MAX_DIM = 8500

_BAD_ID_PARTS = ("/", "\\", "..", ":")


class InsufficientDiskSpaceError(RuntimeError):
    """Free disk below BuildConfig.min_free_gb; nothing was written."""


class IncompleteBuildError(RuntimeError):
    """Some grid cells failed. Successful files + manifest are on disk; the
    failure rows are in failures.jsonl and on ``self.failures``."""

    def __init__(self, message: str, result: BuildResult, failures: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.result = result
        self.failures = failures


@dataclass(frozen=True)
class BuildConfig:
    min_free_gb: float = 40.0  # abort threshold for shutil.disk_usage free space
    chunk_images: int = 32  # images per submission wave (bounds peak memory when parallel)


@dataclass(frozen=True)
class BuildResult:
    subset: str
    out_dir: str
    manifest_path: str
    failures_path: str
    n_written: int
    n_failed: int


def _encode_jpeg(image: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _rel_path(subset: str, corruption: str, severity: int, image_id: str) -> str:
    return f"{subset}/{corruption}/s{severity}/{image_id}.jpg"


def _check_image_id(image_id: str) -> None:
    if not image_id or any(part in image_id for part in _BAD_ID_PARTS):
        raise ValueError(f"image_id {image_id!r} is not filesystem-safe (used as a path component)")


def _free_gb(path: Path) -> float:
    # Walk up to the nearest existing ancestor so the guard never creates anything.
    probe = path.resolve()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe).free / 2**30


def _build_cell(task: tuple[str, str, np.ndarray, str, int, str, int]) -> dict[str, Any]:
    """Corrupt + encode + write ONE grid cell. TOP-LEVEL for Windows spawn pickling.

    Returns {"ok": manifest_row} or {"err": failure_row}; never raises for
    per-cell corruption/encode errors (continue-on-error contract).
    """
    subset, image_id, image, corruption, severity, out_dir, quality = task
    # In-worker import (module-level import already ran, but spawn children hit
    # this fresh; keeps the dependency explicit for the spawn path).
    from docrobust.data import loader as _loader

    seed = base.derive_seed(subset, image_id, corruption, severity)
    try:
        out, entry = _loader.corrupt_page(subset, image_id, image, corruption, severity)
        data = _encode_jpeg(out, quality)
        path = Path(out_dir) / subset / corruption / f"s{severity}" / f"{image_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        row = entry.to_dict()
        row["bytes"] = len(data)
        row["file_sha256"] = hashlib.sha256(data).hexdigest()
        row["path"] = _rel_path(subset, corruption, severity, image_id)
        return {"ok": row}
    except Exception as exc:  # noqa: BLE001 — continue-on-error by design
        return {
            "err": {
                "dataset": subset,
                "image_id": image_id,
                "corruption": corruption,
                "severity": severity,
                "seed": seed,
                "error": repr(exc),
            }
        }


def _iter_tasks(
    subset_key: str,
    images: Iterable[tuple[str, loader.ImageLike]],
    corruptions: Sequence[str],
    severities: Sequence[int],
    out_dir: str,
    jpeg_quality: int,
) -> Iterator[tuple[str, str, np.ndarray, str, int, str, int]]:
    for image_id, image in images:
        _check_image_id(image_id)
        arr = loader.as_array(image)  # coerce once per image, not per cell
        for corruption in corruptions:
            for severity in severities:
                yield (subset_key, image_id, arr, corruption, severity, out_dir, jpeg_quality)


def build_shard(
    subset_key: str,
    images: Iterable[tuple[str, loader.ImageLike]],
    corruptions: Sequence[str],
    severities: Sequence[int],
    out_dir: str | os.PathLike[str],
    *,
    jpeg_quality: int = 90,
    max_workers: int = 1,
    config: BuildConfig | None = None,
    worker_initializer: Callable[[], None] | None = None,
) -> BuildResult:
    """Build the corrupted-JPEG shard for one subset over corruptions x severities.

    ``images`` yields (image_id, RGB uint8 array | PIL image); may be lazy — it is
    consumed once, in chunks of ``config.chunk_images``. Rebuild into the same
    out_dir overwrites manifest/files (byte-identical given identical inputs).
    ``worker_initializer`` runs once per spawned worker (registry extension hooks).
    Raises IncompleteBuildError after the full pass if any cell failed.
    """
    config = config or BuildConfig()
    get_subset(subset_key)  # fail fast on typo'd subset keys
    for s in severities:
        if not 1 <= int(s) <= base.N_SEVERITIES:
            raise ValueError(f"severity must be in 1..{base.N_SEVERITIES}, got {s}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    out_root = Path(out_dir)
    free = _free_gb(out_root)
    if free < config.min_free_gb:
        raise InsufficientDiskSpaceError(
            f"{free:.1f} GB free at {out_root}, below min_free_gb={config.min_free_gb}; "
            "nothing written (chunked generate->upload->delete protocol assumed)"
        )
    if not os.environ.get("HF_HOME"):
        _LOG.warning(
            "HF_HOME is not set; the HF cache will land on the default drive — "
            "set it before large builds (storage protocol, Amendments §7.4)"
        )

    shard_dir = out_root / subset_key
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shard_dir / "manifest.jsonl"
    failures_path = shard_dir / "failures.jsonl"
    failures_path.unlink(missing_ok=True)  # never leave a stale failure file on a clean rebuild

    tasks = _iter_tasks(subset_key, images, corruptions, severities, str(out_root), jpeg_quality)
    chunk_cells = max(1, config.chunk_images) * max(1, len(corruptions) * len(severities))

    n_written = 0
    failures: list[dict[str, Any]] = []
    # MANIFEST-LAST discipline (matrix-w14/w16 incidents 2026-07-10): the
    # manifest is the downstream completion sentinel (matrix_pod.sh skips a
    # subset when it exists), so it must never exist for an interrupted
    # build. Stream rows to a .partial file and rename only on a clean pass -
    # a killed build then self-heals by rebuilding on the next run instead of
    # masquerading as complete (the exact trap behind the restart playbook).
    partial_path = shard_dir / "manifest.jsonl.partial"
    manifest_path.unlink(missing_ok=True)
    with open(partial_path, "w", encoding="utf-8", newline="\n") as manifest:

        def _consume(results: Iterable[dict[str, Any]]) -> None:
            nonlocal n_written
            for res in results:
                if "ok" in res:
                    manifest.write(json.dumps(res["ok"], ensure_ascii=False) + "\n")
                    n_written += 1
                else:
                    failures.append(res["err"])

        if max_workers == 1:
            _consume(_build_cell(t) for t in tasks)
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=max_workers, mp_context=ctx, initializer=worker_initializer
            ) as pool:
                while chunk := list(itertools.islice(tasks, chunk_cells)):
                    # GIANT-PAGE RAM guard (matrix-w16 p4 OOM 2026-07-11):
                    # oversized pages decode to 200-500MB arrays; shipping
                    # several to workers concurrently (pickle buffers + the
                    # corruption fallbacks' copies) spiked past host RAM and
                    # the kernel killed a worker (BrokenProcessPool). Giant
                    # cells run IN-PROCESS (zero pickling, one at a time);
                    # normal cells keep full pool parallelism. Results are
                    # consumed in original chunk order, so the manifest stays
                    # byte-deterministic.
                    slots: list[Any] = []
                    for t in chunk:
                        h, w = t[2].shape[:2]
                        if max(h, w) > GIANT_PAGE_MAX_DIM:
                            slots.append(("inline", t))
                        else:
                            slots.append(("future", pool.submit(_build_cell, t)))
                    _consume(
                        _build_cell(payload) if kind == "inline" else payload.result()
                        for kind, payload in slots
                    )
    if not failures:
        os.replace(partial_path, manifest_path)

    result = BuildResult(
        subset=subset_key,
        out_dir=str(out_root),
        # On failure the rows stay in the .partial file (forensics); the real
        # manifest name is reserved for COMPLETE builds only - it is the
        # downstream completion sentinel.
        manifest_path=str(manifest_path if not failures else partial_path),
        failures_path=str(failures_path),
        n_written=n_written,
        n_failed=len(failures),
    )
    if failures:
        with open(failures_path, "w", encoding="utf-8", newline="\n") as fh:
            for row in failures:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        raise IncompleteBuildError(
            f"{len(failures)} of {n_written + len(failures)} cells failed for "
            f"{subset_key!r}; see {failures_path}",
            result,
            failures,
        )
    return result
