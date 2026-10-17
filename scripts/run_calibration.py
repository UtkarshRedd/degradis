"""Checkpointed W2-3 severity-calibration runner (the long-run workhorse).

Sweeps the calibration corpus (7 ViDoRe subsets x 25 pages by default) over the
full corruption registry (13 types x severities 1..4) and appends one JSON line
per (subset, image_id, corruption, severity) cell to calibration_raw.jsonl:

    {"subset", "image_id", "corruption", "severity",
     "ssim", "ms_ssim", "cer", "ocr_engine", "ts"}

Semantics: ``cer`` is jiwer.cer(OCR(clean), OCR(corrupted)) on whitespace-
normalized text — the pseudo-reference delta-CER (clean baseline == 0 by
construction, METHODS section 4.5); null when --ocr none or the clean OCR text
is empty. OCR uses the pinned HELD-OUT engine (docTR; never a baseline engine).

Resume-safe: existing (subset, image_id, corruption, severity) keys in
calibration_raw.jsonl are skipped on restart, and clean-page OCR is computed
once per page and cached in ocr_clean.jsonl (also append-only/resumable; a torn
final line from a killed run is ignored and recomputed). Seeding is the
canonical loader convention: derive_seed(subset_key|image_id|corruption|
severity) via apply_corruption(dataset=subset_key, image_id=...).

At the end the raw rows are aggregated to calibration_table.csv (per corruption
x severity: n, ssim mean/std, ms_ssim mean/std, cer mean/std) and a summary is
printed.

Usage:
  python scripts/run_calibration.py --estimate-only
  python scripts/run_calibration.py                       # full ~1-3 h run
  python scripts/run_calibration.py --pages-per-subset 2 --types brightness contrast \
      --severities 1 4 --out-dir /tmp/mini                # mini-run
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import jiwer
import numpy as np

import docrobust.corruptions as corruptions_pkg  # noqa: F401 — registers the taxonomy
from docrobust.calibration.covariates import (
    DocTRBackend,
    OCRUnavailable,
    _normalize,
    ms_ssim_to_clean,
    ssim_to_clean,
)
from docrobust.calibration.table import load_page
from docrobust.corruptions.base import N_SEVERITIES, apply_corruption

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = REPO_ROOT / "data_cache" / "calibration_pages"
DEFAULT_OUT = REPO_ROOT / "docs" / "calibration"

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")

RAW_NAME = "calibration_raw.jsonl"
CLEAN_OCR_NAME = "ocr_clean.jsonl"
TABLE_NAME = "calibration_table.csv"

TABLE_FIELDS = (
    "corruption",
    "severity",
    "n",
    "ssim_mean",
    "ssim_std",
    "ms_ssim_mean",
    "ms_ssim_std",
    "cer_mean",
    "cer_std",
    "n_cer",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _batches(seq: Sequence, size: int) -> Iterable[Sequence]:
    for start in range(0, len(seq), size):
        yield seq[start : start + size]


# --- corpus ---


def read_manifest(corpus_dir: Path) -> dict[str, list[str]]:
    """subset_key -> image_ids in manifest order."""
    mpath = corpus_dir / "manifest.csv"
    if not mpath.exists():
        raise FileNotFoundError(f"no manifest.csv in {corpus_dir}")
    groups: dict[str, list[str]] = {}
    with mpath.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            groups.setdefault(row["subset_key"], []).append(row["image_id"])
    if not groups:
        raise ValueError(f"manifest.csv in {corpus_dir} has no rows")
    return groups


def resolve_page_path(corpus_dir: Path, subset: str, image_id: str) -> Path:
    for suffix in _IMAGE_SUFFIXES:
        p = corpus_dir / subset / f"{image_id}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"page image {subset}/{image_id} not found under {corpus_dir}")


def build_page_list(corpus_dir: Path, pages_per_subset: int) -> list[tuple[str, str, Path]]:
    """[(subset, image_id, path)] — subsets sorted, pages in manifest order."""
    groups = read_manifest(corpus_dir)
    pages: list[tuple[str, str, Path]] = []
    for subset in sorted(groups):
        for image_id in groups[subset][:pages_per_subset]:
            pages.append((subset, image_id, resolve_page_path(corpus_dir, subset, image_id)))
    return pages


# --- resume-safe JSONL state ---


def _iter_jsonl(path: Path) -> Iterable[dict]:
    """Yield parsed rows, silently dropping a torn (killed-mid-write) tail line."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue  # torn tail from a killed run: recomputed on resume


def load_done_keys(raw_path: Path) -> set[tuple[str, str, str, int]]:
    return {
        (d["subset"], d["image_id"], d["corruption"], int(d["severity"]))
        for d in _iter_jsonl(raw_path)
    }


def load_clean_texts(clean_path: Path) -> dict[tuple[str, str], str]:
    return {(d["subset"], d["image_id"]): d["text"] for d in _iter_jsonl(clean_path)}


# --- OCR / metrics ---


def _cell_cer(ref_normalized: str | None, corrupted_text: str | None) -> float | None:
    """Pseudo-reference delta-CER for one cell; None when unscorable."""
    if not ref_normalized or corrupted_text is None:
        return None
    return float(jiwer.cer(reference=ref_normalized, hypothesis=_normalize(corrupted_text)))


def ensure_clean_ocr(
    page_list: list[tuple[str, str, Path]],
    backend: DocTRBackend,
    clean_path: Path,
) -> dict[tuple[str, str], str]:
    """Clean-page OCR, computed once per page and cached in ocr_clean.jsonl."""
    clean_texts = load_clean_texts(clean_path)
    missing = [(s, i, p) for (s, i, p) in page_list if (s, i) not in clean_texts]
    if not missing:
        print(f"[clean-ocr] all {len(page_list)} clean pages cached in {clean_path.name}")
        return clean_texts
    print(f"[clean-ocr] {len(missing)} of {len(page_list)} clean pages to OCR")
    t0 = time.monotonic()
    n_done = 0
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    with clean_path.open("a", encoding="utf-8") as fh:
        for chunk in _batches(missing, backend.batch_size):
            texts = backend.read_texts([load_page(p) for _, _, p in chunk])
            for (subset, image_id, _), text in zip(chunk, texts):
                clean_texts[(subset, image_id)] = text
                fh.write(
                    json.dumps(
                        {
                            "subset": subset,
                            "image_id": image_id,
                            "text": text,
                            "ocr_engine": backend.name,
                            "ts": _now_iso(),
                        }
                    )
                    + "\n"
                )
            fh.flush()
            n_done += len(chunk)
            elapsed = time.monotonic() - t0
            rate = n_done / elapsed * 60.0 if elapsed > 0 else float("inf")
            eta_min = (len(missing) - n_done) / rate if rate > 0 else float("inf")
            print(
                f"[clean-ocr] {n_done}/{len(missing)} pages | {rate:.1f} pages/min | ETA {eta_min:.1f} min"
            )
    print(f"[ocr] doctr device: {backend.device}")
    return clean_texts


# --- aggregation ---


def aggregate(raw_path: Path, table_path: Path) -> list[dict]:
    """Aggregate calibration_raw.jsonl to per (corruption, severity) stats."""
    groups: dict[tuple[str, int], dict[str, list]] = {}
    engines: dict[tuple[str, int], set] = {}
    for d in _iter_jsonl(raw_path):
        key = (d["corruption"], int(d["severity"]))
        g = groups.setdefault(key, {"ssim": [], "ms_ssim": [], "cer": []})
        g["ssim"].append(float(d["ssim"]))
        g["ms_ssim"].append(float(d["ms_ssim"]))
        if d.get("cer") is not None:
            g["cer"].append(float(d["cer"]))
        engines.setdefault(key, set()).add(d.get("ocr_engine"))

    rows: list[dict] = []
    for corruption, severity in sorted(groups):
        g = groups[(corruption, severity)]
        cer = g["cer"]
        rows.append(
            {
                "corruption": corruption,
                "severity": severity,
                "n": len(g["ssim"]),
                "ssim_mean": float(np.mean(g["ssim"])),
                "ssim_std": float(np.std(g["ssim"])),  # population std (descriptive)
                "ms_ssim_mean": float(np.mean(g["ms_ssim"])),
                "ms_ssim_std": float(np.std(g["ms_ssim"])),
                "cer_mean": float(np.mean(cer)) if cer else None,
                "cer_std": float(np.std(cer)) if cer else None,
                "n_cer": len(cer),
            }
        )

    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row[k] is None else row[k]) for k in TABLE_FIELDS})
    return rows


def print_summary(rows: list[dict]) -> None:
    print(f"\n{'corruption':<18} {'sev':>3} {'n':>5} {'ssim':>14} {'ms_ssim':>14} {'cer':>14}")
    for r in rows:
        ssim = f"{r['ssim_mean']:.4f}+-{r['ssim_std']:.4f}"
        ms = f"{r['ms_ssim_mean']:.4f}+-{r['ms_ssim_std']:.4f}"
        cer = f"{r['cer_mean']:.4f}+-{r['cer_std']:.4f}" if r["cer_mean"] is not None else "-"
        print(f"{r['corruption']:<18} {r['severity']:>3} {r['n']:>5} {ssim:>14} {ms:>14} {cer:>14}")


# --- estimate-only mode ---


def run_estimate(
    page_list: list[tuple[str, str, Path]],
    backend: DocTRBackend | None,
    pages_per_subset: int,
    n_subsets: int,
) -> int:
    """Measure per-row cost on 2 pages x 3 types x 2 severities; write nothing."""
    # First page of the first two subsets (size variety without a full sweep).
    seen: dict[str, tuple[str, str, Path]] = {}
    for subset, image_id, path in page_list:
        seen.setdefault(subset, (subset, image_id, path))
        if len(seen) == 2:
            break
    est_pages = list(seen.values())
    if not est_pages:
        print("error: empty corpus")
        return 2

    all_types = corruptions_pkg.names()
    preferred = [t for t in ("brightness", "defocus_blur", "ink_bleed") if t in all_types]
    est_types = (preferred + [t for t in all_types if t not in preferred])[:3]
    est_sevs = (1, 4)

    t_load = 0.0
    if backend is not None:
        t0 = time.monotonic()
        backend.read_texts([load_page(est_pages[0][2])])  # triggers lazy model init
        t_load = time.monotonic() - t0
        print(f"[estimate] model load + first OCR: {t_load:.1f} s (device: {backend.device})")

    clean_times: list[float] = []
    refs: dict[tuple[str, str], str | None] = {}
    for subset, image_id, path in est_pages:
        img = load_page(path)
        if backend is not None:
            t0 = time.monotonic()
            text = backend.read_texts([img])[0]
            clean_times.append(time.monotonic() - t0)
            refs[(subset, image_id)] = _normalize(text)
        else:
            refs[(subset, image_id)] = None

    row_times: list[float] = []
    for subset, image_id, path in est_pages:
        img = load_page(path)
        for name in est_types:
            for sev in est_sevs:
                t0 = time.monotonic()
                corrupted = apply_corruption(img, name, sev, dataset=subset, image_id=image_id)
                ssim_to_clean(img, corrupted)
                ms_ssim_to_clean(img, corrupted)
                if backend is not None:
                    text = backend.read_texts([corrupted])[0]
                    _cell_cer(refs[(subset, image_id)], text)
                row_times.append(time.monotonic() - t0)

    t_row = float(np.mean(row_times))
    t_clean = float(np.mean(clean_times)) if clean_times else 0.0
    n_pages_full = n_subsets * pages_per_subset
    n_rows_full = n_pages_full * len(all_types) * N_SEVERITIES
    total_s = t_load + n_pages_full * t_clean + n_rows_full * t_row

    print(
        f"[estimate] measured {len(row_times)} rows on {len(est_pages)} pages "
        f"x {len(est_types)} types {est_types} x severities {list(est_sevs)}"
    )
    print(f"[estimate] per-row cost: mean {t_row:.2f} s, median {np.median(row_times):.2f} s")
    if clean_times:
        print(f"[estimate] clean-page OCR: mean {t_clean:.2f} s/page")
    print(
        f"[estimate] projected full run ({n_pages_full} pages x {len(all_types)} types x "
        f"{N_SEVERITIES} severities = {n_rows_full} rows + {n_pages_full} clean OCR): "
        f"{total_s / 3600:.2f} h ({total_s / 60:.0f} min)"
    )
    print(
        "[estimate] note: bad_photocopy pays a one-off ~30-60 s numba JIT on its first "
        "call (not in this sample); OCR batching in the real run amortizes per-call overhead."
    )
    print("[estimate] nothing was written (estimate-only)")
    return 0


# --- main ---


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pages-per-subset", type=int, default=25)
    parser.add_argument("--ocr", choices=["doctr", "none"], default="doctr")
    parser.add_argument("--ocr-batch", type=int, default=4, help="docTR batch size (8 GB VRAM -> 4)")
    parser.add_argument(
        "--types", nargs="+", default=None, help="restrict corruption types (default: all registered)"
    )
    parser.add_argument(
        "--severities", nargs="+", type=int, default=None, help="restrict severities (default: 1..4)"
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="measure per-row cost on 2 pages x 3 types x 2 severities, project the full "
        "wall-clock, write nothing",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="stop after N new rows and exit with code 3 (segment done, more work left). "
        "Bounds per-process memory against the docTR/torch native leak (~85 MB/row of "
        "commit that gc cannot reclaim); a driver loop restarts the process, which "
        "resumes from the checkpoint. Aggregation runs only on the final full segment.",
    )
    args = parser.parse_args(argv)

    registered = corruptions_pkg.names()
    types = sorted(args.types) if args.types else registered
    unknown = [t for t in types if t not in registered]
    if unknown:
        print(f"error: unknown corruption types {unknown}; registered: {registered}")
        return 2
    severities = sorted(set(args.severities)) if args.severities else list(range(1, N_SEVERITIES + 1))
    bad_sev = [s for s in severities if not 1 <= s <= N_SEVERITIES]
    if bad_sev:
        print(f"error: severities must be in 1..{N_SEVERITIES}, got {bad_sev}")
        return 2

    try:
        page_list = build_page_list(args.corpus_dir, args.pages_per_subset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    n_subsets = len({s for s, _, _ in page_list})

    backend: DocTRBackend | None = None
    if args.ocr == "doctr":
        backend = DocTRBackend(batch_size=args.ocr_batch)
        try:
            import torch

            cuda = torch.cuda.is_available()
            device_name = torch.cuda.get_device_name(0) if cuda else "cpu"
            print(f"[gpu] torch.cuda.is_available()={cuda} device={device_name}")
        except Exception as exc:  # torch missing entirely
            print(f"error: --ocr doctr but torch is unavailable: {exc}")
            return 2

    print(
        f"[run] corpus={args.corpus_dir} subsets={n_subsets} pages={len(page_list)} "
        f"types={len(types)} severities={severities} ocr={args.ocr}"
    )

    if args.estimate_only:
        try:
            return run_estimate(page_list, backend, args.pages_per_subset, n_subsets)
        except OCRUnavailable as exc:
            print(f"error: {exc}")
            return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / RAW_NAME
    clean_path = args.out_dir / CLEAN_OCR_NAME

    clean_texts: dict[tuple[str, str], str] = {}
    if backend is not None:
        try:
            clean_texts = ensure_clean_ocr(page_list, backend, clean_path)
        except OCRUnavailable as exc:
            print(f"error: {exc}")
            return 2

    done = load_done_keys(raw_path)
    work: list[tuple[str, str, Path, list[tuple[str, int]]]] = []
    n_skipped = 0
    for subset, image_id, path in page_list:
        cells = []
        for name in types:
            for sev in severities:
                if (subset, image_id, name, sev) in done:
                    n_skipped += 1
                else:
                    cells.append((name, sev))
        if cells:
            work.append((subset, image_id, path, cells))
    n_todo = sum(len(cells) for _, _, _, cells in work)
    print(f"[resume] {n_skipped} rows already in {raw_path.name}; {n_todo} to compute")

    chunk_size = args.ocr_batch if backend is not None else 8
    t0 = time.monotonic()
    computed = 0
    budget_hit = False
    with raw_path.open("a", encoding="utf-8") as fh:
        for subset, image_id, path, cells in work:
            if budget_hit:
                break
            img = load_page(path)
            clean_text = clean_texts.get((subset, image_id)) if backend is not None else None
            ref = _normalize(clean_text) if clean_text is not None else None
            for chunk in _batches(cells, chunk_size):
                corrupted = [
                    apply_corruption(img, name, sev, dataset=subset, image_id=image_id)
                    for name, sev in chunk
                ]
                ssims = [ssim_to_clean(img, arr) for arr in corrupted]
                ms_ssims = [ms_ssim_to_clean(img, arr) for arr in corrupted]
                texts: list[str | None] = [None] * len(chunk)
                if backend is not None:
                    texts = list(backend.read_texts(corrupted))
                for (name, sev), ssim_v, ms_v, text in zip(chunk, ssims, ms_ssims, texts):
                    fh.write(
                        json.dumps(
                            {
                                "subset": subset,
                                "image_id": image_id,
                                "corruption": name,
                                "severity": sev,
                                "ssim": ssim_v,
                                "ms_ssim": ms_v,
                                "cer": _cell_cer(ref, text) if backend is not None else None,
                                "ocr_engine": backend.name if backend is not None else None,
                                "ts": _now_iso(),
                            }
                        )
                        + "\n"
                    )
                    computed += 1
                    if computed % 25 == 0:
                        elapsed = time.monotonic() - t0
                        rate = computed / elapsed * 60.0 if elapsed > 0 else float("inf")
                        eta_min = (n_todo - computed) / rate if rate > 0 else float("inf")
                        print(
                            f"[grid] {computed}/{n_todo} rows | {rate:.1f} rows/min | "
                            f"ETA {eta_min:.1f} min | at {subset}/{image_id}"
                        )
                fh.flush()
                if args.max_rows is not None and computed >= args.max_rows:
                    budget_hit = True
                    break

    elapsed = time.monotonic() - t0
    if budget_hit and computed < n_todo:
        print(
            f"[segment] row budget reached: {computed} rows in {elapsed / 60:.1f} min; "
            f"{n_todo - computed} remaining — restart to resume from checkpoint"
        )
        return 3
    print(f"[grid] done: {computed} new rows in {elapsed / 60:.1f} min ({n_skipped} skipped)")

    table_path = args.out_dir / TABLE_NAME
    rows = aggregate(raw_path, table_path)
    print(f"[aggregate] wrote {table_path} ({len(rows)} condition rows)")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
