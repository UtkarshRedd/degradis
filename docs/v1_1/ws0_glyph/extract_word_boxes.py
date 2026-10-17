"""PS-0.4 step 1: docTR word boxes on the 6,729 clean v1.0 pages (resumable, segmented).

Engine: the held-out calibration engine exactly as the July calibration built it —
``docrobust.calibration.covariates.DocTRBackend`` (``doctr.models.ocr_predictor(pretrained=True)``:
fast_base detector + crnn_vgg16_bn recogniser, python-doctr 1.0.1, moved to CUDA when visible).
The predictor object is taken from the backend itself (``DocTRBackend._load``) so its construction
cannot drift from the calibration's.

Two views per page, from the same predictor:
  tiled (PRIMARY, glyph heights at native resolution): the page is cut into TILE x TILE native-pixel
        tiles (overlap OVERLAP; last tile flush with the page edge; tiles white-padded to TILE x TILE,
        so the detector's own resize is the identity and it sees the text at native scale). A word is
        kept by the tile whose core (the tile minus half of each shared overlap) contains its centre,
        so every page point belongs to exactly one tile.
  page  (SENSITIVITY, the calibration view): the whole page as the calibration OCRs it; the detector
        downsamples pages whose long side exceeds 1,024 px (det_scale recorded).
Word boxes are stored in native page pixels: [value, confidence, x0, y0, x1, y1].

Outputs (git-ignored, <DATA_ROOT>/data_cache/v1_1/ws0_glyph/word_boxes/):
  <subset>.jsonl    one line per page (append-only; torn tail lines are recomputed on resume)
  engine.json       doctr/torch versions, device, archs, weight-file SHA-256, detector input size
  fingerprint.json  July calibration pages re-read by the same backend: text identical to
                    docs/calibration/ocr_clean.jsonl? (GPU: expected identical; CPU: informative)
  segments.log      driver log

Memory: the docTR/torch native leak scales with torch's CPU threads (see run_segment), so torch runs with
2 intra-op threads, and a segment also ends early (exit 3) once the process has committed more than
--max-private-gb; the driver restarts it from the checkpoint.

Usage (GPU run; see docs/v1_1/LOCAL_GPU_QUEUE.md):
  python extract_word_boxes.py --driver --max-pages 150 --require-fingerprint-match
  python extract_word_boxes.py --status
CPU test (5 pages, separate output dir):
  CUDA_VISIBLE_DEVICES=-1 python extract_word_boxes.py --test-sample 5 --out-dir <dir> --fingerprint 2
Exit codes: 0 done, 3 segment budget reached (more work left), 2 error, 4 fingerprint mismatch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_glyph import (CALIB_OCR_CLEAN, CALIB_PAGES, CORPORA, OVERLAP, SEED, TILE,  # noqa: E402
                          V10_SUBSETS, WORD_BOX_DIR, iter_jsonl, sha256_file, write_json)

import docrobust  # noqa: E402,F401  (import the package before torch on Windows)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # trusted corpus files; the tallest infographic is 6875 x 24978


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def private_gb() -> float:
    """This process's committed (private) memory in GiB (Windows 'private'; rss elsewhere)."""
    import psutil

    mi = psutil.Process().memory_info()
    return getattr(mi, "private", mi.rss) / 2**30


# ------------------------------------------------------------------ page list
def page_list(subsets: list[str]) -> list[tuple[str, str, Path]]:
    from docrobust.retrieval.corpus import load_dataset_dir

    out = []
    for s in subsets:
        ds = load_dataset_dir(CORPORA, s)
        out.extend((s, p.image_id, p.path) for p in sorted(ds.pages, key=lambda p: p.image_id))
    return out


def done_keys(out_dir: Path, subsets: list[str]) -> set[tuple[str, str]]:
    keys = set()
    for s in subsets:
        for d in iter_jsonl(out_dir / f"{s}.jsonl"):
            keys.add((d["subset"], d["image_id"]))
    return keys


# ------------------------------------------------------------------ tiling
def tile_starts(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Tile origins along one axis: stride tile-overlap, last tile flush with the edge."""
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def core_bounds(starts: list[int], length: int, tile: int = TILE) -> list[tuple[float, float]]:
    """Core interval of each tile: boundaries at the midpoints of consecutive overlaps; partitions [0, length)."""
    bounds = []
    for i, a in enumerate(starts):
        lo = 0.0 if i == 0 else (a + starts[i - 1] + tile) / 2.0
        hi = float(length) if i == len(starts) - 1 else (starts[i + 1] + a + tile) / 2.0
        bounds.append((lo, hi))
    return bounds


def _words_of(doc_page, sx: float, sy: float, ox: float = 0.0, oy: float = 0.0):
    """Flatten a docTR page into [value, conf, x0, y0, x1, y1] in page pixels."""
    out = []
    for block in doc_page.blocks:
        for line in block.lines:
            for w in line.words:
                (x0, y0), (x1, y1) = w.geometry
                out.append([w.value, round(float(w.confidence), 4),
                            round(x0 * sx + ox, 1), round(y0 * sy + oy, 1),
                            round(x1 * sx + ox, 1), round(y1 * sy + oy, 1)])
    return out


def tiled_words(predictor, torch, img: np.ndarray, tile_batch: int) -> tuple[list, int]:
    h, w = img.shape[:2]
    xs, ys = tile_starts(w), tile_starts(h)
    xb, yb = core_bounds(xs, w), core_bounds(ys, h)
    jobs = [(ix, iy) for iy in range(len(ys)) for ix in range(len(xs))]
    kept = []
    for start in range(0, len(jobs), tile_batch):
        chunk = jobs[start:start + tile_batch]
        tiles = []
        for ix, iy in chunk:
            x0, y0 = xs[ix], ys[iy]
            crop = img[y0:y0 + TILE, x0:x0 + TILE]
            if crop.shape[0] != TILE or crop.shape[1] != TILE:
                pad = np.full((TILE, TILE, 3), 255, dtype=np.uint8)
                pad[:crop.shape[0], :crop.shape[1]] = crop
                crop = pad
            tiles.append(np.ascontiguousarray(crop))
        with torch.inference_mode():
            res = predictor(tiles)
        for (ix, iy), doc_page in zip(chunk, res.pages):
            (clo, chi), (rlo, rhi) = xb[ix], yb[iy]
            for word in _words_of(doc_page, TILE, TILE, xs[ix], ys[iy]):
                cx, cy = (word[2] + word[4]) / 2.0, (word[3] + word[5]) / 2.0
                if clo <= cx < chi and rlo <= cy < rhi:
                    word[2], word[4] = max(0.0, word[2]), min(float(w), word[4])
                    word[3], word[5] = max(0.0, word[3]), min(float(h), word[5])
                    kept.append(word)
    return kept, len(jobs)


def page_words(predictor, torch, backend, img: np.ndarray) -> tuple[list, float]:
    h, w = img.shape[:2]
    prepared = backend._prepare(img)  # the calibration's own white padding of sub-32 px pages
    with torch.inference_mode():
        res = predictor([prepared])
    ph, pw = prepared.shape[:2]
    return _words_of(res.pages[0], pw, ph), min(TILE / h, TILE / w)


# ------------------------------------------------------------------ engine identity
def engine_info(backend, predictor, torch) -> dict:
    import doctr

    cache = Path(os.environ.get("DOCTR_CACHE_DIR", Path.home() / ".cache" / "doctr")) / "models"
    weights = {p.name: sha256_file(p) for p in sorted(cache.glob("*.pt"))
               if p.name.startswith(("fast_base", "crnn_vgg16_bn"))} if cache.is_dir() else {}
    size = tuple(int(v) for v in predictor.det_predictor.pre_processor.resize.size)
    return {
        "engine": backend.name, "doctr": doctr.__version__, "torch": torch.__version__,
        "device": backend.device,
        "cuda_device": torch.cuda.get_device_name(0) if backend.device == "cuda" else None,
        "det_arch": type(predictor.det_predictor.model).__name__,
        "reco_arch": type(predictor.reco_predictor.model).__name__,
        "detector_input_size": size, "assume_straight_pages": bool(predictor.assume_straight_pages),
        "weights_sha256": weights, "tile": TILE, "overlap": OVERLAP,
        "python": platform.python_version(), "script_sha256": sha256_file(Path(__file__)),
    }


def run_fingerprint(backend, n: int, out_dir: Path) -> dict:
    """Re-read n July calibration pages (first page of each subset in manifest order) with the backend."""
    import csv

    import jiwer
    from docrobust.calibration.covariates import _normalize

    july = {(d["subset"], d["image_id"]): d["text"] for d in iter_jsonl(CALIB_OCR_CLEAN)}
    first: dict[str, str] = {}
    with (CALIB_PAGES / "manifest.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            first.setdefault(row["subset_key"], row["image_id"])
    picks = sorted(first.items())[:n]
    rows = []
    for subset, image_id in picks:
        path = next(p for p in (CALIB_PAGES / subset).glob(f"{image_id}.*"))
        with Image.open(path) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        text = backend.read_texts([img])[0]
        ref = july[(subset, image_id)]
        cer = float(jiwer.cer(reference=_normalize(ref), hypothesis=_normalize(text))) if _normalize(ref) else None
        rows.append({"subset": subset, "image_id": image_id, "identical": text == ref, "cer_vs_july": cer,
                     "n_chars_july": len(ref), "n_chars_now": len(text)})
    fp = {"device": backend.device, "n_pages": len(rows), "n_identical": sum(r["identical"] for r in rows),
          "max_cer_vs_july": max((r["cer_vs_july"] or 0.0) for r in rows) if rows else None,
          "pages": rows, "ts": _now(),
          "note": "July rows were produced on the RTX 4070 (CUDA); a CPU re-read may differ in rare characters."}
    write_json(out_dir / f"fingerprint_{backend.device}.json", fp)
    return fp


# ------------------------------------------------------------------ segment
def run_segment(args) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    subsets = args.subsets
    pages = page_list(subsets)
    if args.test_sample:
        rng = np.random.default_rng(SEED)
        pages = [pages[i] for i in sorted(rng.choice(len(pages), size=args.test_sample, replace=False))]
    done = done_keys(out_dir, subsets)
    todo = [p for p in pages if (p[0], p[1]) not in done]
    print(f"[segment] {len(pages) - len(todo)}/{len(pages)} pages done; {len(todo)} to go; "
          f"views={args.views} max_pages={args.max_pages}", flush=True)
    if not todo:
        return 0

    import torch
    from docrobust.calibration.covariates import DocTRBackend

    # The docTR/torch native leak (committed memory that gc cannot reclaim; ~85 MB per page in the July
    # calibration) grows with torch's intra-op CPU threads: measured on this laptop's CPU, one 1024-px tile
    # through the predictor adds ~150 MB of private memory per call at the default 22 threads, ~39 MB at 4,
    # ~6 MB at 2. On the GPU the models run on the device and only light pre-processing uses CPU threads,
    # so 2 threads cost little; the July-text fingerprint below guards output identity.
    torch.set_num_threads(args.torch_threads)
    backend = DocTRBackend(batch_size=4)
    predictor = backend._load()
    info = engine_info(backend, predictor, torch)
    info["torch_threads"] = args.torch_threads
    if info["detector_input_size"] != (TILE, TILE):
        print(f"error: detector input {info['detector_input_size']} != {(TILE, TILE)}; tiles would be rescaled")
        return 2
    eng_path = out_dir / "engine.json"
    if eng_path.exists():
        prev = json.loads(eng_path.read_text(encoding="utf-8"))
        for k in ("doctr", "torch", "device", "det_arch", "reco_arch", "weights_sha256", "tile", "overlap",
                  "torch_threads"):
            if prev.get(k) != info.get(k):
                print(f"error: engine changed since the first segment ({k}: {prev.get(k)} -> {info.get(k)}); "
                      f"refusing to mix outputs in {out_dir}")
                return 2
    else:
        write_json(eng_path, info)
    print(f"[engine] doctr {info['doctr']} torch {info['torch']} device {info['device']} "
          f"({info['cuda_device']}) det {info['det_arch']} reco {info['reco_arch']}", flush=True)

    if args.fingerprint and not (out_dir / f"fingerprint_{backend.device}.json").exists():
        fp = run_fingerprint(backend, args.fingerprint, out_dir)
        print(f"[fingerprint] {fp['n_identical']}/{fp['n_pages']} July pages re-read identically "
              f"(max CER vs July {fp['max_cer_vs_july']})", flush=True)
        if args.require_fingerprint_match and fp["n_identical"] != fp["n_pages"]:
            print("error: the engine does not reproduce the July clean-OCR texts; stopping (exit 4)")
            return 4

    t0 = time.monotonic()
    n = 0
    handles: dict[str, object] = {}
    try:
        for subset, image_id, path in todo:
            with Image.open(path) as im:
                img = np.asarray(im.convert("RGB"), dtype=np.uint8)
            h, w = img.shape[:2]
            rec = {"subset": subset, "image_id": image_id, "width": w, "height": h}
            if "tiled" in args.views:
                t = time.monotonic()
                words, n_tiles = tiled_words(predictor, torch, img, args.tile_batch)
                rec["tiled"] = {"tile": TILE, "overlap": OVERLAP, "n_tiles": n_tiles,
                                "seconds": round(time.monotonic() - t, 3), "words": words}
            if "page" in args.views:
                t = time.monotonic()
                words, scale = page_words(predictor, torch, backend, img)
                rec["page"] = {"det_scale": round(scale, 5), "seconds": round(time.monotonic() - t, 3),
                               "words": words}
            rec["device"] = backend.device
            rec["ts"] = _now()
            fh = handles.get(subset)
            if fh is None:
                fh = handles[subset] = (out_dir / f"{subset}.jsonl").open("a", encoding="utf-8")
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            el = time.monotonic() - t0
            mem = private_gb()
            if n % 10 == 0 or n == len(todo):
                rate = n / el * 60 if el > 0 else 0.0
                print(f"[pages] {n}/{len(todo)} | {rate:.1f} pages/min | ETA {(len(todo) - n) / max(rate, 1e-9):.1f} min"
                      f" | private {mem:.2f} GB | at {subset}/{image_id} ({w}x{h}, "
                      f"{rec.get('tiled', {}).get('n_tiles', '-')} tiles, "
                      f"{len(rec.get('tiled', rec.get('page', {})).get('words', []))} words)", flush=True)
            if n < len(todo) and args.max_pages is not None and n >= args.max_pages:
                print(f"[segment] budget {args.max_pages} pages reached in {el / 60:.1f} min; {len(todo) - n} left", flush=True)
                return 3
            if n < len(todo) and mem > args.max_private_gb:
                print(f"[segment] private memory {mem:.2f} GB > {args.max_private_gb} GB after {n} pages "
                      f"({el / 60:.1f} min); {len(todo) - n} left", flush=True)
                return 3
    finally:
        for fh in handles.values():
            fh.close()
    print(f"[segment] done: {n} pages in {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    return 0


def run_driver(args) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "segments.log"
    base = [sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir),
            "--max-pages", str(args.max_pages or 150), "--views", *args.views,
            "--subsets", *args.subsets, "--tile-batch", str(args.tile_batch),
            "--fingerprint", str(args.fingerprint), "--torch-threads", str(args.torch_threads),
            "--max-private-gb", str(args.max_private_gb)]
    if args.require_fingerprint_match:
        base.append("--require-fingerprint-match")
    fails, seg = 0, 0
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"=== driver started {_now()} max_pages={args.max_pages} ===\n")
        log.flush()
        while True:
            seg += 1
            proc = subprocess.run(base, stdout=log, stderr=subprocess.STDOUT)
            log.write(f"=== segment {seg} exit {proc.returncode} {_now()} ===\n")
            log.flush()
            if proc.returncode == 0:
                log.write("=== RUN COMPLETE ===\n")
                return 0
            if proc.returncode == 3:
                fails = 0
                continue
            if proc.returncode in (2, 4):
                log.write(f"=== stopping: exit {proc.returncode} is not retryable ===\n")
                return proc.returncode
            fails += 1
            if fails >= 3:
                log.write("=== aborting after 3 consecutive failed segments ===\n")
                return 1


def status(args) -> int:
    pages = page_list(args.subsets)
    done = done_keys(args.out_dir, args.subsets)
    by = {}
    for s, i, _ in pages:
        by.setdefault(s, [0, 0])
        by[s][1] += 1
        by[s][0] += (s, i) in done
    for s, (d, t) in by.items():
        print(f"{s:40s} {d:5d}/{t:5d}")
    print(f"total {sum(v[0] for v in by.values())}/{len(pages)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=WORD_BOX_DIR)
    ap.add_argument("--subsets", nargs="+", default=V10_SUBSETS)
    ap.add_argument("--views", nargs="+", default=["tiled", "page"], choices=["tiled", "page"])
    ap.add_argument("--max-pages", type=int, default=None, help="segment budget (pages); exit 3 when reached")
    ap.add_argument("--tile-batch", type=int, default=6, help="tiles per predictor call (speed only)")
    ap.add_argument("--torch-threads", type=int, default=2, help="torch intra-op CPU threads (bounds the native leak)")
    ap.add_argument("--max-private-gb", type=float, default=8.0,
                    help="end the segment (exit 3) once this process has committed more than this many GiB")
    ap.add_argument("--fingerprint", type=int, default=7, help="July pages to re-read first (0 = skip)")
    ap.add_argument("--require-fingerprint-match", action="store_true")
    ap.add_argument("--test-sample", type=int, default=0, help="seeded random pages (tests only)")
    ap.add_argument("--driver", action="store_true", help="loop segments in subprocesses until done")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    unknown = [s for s in args.subsets if s not in V10_SUBSETS]
    if unknown:
        print(f"error: not v1.0 subsets: {unknown}")
        return 2
    if args.status:
        return status(args)
    if args.driver:
        return run_driver(args)
    return run_segment(args)


if __name__ == "__main__":
    raise SystemExit(main())
