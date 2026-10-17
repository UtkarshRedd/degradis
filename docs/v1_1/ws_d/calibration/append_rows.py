"""Append the staged D1/D2 calibration rows to the calibration record without altering any existing row.

Source (written by run_d_calibration.py through the unchanged July runner):
  run/calibration_raw.jsonl  2,600 rows  {subset, image_id, corruption, severity, ssim, ms_ssim, cer, ocr_engine, ts}
  run/ocr_clean.jsonl           50 rows  {subset, image_id, text, ocr_engine, ts}
Targets (the July files, in the checkout this script lives in):
  docs/calibration/calibration_raw.jsonl, docs/calibration/ocr_clean.jsonl
Never touched: docs/calibration/calibration_table.csv, band_table.csv, type_severity_dcer.csv (v1.0
artefacts; canonical v1.2 reads calibration_table.csv).

Checks before writing: source complete (every panel page x 13 types x 4 severities exactly once; every
panel page has a clean-OCR row; engine "doctr"; July key order; finite SSIM/MS-SSIM); no (subset, image_id,
corruption, severity) or (subset, image_id) key already in the target; each target ends with a newline;
appended rows reuse the target's own line ending (CRLF for the July files, stored byte-exact as -text).
After writing: the target's first N bytes still hash to the pre-append SHA-256 (existing rows unchanged
byte for byte) and the line count grew by exactly the appended rows. A receipt with all hashes is written
to append_receipt.json.

  python append_rows.py            # dry run: checks only, writes nothing
  python append_rows.py --apply    # append + verify + receipt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
RUN_DIR = HERE / "run"
TARGET_DIR = WORKTREE / "docs" / "calibration"
RAW_KEYS = ["subset", "image_id", "corruption", "severity", "ssim", "ms_ssim", "cer", "ocr_engine", "ts"]
CLEAN_KEYS = ["subset", "image_id", "text", "ocr_engine", "ts"]
V10_TYPES = ["bad_photocopy", "brightness", "contrast", "defocus_blur", "dim_scan", "ink_bleed",
             "jpeg_compression", "motion_blur", "perspective", "pixelate", "resolution_loss", "rotation",
             "shadow_lighting"]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_lines(p: Path) -> list[str]:
    return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def check_source(panel: list[dict], run_dir: Path) -> tuple[list[str], list[str], list[str]]:
    problems = []
    raw = read_lines(run_dir / "calibration_raw.jsonl")
    clean = read_lines(run_dir / "ocr_clean.jsonl")
    want_raw = {(r["subset"], r["image_id"], t, s) for r in panel for t in V10_TYPES for s in (1, 2, 3, 4)}
    want_clean = {(r["subset"], r["image_id"]) for r in panel}
    seen = set()
    for l in raw:
        d = json.loads(l)
        if list(d.keys()) != RAW_KEYS:
            problems.append(f"raw row keys {list(d.keys())} != July order")
            break
        k = (d["subset"], d["image_id"], d["corruption"], int(d["severity"]))
        if k in seen:
            problems.append(f"duplicate staged row {k}")
        seen.add(k)
        if d["ocr_engine"] != "doctr":
            problems.append(f"row {k} engine {d['ocr_engine']}")
        if not all(isinstance(d[f], float) and math.isfinite(d[f]) for f in ("ssim", "ms_ssim")):
            problems.append(f"row {k} non-finite SSIM")
    if seen != want_raw:
        problems.append(f"staged rows {len(seen)} vs planned {len(want_raw)}: missing {len(want_raw - seen)}, "
                        f"unexpected {len(seen - want_raw)}")
    cseen = set()
    for l in clean:
        d = json.loads(l)
        if list(d.keys()) != CLEAN_KEYS:
            problems.append(f"clean row keys {list(d.keys())} != July order")
            break
        cseen.add((d["subset"], d["image_id"]))
    if cseen != want_clean:
        problems.append(f"clean OCR rows {len(cseen)} vs 50 planned")
    return problems, raw, clean


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR, help="tests only")
    ap.add_argument("--target-dir", type=Path, default=TARGET_DIR, help="tests only (copies of the July files)")
    args = ap.parse_args(argv)
    with (HERE / "panel_pages.csv").open(encoding="utf-8", newline="") as fh:
        panel = list(csv.DictReader(fh))
    problems, raw, clean = check_source(panel, args.run_dir)
    targets = {"calibration_raw.jsonl": (raw, lambda d: (d["subset"], d["image_id"], d["corruption"], int(d["severity"]))),
               "ocr_clean.jsonl": (clean, lambda d: (d["subset"], d["image_id"]))}
    pre = {}
    for name, (rows, keyf) in targets.items():
        p = args.target_dir / name
        b = p.read_bytes()
        if not b.endswith(b"\n"):
            problems.append(f"{p} does not end with a newline")
        existing = {keyf(json.loads(l)) for l in b.decode("utf-8").splitlines() if l.strip()}
        clash = existing & {keyf(json.loads(l)) for l in rows}
        if clash:
            problems.append(f"{name}: {len(clash)} keys already present (already appended?)")
        pre[name] = {"bytes": len(b), "sha256": sha_bytes(b), "lines": b.count(b"\n")}
    if problems:
        print("checks FAILED:\n  " + "\n  ".join(problems))
        return 2
    print(f"checks ok: {len(raw)} raw rows and {len(clean)} clean-OCR rows ready; targets "
          + ", ".join(f"{n} {v['lines']} lines" for n, v in pre.items()))
    if not args.apply:
        print("dry run: nothing written (use --apply)")
        return 0
    receipt = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "targets": {}}
    for name, (rows, _k) in targets.items():
        p = args.target_dir / name
        first = p.read_bytes().split(b"\n", 1)[0]
        nl = "\r\n" if first.endswith(b"\r") else "\n"  # the July files are CRLF, stored byte-exact (-text)
        with p.open("ab") as fh:
            fh.write((nl.join(rows) + nl).encode("utf-8"))
        b = p.read_bytes()
        prefix_ok = sha_bytes(b[:pre[name]["bytes"]]) == pre[name]["sha256"]
        lines_ok = b.count(b"\n") == pre[name]["lines"] + len(rows)
        receipt["targets"][name] = {"before": pre[name], "after": {"bytes": len(b), "sha256": sha_bytes(b),
                                                                   "lines": b.count(b"\n")},
                                    "appended_rows": len(rows), "existing_prefix_unchanged": prefix_ok,
                                    "line_count_ok": lines_ok}
        if not (prefix_ok and lines_ok):
            (HERE / "append_receipt.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
            raise SystemExit(f"{name}: post-append verification FAILED (see append_receipt.json)")
    receipt["source"] = {n: sha_bytes((args.run_dir / n).read_bytes()) for n in ("calibration_raw.jsonl", "ocr_clean.jsonl")}
    receipt["target_dir"] = str(args.target_dir)
    (args.target_dir / "append_receipt.json" if args.target_dir != TARGET_DIR else HERE / "append_receipt.json"
     ).write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    print("appended; existing rows verified unchanged; receipt: append_receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
