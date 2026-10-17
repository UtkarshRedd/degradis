"""Driver for the D1/D2 docTR calibration: the 13 v1.0 ladders (12 core types + dim_scan) x
severities 1-4 on the 50 staged panel pages, with the UNCHANGED July runner scripts/run_calibration.py.

The runner writes into a staging directory (run/ next to this script), never into docs/calibration:
the runner always re-aggregates its out-dir into calibration_table.csv, and docs/calibration/
calibration_table.csv is a v1.0 artefact read by docs/paper/build_canonical.py, so it must not be
regenerated. append_rows.py then appends the staged rows to docs/calibration/calibration_raw.jsonl and
ocr_clean.jsonl without altering any existing row.

Segments: the runner's --max-rows budget (exit 3 = more work left) bounds the docTR/torch native leak
(~85 MB of committed memory per row), as in the July run (51 segments of 152 rows); the default here is
76 rows so the peak stays near 6.5 GB on a shared laptop. This driver restarts the runner until exit 0.

  python run_d_calibration.py                 # full run (GPU), ~2 h on an unshared RTX 4070 Laptop
  python run_d_calibration.py --check-only    # pre-flight: staged pages, registry, types; runs nothing
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT", r"<home>\Downloads\GenAI Research Project\docrobust"))
STAGE = DATA_ROOT / "data_cache" / "calibration_pages_ws_d"
RUN_DIR = HERE / "run"
RUNNER = WORKTREE / "scripts" / "run_calibration.py"
V10_TYPES = ["bad_photocopy", "brightness", "contrast", "defocus_blur", "dim_scan", "ink_bleed",
             "jpeg_compression", "motion_blur", "perspective", "pixelate", "resolution_loss", "rotation",
             "shadow_lighting"]
EXPECTED_ROWS = 50 * len(V10_TYPES) * 4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight() -> list[str]:
    problems = []
    with (HERE / "panel_pages.csv").open(encoding="utf-8", newline="") as fh:
        panel = list(csv.DictReader(fh))
    if len(panel) != 50:
        problems.append(f"panel_pages.csv has {len(panel)} rows, expected 50")
    for r in panel:
        p = STAGE / r["subset"] / f"{r['image_id']}.png"
        if not p.exists():
            problems.append(f"missing staged page {p} (run select_panel.py --stage)")
        elif sha256_file(p) != r["png_sha256"]:
            problems.append(f"staged page hash mismatch {p}")
    sys.path.insert(0, str(WORKTREE / "src"))
    import docrobust.corruptions as cp  # noqa: E402

    missing = [t for t in V10_TYPES if t not in cp.names()]
    if missing:
        problems.append(f"registry lacks v1.0 types {missing}")
    prov = [t for t in V10_TYPES if t in cp.names() and getattr(cp.get(t).spec, "provisional", False)]
    if prov:
        problems.append(f"provisional types {prov}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-rows", type=int, default=76,
                    help="rows per segment; July used 152 (~13 GB peak commit at ~85 MB/row); 76 keeps the peak near "
                         "6.5 GB on a shared laptop; the segment size never changes a row")
    ap.add_argument("--ocr-batch", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)
    problems = preflight()
    if problems:
        print("pre-flight FAILED:\n  " + "\n  ".join(problems))
        return 2
    print(f"pre-flight ok: 50 staged pages hash-checked; 13 v1.0 types registered; {EXPECTED_ROWS} rows planned")
    if args.check_only:
        return 0
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(RUNNER), "--corpus-dir", str(STAGE), "--out-dir", str(RUN_DIR),
           "--pages-per-subset", "25", "--ocr", "doctr", "--ocr-batch", str(args.ocr_batch),
           "--types", *V10_TYPES, "--max-rows", str(args.max_rows)]
    env = dict(os.environ, PYTHONPATH=str(WORKTREE / "src"))
    fails, seg = 0, 0
    with (RUN_DIR / "segments.log").open("a", encoding="utf-8") as log:
        log.write(f"=== driver started {_now()} cmd={' '.join(cmd[1:])} ===\n")
        log.flush()
        while True:
            seg += 1
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            log.write(f"=== segment {seg} exit {proc.returncode} {_now()} ===\n")
            log.flush()
            if proc.returncode == 0:
                log.write("=== RUN COMPLETE ===\n")
                break
            if proc.returncode == 3:
                fails = 0
                continue
            if proc.returncode == 2:
                log.write("=== stopping: runner usage/engine error (exit 2) ===\n")
                return 2
            fails += 1
            if fails >= 3:
                log.write("=== aborting after 3 consecutive failed segments ===\n")
                return 1
    print(f"run complete; staged rows in {RUN_DIR}; next: python append_rows.py (dry run), then --apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
