#!/usr/bin/env bash
# W5' POD VALIDATION session - runs INSIDE a RunPod pod (bash), building on the
# matrix_pod.sh / gate_benchmark.sh patterns. This is the ~one-GPU-hour session
# that GATES the W6-8 matrix: it validates every locally-unvalidatable row on
# real 4090 silicon and measures real pages/s for every row the W5 gate did not
# cover, so the launch ETA is derived from measurements instead of bands.
#
# Ship the repo first (validate_pod.py --run does `git archive HEAD | ssh ...
# tar -x` into /workspace/docrobust, then uploads this script to
# /workspace/pod_validate.sh and runs it):
#     bash /workspace/pod_validate.sh [--self-stop] [--pod-id <id>]
#
# DETACHED EXECUTION (SSH-drop lesson, 2026-07-08): that invocation is only a
# LAUNCHER - it re-invokes this script (CRLF-normalized copy) via setsid+nohup
# with all stdio detached, echoes the payload pid + log + status paths, and
# returns immediately. The WORK never runs in the ssh process, so a dropped
# connection cannot kill the run:
#     log:    /workspace/pod_validate.log     (validate_pod.py --follow tails it)
#     status: /workspace/pod_validate.status  (running | done <rc> | failed <rc>)
# The status file and the --self-stop EXIT trap live INSIDE the payload, so
# both fire on real completion - never on SSH death.
#
# What the payload does (every step idempotent; markers/venvs SHARED with
# matrix_pod.sh so a later matrix run on the same volume reuses the envs):
#   1. SYSTEM python: pinned corruption/data stack + docrobust -e
#      (identical pins + marker to matrix_pod.sh / pod_build_shards.sh).
#   2. TWO venvs on the volume (same paths + markers as matrix_pod.sh):
#      main (transformers 5.12.1 retrieval stack) and surya
#      (surya-ocr==0.17.1 + transformers==4.57.3 - surya's metadata leaves
#      transformers UNBOUNDED above 4.56.1 and 5.x breaks SuryaDecoderConfig,
#      datalab-to/surya#484, the W5' failure). The surya venv BUILD + a
#      post-install predictor probe are themselves validation targets here
#      (task d): failure marks the surya row FAILED. The nemo-legacy venv +
#      flash-attn wheel step were RETIRED 2026-07-08.
#   3. Corpus: ~VAL_TOTAL_PAGES unique shiftproject pages streamed at the
#      REGISTRY-pinned revision (read from docrobust.data.registry, never
#      hardcoded) + 8 real query texts; reuses /workspace/gate_pages when the
#      volume already has them.
#   4. Per-row compact benchmark in the MAIN venv (val_measure.py): clean
#      pages/s + peak VRAM at the row's batch_default (halving on OOM), a
#      shard-style corrupted set (corrupt_page + JPEG q85 round-trip - the
#      build_shards pixel path; VALIDATION ONLY, not canonical results), and a
#      scoring sanity check through the same model_registry.build_retriever /
#      score_matrix path the matrix driver uses. Model-load failures record
#      the FULL traceback chain (+ any per-attention-backend errors the
#      wrapper kept) into the results JSON - the W5' nemo failure lost them.
#   5. Nemotron ColEmbed V2 in the MAIN venv (val_nemo.py; the nemo-legacy
#      venv is gone): the BLOCKING equivalence gate via
#      nemo_colembed.run_equivalence_check - card-native get_scores vs
#      docrobust score_maxsim over one shared forward pass, ~8 pages x 4
#      queries; relative mismatch > VAL_NEMO_TOL (default 1e-3) HARD-FAILS
#      the row (exit 5) - plus the compact throughput benchmark.
#      VAL_SKIP_NEMO=1 skips the stage AND the gate.
#   6. Surya extraction via a self-contained SHIM in the SURYA venv
#      (val_surya.py: page PNGs in, TextExtractionCache-layout JSONL out - NO
#      docrobust import inside that venv), then a cache-only strict re-read
#      (engine=None) in the MAIN venv (val_surya_reread.py) proving the
#      pod-decoupled flow of ocr_baselines driver note 4; extraction pages/s
#      recorded.
#   7. Merge -> /workspace/pod_validation.json
#      {schema, ts, pod_id, env, nemo_equivalence, rows: {row_key:
#      {pages_per_s, vram_peak_gb, batch, validated, notes, ...}}}, echoed
#      between ===POD_VALIDATION_BEGIN=== / ===POD_VALIDATION_END=== sentinels
#      into the run log (captured by --follow / re-fetched by --collect).
#
# Env overrides (all optional; inherited by the detached payload):
#   VAL_N_PAGES        clean pages per row benchmark      (default 30)
#   VAL_CORRUPT_PAGES  corrupted pages per row            (default 10)
#   VAL_CONDITION      on-the-fly corruption cell         (default defocus_blur:2)
#   VAL_MODELS         default-env row keys to benchmark  (default: the 8 rows
#                      lacking a W5 gate measurement; nemo + surya have their
#                      own stages)
#   VAL_TOTAL_PAGES    pages to download                  (default 60)
#   VAL_NEMO_PAGES     equivalence-check pages            (default 8)
#   VAL_NEMO_QUERIES   equivalence-check queries          (default 4)
#   VAL_NEMO_TOL       equivalence relative tolerance     (default 1e-3)
#   VAL_SKIP_NEMO      1 = skip the nemo stage + its blocking gate (default 0)
#   VAL_SURYA_PAGES    surya extraction pages             (default 20)
#   VAL_WRAPPER_PIP    main-venv wrapper extras           (matrix_pod.sh default)
#   HF_TOKEN           forwarded by validate_pod.py --deploy when found
#
# Payload exit codes (written to the status file as "done|failed <rc>"):
# 0 = all stages ran and Nemo equivalence PASSED (or VAL_SKIP_NEMO=1); 5 =
# Nemo equivalence FAILED or missing (BLOCKING - the nemo row must not
# launch); 6 = a stage runner crashed (rows recorded validated=false).
# Launcher exit codes: 0 = payload detached; 9 = a run is already active.
#
# Self-stop: same FIXED --pod-id plumbing as gate_benchmark.sh/matrix_pod.sh
# (SSH sessions do not inherit RUNPOD_POD_ID; /etc/rp_environment fallback).
# The EXIT trap runs in the DETACHED payload so the pod stops billing on real
# completion even on failure - and never because the SSH session died.
set -euo pipefail

SELF_STOP=0
POD_ID_ARG=""
PAYLOAD=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --self-stop) SELF_STOP=1 ;;
    --payload) PAYLOAD=1 ;;  # internal: this process IS the detached payload
    --pod-id)
      [ "$#" -ge 2 ] || { echo "[validate] --pod-id requires a value" >&2; exit 2; }
      POD_ID_ARG="$2"; shift ;;
    --pod-id=*) POD_ID_ARG="${1#--pod-id=}" ;;
    *) echo "[validate] unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

# SSH-free mode (scripts/pod_bootstrap.sh, 2026-07-08): the bootstrap IS the
# container process, so there is nothing to detach from - run the payload
# branch directly in the foreground. The setsid path below stays intact for
# the SSH fallback.
[ "${DOCROBUST_FOREGROUND:-0}" = "1" ] && PAYLOAD=1

REPO=/workspace/docrobust
RUN_LOG=/workspace/pod_validate.log
STATUS_FILE=/workspace/pod_validate.status
PID_FILE=/workspace/pod_validate.pid

if [ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ]; then
  set +u
  # shellcheck disable=SC1091
  . /etc/rp_environment || true
  set -u
fi
POD_ID="${POD_ID_ARG:-${RUNPOD_POD_ID:-}}"
[ -n "$POD_ID" ] && export RUNPOD_POD_ID="$POD_ID"

self_stop_pod() {
  if [ -z "${POD_ID:-}" ]; then
    echo "[validate] WARNING: self-stop requested but no pod id available (pass --pod-id) - stop the pod manually" >&2
    return 0
  fi
  echo "[validate] self-stop: stopping pod $POD_ID"
  runpodctl pod stop "$POD_ID" || runpodctl stop pod "$POD_ID" \
    || echo "[validate] WARNING: self-stop failed - stop the pod manually" >&2
}

# --- detached execution (SSH-drop lesson, 2026-07-08) -------------------------
# The ssh-owned invocation only LAUNCHES the run: it re-invokes this script
# (CRLF-normalized copy) via setsid+nohup, fully detached from the tty, then
# returns. Killing the ssh session cannot kill the run.
if [ "$PAYLOAD" != "1" ]; then
  if [ -f "$STATUS_FILE" ] && [ "$(cut -d' ' -f1 "$STATUS_FILE" 2>/dev/null)" = "running" ] \
     && [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
    echo "[validate] FATAL: a detached run is already active (pid $(cat "$PID_FILE")) - follow it (validate_pod.py --follow) or kill it first" >&2
    exit 9
  fi
  SRC="$0"  # a real file when invoked as `bash /workspace/pod_validate.sh`
  [ -f "$SRC" ] || SRC="$REPO/scripts/pod_validate.sh"  # ssh-stdin (`bash -s`) case
  [ -f "$SRC" ] || { echo "[validate] FATAL: cannot locate this script to detach ($SRC missing - ship the repo first)" >&2; exit 3; }
  PAYLOAD_COPY=/workspace/pod_validate.payload.sh
  tr -d '\r' < "$SRC" > "$PAYLOAD_COPY"  # bash chokes on CRLF
  set -- --payload
  [ "$SELF_STOP" = "1" ] && set -- "$@" --self-stop
  [ -n "$POD_ID" ] && set -- "$@" --pod-id "$POD_ID"
  echo "running" > "$STATUS_FILE"
  if command -v setsid >/dev/null 2>&1; then
    setsid nohup bash "$PAYLOAD_COPY" "$@" > "$RUN_LOG" 2>&1 < /dev/null &
  else
    nohup bash "$PAYLOAD_COPY" "$@" > "$RUN_LOG" 2>&1 < /dev/null &
  fi
  PID=$!
  echo "$PID" > "$PID_FILE"
  echo "[validate] DETACHED payload pid=$PID (VAL_* env inherited; survives SSH loss)"
  echo "[validate] log:    $RUN_LOG"
  echo "[validate] status: $STATUS_FILE (running | done <rc> | failed <rc>)"
  echo "[validate] follow: python scripts/validate_pod.py --follow   (or: tail -f $RUN_LOG)"
  exit 0
fi

# --- payload: status file + self-stop fire on REAL completion, not SSH death --
payload_exit() {
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "done $rc" > "$STATUS_FILE"
  else
    echo "failed $rc" > "$STATUS_FILE"
  fi
  if [ "$SELF_STOP" = "1" ]; then
    self_stop_pod
  fi
}
trap payload_exit EXIT

PAGES_DIR=/workspace/val_pages
QUERIES_FILE=/workspace/val_queries.json
ROWS_JSON=/workspace/val_rows.json
NEMO_JSON=/workspace/val_nemo.json
SURYA_JSON=/workspace/val_surya.json
RESULTS=/workspace/pod_validation.json
OCR_CACHE=/workspace/ocr_text_val
VENVS=/workspace/venvs
MAIN_VENV=$VENVS/main
SURYA_VENV=$VENVS/surya
MAIN_PY=$MAIN_VENV/bin/python
SURYA_PY=$SURYA_VENV/bin/python
# Markers SHARED with matrix_pod.sh / pod_build_shards.sh: a matrix run on the
# same volume must skip all of this setup (and vice versa). surya marker is v2:
# v1 volumes may hold a broken transformers-5.x surya venv (datalab-to/surya#484).
# main marker is v3: v1 venvs ran the image's nightly torch (jina RCA
# 2026-07-09); v2 pinned torch/torchvision but left the image's torchaudio
# visible (ABI crash at transformers' eager loss_rnnt import, w9 p1); v3 runs
# TORCHAUDIO-FREE (system copy uninstalled; no matched build exists for this
# torch - cu126 torchaudio tops out at 2.11.0). Pins MUST stay identical to
# matrix_pod.sh or the shared marker would let a mismatched venv skip its
# build.
SYS_MARKER=/workspace/.docrobust_shard_stack_v1.installed
MAIN_MARKER=/workspace/.docrobust_matrix_main_v3.installed
SURYA_MARKER=/workspace/.docrobust_matrix_surya_v2.installed
MAIN_TORCH_PIN="2.12.1"
MAIN_TORCHVISION_PIN="0.27.1"
# Blackwell-aware wheel index (w12 p3 incident 2026-07-09; identical logic
# to matrix_pod.sh - the shared marker demands identical venvs): cu126
# wheels carry no sm_120 kernels.
GPU_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo 0)
case "$GPU_COMPUTE_CAP" in (''|*[!0-9]*) GPU_COMPUTE_CAP=0 ;; esac
if [ "$GPU_COMPUTE_CAP" -ge 12 ]; then
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
else
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"
fi
echo "[validate] gpu compute_cap=$GPU_COMPUTE_CAP -> torch index $TORCH_INDEX_URL"

N_PAGES="${VAL_N_PAGES:-30}"
CORRUPT_PAGES="${VAL_CORRUPT_PAGES:-10}"
CONDITION="${VAL_CONDITION:-defocus_blur:2}"
TOTAL_PAGES="${VAL_TOTAL_PAGES:-60}"
[ "$N_PAGES" -gt "$TOTAL_PAGES" ] && TOTAL_PAGES="$N_PAGES"
NEMO_PAGES="${VAL_NEMO_PAGES:-8}"
NEMO_QUERIES="${VAL_NEMO_QUERIES:-4}"
NEMO_TOL="${VAL_NEMO_TOL:-1e-3}"
SURYA_PAGES="${VAL_SURYA_PAGES:-20}"
# The default-env rows without a W5 gate measurement (colqwen2/colqwen2.5
# are gate-proven; nemotron_colembed_3b_v2 + surya run in their own stages).
# jina-v4 pair REMOVED 2026-07-09: env=legacy4x rows cannot run under this
# script's transformers-5.12.1 venv (silent vision-side collapse would pass
# the shape/finiteness checks here - quality-blind validation theater); they
# are validated by local 4.57.3 gold-rank checks + the fleet's clean_sanity
# smoke gate inside the legacy4x venv.
DEFAULT_MODELS="colpali-v1.3 colmodernvbert ops-colqwen3 dse gme qwen3_vl_embedding"
MODELS="${VAL_MODELS:-$DEFAULT_MODELS}"
VAL_WRAPPER_PIP="${VAL_WRAPPER_PIP:-sentence-transformers==5.6.0 bm25s==0.3.9 pytesseract}"

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/workspace/hf   # model/dataset cache on the volume, survives a stop

echo "[validate] host: $(hostname)  pod: ${RUNPOD_POD_ID:-<unset>}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "[validate] python: $(python -V 2>&1)"
[ -d "$REPO" ] || { echo "[validate] FATAL: $REPO missing - ship the repo first (validate_pod.py --run)" >&2; exit 3; }
cd "$REPO"

# --- 1. system python: pinned corruption/data stack (matrix_pod.sh pins) -----
TORCH_BEFORE=$(python -c "import torch; print(torch.__version__)")
echo "[validate] image torch: $TORCH_BEFORE (accepted + recorded; never reinstalled)"

# The fleet runs TORCHAUDIO-FREE (w9 p1 ABI incident; see MAIN_MARKER note).
# Unconditional + idempotent, matching matrix_pod.sh.
python -m pip uninstall -y -q torchaudio >/dev/null 2>&1 || true
echo "[validate] torchaudio: $(python -c 'import torchaudio' 2>/dev/null && echo 'STILL PRESENT (unexpected)' || echo 'absent (fleet contract)')"

sys_stack_ok() {
  [ -f "$SYS_MARKER" ] && python - <<'PY' >/dev/null 2>&1
import augraphy, cv2, datasets, numpy, skimage  # noqa: F401
import docrobust.corruptions  # noqa: F401
PY
}
if sys_stack_ok; then
  echo "[validate] system corruption stack present (marker + import probe) - skipping"
else
  echo "[validate] installing pinned corruption stack into the system python ..."
  SCIPY_PIN=$(python -c "import sys; print('1.18.0' if sys.version_info >= (3, 12) else '1.17.0')")
  python -m pip install -q --no-cache-dir \
    numpy==2.4.6 opencv-python-headless==4.13.0.92 scikit-image==0.26.0 \
    pillow==12.3.0 numba==0.65.1 "scipy==${SCIPY_PIN}" pyyaml jiwer \
    pytrec_eval-terrier==0.5.10 datasets==5.0.0 \
    matplotlib==3.11.0 scikit-learn==1.9.0 requests==2.34.2
  python -m pip install -q --no-cache-dir --no-deps augraphy==8.2.6
  python -m pip install -q --no-cache-dir --no-deps --ignore-requires-python -e "$REPO"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$SYS_MARKER"
fi

# --- 2a. main venv: pinned retrieval stack + wrapper extras ------------------
main_ok() {
  [ -f "$MAIN_MARKER" ] && [ -x "$MAIN_PY" ] && MAIN_TORCH_PIN="$MAIN_TORCH_PIN" "$MAIN_PY" - <<'PY' >/dev/null 2>&1
import os
import colpali_engine, transformers  # noqa: F401
assert transformers.__version__ == "5.12.1", transformers.__version__
import torch
# venv-local pinned torch (jina RCA 2026-07-09), NOT the image nightly:
assert torch.__version__.split("+")[0] == os.environ["MAIN_TORCH_PIN"], torch.__version__
# torchaudio must stay UN-IMPORTABLE (w9 p1 incident: the image build's ABI
# dies at transformers' eager loss_rnnt import; absence is guarded fine):
try:
    import torchaudio  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("torchaudio importable - ABI risk (fleet runs torchaudio-free)")
# CUDA availability + kernel probe (w12 p3: arch-mismatched wheels die at
# the first kernel; w14 p5: driver too old for the CUDA build -> silent CPU
# fallback at 1/200th speed - fail HERE so the build re-runs):
assert torch.cuda.is_available(), "cuda unavailable - driver/wheel mismatch"
assert float((torch.zeros(2, device="cuda") + 1).sum().item()) == 2.0
PY
}
if main_ok; then
  echo "[validate] main venv ok - skipping"
else
  echo "[validate] building main venv -> $MAIN_VENV"
  python -m venv --system-site-packages "$MAIN_VENV"
  "$MAIN_PY" -m pip install -q --no-cache-dir --upgrade pip
  # Pinned torch FIRST (identical to matrix_pod.sh - the shared v3 marker
  # requires both scripts to build the same venv): venv-local torch +
  # torchvision shadow the image's nightly builds; torchaudio stays ABSENT.
  echo "[validate] pinning main venv torch==$MAIN_TORCH_PIN torchvision==$MAIN_TORCHVISION_PIN ($TORCH_INDEX_URL)"
  "$MAIN_PY" -m pip install -q --no-cache-dir \
    "torch==$MAIN_TORCH_PIN" "torchvision==$MAIN_TORCHVISION_PIN" \
    --index-url "$TORCH_INDEX_URL"
  # colpali-engine 0.3.17 declares torch<2.12.0: --no-deps so pip cannot touch
  # the pinned torch (same contract as gate_benchmark.sh / matrix_pod.sh).
  "$MAIN_PY" -m pip install -q --no-cache-dir --no-deps colpali-engine==0.3.17
  "$MAIN_PY" -m pip install -q --no-cache-dir \
    transformers==5.12.1 peft==0.19.1 accelerate==1.14.0 tokenizers==0.22.2 safetensors==0.8.0
  if [ -n "$VAL_WRAPPER_PIP" ]; then
    echo "[validate] installing wrapper extras: $VAL_WRAPPER_PIP"
    # shellcheck disable=SC2086
    "$MAIN_PY" -m pip install -q --no-cache-dir $VAL_WRAPPER_PIP
  fi
  date -u +%Y-%m-%dT%H:%M:%SZ > "$MAIN_MARKER"
fi

# --- 2b. surya venv: isolated OCR engine (validation target, task d) ---------
# surya-ocr==0.17.1 declares transformers>=4.56.1 with NO upper bound, and
# transformers 5.x breaks SuryaDecoderConfig ('pad_token_id' - the W5' failure,
# datalab-to/surya#484), so transformers is co-pinned to 4.57.3 (the last 4.x
# line). The venv gets ONLY surya's own dep set: docrobust and the main 5.12.1
# stack are NEVER installed here (the extraction shim below needs neither).
# (The nemo-legacy venv + flash-attn wheel step were RETIRED 2026-07-08.)
surya_ok() {
  [ -f "$SURYA_MARKER" ] && [ -x "$SURYA_PY" ] && "$SURYA_PY" - <<'PY' >/dev/null 2>&1
import surya  # noqa: F401
import transformers

assert int(transformers.__version__.split(".")[0]) < 5, transformers.__version__
PY
}
surya_probe() {
  # Post-install LOAD probe: import + predictor build + a tiny-image
  # recognition pass, so issue-#484-class breakage fails the SETUP stage
  # loudly instead of surfacing OCRUnavailable mid-run. Downloads the surya
  # checkpoints (~1.4 GB) once, pre-warming them for the extraction stage.
  "$SURYA_PY" - <<'PY'
import transformers

assert int(transformers.__version__.split(".")[0]) < 5, (
    "transformers %s in the surya venv - needs <5 (datalab-to/surya#484)"
    % transformers.__version__
)

from PIL import Image, ImageDraw

import surya  # noqa: F401
from surya.detection import DetectionPredictor
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor

img = Image.new("RGB", (256, 96), "white")
ImageDraw.Draw(img).text((12, 30), "probe 123", fill="black")
rec = RecognitionPredictor(FoundationPredictor())
det = DetectionPredictor()
preds = rec([img], det_predictor=det)
assert len(preds) == 1, "probe: %d predictions for 1 image" % len(preds)
print("[surya-probe] OK: predictors built + 1 page recognized")
PY
}
SURYA_VENV_OK=1
if surya_ok; then
  echo "[validate] surya venv ok - skipping"
else
  echo "[validate] building surya venv -> $SURYA_VENV (surya-ocr==0.17.1 + transformers==4.57.3, isolated)"
  SURYA_VENV_OK=0
  if python -m venv --system-site-packages "$SURYA_VENV" \
     && "$SURYA_PY" -m pip install -q --no-cache-dir --upgrade pip \
     && "$SURYA_PY" -m pip install -q --no-cache-dir surya-ocr==0.17.1 transformers==4.57.3; then
    echo "[validate] surya load probe (predictor init on a tiny image) ..."
    if surya_probe; then
      SURYA_VENV_OK=1
      date -u +%Y-%m-%dT%H:%M:%SZ > "$SURYA_MARKER"
    else
      # Unlike matrix_pod.sh this is a validation FAILURE, not a warning: the
      # surya row is recorded validated=false below (task d).
      echo "[validate] ERROR: surya load probe FAILED - surya row will be marked failed" >&2
    fi
  else
    echo "[validate] ERROR: surya venv build FAILED - surya row will be marked failed" >&2
  fi
fi

TORCH_AFTER=$(python -c "import torch; print(torch.__version__)")
if [ "$TORCH_BEFORE" != "$TORCH_AFTER" ]; then
  echo "[validate] FATAL: pip replaced the system torch ($TORCH_BEFORE -> $TORCH_AFTER)" >&2
  exit 4
fi

# --- 3. corpus: shiftproject pages at the REGISTRY pin + query texts ---------
cat > /workspace/val_fetch_pages.py <<'PY'
"""Fetch ~N unique shiftproject pages + query texts at the registry pin.

The revision comes from docrobust.data.registry (never hardcoded here);
existing pages (including a reused /workspace/gate_pages) are kept. Query
texts are the first non-null `query` values in streaming row order.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/docrobust/src")

FALLBACK_QUERY = "What is the total energy consumption reported in this document?"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--queries-out", type=Path, required=True)
    parser.add_argument("--n-pages", type=int, default=60)
    parser.add_argument("--n-queries", type=int, default=8)
    parser.add_argument("--reuse-dir", type=Path, default=None)
    args = parser.parse_args()

    from docrobust.data.registry import get_subset

    spec = get_subset("shiftproject")
    args.pages_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_dir and args.reuse_dir.is_dir():
        import shutil

        for src in sorted(args.reuse_dir.glob("*.png")):
            dst = args.pages_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)

    seen = {p.stem for p in args.pages_dir.glob("*.png")}
    need_pages = len(seen) < args.n_pages
    need_queries = not args.queries_out.is_file()
    if not need_pages and not need_queries:
        print(f"[fetch] cached: {len(seen)} pages + queries present", flush=True)
        return 0

    from datasets import load_dataset

    print(f"[fetch] streaming {spec.hf_repo} @ {spec.hf_revision[:12]} (registry pin)", flush=True)
    ds = load_dataset(spec.hf_repo, split="test", revision=spec.hf_revision, streaming=True)
    queries: list[str] = []
    for row in ds:
        stem = Path(row["image_filename"]).stem
        if stem not in seen and len(seen) < args.n_pages:
            seen.add(stem)
            row["image"].convert("RGB").save(args.pages_dir / (stem + ".png"), format="PNG")
        query = row.get("query")
        if query is not None and str(query).strip() and len(queries) < args.n_queries:
            queries.append(str(query).strip())
        if len(seen) >= args.n_pages and len(queries) >= args.n_queries:
            break
    while len(queries) < args.n_queries:  # shiftproject has 100 non-null queries; belt-and-braces
        queries.append(FALLBACK_QUERY)
    args.queries_out.write_text(json.dumps(queries, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[fetch] ready: {len(seen)} pages, {len(queries)} queries", flush=True)
    return 0


if __name__ == "__main__":
    import os as _os
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Hard-exit before interpreter finalization: numba+torch+pyarrow teardown
    # races a PyGILState_Release fatal abort (observed 2026-07-08, rc=134 with
    # all work complete). main()'s true return code is preserved.
    _os._exit(_rc or 0)
PY
python /workspace/val_fetch_pages.py \
  --pages-dir "$PAGES_DIR" --queries-out "$QUERIES_FILE" \
  --n-pages "$TOTAL_PAGES" --n-queries 8 --reuse-dir /workspace/gate_pages
page_count=$(find "$PAGES_DIR" -name '*.png' 2>/dev/null | wc -l)
if [ "$page_count" -lt "$TOTAL_PAGES" ] || [ ! -s "$QUERIES_FILE" ]; then
  echo "[fetch] FATAL: artifacts incomplete (pages=$page_count/$TOTAL_PAGES)"
  exit 4
fi
echo "[fetch] artifact check passed: $page_count pages + queries file"

# --- 4. write the stage drivers ----------------------------------------------
cat > /workspace/val_measure.py <<'PY'
"""W5' compact per-row validation benchmark (MAIN venv; py3.11-safe).

Each requested default-env result row is built through the SAME
model_registry.build_retriever path scripts/run_matrix.py uses, then:
clean pages/s + peak VRAM at the row's batch_default (halving on OOM), a
shard-style corrupted set (corrupt_page + JPEG q85 round-trip; VALIDATION
ONLY), and a scoring sanity check (score_matrix shape + finiteness). One
row's failure never kills the run; --out is checkpointed after every row.
"""
import argparse
import gc
import io
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/workspace/docrobust/src")

import docrobust.corruptions  # noqa: F401  (registers the taxonomy; corruptions-before-torch)
from docrobust.corruptions import base as corr_base
from docrobust.data.loader import corrupt_page


def log(msg):
    print("[validate] %s" % msg, flush=True)


def load_arrays(paths):
    import numpy as np
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return out


def shard_style_jpeg(arr):
    """JPEG q85 round-trip: mimics the released shard pixels (build_shards --jpeg-quality 85)."""
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def cuda_sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_reset():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def vram_peak_gb():
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def timed_embed(retriever, arrays, batch):
    """(embeddings, seconds, batch_used, oom_note) with halving OOM backoff."""
    import torch

    note = ""
    b = int(batch)
    while True:
        cuda_reset()
        try:
            cuda_sync()
            t0 = time.perf_counter()
            embs = retriever.embed_pages(arrays, batch_size=b)
            cuda_sync()
            return embs, time.perf_counter() - t0, b, note
        except torch.cuda.OutOfMemoryError:
            cuda_reset()
            if b <= 1:
                raise
            note += "OOM at batch %d; " % b
            b = max(1, b // 2)


def classify_error(exc):
    text = "%s: %s" % (type(exc).__name__, exc)
    low = text.lower()
    gated = ("gated", "403", "401", "authorized", "access to model", "accept the conditions", "restricted")
    return ("gated" if any(m in low for m in gated) else "failed"), text


def failure_details(exc):
    """Full traceback CHAIN (+ any per-backend load errors the wrapper kept).

    The W5' nemo model-load failure surfaced as a bare 'could not load ...
    with any attention backend' with the per-backend tracebacks LOST from the
    results JSON - so failures now persist the whole chain. Wrappers may
    attach ``backend_errors`` ({backend: exception|text}) to the raised
    error (or its __cause__); each entry is formatted separately.
    """
    parts = ["".join(traceback.format_exception(type(exc), exc, exc.__traceback__))]
    backend_errors = getattr(exc, "backend_errors", None) or getattr(
        getattr(exc, "__cause__", None), "backend_errors", None
    )
    if isinstance(backend_errors, dict):
        for backend, err in backend_errors.items():
            if isinstance(err, BaseException):
                detail = "".join(traceback.format_exception(type(err), err, err.__traceback__))
            else:
                detail = str(err)
            parts.append("--- attention backend %r ---\n%s" % (backend, detail))
    return "\n".join(parts)


def bench_row(key, spec, arrays, corrupted, texts):
    import torch

    from docrobust.retrieval import models as model_registry
    from docrobust.retrieval.base import score_matrix

    batch = int(spec.get("batch_default") or 4)
    entry = {
        "pages_per_s": None,
        "vram_peak_gb": None,
        "batch": batch,
        "validated": False,
        "notes": "",
        "model_id": spec["model_id"],
        "embedding_type": spec["embedding_type"],
    }
    retriever = model_registry.build_retriever(spec, mode=None, device=None, dtype=None)
    log("%s: loading + warmup (2 pages)" % key)
    retriever.embed_pages(arrays[:2], batch_size=min(2, batch))
    entry["revision"] = getattr(retriever, "loaded_revision", None) or spec.get("revision")

    embs, dt, b, note = timed_embed(retriever, arrays, batch)
    entry["batch"] = b
    entry["pages_per_s"] = round(len(arrays) / dt, 3)
    entry["embed_seconds"] = round(dt, 2)
    entry["vram_peak_gb"] = vram_peak_gb()
    if spec["embedding_type"] == "multi":
        entry["mean_tokens_per_page"] = round(sum(int(e.shape[0]) for e in embs) / len(embs), 1)
    log("%s: clean %d pages @ batch %d -> %.3f pages/s, %s GB peak"
        % (key, len(arrays), b, entry["pages_per_s"], entry["vram_peak_gb"]))

    q_embs = retriever.embed_queries(list(texts))
    scores = score_matrix(q_embs, embs, retriever.scoring)
    shape_ok = tuple(scores.shape) == (len(texts), len(arrays))
    finite_ok = bool(torch.isfinite(scores).all().item())
    entry["scoring"] = retriever.scoring
    entry["score_shape_ok"] = shape_ok
    entry["score_finite_ok"] = finite_ok
    del q_embs, scores, embs

    c_embs, c_dt, cb, c_note = timed_embed(retriever, corrupted, b)
    entry["corrupted_pages_per_s"] = round(len(corrupted) / c_dt, 3)
    entry["corrupted_batch"] = cb
    del c_embs

    entry["validated"] = shape_ok and finite_ok
    notes = note + c_note
    if not shape_ok:
        notes += "score shape mismatch; "
    if not finite_ok:
        notes += "non-finite scores; "
    entry["notes"] = notes.strip() or "GPU-validated on real full-res registry pages"
    del retriever
    cuda_reset()
    return entry


def env_versions():
    import platform
    from importlib import metadata as md

    def v(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    info = {"python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception as exc:  # noqa: BLE001 - report, never crash the validation here
        info["torch_probe_error"] = str(exc)
    for pkg in ("transformers", "colpali-engine", "sentence-transformers", "peft",
                "accelerate", "numpy", "pillow"):
        info[pkg] = v(pkg)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description="W5' per-row validation (in-pod, main venv)")
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-pages", type=int, default=30)
    parser.add_argument("--n-corrupt", type=int, default=10)
    parser.add_argument("--condition", default="defocus_blur:2")
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args(argv)

    corrupt_name, _, sev_text = args.condition.partition(":")
    corrupt_sev = int(sev_text or "2")
    corr_base.get(corrupt_name)  # fail fast on typos, with the known-names list

    paths = sorted(args.pages_dir.glob("*.png"))[: args.n_pages]
    if len(paths) < args.n_pages:
        log("WARNING: only %d pages available (wanted %d)" % (len(paths), args.n_pages))
    arrays = load_arrays(paths)
    texts = json.loads(args.queries.read_text(encoding="utf-8"))[:4]

    log("generating %d shard-style corrupted pages (%s)" % (args.n_corrupt, args.condition))
    corrupted = [
        shard_style_jpeg(corrupt_page("shiftproject", p.stem, arr, corrupt_name, corrupt_sev)[0])
        for p, arr in zip(paths[: args.n_corrupt], arrays[: args.n_corrupt])
    ]

    from docrobust.retrieval import models as model_registry

    specs = model_registry.load_specs()
    unknown = [m for m in args.models if m not in specs]
    if unknown:
        log("FATAL: unknown row keys %s; known: %s" % (unknown, sorted(specs)))
        return 2

    fragment = {
        "schema": "docrobust.pod_validation_rows.v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "n_pages": len(arrays),
        "n_corrupt_pages": len(corrupted),
        "condition": args.condition,
        "full_resolution_pages": True,
        "env": env_versions(),
        "rows": {},
    }

    def checkpoint():
        args.out.write_text(json.dumps(fragment, indent=1), encoding="utf-8")

    checkpoint()
    for key in args.models:
        spec = specs[key]
        if spec["env"] != "default":
            fragment["rows"][key] = {
                "pages_per_s": None, "vram_peak_gb": None, "batch": None,
                "validated": False,
                "notes": "env %r rows run in their own stage (val_nemo.py)" % spec["env"],
            }
            checkpoint()
            continue
        try:
            fragment["rows"][key] = bench_row(key, spec, arrays, corrupted, texts)
        except Exception as exc:  # noqa: BLE001 - one row never kills the validation
            status, text = classify_error(exc)
            log("%s: %s -> %s" % (key, status.upper(), text))
            traceback.print_exc()
            fragment["rows"][key] = {
                "pages_per_s": None, "vram_peak_gb": None,
                "batch": spec.get("batch_default"), "validated": False,
                "notes": ("%s: %s" % (status, text))[:500],
                "traceback": failure_details(exc)[:12000],
            }
            cuda_reset()
        checkpoint()
    log("wrote %s" % args.out)
    ok = sum(1 for e in fragment["rows"].values() if e.get("validated"))
    log("rows validated: %d/%d" % (ok, len(fragment["rows"])))
    return 0


if __name__ == "__main__":
    import os as _os
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Hard-exit before interpreter finalization: numba+torch+pyarrow teardown
    # races a PyGILState_Release fatal abort (observed 2026-07-08, rc=134 with
    # all work complete). main()'s true return code is preserved.
    _os._exit(_rc or 0)
PY

cat > /workspace/val_nemo.py <<'PY'
"""Nemotron ColEmbed V2 pod validation (MAIN venv - the nemo-legacy venv was
retired 2026-07-08; the 3B V2 row loads on the pinned 5.12.1 stack).

(1) BLOCKING equivalence check, delegated to the wrapper's own gate
(nemo_colembed.run_equivalence_check): ONE forward pass scored by the
card-native get_scores AND docrobust score_maxsim over the normalized
embeddings, on --eq-pages x --eq-queries; relative mismatch (max-norm,
absolute floor 1.0) > --tol HARD-FAILS the row.
(2) Compact throughput: clean pages/s + peak VRAM at --batch (halving on
OOM) + a shard-style corrupted set, mirroring val_measure.py.

--out is checkpointed after every phase, so a crash still leaves partials;
model-load failures persist the full traceback chain (failure_details).
"""
import argparse
import gc
import io
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/workspace/docrobust/src")

import docrobust.corruptions  # noqa: F401  (registers the taxonomy; corruptions-before-torch)
from docrobust.data.loader import corrupt_page


def log(msg):
    print("[validate:nemo] %s" % msg, flush=True)


def load_arrays(paths):
    import numpy as np
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return out


def shard_style_jpeg(arr):
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def cuda_sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_reset():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def vram_peak_gb():
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def timed_embed(retriever, arrays, batch):
    import torch

    note = ""
    b = int(batch)
    while True:
        cuda_reset()
        try:
            cuda_sync()
            t0 = time.perf_counter()
            embs = retriever.embed_pages(arrays, batch_size=b)
            cuda_sync()
            return embs, time.perf_counter() - t0, b, note
        except torch.cuda.OutOfMemoryError:
            cuda_reset()
            if b <= 1:
                raise
            note += "OOM at batch %d; " % b
            b = max(1, b // 2)


def failure_details(exc):
    """Full traceback CHAIN (+ any per-backend load errors the wrapper kept).

    The W5' failure lost the per-attention-backend tracebacks behind 'could
    not load ... with any attention backend'; the results JSON now carries
    the whole chain, plus every entry of a ``backend_errors`` dict when the
    wrapper (or its __cause__) attached one.
    """
    parts = ["".join(traceback.format_exception(type(exc), exc, exc.__traceback__))]
    backend_errors = getattr(exc, "backend_errors", None) or getattr(
        getattr(exc, "__cause__", None), "backend_errors", None
    )
    if isinstance(backend_errors, dict):
        for backend, err in backend_errors.items():
            if isinstance(err, BaseException):
                detail = "".join(traceback.format_exception(type(err), err, err.__traceback__))
            else:
                detail = str(err)
            parts.append("--- attention backend %r ---\n%s" % (backend, detail))
    return "\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Nemo equivalence + throughput (in-pod, main venv)")
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-pages", type=int, default=30)
    parser.add_argument("--n-corrupt", type=int, default=10)
    parser.add_argument("--condition", default="defocus_blur:2")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eq-pages", type=int, default=8)
    parser.add_argument("--eq-queries", type=int, default=4)
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args(argv)

    from docrobust.retrieval.nemo_colembed import (
        MODEL_SPECS,
        NemotronColEmbedRetriever,
        run_equivalence_check,
    )

    spec = MODEL_SPECS["nemotron_colembed_3b_v2"]
    row = {
        "pages_per_s": None, "vram_peak_gb": None, "batch": args.batch,
        "validated": False, "notes": "", "model_id": spec["model_id"],
        "revision": spec["revision"], "env": spec.get("env", "default"),
    }
    out = {
        "schema": "docrobust.pod_validation_nemo.v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "row": row,
        "equivalence": None,
    }

    def checkpoint():
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    checkpoint()
    paths = sorted(args.pages_dir.glob("*.png"))[: args.n_pages]
    arrays = load_arrays(paths)
    texts = json.loads(args.queries.read_text(encoding="utf-8"))[: args.eq_queries]

    retriever = NemotronColEmbedRetriever()
    try:
        # -- (1) BLOCKING equivalence: the wrapper's own gate (one forward
        # pass, scored by card-native get_scores AND score_maxsim) ------------
        eq_imgs = arrays[: args.eq_pages]
        log("equivalence: %d queries x %d pages, tol=%g (max-norm relative, floor 1.0)"
            % (len(texts), len(eq_imgs), args.tol))
        eq = run_equivalence_check(
            texts, eq_imgs, retriever=retriever, tolerance=args.tol, batch_size=args.batch
        )
        out["equivalence"] = eq
        checkpoint()
        log("equivalence: %s (%s)" % ("PASSED" if eq.get("passed") else "FAILED", json.dumps(eq)))

        # -- (2) compact throughput --------------------------------------------
        embs, dt, b, note = timed_embed(retriever, arrays, args.batch)
        row["batch"] = b
        row["pages_per_s"] = round(len(arrays) / dt, 3)
        row["embed_seconds"] = round(dt, 2)
        row["vram_peak_gb"] = vram_peak_gb()
        row["mean_tokens_per_page"] = round(sum(int(e.shape[0]) for e in embs) / len(embs), 1)
        del embs
        log("clean %d pages @ batch %d -> %.3f pages/s" % (len(arrays), b, row["pages_per_s"]))

        corrupt_name, _, sev_text = args.condition.partition(":")
        corrupted = [
            shard_style_jpeg(corrupt_page("shiftproject", p.stem, a, corrupt_name, int(sev_text or "2"))[0])
            for p, a in zip(paths[: args.n_corrupt], arrays[: args.n_corrupt])
        ]
        c_embs, c_dt, cb, c_note = timed_embed(retriever, corrupted, b)
        row["corrupted_pages_per_s"] = round(len(corrupted) / c_dt, 3)
        del c_embs

        row["validated"] = bool(eq.get("passed"))
        row["notes"] = (note + c_note + (
            "BLOCKING equivalence PASSED (get_scores vs score_maxsim)" if eq.get("passed")
            else "BLOCKING equivalence FAILED: max_rel_diff=%s > tol=%s"
                 % (eq.get("max_rel_diff", eq.get("error")), args.tol)
        )).strip()
    except Exception as exc:  # noqa: BLE001 - always leave a JSON behind
        log("FAILED: %s: %s" % (type(exc).__name__, exc))
        traceback.print_exc()
        row["notes"] = ("failed: %s: %s" % (type(exc).__name__, exc))[:500]
        row["traceback"] = failure_details(exc)[:12000]
    checkpoint()
    log("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    import os as _os
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Hard-exit before interpreter finalization: numba+torch+pyarrow teardown
    # races a PyGILState_Release fatal abort (observed 2026-07-08, rc=134 with
    # all work complete). main()'s true return code is preserved.
    _os._exit(_rc or 0)
PY

cat > /workspace/val_surya.py <<'PY'
"""Surya extraction SHIM (SURYA venv, surya-ocr==0.17.1) - NO docrobust import.

The isolated surya venv carries ONLY surya's own pinned dep set (its
transformers<5 line conflicts with the main 5.12.1 stack, datalab-to/surya
issue #484), so this shim is fully self-contained: it reads page PNGs and
appends rows to the TextExtractionCache JSONL layout
(<cache-root>/surya/shiftproject/clean.jsonl, rows
{image_id, text, engine, ts}) that the MAIN venv then re-reads cache-only
strict (val_surya_reread.py; ocr_baselines driver note 4). Resume-safe:
already-cached ids are skipped, one flushed JSON row per batch.
"""
import argparse
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


def log(msg):
    print("[validate:surya] %s" % msg, flush=True)


def stack_versions():
    from importlib import metadata as ilmd

    def _v(pkg):
        try:
            return ilmd.version(pkg)
        except ilmd.PackageNotFoundError:
            return None

    return {pkg: _v(pkg) for pkg in ("surya-ocr", "transformers", "torch", "pillow")}


def read_cached(path):
    """{image_id: text} from an existing cache JSONL; torn tail lines dropped."""
    texts = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue  # torn tail from a killed run: recomputed on resume
            texts[row["image_id"]] = row["text"]
    return texts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Surya extraction shim (in-pod, surya venv)")
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-pages", type=int, default=20)
    parser.add_argument("--cache-root", type=Path, default=Path("/workspace/ocr_text_val"))
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args(argv)

    row = {
        "pages_per_s": None, "vram_peak_gb": None, "batch": args.batch,
        "validated": False, "extraction_ok": False, "notes": "",
        "model_id": "ocr/surya-extraction", "engine_pin": "surya-ocr==0.17.1",
    }
    out = {
        "schema": "docrobust.pod_validation_surya.v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "versions": stack_versions(),
        "row": row,
    }

    def checkpoint():
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    checkpoint()
    try:
        import torch
        from PIL import Image
        from surya.detection import DetectionPredictor
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor

        paths = sorted(args.pages_dir.glob("*.png"))[: args.n_pages]
        ids = [p.stem for p in paths]
        # TextExtractionCache layout: <root>/<engine>/<subset>/<condition>.jsonl
        cache_path = args.cache_root / "surya" / "shiftproject" / "clean.jsonl"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        texts = read_cached(cache_path)
        missing = [p for p in paths if p.stem not in texts]

        log("extracting %d pages (%d cached) at batch %d ..."
            % (len(missing), len(ids) - len(missing), args.batch))
        rec = RecognitionPredictor(FoundationPredictor())
        det = DetectionPredictor()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with cache_path.open("a", encoding="utf-8") as fh:
            for start in range(0, len(missing), args.batch):
                chunk = missing[start : start + args.batch]
                pils = []
                for p in chunk:
                    with Image.open(p) as im:
                        pils.append(im.convert("RGB"))
                preds = rec(pils, det_predictor=det)
                assert len(preds) == len(pils), (
                    "surya returned %d results for %d images" % (len(preds), len(pils))
                )
                for p, pred in zip(chunk, preds):
                    text = "\n".join(line.text for line in pred.text_lines)
                    fh.write(
                        json.dumps(
                            {"image_id": p.stem, "text": text, "engine": "surya",
                             "ts": datetime.now(timezone.utc).isoformat()},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    texts[p.stem] = text
                fh.flush()  # checkpoint: killed runs resume after this batch
                log("%d/%d pages" % (min(start + args.batch, len(missing)), len(missing)))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if missing:
            row["pages_per_s"] = round(len(missing) / dt, 3)
            row["extract_seconds"] = round(dt, 2)
        else:
            row["notes"] = "all pages already cached; extraction rate not remeasured; "
        if torch.cuda.is_available():
            row["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

        nonempty = sum(1 for i in ids if str(texts.get(i, "")).strip())
        row["nonempty_fraction"] = round(nonempty / max(1, len(ids)), 3)
        row["mean_chars_per_page"] = round(
            sum(len(texts.get(i, "")) for i in ids) / max(1, len(ids)), 1
        )
        row["extraction_ok"] = all(i in texts for i in ids)
        row["cache_jsonl"] = str(cache_path)
        row["notes"] += (
            "extraction OK; validated after the main-env cache-only re-read"
            if row["extraction_ok"]
            else "extraction incomplete: %d of %d ids missing"
            % (sum(1 for i in ids if i not in texts), len(ids))
        )
        log("extraction done: %s pages/s, nonempty %.0f%%"
            % (row["pages_per_s"], 100 * row["nonempty_fraction"]))
    except Exception as exc:  # noqa: BLE001 - always leave a JSON behind
        log("FAILED: %s: %s" % (type(exc).__name__, exc))
        traceback.print_exc()
        row["notes"] = ("failed: %s: %s" % (type(exc).__name__, exc))[:500]
        row["traceback"] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )[:12000]
    checkpoint()
    log("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    import os as _os
    import sys

    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Hard-exit before interpreter finalization (teardown-race guard shared
    # with the other stage drivers). main()'s true return code is preserved.
    _os._exit(_rc or 0)
PY

cat > /workspace/val_surya_reread.py <<'PY'
"""Cache-only strict re-read of the surya extraction (MAIN venv).

Proves the pod-decoupled flow of ocr_baselines driver note 4: a FRESH
TextExtractionCache with engine=None (cache-only STRICT) must satisfy every
id the isolated-venv shim extracted - i.e. the scoring env will find every
text without importing surya. Updates the shim's fragment JSON in place
(cache_reread_ok / validated / notes).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, "/workspace/docrobust/src")

# ocr_baselines imports the corruptions stack before torch (its own
# import-order guard); importing it first keeps that contract here too.
from docrobust.retrieval.ocr_baselines import TextExtractionCache


def log(msg):
    print("[validate:surya-reread] %s" % msg, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Surya cache-only re-read (in-pod, main venv)")
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--n-pages", type=int, default=20)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)

    out = json.loads(args.results.read_text(encoding="utf-8"))
    row = out.setdefault("row", {})
    ids = [p.stem for p in sorted(args.pages_dir.glob("*.png"))[: args.n_pages]]

    # The image callables raise, proving no page is re-resolved on a cache hit.
    def boom():
        raise RuntimeError("cache-only mode resolved an image (unexpected cache miss)")

    try:
        if not row.get("extraction_ok"):
            row["cache_reread_ok"] = False
            row["validated"] = False
            row["notes"] = (row.get("notes") or "") + " | cache re-read skipped: extraction failed"
        else:
            strict = TextExtractionCache(args.cache_root)
            reread = strict.extract_texts(
                "shiftproject", "clean", {i: boom for i in ids}, None, engine_name="surya"
            )
            missing = [i for i in ids if i not in reread]
            nonempty = sum(1 for i in ids if str(reread.get(i, "")).strip())
            frac = nonempty / max(1, len(ids))
            row["cache_reread_ok"] = not missing
            row["nonempty_fraction"] = round(frac, 3)
            row["validated"] = not missing and frac >= 0.8
            row["notes"] = (
                "isolated-venv extraction + main-env cache-only strict re-read OK"
                if row["validated"]
                else "cache_reread_ok=%s nonempty_fraction=%.2f (threshold 0.8)"
                % (not missing, frac)
            )
            log("re-read %d ids: cache_reread_ok=%s nonempty %.0f%%"
                % (len(ids), not missing, 100 * frac))
    except Exception as exc:  # noqa: BLE001 - always leave a JSON behind
        log("FAILED: %s: %s" % (type(exc).__name__, exc))
        traceback.print_exc()
        row["cache_reread_ok"] = False
        row["validated"] = False
        row["notes"] = (row.get("notes") or "") + " | reread failed: %s: %s" % (
            type(exc).__name__, exc,
        )
        row["traceback"] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )[:12000]
    args.results.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log("updated %s" % args.results)
    return 0


if __name__ == "__main__":
    import os as _os

    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Hard-exit before interpreter finalization: numba+torch+pyarrow teardown
    # races a PyGILState_Release fatal abort (observed 2026-07-08, rc=134 with
    # all work complete). main()'s true return code is preserved.
    _os._exit(_rc or 0)
PY

cat > /workspace/val_merge.py <<'PY'
"""Merge the stage fragments into /workspace/pod_validation.json.

Schema docrobust.pod_validation.v1: {schema, ts, pod_id, subset, n_pages,
n_corrupt_pages, condition, stage_rc, env, nemo_equivalence, rows}. Every row
carries at least {pages_per_s, vram_peak_gb, batch, validated, notes}; a
stage that crashed without a fragment yields a validated=false row.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = ("pages_per_s", "vram_peak_gb", "batch", "validated", "notes")


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def normalize(row):
    out = dict(row or {})
    for key in REQUIRED:
        out.setdefault(key, None)
    out["validated"] = bool(out.get("validated"))
    out["notes"] = out.get("notes") or ""
    return out


def crashed(stage, rc):
    return normalize({"notes": "%s runner produced no results (rc=%s); see run log" % (stage, rc)})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--nemo", type=Path, required=True)
    parser.add_argument("--surya", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rc-measure", type=int, required=True)
    parser.add_argument("--rc-nemo", type=int, required=True)
    parser.add_argument("--rc-surya", type=int, required=True)
    parser.add_argument("--n-pages", type=int, required=True)
    parser.add_argument("--n-corrupt", type=int, required=True)
    parser.add_argument("--condition", required=True)
    args = parser.parse_args(argv)

    rows_frag = load(args.rows)
    nemo_frag = load(args.nemo)
    surya_frag = load(args.surya)

    rows = {}
    if rows_frag and isinstance(rows_frag.get("rows"), dict):
        for key, row in rows_frag["rows"].items():
            rows[key] = normalize(row)
    elif args.rc_measure != 0:
        rows["_measure_stage"] = crashed("measure", args.rc_measure)

    rows["nemotron_colembed_3b_v2"] = (
        normalize(nemo_frag["row"]) if nemo_frag and nemo_frag.get("row")
        else crashed("nemo", args.rc_nemo)
    )
    rows["surya_extraction"] = (
        normalize(surya_frag["row"]) if surya_frag and surya_frag.get("row")
        else crashed("surya", args.rc_surya)
    )

    equivalence = (nemo_frag or {}).get("equivalence") or {
        "passed": False,
        "error": "nemo runner produced no equivalence result (rc=%s)" % args.rc_nemo,
    }

    env = (rows_frag or {}).get("env")
    if not env:
        env = {}
        try:
            import torch

            env["torch"] = torch.__version__
            if torch.cuda.is_available():
                env["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass

    result = {
        "schema": "docrobust.pod_validation.v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "pod_id": os.environ.get("RUNPOD_POD_ID"),
        "subset": "shiftproject",
        "n_pages": args.n_pages,
        "n_corrupt_pages": args.n_corrupt,
        "condition": args.condition,
        "stage_rc": {"measure": args.rc_measure, "nemo": args.rc_nemo, "surya": args.rc_surya},
        "env": env,
        "nemo_equivalence": equivalence,
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    ok = sum(1 for r in rows.values() if r["validated"])
    print("[validate] merged %d rows (%d validated) -> %s" % (len(rows), ok, args.out), flush=True)
    return 0


if __name__ == "__main__":
    import os as _os
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Hard-exit before interpreter finalization: numba+torch+pyarrow teardown
    # races a PyGILState_Release fatal abort (observed 2026-07-08, rc=134 with
    # all work complete). main()'s true return code is preserved.
    _os._exit(_rc or 0)
PY

# --- 5. run the stages (each rc captured; one crash never hides the others) --
echo "[validate] ===== stage 1/3: per-row benchmark (main venv) ====="
echo "[validate] rows: $MODELS"
set +e
# shellcheck disable=SC2086
"$MAIN_PY" /workspace/val_measure.py \
  --pages-dir "$PAGES_DIR" --queries "$QUERIES_FILE" --out "$ROWS_JSON" \
  --n-pages "$N_PAGES" --n-corrupt "$CORRUPT_PAGES" --condition "$CONDITION" \
  --models $MODELS
RC_MEASURE=$?
set -e
echo "[validate] measure stage rc=$RC_MEASURE"

echo "[validate] ===== stage 2/3: Nemo equivalence + throughput (main venv) ====="
if [ "${VAL_SKIP_NEMO:-0}" = "1" ]; then
  echo "[validate] VAL_SKIP_NEMO=1 - skipping the nemo stage (row recorded as skipped; gate bypassed)"
  RC_NEMO=0
  python - "$NEMO_JSON" <<'PY'
import json
import sys
from datetime import datetime, timezone

payload = {
    "schema": "docrobust.pod_validation_nemo.v1",
    "ts": datetime.now(timezone.utc).isoformat(),
    "row": {
        "pages_per_s": None, "vram_peak_gb": None, "batch": None,
        "validated": False, "notes": "nemo stage skipped (VAL_SKIP_NEMO=1)",
    },
    "equivalence": {
        "passed": False, "skipped": True,
        "error": "nemo stage skipped (VAL_SKIP_NEMO=1)",
    },
}
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(payload, indent=1))
PY
else
  set +e
  "$MAIN_PY" /workspace/val_nemo.py \
    --pages-dir "$PAGES_DIR" --queries "$QUERIES_FILE" --out "$NEMO_JSON" \
    --n-pages "$N_PAGES" --n-corrupt "$CORRUPT_PAGES" --condition "$CONDITION" \
    --eq-pages "$NEMO_PAGES" --eq-queries "$NEMO_QUERIES" --tol "$NEMO_TOL"
  RC_NEMO=$?
  set -e
fi
echo "[validate] nemo stage rc=$RC_NEMO"

echo "[validate] ===== stage 3/3: Surya extraction (surya venv shim + main-venv re-read) ====="
if [ "$SURYA_VENV_OK" = "1" ]; then
  set +e
  "$SURYA_PY" /workspace/val_surya.py \
    --pages-dir "$PAGES_DIR" --out "$SURYA_JSON" \
    --n-pages "$SURYA_PAGES" --cache-root "$OCR_CACHE"
  RC_SURYA=$?
  set -e
  if [ "$RC_SURYA" -eq 0 ]; then
    # Cache-only strict re-read in the MAIN venv (driver note 4): the scoring
    # env must find every extracted text with engine=None, no surya import.
    set +e
    "$MAIN_PY" /workspace/val_surya_reread.py \
      --pages-dir "$PAGES_DIR" --n-pages "$SURYA_PAGES" \
      --cache-root "$OCR_CACHE" --results "$SURYA_JSON"
    RC_SURYA=$?
    set -e
  fi
else
  echo "[validate] surya venv build/probe failed earlier - recording the row as failed" >&2
  RC_SURYA=90
fi
echo "[validate] surya stage rc=$RC_SURYA"

# --- 6. merge + emit ----------------------------------------------------------
python /workspace/val_merge.py \
  --rows "$ROWS_JSON" --nemo "$NEMO_JSON" --surya "$SURYA_JSON" --out "$RESULTS" \
  --rc-measure "$RC_MEASURE" --rc-nemo "$RC_NEMO" --rc-surya "$RC_SURYA" \
  --n-pages "$N_PAGES" --n-corrupt "$CORRUPT_PAGES" --condition "$CONDITION"

# HF results push (SSH-free channel; ADDITIVE - inert unless DOCROBUST_HF_RUN
# is exported by scripts/pod_bootstrap.sh). A push failure never fails the
# validation: the file stays on the volume and the bootstrap retries at exit.
if [ -n "${DOCROBUST_HF_RUN:-}" ] && [ -f "$RESULTS" ]; then
  python "$REPO/scripts/hf_channel.py" --push-file "$DOCROBUST_HF_RUN" \
    --path "$RESULTS" --dest results/pod_validation.json \
    || echo "[validate] WARNING: HF push of pod_validation.json failed (file remains on the volume)" >&2
fi

echo "===POD_VALIDATION_BEGIN==="
cat "$RESULTS"
echo
echo "===POD_VALIDATION_END==="

EQ_PASSED=$(python - "$RESULTS" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
eq = data.get("nemo_equivalence") or {}
print("1" if eq.get("passed") else "0")
PY
)
if [ "${VAL_SKIP_NEMO:-0}" = "1" ]; then
  echo "[validate] nemo equivalence gate BYPASSED (VAL_SKIP_NEMO=1) - the nemo row remains unvalidated"
elif [ "$EQ_PASSED" != "1" ]; then
  echo "[validate] FATAL: Nemo equivalence check FAILED or missing - the nemo row is BLOCKED (exit 5)" >&2
  exit 5
fi
if [ "$RC_MEASURE" -ne 0 ] || [ "$RC_NEMO" -ne 0 ] || [ "$RC_SURYA" -ne 0 ]; then
  echo "[validate] a stage runner crashed (measure=$RC_MEASURE nemo=$RC_NEMO surya=$RC_SURYA) - see rows for details (exit 6)" >&2
  exit 6
fi
echo "[validate] done"
