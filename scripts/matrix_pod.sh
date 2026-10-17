#!/usr/bin/env bash
# W6-8 matrix-run pod bootstrap + segmented driver loop - runs INSIDE a RunPod
# pod (bash), building on the gate_benchmark.sh / pod_build_shards.sh patterns.
#
# Ship the repo first (e.g. `git archive HEAD | ssh ... tar -x` into
# /workspace/docrobust), then stream this script over ssh stdin:
#     bash -s -- [--self-stop] [--pod-id <id>] [--plan-only]
#
# DETACHED EXECUTION (SSH-drop lesson, 2026-07-08): the invocation above is
# only a LAUNCHER - it re-invokes this script (CRLF-normalized copy) via
# setsid+nohup with all stdio detached, echoes the payload pid + log + status
# paths, and returns immediately. The WORK never runs in the ssh process, so a
# dropped connection cannot kill a multi-day matrix run:
#     log:    /workspace/matrix_pod.log     (tail -f to follow; reconnect-safe)
#     status: /workspace/matrix_pod.status  (running | done <rc> | failed <rc>)
# The status file and the --self-stop EXIT trap live INSIDE the payload, so
# both fire on real completion - never on SSH death.
#
# What the payload does (every step idempotent; a restarted container resumes):
#   1. tesseract via apt (OCR weak baseline).
#   2. SYSTEM python: pinned corruption/data stack + docrobust -e
#      (identical pins to pod_build_shards.sh; marker + import probe).
#   3. TWO venvs on the volume (both --system-site-packages; venv-local
#      site-packages shadow the system ones):
#        /workspace/venvs/main   PINNED torch 2.12.1+cu126 + torchvision
#                                0.27.1 (venv-local, shadowing the image's
#                                March-2025 NIGHTLY torch - jina RCA
#                                2026-07-09: retrieval rows were only ever
#                                quality-validated on 2.12.1), then
#                                colpali-engine --no-deps + pinned
#                                transformers 5.12.1 retrieval stack +
#                                wrapper extras (MATRIX_WRAPPER_PIP)
#        /workspace/venvs/surya  surya-ocr==0.17.1 + transformers==4.57.3 (its
#                                metadata says transformers>=4.56.1 UNBOUNDED,
#                                and 5.x breaks SuryaDecoderConfig - the W5'
#                                failure, datalab-to/surya#484). pillow<11 /
#                                opencv 4.11 conflict with the main stack, so
#                                it stays isolated; it pre-populates the OCR
#                                text cache, scoring then runs cache-only in
#                                the main env (ocr_baselines note 4). ONLY
#                                surya's own dep set goes in - docrobust and
#                                the 5.12.1 stack are never installed here. A
#                                post-install probe builds the predictors on a
#                                tiny image so venv breakage fails SETUP, not
#                                the run (exit 8 when surya rows are in play).
#      (the nemo-legacy venv + its flash-attn wheel step were RETIRED
#      2026-07-08 along with the nemo-legacy env routing.)
#      The surya venv and the system python keep sharing the IMAGE torch
#      (their stacks were quality-validated on-pod); only the main venv
#      carries its own pinned torch.
#   4. Corpus export for all 10 HF-backed subsets at their pinned revisions
#      (skip when queries.json(l) already present).
#   5. Corrupted shards under /workspace/shards:
#        - Tier-1 (shiftproject/tatdqa/tabfquad): TAR-FIRST from the PRIVATE
#          HF staging repo utkarsh-lal/docrobust-corrupted-core (HF_TOKEN
#          required) - these are the released pixels. ONE hf_hub_download of
#          _ops/shard_tars/<subset>.tar per subset (untarred + count-verified
#          against manifest.jsonl); the per-file snapshot_download runs ONLY
#          when the tar is absent. Jittered start + sized fetch timeout with one
#          retry (fleet rate-limit incident 2026-07-08: 5 pods pulling the
#          same 3,361-file subset with one token -> ~205 s/file crawl);
#        - loader-tier (7 subsets): generated pod-side via
#          scripts/pod_build_shards.sh (license rationale in its header);
#          skipped per subset when <subset>/manifest.jsonl already exists.
#   6. scripts/run_matrix.py --plan (the launch plan, into the log), then the
#      SEGMENT LOOP: run_matrix.py with --max-conditions per process, restart
#      on exit 3 (docTR-leak pattern - the OS reclaims leaked native memory
#      between segments), stop on exit 0, abort on anything else. A no-progress
#      guard (results.jsonl line count must grow across an exit-3 segment)
#      prevents an infinite loop on misconfiguration.
#
# Env overrides (all optional):
#   MATRIX_SUBSETS         space-separated registry subset keys (default: all 10)
#   MATRIX_MODELS          space-separated result-row keys (default: all rows)
#   MATRIX_SEGMENT_BUDGET  conditions embedded per process (default 24)
#   MATRIX_MAX_SEGMENTS    hard cap on restart-loop iterations (default 400)
#   MATRIX_EXTRA_ARGS      extra run_matrix.py args (e.g. "--dim-scan")
#   MATRIX_SHARDS_COMPOUND compound-family (dim_scan) shard extension tree
#                          (default /workspace/shards_compound; built on demand
#                          for the subsets whose phase scores compound
#                          conditions - the released core shards exclude them)
#   MATRIX_WRAPPER_PIP     wrapper-stack pip specs for the main venv (see below)
#   SHARD_WORKERS          pod_build_shards.sh workers (default 8)
#   HF_TOKEN               REQUIRED for the private Tier-1 staging repo
#
# FLEET ASSIGNMENT MODE (scripts/fleet.py two-phase protocol; set by
# scripts/pod_bootstrap.sh in DOCROBUST_RUN_MODE=matrix-fleet):
#   MATRIX_ASSIGNMENT_FILE  pod assignment JSON (docrobust.fleet_assignment.v1)
#   MATRIX_PHASE            1 = smoke slice, 2 = full partition (default 2)
# In this mode MATRIX_SUBSETS/MATRIX_MODELS are DERIVED from the selected
# phase's units (so phase 1 only exports/downloads tabfquad and phase 2 only
# builds what the partition needs), the segment loop drives run_matrix.py
# with --assignment-file/--phase instead of --subsets/--models, and a surya
# EXTRACTION PRE-PASS (isolated venv, RECOGNITION_BATCH_SIZE/
# DETECTOR_BATCH_SIZE honored) pre-populates the OCR text cache for every
# (subset x condition) the phase's surya rows will score cache-only strict
# (ocr_baselines driver note 4).
#
# Self-stop: same --pod-id plumbing as gate_benchmark.sh (SSH sessions do not
# inherit RUNPOD_POD_ID; /etc/rp_environment fallback). The EXIT trap that
# writes the status file and stops the pod runs in the DETACHED payload only.
set -euo pipefail

SELF_STOP=0
POD_ID_ARG=""
PLAN_ONLY=0
PAYLOAD=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --self-stop) SELF_STOP=1 ;;
    --plan-only) PLAN_ONLY=1 ;;
    --payload) PAYLOAD=1 ;;  # internal: this process IS the detached payload
    --pod-id)
      [ "$#" -ge 2 ] || { echo "[matrix] --pod-id requires a value" >&2; exit 2; }
      POD_ID_ARG="$2"; shift ;;
    --pod-id=*) POD_ID_ARG="${1#--pod-id=}" ;;
    *) echo "[matrix] unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

# SSH-free mode (scripts/pod_bootstrap.sh, 2026-07-08): the bootstrap IS the
# container process, so there is nothing to detach from - run the payload
# branch directly in the foreground. The setsid path below stays intact for
# the SSH fallback.
[ "${DOCROBUST_FOREGROUND:-0}" = "1" ] && PAYLOAD=1

REPO=/workspace/docrobust
RUN_LOG=/workspace/matrix_pod.log
STATUS_FILE=/workspace/matrix_pod.status
PID_FILE=/workspace/matrix_pod.pid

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
    echo "[matrix] WARNING: self-stop requested but no pod id available (pass --pod-id) - stop the pod manually" >&2
    return 0
  fi
  echo "[matrix] self-stop: stopping pod $POD_ID"
  runpodctl pod stop "$POD_ID" || runpodctl stop pod "$POD_ID" \
    || echo "[matrix] WARNING: self-stop failed - stop the pod manually" >&2
}

# --- detached execution (SSH-drop lesson, 2026-07-08) -------------------------
# The ssh-owned invocation only LAUNCHES the run: it re-invokes this script
# (CRLF-normalized copy) via setsid+nohup, fully detached from the tty, then
# returns. Killing the ssh session cannot kill the run.
if [ "$PAYLOAD" != "1" ]; then
  if [ -f "$STATUS_FILE" ] && [ "$(cut -d' ' -f1 "$STATUS_FILE" 2>/dev/null)" = "running" ] \
     && [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
    echo "[matrix] FATAL: a detached run is already active (pid $(cat "$PID_FILE")) - follow it (tail -f $RUN_LOG) or kill it first" >&2
    exit 9
  fi
  SRC="$0"  # a real file when invoked as `bash /path/matrix_pod.sh`
  [ -f "$SRC" ] || SRC="$REPO/scripts/matrix_pod.sh"  # ssh-stdin (`bash -s`) case
  [ -f "$SRC" ] || { echo "[matrix] FATAL: cannot locate this script to detach ($SRC missing - ship the repo first)" >&2; exit 3; }
  PAYLOAD_COPY=/workspace/matrix_pod.payload.sh
  tr -d '\r' < "$SRC" > "$PAYLOAD_COPY"  # bash chokes on CRLF
  set -- --payload
  [ "$SELF_STOP" = "1" ] && set -- "$@" --self-stop
  [ "$PLAN_ONLY" = "1" ] && set -- "$@" --plan-only
  [ -n "$POD_ID" ] && set -- "$@" --pod-id "$POD_ID"
  echo "running" > "$STATUS_FILE"
  if command -v setsid >/dev/null 2>&1; then
    setsid nohup bash "$PAYLOAD_COPY" "$@" > "$RUN_LOG" 2>&1 < /dev/null &
  else
    nohup bash "$PAYLOAD_COPY" "$@" > "$RUN_LOG" 2>&1 < /dev/null &
  fi
  PID=$!
  echo "$PID" > "$PID_FILE"
  echo "[matrix] DETACHED payload pid=$PID (env overrides inherited; survives SSH loss)"
  echo "[matrix] log:    $RUN_LOG"
  echo "[matrix] status: $STATUS_FILE (running | done <rc> | failed <rc>)"
  echo "[matrix] follow: tail -f $RUN_LOG   (safe to disconnect at any time)"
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

CORPORA=/workspace/corpora
SHARDS=/workspace/shards
# Compound-family extension tree (dim_scan): the released core shards
# deliberately exclude the compound family (upload_release.py), so pods that
# score compound conditions build them HERE (same build_shard layout, q85,
# canonical derive_seed) and run_matrix reads the tree via
# --shards-dir-compound (ShardSource compound extension, 2026-07-20).
SHARDS_COMPOUND="${MATRIX_SHARDS_COMPOUND:-/workspace/shards_compound}"
VENVS=/workspace/venvs
MAIN_VENV=$VENVS/main
MAIN_PY=$MAIN_VENV/bin/python
LEGACY4X_VENV=$VENVS/legacy4x
LEGACY4X_PY=$LEGACY4X_VENV/bin/python
SYS_MARKER=/workspace/.docrobust_shard_stack_v1.installed   # shared with pod_build_shards.sh
# v3: v2 pinned torch/torchvision but left the IMAGE's torchaudio visible
# through --system-site-packages; transformers 5.12.1 eagerly imports
# torchaudio when present (loss_rnnt) and the image build (torch-2.8-nightly
# c10 ABI) dies with 'undefined symbol' against the pinned venv torch
# (matrix-w9 p1 incident 2026-07-09). Fix: the fleet runs TORCHAUDIO-FREE -
# the system copy is uninstalled below (nothing in any stack imports it;
# transformers guards ABSENCE gracefully - the locally-validated
# configuration) and the venv probes assert it stays un-importable. A
# matched-pin shadow was impossible: torchaudio versioning no longer tracks
# torch (cu126 index tops out at 2.11.0; no 2.12.1 exists - w10 incident).
# New marker name forces a rebuild on any volume holding a v1/v2 venv.
MAIN_MARKER=/workspace/.docrobust_matrix_main_v3.installed
# legacy4x: isolated transformers-4.57.3 venv for the 4.57-era remote-code
# rows (jina-v4 pair + tomoro) - both checkpoints are broken under the main
# venv's 5.12.1 and quality-proven under 4.57.3 (local CPU gold-rank checks
# 2026-07-09). Same pinned torch triple as main; surya-pattern isolation.
LEGACY4X_MARKER=/workspace/.docrobust_matrix_legacy4x_v1.installed
LEGACY4X_TRANSFORMERS_PIN="4.57.3"

# torch parity with the locally-validated stack (jina RCA 2026-07-09): the
# runpod/pytorch:2.8.0 image actually ships a March-2025 torch NIGHTLY
# (2.8.0.dev+cu128). Every retrieval row was quality-validated on torch
# 2.12.1 LOCALLY, and W5' pod validation only ever checked score-matrix shape
# + finiteness — so the nightly was never quality-proven. The main venv pins
# the validated torch (cu126 wheels run fine on the image's 12.8 driver);
# torchvision/torchaudio are pinned to the matching pair releases. System
# python + surya venv keep the image torch (quality-validated on-pod).
MAIN_TORCH_PIN="2.12.1"
MAIN_TORCHVISION_PIN="0.27.1"
# Blackwell-aware wheel index (w12 p3 incident 2026-07-09): cu126 wheels
# carry no sm_120 kernels - every CUDA op on an RTX 5090 died with 'no
# kernel image is available'. Same pinned torch VERSION on every GPU; only
# the CUDA build tracks the hardware generation (execution stamps record
# torch.__version__ incl. the +cuXXX suffix per row). compute_cap >= 12 =
# Blackwell -> cu130 (2.12.1+cu130 verified to exist); else cu126 (the
# 4090-validated build).
GPU_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo 0)
case "$GPU_COMPUTE_CAP" in (''|*[!0-9]*) GPU_COMPUTE_CAP=0 ;; esac
if [ "$GPU_COMPUTE_CAP" -ge 12 ]; then
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"
else
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"
fi
echo "[matrix] gpu compute_cap=$GPU_COMPUTE_CAP -> torch index $TORCH_INDEX_URL"

ALL_SUBSETS="shiftproject tatdqa tabfquad syntheticdocqa_artificial_intelligence syntheticdocqa_energy syntheticdocqa_government_reports syntheticdocqa_healthcare_industry docvqa infovqa arxivqa"
TIER1_SUBSETS="shiftproject tatdqa tabfquad"
# v1.1 hard split (registry grid "v1.1", loader-only) and the generated
# template-collapse set: built pod-side like the seven v1.0 loader subsets, but
# only when an assignment names them - the classic default ALL_SUBSETS stays
# the frozen v1.0 ten. A generated subset's clean pages are never exported:
# they arrive as one pin-verified tar (scripts/generated_corpus.py fetch).
LOADER_SUBSETS="syntheticdocqa_artificial_intelligence syntheticdocqa_energy syntheticdocqa_government_reports syntheticdocqa_healthcare_industry docvqa infovqa arxivqa vidore_v3_finance_en realmmrag_finslides template_collapse_v1_1"
SUBSETS="${MATRIX_SUBSETS:-$ALL_SUBSETS}"
SEGMENT_BUDGET="${MATRIX_SEGMENT_BUDGET:-24}"
MAX_SEGMENTS="${MATRIX_MAX_SEGMENTS:-400}"
SHARD_WORKERS="${SHARD_WORKERS:-8}"
STAGING_REPO="utkarsh-lal/docrobust-corrupted-core"

# --- fleet assignment mode: derive SUBSETS/MATRIX_MODELS from the phase's
# units (see header). System python (stdlib json) - runs before any pip step.
ASSIGNMENT_FILE="${MATRIX_ASSIGNMENT_FILE:-}"
MATRIX_PHASE="${MATRIX_PHASE:-2}"
if [ -n "$ASSIGNMENT_FILE" ]; then
  [ -f "$ASSIGNMENT_FILE" ] || { echo "[matrix] FATAL: MATRIX_ASSIGNMENT_FILE=$ASSIGNMENT_FILE missing" >&2; exit 2; }
  DERIVED=$(ASSIGNMENT_FILE="$ASSIGNMENT_FILE" PHASE="$MATRIX_PHASE" python - <<'PY'
import json, os

payload = json.load(open(os.environ["ASSIGNMENT_FILE"], encoding="utf-8"))
assert payload.get("schema") == "docrobust.fleet_assignment.v1", payload.get("schema")
units = payload["phase%s" % os.environ["PHASE"]]["units"]
# Compound family members (taxonomy v1.0, LOCKED 2026-07-02): dim_scan is the
# only one. Textual here because this block runs on the STOCK system python,
# before any pip step could install the corruption stack.
COMPOUND = {"dim_scan"}
subsets, rows = [], []
core_subsets, compound_subsets = [], []
envs = set()
# Per subset: the core corruption types and severities this phase scores
# (v1.1 cell blocks build only these; a clean-only subset needs no shard).
shard_types, shard_sevs = {}, {}
for unit in units:
    subsets.extend(s for s in unit["subsets"] if s not in subsets)
    rows.extend(r for r in unit["rows"] if r not in rows)
    envs.add(unit.get("env", "default"))
    labels = unit["conditions"]
    # "core-needed" includes clean-only units: the driver still constructs a
    # ShardSource per subset, so pre-compound behavior is preserved for every
    # unit that is not purely compound-family.
    has_core = any(l.partition(":")[0] not in COMPOUND for l in labels)
    has_compound = any(l.partition(":")[0] in COMPOUND for l in labels)
    for s in unit["subsets"]:
        if has_core and s not in core_subsets:
            core_subsets.append(s)
        if has_compound and s not in compound_subsets:
            compound_subsets.append(s)
        for l in labels:
            name, _, sev = l.partition(":")
            if l == "clean" or name in COMPOUND:
                continue
            shard_types.setdefault(s, set()).add(name)
            shard_sevs.setdefault(s, set()).add(int(sev))
print(" ".join(subsets))
print(" ".join(rows))
print("1" if "default" in envs else "0")
print("1" if "legacy4x" in envs else "0")
print(" ".join(core_subsets))
print(" ".join(compound_subsets))
print(" ".join(
    "%s=%s:%s" % (s, ",".join(sorted(shard_types[s])), ",".join(str(v) for v in sorted(shard_sevs[s])))
    for s in subsets if s in shard_types
))
print(" ".join(sorted(s for s in (payload.get("generated_corpora") or {}) if s in subsets)))
PY
  ) || { echo "[matrix] FATAL: could not parse $ASSIGNMENT_FILE (phase $MATRIX_PHASE)" >&2; exit 2; }
  SUBSETS=$(printf '%s\n' "$DERIVED" | sed -n 1p)
  MATRIX_MODELS=$(printf '%s\n' "$DERIVED" | sed -n 2p)
  HAS_DEFAULT_UNITS=$(printf '%s\n' "$DERIVED" | sed -n 3p)
  HAS_LEGACY_UNITS=$(printf '%s\n' "$DERIVED" | sed -n 4p)
  CORE_SUBSETS=$(printf '%s\n' "$DERIVED" | sed -n 5p)
  COMPOUND_SUBSETS=$(printf '%s\n' "$DERIVED" | sed -n 6p)
  # "subset=type1,type2:sev1,sev2 ..." - the cells this phase will score
  SHARD_PLAN=$(printf '%s\n' "$DERIVED" | sed -n 7p)
  # generated subsets of this phase (their corpus is fetched, never exported)
  GENERATED_SUBSETS=$(printf '%s\n' "$DERIVED" | sed -n 8p)
  [ -n "${SUBSETS// /}" ] || { echo "[matrix] FATAL: assignment phase $MATRIX_PHASE has no subsets" >&2; exit 2; }
  [ -n "${MATRIX_MODELS// /}" ] || { echo "[matrix] FATAL: assignment phase $MATRIX_PHASE has no rows" >&2; exit 2; }
  echo "[matrix] assignment mode (phase $MATRIX_PHASE): rows [$MATRIX_MODELS]"
  echo "[matrix] assignment mode: subsets [$SUBSETS]"
  echo "[matrix] assignment mode: default-env units=$HAS_DEFAULT_UNITS legacy4x units=$HAS_LEGACY_UNITS"
  echo "[matrix] assignment mode: core-shard subsets [$CORE_SUBSETS]"
  echo "[matrix] assignment mode: compound-shard subsets [${COMPOUND_SUBSETS:-<none>}]"
  echo "[matrix] assignment mode: shard cells per subset [${SHARD_PLAN:-<none>}]"
  echo "[matrix] assignment mode: generated corpora [${GENERATED_SUBSETS:-<none>}]"
else
  # Direct (non-assignment) runs execute in the main venv only; legacy4x rows
  # ship via fleet assignments (fleet.py --only-rows for the mini-fleet).
  HAS_DEFAULT_UNITS=1
  HAS_LEGACY_UNITS=0
  # Classic mode keeps the pre-compound behavior: every subset gets its core
  # shard tree; the compound tree is built only when --dim-scan is requested.
  CORE_SUBSETS="$SUBSETS"
  COMPOUND_SUBSETS=""
  SHARD_PLAN=""  # classic mode: every loader subset gets the full core 12 x 4
  GENERATED_SUBSETS=""
  case " ${MATRIX_EXTRA_ARGS:-} " in
    *" --dim-scan "*) COMPOUND_SUBSETS="$SUBSETS" ;;
  esac
fi

# Wrapper-stack extras for the main venv (pins recorded by the wrapper
# modules 2026-07-02: ocr_baselines.py docstring). surya-ocr is DELIBERATELY
# absent: it pins pillow<11 + opencv 4.11 (conflicts with the pinned stack)
# and runs in its OWN venv below, pre-populating the OCR text cache
# (ocr_baselines driver note 4).
MATRIX_WRAPPER_PIP="${MATRIX_WRAPPER_PIP:-sentence-transformers==5.6.0 bm25s==0.3.9 pytesseract}"

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/workspace/hf   # model/dataset cache on the volume, survives a stop

echo "[matrix] host: $(hostname)  pod: ${RUNPOD_POD_ID:-<unset>}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "[matrix] python: $(python -V 2>&1)"
[ -d "$REPO" ] || { echo "[matrix] FATAL: $REPO missing - ship the repo first (see header)" >&2; exit 3; }
cd "$REPO"

# --- 1. tesseract (OCR weak baseline) --------------------------------------
if ! command -v tesseract >/dev/null 2>&1; then
  echo "[matrix] installing tesseract via apt ..."
  apt-get update -qq && apt-get install -y -qq tesseract-ocr >/dev/null
fi
echo "[matrix] tesseract: $(tesseract --version 2>&1 | head -n1)"

# --- 2. system python: pinned corruption/data stack (pod_build_shards pins) --
TORCH_BEFORE=$(python -c "import torch; print(torch.__version__)")
echo "[matrix] image torch: $TORCH_BEFORE (kept for system python + surya venv; the main venv pins torch==$MAIN_TORCH_PIN)"

# The fleet runs TORCHAUDIO-FREE (w9 p1 ABI incident; see MAIN_MARKER note).
# Unconditional + idempotent: ~1s when already absent; NOT marker-gated so a
# volume from any earlier fleet is cleaned on the next boot too. Nothing in
# the corruption stack, surya, docTR, or our wrappers imports torchaudio.
python -m pip uninstall -y -q torchaudio >/dev/null 2>&1 || true
echo "[matrix] torchaudio: $(python -c 'import torchaudio' 2>/dev/null && echo 'STILL PRESENT (unexpected)' || echo 'absent (fleet contract)')"

sys_stack_ok() {
  [ -f "$SYS_MARKER" ] && python - <<'PY' >/dev/null 2>&1
import augraphy, cv2, datasets, numpy, skimage  # noqa: F401
import docrobust.corruptions  # noqa: F401
PY
}
if sys_stack_ok; then
  echo "[matrix] system corruption stack present (marker + import probe) - skipping"
else
  echo "[matrix] installing pinned corruption stack into the system python ..."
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

# --- 3a. main venv: pinned retrieval stack + wrapper extras ------------------
main_ok() {
  [ -f "$MAIN_MARKER" ] && [ -x "$MAIN_PY" ] && MAIN_TORCH_PIN="$MAIN_TORCH_PIN" "$MAIN_PY" - <<'PY' >/dev/null 2>&1
import os
import colpali_engine, transformers  # noqa: F401
assert transformers.__version__ == "5.12.1", transformers.__version__
import torch
# venv-local pinned torch (jina RCA 2026-07-09), NOT the image nightly:
assert torch.__version__.split("+")[0] == os.environ["MAIN_TORCH_PIN"], torch.__version__
# torchaudio must stay UN-IMPORTABLE (w9 p1 incident: the image build's ABI
# dies at transformers' eager loss_rnnt import; absence is guarded fine -
# the locally-validated configuration):
try:
    import torchaudio  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("torchaudio importable - ABI risk (fleet runs torchaudio-free)")
# CUDA kernel probe (w12 p3 + w14 p5 incidents): cu126 wheels on Blackwell
# die at the first kernel launch, and a driver too old for the venv's CUDA
# build makes cuda.is_available() FALSE -> silent CPU fallback at ~1/200th
# speed (w14 p5 crawled at 0.011 pages/s, healthy scores, $ burning). On a
# GPU pod CUDA must BE available AND run a kernel; either failure means the
# venv/driver pairing is wrong for THIS host.
assert torch.cuda.is_available(), (
    "torch.cuda unavailable in this venv (driver too old for the wheel's "
    "CUDA build?) - refusing silent CPU fallback"
)
assert float((torch.zeros(2, device="cuda") + 1).sum().item()) == 2.0
PY
}
if main_ok; then
  echo "[matrix] main venv ok - skipping"
else
  echo "[matrix] building main venv -> $MAIN_VENV"
  python -m venv --system-site-packages "$MAIN_VENV"
  "$MAIN_PY" -m pip install -q --no-cache-dir --upgrade pip
  # Pinned torch FIRST: venv-local site-packages shadow the system ones, so
  # this (and only this) venv leaves the image's nightly torch behind. The
  # matched torchvision comes along; torchaudio stays ABSENT everywhere (the
  # system copy is uninstalled above - no matched build exists for this
  # torch, and transformers 5.12.1 eagerly imports it when importable).
  echo "[matrix] pinning main venv torch==$MAIN_TORCH_PIN torchvision==$MAIN_TORCHVISION_PIN ($TORCH_INDEX_URL)"
  "$MAIN_PY" -m pip install -q --no-cache-dir \
    "torch==$MAIN_TORCH_PIN" "torchvision==$MAIN_TORCHVISION_PIN" \
    --index-url "$TORCH_INDEX_URL"
  # Loud arch/driver check at BUILD time (w12 p3: kernel-less wheels; w14
  # p5: driver too old for the CUDA build -> silent CPU fallback at 1/200th
  # speed) - dies here, not mid-run:
  "$MAIN_PY" -c "import torch; assert torch.cuda.is_available(), 'cuda unavailable - driver/wheel mismatch'; (torch.zeros(2, device='cuda') + 1).sum().item(); print('[matrix] cuda kernel probe OK:', torch.__version__)"
  # colpali-engine 0.3.17 declares torch<2.12.0: --no-deps so pip cannot touch
  # the pinned torch (same contract as the local venv / pyproject [retrieval]).
  "$MAIN_PY" -m pip install -q --no-cache-dir --no-deps colpali-engine==0.3.17
  "$MAIN_PY" -m pip install -q --no-cache-dir \
    transformers==5.12.1 peft==0.19.1 accelerate==1.14.0 tokenizers==0.22.2 safetensors==0.8.0
  if [ -n "$MATRIX_WRAPPER_PIP" ]; then
    echo "[matrix] installing wrapper extras: $MATRIX_WRAPPER_PIP"
    # shellcheck disable=SC2086
    "$MAIN_PY" -m pip install -q --no-cache-dir $MATRIX_WRAPPER_PIP
  fi
  MAIN_TORCH_ACTUAL=$("$MAIN_PY" -c "import torch; print(torch.__version__)")
  echo "[matrix] main venv torch: $MAIN_TORCH_ACTUAL (image torch stays for system python + surya venv)"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$MAIN_MARKER"
fi

# --- 3a2. legacy4x venv: isolated transformers-4.57.3 retrieval env ----------
# Built ONLY when the phase carries legacy4x units (jina-v4 pair + tomoro,
# rerouted 2026-07-09: both checkpoints' 4.57-era remote code is broken under
# the main venv's transformers 5.12.1 - jina degrades silently, tomoro cannot
# import - and both are quality-proven under 4.57.3 by local CPU gold-rank
# checks). Same pinned torch triple as the main venv (ABI lesson, w9 p1); NO
# colpali-engine (unneeded: proven by the local 4.57.3 check venv); docrobust
# reaches it via --system-site-packages (system python -e install).
legacy4x_ok() {
  [ -f "$LEGACY4X_MARKER" ] && [ -x "$LEGACY4X_PY" ] && \
    MAIN_TORCH_PIN="$MAIN_TORCH_PIN" LEGACY4X_TRANSFORMERS_PIN="$LEGACY4X_TRANSFORMERS_PIN" \
    "$LEGACY4X_PY" - <<'PY' >/dev/null 2>&1
import os
import transformers
assert transformers.__version__ == os.environ["LEGACY4X_TRANSFORMERS_PIN"], transformers.__version__
import peft  # noqa: F401
import torch
assert torch.__version__.split("+")[0] == os.environ["MAIN_TORCH_PIN"], torch.__version__
try:
    import torchaudio  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("torchaudio importable - ABI risk (fleet runs torchaudio-free)")
assert torch.cuda.is_available(), "cuda unavailable - driver/wheel mismatch"
assert float((torch.zeros(2, device="cuda") + 1).sum().item()) == 2.0
PY
}
if [ "${HAS_LEGACY_UNITS:-0}" = "1" ]; then
  if legacy4x_ok; then
    echo "[matrix] legacy4x venv ok - skipping"
  else
    echo "[matrix] building legacy4x venv -> $LEGACY4X_VENV"
    python -m venv --system-site-packages "$LEGACY4X_VENV"
    "$LEGACY4X_PY" -m pip install -q --no-cache-dir --upgrade pip
    echo "[matrix] pinning legacy4x venv torch==$MAIN_TORCH_PIN torchvision==$MAIN_TORCHVISION_PIN ($TORCH_INDEX_URL)"
    "$LEGACY4X_PY" -m pip install -q --no-cache-dir \
      "torch==$MAIN_TORCH_PIN" "torchvision==$MAIN_TORCHVISION_PIN" \
      --index-url "$TORCH_INDEX_URL"
    "$LEGACY4X_PY" -m pip install -q --no-cache-dir \
      "transformers==$LEGACY4X_TRANSFORMERS_PIN" peft==0.19.1 accelerate==1.14.0 \
      tokenizers==0.22.2 safetensors==0.8.0
    LEGACY4X_ACTUAL=$("$LEGACY4X_PY" -c "import transformers, torch; print(transformers.__version__, torch.__version__)")
    echo "[matrix] legacy4x venv: transformers/torch = $LEGACY4X_ACTUAL"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$LEGACY4X_MARKER"
  fi
fi

# --- 3b. surya venv: isolated OCR extraction engine ---------------------------
# surya-ocr==0.17.1 pins pillow<11 + opencv-python-headless==4.11.0.86, which
# CONFLICT with the pinned stack — so it gets its own venv (venv-local pillow/
# opencv shadow the system ones; torch inherited from the image). Its metadata
# declares transformers>=4.56.1 with NO upper bound, and transformers 5.x
# breaks SuryaDecoderConfig ('pad_token_id', datalab-to/surya#484 — the W5'
# OCRUnavailable failure), so transformers is co-pinned to 4.57.3 (the last
# 4.x line, the version the 0.17.x series was built against). The venv gets
# ONLY surya's own dep set: docrobust and the main 5.12.1 stack are NEVER
# installed here. Extraction from this venv pre-populates data_cache/ocr_text
# (TextExtractionCache JSONL layout); the matrix then scores cache-only
# (engine=None) in the main env (ocr_baselines driver note 4).
SURYA_VENV=$VENVS/surya
SURYA_PY=$SURYA_VENV/bin/python
# v2 marker: v1 volumes may hold a broken transformers-5.x surya venv (the
# import-only probe passed while predictor init was broken) - force a rebuild.
SURYA_MARKER=/workspace/.docrobust_matrix_surya_v2.installed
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
  # checkpoints (~1.4 GB) once, pre-warming them for the run itself.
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
# Surya rows are in the run set by default (empty MATRIX_MODELS = all rows);
# a broken surya venv is FATAL then, because the OCR cache could never be
# pre-populated and the cache-only scoring pass would fail hours later.
SURYA_ROWS_REQUESTED=1
if [ -n "${MATRIX_MODELS:-}" ]; then
  case " $MATRIX_MODELS " in
    *surya*) SURYA_ROWS_REQUESTED=1 ;;
    *) SURYA_ROWS_REQUESTED=0 ;;
  esac
fi
if [ -n "$ASSIGNMENT_FILE" ] && [ "$SURYA_ROWS_REQUESTED" != "1" ]; then
  # Assignment phases without surya rows (most v1.1 campaign pods) never
  # touch the surya venv: skip its build, pip and ~1.4 GB probe download.
  echo "[matrix] no surya rows in this assignment phase - surya venv not built"
elif surya_ok; then
  echo "[matrix] surya venv ok - skipping"
else
  echo "[matrix] building surya venv -> $SURYA_VENV (surya-ocr==0.17.1 + transformers==4.57.3, isolated)"
  SURYA_BUILD_OK=0
  if python -m venv --system-site-packages "$SURYA_VENV" \
     && "$SURYA_PY" -m pip install -q --no-cache-dir --upgrade pip \
     && "$SURYA_PY" -m pip install -q --no-cache-dir surya-ocr==0.17.1 transformers==4.57.3; then
    echo "[matrix] surya load probe (predictor init on a tiny image) ..."
    if surya_probe; then
      SURYA_BUILD_OK=1
      date -u +%Y-%m-%dT%H:%M:%SZ > "$SURYA_MARKER"
    else
      echo "[matrix] ERROR: surya load probe FAILED - the venv is unusable" >&2
    fi
  else
    echo "[matrix] ERROR: surya venv pip install failed" >&2
  fi
  if [ "${SURYA_BUILD_OK:-0}" != "1" ]; then
    if [ "$SURYA_ROWS_REQUESTED" = "1" ]; then
      echo "[matrix] FATAL: surya venv unusable and surya rows are in this run" \
           "(default MATRIX_MODELS includes them) - fix the venv or exclude the" \
           "surya rows via MATRIX_MODELS" >&2
      exit 8
    fi
    echo "[matrix] WARNING: surya venv unusable - continuing (no surya rows requested)" >&2
  fi
fi

TORCH_AFTER=$(python -c "import torch; print(torch.__version__)")
if [ "$TORCH_BEFORE" != "$TORCH_AFTER" ]; then
  echo "[matrix] FATAL: pip replaced the system torch ($TORCH_BEFORE -> $TORCH_AFTER)" >&2
  exit 4
fi

# --- 3c. background prebuild (v1.1 campaigns): phase 2 waits for it ----------
# pod_bootstrap.sh starts scripts/pod_prebuild.sh in the background when the
# assignment asks for it: the phase-2 corpus exports and this pod's shard
# cells are built WHILE phase 1 (venvs, model downloads, smoke) and the
# go-flag wait run. Phase 2 must not start a second build of the same subset,
# so it waits for a live prebuild; whatever the prebuild did not finish (it
# failed, or a container restart killed it) is built by steps 4-5 below,
# which skip everything already present (manifest-last sentinels).
PREBUILD_PID_FILE=/workspace/.docrobust_prebuild.pid
if [ "${MATRIX_PHASE:-2}" = "2" ] && [ -f "$PREBUILD_PID_FILE" ]; then
  PB_PID=$(cat "$PREBUILD_PID_FILE" 2>/dev/null || true)
  PB_WAITED=0
  PB_WAIT_MAX="${MATRIX_PREBUILD_WAIT_S:-14400}"
  while [ -n "$PB_PID" ] && kill -0 "$PB_PID" 2>/dev/null; do
    if [ "$PB_WAITED" -ge "$PB_WAIT_MAX" ]; then
      echo "[matrix] WARNING: background prebuild still running after ${PB_WAIT_MAX}s - stopping it; steps 4-5 finish the work" >&2
      kill "$PB_PID" 2>/dev/null || true
      sleep 5
      break
    fi
    if [ $((PB_WAITED % 300)) -eq 0 ]; then
      echo "[matrix] waiting for the background prebuild (pid $PB_PID, ${PB_WAITED}s): $(tail -n 1 /workspace/prebuild.log 2>/dev/null | tr -d '\r')"
    fi
    sleep 30
    PB_WAITED=$((PB_WAITED + 30))
  done
  echo "[matrix] background prebuild: $(cat /workspace/.docrobust_prebuild.status 2>/dev/null || echo 'no status') - steps 4-5 build anything missing"
fi

# --- anti-lockstep jitter (fleet rate-limit incident, 2026-07-08) -------------
# 5 simultaneously-launched pods ran the SAME HF bulk fetches with one token
# and HF throttled the fleet to ~205 s/file (from ~30 files/s). A random start
# offset before ANY HF bulk fetch (corpus export + Tier-1 shards below) keeps
# fleets desynchronized - belt-and-braces on top of the tar-first fetch.
JITTER=$((RANDOM % 60))
echo "[matrix] fleet jitter: sleeping ${JITTER}s before HF bulk fetches"
sleep "$JITTER"

# --- 4. corpus export (pinned revisions; skip already-exported subsets) ------
NEED_EXPORT=""
for s in $SUBSETS; do
  case " ${GENERATED_SUBSETS:-} " in *" $s "*) continue ;; esac
  if [ ! -f "$CORPORA/$s/queries.json" ] && [ ! -f "$CORPORA/$s/queries.jsonl" ]; then
    NEED_EXPORT="$NEED_EXPORT $s"
  fi
done
# --- 4a. generated corpora (template collapse): fetch + pin-verify ------------
# Idempotent (a verified marker skips it): usually the background prebuild has
# done this already; it also runs here so a phase never depends on the prebuild.
if [ -n "${GENERATED_SUBSETS// /}" ]; then
  echo "[matrix] generated corpora: $GENERATED_SUBSETS (fetch + pixel-pin verification)"
  if ! python scripts/generated_corpus.py fetch --assignment "$ASSIGNMENT_FILE" --corpora "$CORPORA"; then
    echo "[matrix] FATAL: generated corpus fetch/verification failed" >&2
    exit 11
  fi
fi
if [ -n "${NEED_EXPORT// /}" ]; then
  echo "[matrix] exporting corpora:$NEED_EXPORT"
  # --skip-audit: the v1.1 duplicate-slide audit changes no page/query/qrel
  # and costs tens of minutes on D1 (a no-op for the v1.0 subsets).
  # shellcheck disable=SC2086
  "$MAIN_PY" scripts/export_corpus.py --subsets $NEED_EXPORT --out-root "$CORPORA" --skip-audit
else
  echo "[matrix] all corpora already exported"
fi

# --- 5a. Tier-1 shards: download the released JPEGs from the staging repo ----
# Membership check is against CORE_SUBSETS (not SUBSETS): a subset whose
# assignment phase only scores compound-family conditions (dim_scan) needs no
# core shard tree at all — its ShardSource resolves from the compound tree
# (2026-07-20; behavior for any subset with core conditions is unchanged).
TIER1_NEEDED=""
for s in $TIER1_SUBSETS; do
  case " $CORE_SUBSETS " in *" $s "*)
    [ -f "$SHARDS/$s/manifest.jsonl" ] || TIER1_NEEDED="$TIER1_NEEDED $s" ;;
  esac
done
if [ -n "${TIER1_NEEDED// /}" ]; then
  [ -n "${HF_TOKEN:-}" ] || { echo "[matrix] FATAL: HF_TOKEN required to pull $STAGING_REPO for:$TIER1_NEEDED" >&2; exit 5; }
  # TAR-FIRST (fleet rate-limit incident, 2026-07-08): snapshot-downloading a
  # subset is thousands of requests (tabfquad = 3,361 files) and a 5-pod fleet
  # on one token was throttled to ~205 s/file. _ops/shard_tars/<subset>.tar is
  # ONE request per subset, untarred into $SHARDS and count-verified against
  # manifest.jsonl; the per-file snapshot_download below survives as the
  # fallback ONLY when a tar is absent (404/EntryNotFound). The whole fetch is
  # bounded by a sized timeout (MATRIX_FETCH_TIMEOUT, default 5400s - w11 p5
  # incident) with ONE jittered retry so a rate-limit crawl can never hang
  # the pod for hours silently (the 2026-07-08 payloads sat ~50 min with
  # zero progress).
  echo "[matrix] downloading Tier-1 shards from $STAGING_REPO:$TIER1_NEEDED (tar-first)"
  cat > /workspace/fetch_tier1_shards.py <<'PY'
"""Tier-1 shard fetch: tar-first, per-file snapshot fallback (incident 2026-07-08).

Tries _ops/shard_tars/<subset>.tar (ONE hub request) and untars it into the
shards dir; falls back to the per-file snapshot_download only when the tar is
absent. Either way the on-disk image count is verified against manifest.jsonl
(one manifest row per shard image - upload_release.py layout contract).
"""
import os
import sys
import tarfile

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import EntryNotFoundError


def log(msg):
    print("[matrix] %s" % msg, flush=True)


def verify_subset(shards, subset):
    """On-disk image count must equal the manifest.jsonl row count."""
    manifest = os.path.join(shards, subset, "manifest.jsonl")
    assert os.path.isfile(manifest), "missing after download: %s" % manifest
    with open(manifest, encoding="utf-8") as fh:
        expected = sum(1 for line in fh if line.strip())
    n_imgs = 0
    for _root, _dirs, files in os.walk(os.path.join(shards, subset)):
        n_imgs += sum(1 for f in files if f.lower().endswith((".jpg", ".jpeg", ".png")))
    assert n_imgs == expected, (
        "%s: %d image files on disk != %d manifest rows" % (subset, n_imgs, expected)
    )
    log("shard ready: %s (%d files verified against manifest.jsonl)" % (subset, n_imgs))


subsets = os.environ["TIER1_NEEDED"].split()
shards = os.environ["SHARDS"]
repo = os.environ["STAGING_REPO"]
token = os.environ["HF_TOKEN"]

fallback = []
for s in subsets:
    tar_in_repo = "_ops/shard_tars/%s.tar" % s
    try:
        local_tar = hf_hub_download(repo, tar_in_repo, repo_type="dataset", token=token)
    except EntryNotFoundError:
        log("no tar for %s (%s absent) - queued for per-file snapshot fallback"
            % (s, tar_in_repo))
        fallback.append(s)
        continue
    log("tar-first: extracting %s" % tar_in_repo)
    with tarfile.open(local_tar) as tf:
        members = tf.getmembers()
        # manifest.jsonl LAST: its presence is the completion signal the
        # restart-skip logic keys on, so a killed untar can never look done.
        members.sort(key=lambda m: os.path.basename(m.name) == "manifest.jsonl")
        try:
            tf.extractall(shards, members=members, filter="data")
        except TypeError:  # tarfile without the filter= kwarg (older python)
            tf.extractall(shards, members=members)
    verify_subset(shards, s)
    try:  # free the GB-scale cached tar; best-effort only, never fatal
        blob = os.path.realpath(local_tar)
        os.remove(local_tar)
        if blob != local_tar and os.path.exists(blob):
            os.remove(blob)
    except OSError as exc:
        log("WARNING: could not remove cached tar for %s: %s" % (s, exc))

if fallback:
    log("per-file snapshot fallback for: %s" % " ".join(fallback))
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=shards,
        allow_patterns=[f"{s}/**" for s in fallback],
        token=token,
    )
    for s in fallback:
        verify_subset(shards, s)

sys.exit(0)
PY
  # Timeout sized for the largest tar (shiftproject 19.5 GB): even a modest
  # 8 MB/s stream needs ~41 min, and the w11 p5 incident (2026-07-09) showed
  # the old 1800s ceiling killing a healthy-but-single-stream download. The
  # real speed fix is HF_XET_HIGH_PERFORMANCE above; this is the backstop.
  FETCH_TIMEOUT="${MATRIX_FETCH_TIMEOUT:-5400}"
  fetch_tier1_shards() {
    TIER1_NEEDED="$TIER1_NEEDED" SHARDS="$SHARDS" STAGING_REPO="$STAGING_REPO" \
      timeout "${FETCH_TIMEOUT}s" "$MAIN_PY" /workspace/fetch_tier1_shards.py
  }
  set +e
  fetch_tier1_shards
  TIER1_RC=$?
  if [ "$TIER1_RC" -eq 124 ]; then
    echo "[matrix] WARNING: Tier-1 fetch hit the ${FETCH_TIMEOUT}s timeout (rate-limit crawl?) - retrying once after jitter" >&2
    sleep $((RANDOM % 60))
    fetch_tier1_shards
    TIER1_RC=$?
  fi
  set -e
  if [ "$TIER1_RC" -ne 0 ]; then
    echo "[matrix] FATAL: Tier-1 shard fetch failed (rc=$TIER1_RC)" >&2
    exit 5
  fi
else
  echo "[matrix] Tier-1 shards already present (or not requested)"
fi

# --- 5b. loader-tier shards: generate pod-side (never redistributed) ---------
# Assignment mode builds only the cells the phase scores (SHARD_PLAN:
# "subset=types:severities"; the cross product - a harmless superset when a
# block mixes grids). A subset the phase scores CLEAN-ONLY needs no shard at
# all (run_matrix builds no ShardSource for clean-only selections). An
# existing manifest is reused only when it covers every needed cell.
shard_spec_for() {  # <subset> -> "types:severities" or "" (classic: full grid)
  local item
  for item in $SHARD_PLAN; do
    case "$item" in "$1="*) printf '%s' "${item#*=}"; return 0 ;; esac
  done
  printf ''
}
manifest_covers() {  # <manifest> <types_csv> <sevs_csv>
  MANIFEST_PATH="$1" TYPES_CSV="$2" SEVS_CSV="$3" python - <<'PY'
import json, os, sys
have = set()
with open(os.environ["MANIFEST_PATH"], encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            row = json.loads(line)
            have.add((row["corruption"], int(row["severity"])))
need = {(t, int(s)) for t in os.environ["TYPES_CSV"].split(",") for s in os.environ["SEVS_CSV"].split(",")}
sys.exit(0 if need <= have else 1)
PY
}
for s in $LOADER_SUBSETS; do
  case " $CORE_SUBSETS " in *" $s "*) ;; *) continue ;; esac
  SPEC=""
  if [ -n "$ASSIGNMENT_FILE" ]; then
    SPEC=$(shard_spec_for "$s")
    if [ -z "$SPEC" ]; then
      echo "[matrix] $s: this phase scores clean only - no shard cells to build"
      continue
    fi
  fi
  SPEC_TYPES="${SPEC%%:*}"
  SPEC_SEVS="${SPEC#*:}"
  if [ -f "$SHARDS/$s/manifest.jsonl" ] && { [ -z "$SPEC" ] || manifest_covers "$SHARDS/$s/manifest.jsonl" "$SPEC_TYPES" "$SPEC_SEVS"; }; then
    echo "[matrix] loader shard already built: $s${SPEC:+ (covers $SPEC)}"
  elif [ -n "$SPEC" ]; then
    echo "[matrix] building loader-tier shard cells: $s ($SPEC)"
    bash scripts/pod_build_shards.sh "$s" "$SHARD_WORKERS" "$SPEC_TYPES" "$SPEC_SEVS"
  else
    echo "[matrix] building loader-tier shard: $s"
    bash scripts/pod_build_shards.sh "$s" "$SHARD_WORKERS"
  fi
done

# --- 5b2. compound-family shards (dim_scan): SEPARATE extension tree ---------
# The released core shards + tars deliberately exclude the compound family
# (upload_release.py), so subsets scoring compound conditions build them into
# $SHARDS_COMPOUND: same build_shard layout, release encode (JPEG q85) and
# canonical derive_seed — bit-reproducible pixels. Applies to Tier-1 subsets
# too (dim_scan is not in their tars); like loader shards, these pod-built
# JPEGs never leave the pod. System python carries the corruption stack
# (step 2). run_matrix reads the tree via --shards-dir-compound; manifest.jsonl
# is the per-subset completion sentinel (manifest-last discipline upstream).
for s in $COMPOUND_SUBSETS; do
  if [ -f "$SHARDS_COMPOUND/$s/manifest.jsonl" ]; then
    echo "[matrix] compound shard already built: $s"
  else
    echo "[matrix] building compound-family shard (dim_scan x 1..4): $s"
    python scripts/build_shards.py \
      --pages-dir "$CORPORA/$s" --subset "$s" --out-dir "$SHARDS_COMPOUND" \
      --corruptions dim_scan --jpeg-quality 85 --max-workers "$SHARD_WORKERS"
  fi
done

# --- 5c. fleet mode: surya extraction pre-pass (isolated venv) ----------------
# The two surya rows score CACHE-ONLY STRICT in the main env (ocr_baselines
# driver note 4): every (subset x condition) text they will need must be in
# data_cache/ocr_text BEFORE the segment loop. The shim is self-contained (no
# docrobust import - the surya venv holds only surya's own dep set), reads
# the assignment's explicit condition labels, resolves clean pages from the
# corpora and corrupted pages from the shards, and appends TextExtractionCache
# JSONL rows (resume-safe: cached ids are skipped, one flush per chunk).
# RECOGNITION_BATCH_SIZE / DETECTOR_BATCH_SIZE from the pod env are honored
# by surya's pydantic settings automatically.
if [ -n "$ASSIGNMENT_FILE" ]; then
  case " ${MATRIX_MODELS:-} " in
    *surya*)
      cat > /workspace/fleet_surya_extract.py <<'PY'
"""Fleet surya extraction pre-pass (SURYA venv, surya-ocr==0.17.1; NO docrobust import).

Reads the pod's fleet assignment (docrobust.fleet_assignment.v1), finds the
selected phase's surya-row units and pre-populates the TextExtractionCache
JSONL layout (<cache-root>/surya/<subset>/<condition_slug>.jsonl, rows
{image_id, text, engine, ts}) for every (subset x condition) those rows will
later score cache-only strict in the MAIN venv. Resume-safe like
val_surya.py: already-cached ids are skipped and every chunk is flushed.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def log(msg):
    print("[fleet-surya] %s" % msg, flush=True)


def read_cached(path):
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


def condition_files(label, subset, corpora, shards):
    """Page files for one condition label ('clean' or 'corruption:severity')."""
    if label == "clean":
        pages = corpora / subset / "pages"
        root = pages if pages.is_dir() else corpora / subset
        files = sorted(root.glob("*.png")) + sorted(root.glob("*.jpg"))
        slug = "clean"
    else:
        corruption, _, severity = label.partition(":")
        root = shards / subset / corruption / ("s%s" % severity)
        files = sorted(root.glob("*.jpg")) + sorted(root.glob("*.jpeg")) + sorted(root.glob("*.png"))
        slug = "%s_s%s" % (corruption, severity)
    if not files:
        raise FileNotFoundError("no page files for %s/%s under %s" % (subset, label, root))
    return slug, files


def main(argv=None):
    parser = argparse.ArgumentParser(description="fleet surya extraction pre-pass")
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--corpora", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=16)
    args = parser.parse_args(argv)

    payload = json.loads(args.assignment.read_text(encoding="utf-8"))
    units = payload["phase%d" % args.phase]["units"]
    work = []  # (subset, label) deduped in order
    for unit in units:
        if not any("surya" in r for r in unit["rows"]):
            continue
        for subset in unit["subsets"]:
            for label in unit["conditions"]:
                if (subset, label) not in work:
                    work.append((subset, label))
    if not work:
        log("no surya-row units in phase %d - nothing to extract" % args.phase)
        return 0

    from PIL import Image

    from surya.detection import DetectionPredictor
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor

    log("building predictors (batch env: RECOGNITION/DETECTOR honored by surya settings)")
    rec = RecognitionPredictor(FoundationPredictor())
    det = DetectionPredictor()

    total_new = 0
    t_start = time.perf_counter()
    for i, (subset, label) in enumerate(work, 1):
        slug, files = condition_files(label, subset, args.corpora, args.shards)
        cache_path = args.cache_root / "surya" / subset / ("%s.jsonl" % slug)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        texts = read_cached(cache_path)
        missing = [p for p in files if p.stem not in texts]
        log("[%d/%d] %s/%s: %d pages (%d cached, %d to extract)"
            % (i, len(work), subset, label, len(files), len(files) - len(missing),
               len(missing)))
        if not missing:
            continue
        t0 = time.perf_counter()
        with cache_path.open("a", encoding="utf-8") as fh:
            for start in range(0, len(missing), args.chunk):
                chunk = missing[start : start + args.chunk]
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
                fh.flush()  # checkpoint: killed runs resume after this chunk
        dt = time.perf_counter() - t0
        total_new += len(missing)
        log("[%d/%d] %s/%s: extracted %d pages in %.0fs (%.3f p/s)"
            % (i, len(work), subset, label, len(missing), dt, len(missing) / max(dt, 1e-9)))
    log("DONE: %d conditions, %d new pages, %.0fs total"
        % (len(work), total_new, time.perf_counter() - t_start))
    return 0


if __name__ == "__main__":
    import os as _os
    import sys as _sys

    _rc = main()
    _sys.stdout.flush(); _sys.stderr.flush()
    # Hard-exit before interpreter finalization (teardown-race guard shared
    # with the validation stage drivers). main()'s return code is preserved.
    _os._exit(_rc or 0)
PY
      echo "[matrix] surya extraction pre-pass (assignment phase $MATRIX_PHASE) ..."
      if ! "$SURYA_PY" /workspace/fleet_surya_extract.py \
             --assignment "$ASSIGNMENT_FILE" --phase "$MATRIX_PHASE" \
             --corpora "$CORPORA" --shards "$SHARDS" \
             --cache-root "$REPO/data_cache/ocr_text"; then
        echo "[matrix] FATAL: surya extraction pre-pass failed - the surya rows" \
             "would fail cache-only scoring hours later; aborting now" >&2
        exit 8
      fi
      ;;
    *) echo "[matrix] no surya rows in this assignment phase - extraction pre-pass skipped" ;;
  esac
fi

# --- 6. plan + segment loop ---------------------------------------------------
RESULTS_FILE="$REPO/results/results.jsonl"
MODELS_ARGS=""
[ -n "${MATRIX_MODELS:-}" ] && MODELS_ARGS="--models $MATRIX_MODELS"

# Fleet assignment mode drives the driver with --assignment-file/--phase (per
# unit rows/subsets/explicit conditions/batch overrides/encode-groups); the
# classic mode keeps --subsets/--models. The plan print below stays on the
# derived --subsets/--models either way (informational only).
if [ -n "$ASSIGNMENT_FILE" ]; then
  RUN_SELECT_ARGS="--assignment-file $ASSIGNMENT_FILE --phase $MATRIX_PHASE"
else
  RUN_SELECT_ARGS="--subsets $SUBSETS $MODELS_ARGS"
fi

# --- HF push hook (SSH-free channel; ADDITIVE - inert unless DOCROBUST_HF_RUN
# is exported by scripts/pod_bootstrap.sh). After each segment it overwrites
# results/results.jsonl in the run's _ops/runs/<run>/ prefix and pushes a
# tarball of only the matrices written since the last SUCCESSFUL push (stamp
# file on the volume; the epoch in the tarball name keeps a container restart,
# which resets SEG, from clobbering earlier segment tarballs at HEAD). A push
# failure never fails the run - the next segment retries the same files.
HF_PUSH_STAMP=/workspace/.docrobust_hf_matrices_pushed
MATRIX_RUN_EPOCH=$(date +%s)
hf_push_segment_results() {
  [ -n "${DOCROBUST_HF_RUN:-}" ] || return 0
  if [ -f "$RESULTS_FILE" ]; then
    python "$REPO/scripts/hf_channel.py" --push-file "$DOCROBUST_HF_RUN" \
      --path "$RESULTS_FILE" --dest results/results.jsonl \
      || echo "[matrix] WARNING: HF push of results.jsonl failed (run continues)" >&2
  fi
  [ -d "$REPO/results/matrices" ] || { touch "$HF_PUSH_STAMP"; return 0; }
  # The .json sidecars travel with the .npz since the v1.1 campaign: they
  # carry the qid/docid orderings, so merge_results.py reads them instead of
  # resolving the column order (and the anchor gate has nothing to guess).
  local list=/workspace/hf_matrices_new.txt
  local tarball="/workspace/matrices_${MATRIX_RUN_EPOCH}_seg${SEG:-0}.tar.gz"
  if [ -f "$HF_PUSH_STAMP" ]; then
    (cd "$REPO/results" && find matrices \( -name '*.npz' -o -name '*.json' \) -newer "$HF_PUSH_STAMP" > "$list")
  else
    (cd "$REPO/results" && find matrices \( -name '*.npz' -o -name '*.json' \) > "$list")
  fi
  if [ -s "$list" ]; then
    if tar -czf "$tarball" -C "$REPO/results" -T "$list" \
       && python "$REPO/scripts/hf_channel.py" --push-file "$DOCROBUST_HF_RUN" \
            --path "$tarball" --dest "results/$(basename "$tarball")"; then
      touch "$HF_PUSH_STAMP"
    else
      echo "[matrix] WARNING: HF push of segment matrices failed (retried next segment)" >&2
    fi
    rm -f "$tarball"
  else
    touch "$HF_PUSH_STAMP"
  fi
  return 0
}

echo "[matrix] ===== launch plan ====="
# shellcheck disable=SC2086
"$MAIN_PY" scripts/run_matrix.py --plan \
  --subsets $SUBSETS --shards-dir "$SHARDS" \
  --shards-dir-compound "$SHARDS_COMPOUND" --corpus-root "$CORPORA" \
  $MODELS_ARGS ${MATRIX_EXTRA_ARGS:-}

if [ "$PLAN_ONLY" = "1" ]; then
  echo "[matrix] --plan-only: stopping before the segment loop"
  exit 0
fi

SEG=0
UNIT_FAILURES=0

# One segmented driver loop per python environment. Fleet assignments may mix
# default-env and legacy4x units on one pod (2026-07-09: jina pair + tomoro
# need transformers 4.57.3); each env runs its own loop with --env-filter so
# every unit executes inside the venv its checkpoint was quality-proven in.
# SEG/MAX_SEGMENTS span BOTH loops (per-pod budget); a unit failure in one
# env breaks that env's loop but still lets the other env run (containment
# carries across envs like it does across units).
run_driver_loop() {
  local py="$1" env_filter="$2" env_note="$3"
  local prev_rows=-1 stalls=0 rows rc
  local select_args="$RUN_SELECT_ARGS"
  # --env-filter is an assignment-mode contract; classic mode = main venv only.
  [ -n "$ASSIGNMENT_FILE" ] && select_args="$select_args --env-filter $env_filter"
  echo "[matrix] ===== driver loop: env=$env_filter ($env_note) ====="
  while :; do
    SEG=$((SEG + 1))
    if [ "$SEG" -gt "$MAX_SEGMENTS" ]; then
      echo "[matrix] FATAL: exceeded MATRIX_MAX_SEGMENTS=$MAX_SEGMENTS" >&2
      # NOTE: this is the PAYLOAD's exit 6 (distinct from run_matrix.py's
      # EXIT_UNIT_FAILED=6, which the case below maps to payload rc 10).
      exit 6
    fi
    echo "[matrix] ----- segment $SEG (env $env_filter, budget $SEGMENT_BUDGET conditions) -----"
    set +e
    # shellcheck disable=SC2086
    "$py" scripts/run_matrix.py \
      $select_args --shards-dir "$SHARDS" \
      --shards-dir-compound "$SHARDS_COMPOUND" --corpus-root "$CORPORA" \
      --max-conditions "$SEGMENT_BUDGET" \
      ${MATRIX_EXTRA_ARGS:-}
    rc=$?
    set -e
    case "$rc" in
      0)
        echo "[matrix] segment $SEG: env $env_filter complete"
        return 0 ;;
      3)
        rows=$( [ -f "$RESULTS_FILE" ] && wc -l < "$RESULTS_FILE" || echo 0 )
        if [ "$rows" -le "$prev_rows" ]; then
          stalls=$((stalls + 1))
          echo "[matrix] WARNING: exit 3 with no new result rows ($stalls consecutive stalls)" >&2
          if [ "$stalls" -ge 3 ]; then
            echo "[matrix] FATAL: 3 stalled segments - budget/config bug, aborting" >&2
            exit 7
          fi
        else
          stalls=0
        fi
        prev_rows=$rows
        hf_push_segment_results
        echo "[matrix] segment $SEG: budget exhausted (results rows: $rows) - restarting" ;;
      6)
        # run_matrix EXIT_UNIT_FAILED (per-unit containment, incident
        # 2026-07-09): one or more rows crashed but every other cell is
        # persisted. Record it, push the completed work, and let the OTHER
        # env's loop still run; the payload finishes as PARTIAL (exit 10).
        echo "[matrix] WARNING: run_matrix reported failed unit(s) in env $env_filter - continuing" >&2
        UNIT_FAILURES=$(python -c "import json;print(len(json.load(open('$REPO/results/failed_units.json'))))" 2>/dev/null || echo 1)
        [ "$UNIT_FAILURES" -ge 1 ] 2>/dev/null || UNIT_FAILURES=1
        return 0 ;;
      *)
        echo "[matrix] FATAL: run_matrix.py exited $rc (env $env_filter)" >&2
        exit "$rc" ;;
    esac
  done
}

if [ "${HAS_DEFAULT_UNITS:-1}" = "1" ]; then
  run_driver_loop "$MAIN_PY" default "pinned transformers 5.12.1 main venv"
fi
if [ "${HAS_LEGACY_UNITS:-0}" = "1" ]; then
  run_driver_loop "$LEGACY4X_PY" legacy4x "isolated transformers $LEGACY4X_TRANSFORMERS_PIN venv"
fi

# Final push: the completed run's results.jsonl + the last segment's matrices.
hf_push_segment_results

N_ROWS=$( [ -f "$RESULTS_FILE" ] && wc -l < "$RESULTS_FILE" || echo 0 )
# find must not abort the PARTIAL path under pipefail when results/matrices
# does not exist yet (rc-6 on the very first unit of a fresh volume).
N_MATRICES=$( { find "$REPO/results/matrices" -name '*.npz' 2>/dev/null || true; } | wc -l | tr -d '[:space:]')
echo "MATRIX_DONE segments=$SEG results_rows=$N_ROWS matrices=$N_MATRICES unit_failures=$UNIT_FAILURES"
# Partial completion is LOUD: the bootstrap sees rc 10 (phase 1: pushes
# artifacts + keeps the go-flag gate; phase 2: marks the run failed 10) -
# results are already pushed above. 10 is unused by every other exit in this
# script (2/3/4/5/6/7/8; 9 = the launcher's run-already-active guard).
if [ "$UNIT_FAILURES" != "0" ]; then
  exit 10
fi
