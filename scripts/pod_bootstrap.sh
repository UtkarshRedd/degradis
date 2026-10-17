#!/usr/bin/env bash
# SSH-FREE pod bootstrap - the CONTAINER START COMMAND for DocRobust pod runs.
#
# scripts/launch_pod_run.py creates the pod with dockerStartCmd = ["bash","-c",
# <constant snippet>] that downloads THIS script from the HF staging repo
# (_ops/code/pod_bootstrap.sh) and execs it. This process is the container's
# top-level command: it survives everything short of a container restart - no
# SSH, no setsid, no detach machinery needed. All control/telemetry flows
# through the HF repo (scripts/hf_channel.py: _ops/runs/<run>/status.json,
# heartbeat.json, results/).
#
# Env contract (set by launch_pod_run.py; SECRETS ONLY VIA ENV - never argv):
#   HF_TOKEN               (required) HF write token for the PRIVATE ops repo (the ops-only
#                          pod token, DEGRADIS_POD_HF_TOKEN on the host; never the release token)
#   DOCROBUST_RUN_NAME     (required) run name -> _ops/runs/<name>/
#   DOCROBUST_RUN_MODE     (required) validate | matrix | matrix-fleet
#   DOCROBUST_CODE_PATH    (required) _ops/code/<hash>.tar.gz in the repo
#   DOCROBUST_HF_REPO      (required) the PRIVATE ops repo id; no default since 2026-10-17, and the
#                          dataset repos that become public are refused
#   DOCROBUST_SELF_STOP    1 (default) = runpodctl-stop the pod on completion
#   DOCROBUST_CODE_COMMIT  full HEAD sha of the shipped tarball (fleet launches
#                          export it so matrices.execution_stamp can attribute
#                          artifacts; assignment.json's code_commit is the fallback)
#   DOCROBUST_GO_TIMEOUT_S matrix-fleet: max seconds to poll for the go-flag
#                          between phases (default 86400 = 24 h)
#   VAL_* / MATRIX_*       payload overrides, inherited by the payload
#   RUNPOD_POD_ID          injected by RunPod into the container env
#                          (/etc/rp_environment fallback below, as in the SSH scripts)
#
# MATRIX-FLEET mode (scripts/fleet.py, TWO-PHASE gated launch): the pod first
# downloads _ops/runs/<run>/assignment.json (written by fleet.py BEFORE the
# pod was created), runs the phase-1 SMOKE SLICE through the matrix payload
# (MATRIX_PHASE=1), pushes results.jsonl + matrices_phase1.tar.gz + status
# 'phase1_done', then POLLS the run dir for go.flag every 60 s (up to
# DOCROBUST_GO_TIMEOUT_S). Host-side verification (fleet.py --verify-smoke)
# happens between the phases; fleet.py --go writes the flag; on the flag the
# pod runs its full partition (MATRIX_PHASE=2). Everything stays
# restart-idempotent: a phase-1 done marker skips the smoke re-run, the
# payload's matrices-skip logic absorbs mid-phase container restarts, and an
# already-present go.flag is picked up on the first poll.
#
# What it does:
#   0. exports hub fail-fast timeouts (HF_HUB_DOWNLOAD_TIMEOUT=60 /
#      HF_HUB_ETAG_TIMEOUT=30) + hf_transfer acceleration (import-guarded:
#      unset rather than crash) BEFORE any hub work - rate-limit incident
#      2026-07-08.
#   1. pushes status 'bootstrap', downloads + unpacks the code tarball into
#      /workspace/docrobust (tar OVERWRITES tracked files but PRESERVES
#      untracked state - results/, venvs, shards - so container restarts and
#      volume reuse resume cleanly).
#   2. starts a background heartbeat loop: every 5 min hf_channel.py
#      --push-heartbeat uploads heartbeat.json (ts, disk free, gpu util, last
#      ~30 log lines, log_bytes). The tail is captured through tr "\r" "\n"
#      so \r-terminated tqdm progress surfaces its CURRENT state, and
#      log_bytes is the raw log's byte size - a frozen size at fresh ts =
#      stall alarm (fleet incident 2026-07-08: the tail was byte-identical
#      for 45 min while a rate-limited download crawled). Host-side,
#      hf_channel.py --watch alarms when the heartbeat is >15 min stale -
#      the stall detector replacing SSH probes.
#   3. runs the payload IN THE FOREGROUND with DOCROBUST_FOREGROUND=1
#      (pod_validate.sh / matrix_pod.sh skip their setsid-detach branch: this
#      process IS the container, there is nothing to detach from). --self-stop
#      is NOT passed to the payload - this script owns the stop so that result
#      files are pushed BEFORE the pod stops.
#   4. on payload exit: pushes result files + status done/failed (+rc), writes
#      a done marker so a container RESTART after completion can never re-run
#      the payload (RunPod restarts the container when its start command
#      exits - hence the trailing `sleep infinity`), then self-stops via
#      runpodctl. A MID-run container restart re-runs the idempotent,
#      resume-safe payload: that is the desired crash-resume behavior.
#
# Deliberately NOT `set -e`: every failure path must still push a 'failed'
# status - errors are handled explicitly via finish().
set -uo pipefail

RUN="${DOCROBUST_RUN_NAME:?DOCROBUST_RUN_NAME is required}"
MODE="${DOCROBUST_RUN_MODE:?DOCROBUST_RUN_MODE is required (validate|matrix|matrix-fleet)}"
CODE_PATH="${DOCROBUST_CODE_PATH:?DOCROBUST_CODE_PATH is required}"
HF_REPO="${DOCROBUST_HF_REPO:?DOCROBUST_HF_REPO is required (the PRIVATE ops repo)}"
# Ops data never goes to a dataset repo that is or will become public (risk check 2026-10-17).
case "$HF_REPO" in
  utkarsh-lal/docrobust-corrupted-core|utkarsh-lal/degradis)
    echo "[bootstrap] FATAL: $HF_REPO is a dataset repo that is or will become public; use a separate PRIVATE ops repo" >&2
    sleep 120  # damp the container restart loop
    exit 2 ;;
esac
SELF_STOP="${DOCROBUST_SELF_STOP:-1}"
: "${HF_TOKEN:?HF_TOKEN is required}"

REPO=/workspace/docrobust
RUN_LOG=/workspace/pod_run.log
CODE_TARBALL=/workspace/code.tar.gz
DONE_MARKER="/workspace/.docrobust_run_${RUN}.done"
# Liveness stamp (epoch), rewritten every heartbeat. Read BEFORE the heartbeat
# loop starts so a resumed pod can tell how long it was down (the wall budget
# of campaign pods charges running time only).
ALIVE_FILE="/workspace/.docrobust_alive_${RUN}"
PREV_ALIVE=$(cat "$ALIVE_FILE" 2>/dev/null || true)
case "$PREV_ALIVE" in (*[!0-9]*) PREV_ALIVE="" ;; esac
HF_CHANNEL="$REPO/scripts/hf_channel.py"

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/workspace/hf   # model/dataset cache on the volume, survives a stop
export DOCROBUST_HF_RUN="$RUN"     # enables the additive HF-push hooks in the payload scripts
export DOCROBUST_HF_REPO="$HF_REPO"
# Pod-side hf_channel.py calls (heartbeats, pushes) carry no --repo-id; they
# resolve hf_channel.REPO_ID from DEGRADIS_OPS_REPO. Forward the repo this
# pod was launched against so telemetry can never split across two repos
# (B1 PREP finding F4).
export DEGRADIS_OPS_REPO="$HF_REPO"

# Heartbeat cadence (seconds) and the periodic results.jsonl push (every N
# beats; 0 = only at segment ends, the v1.0 behaviour). v1.1 campaigns run
# 10+ pods, so they beat every 600 s (hub commit rate) and push results
# every 3 beats so the host value gate sees clean cells as they land.
HB_INTERVAL="${DOCROBUST_HEARTBEAT_S:-300}"
case "$HB_INTERVAL" in (''|*[!0-9]*) HB_INTERVAL=300 ;; esac
RESULTS_EVERY="${DOCROBUST_RESULTS_PUSH_EVERY_BEATS:-0}"
case "$RESULTS_EVERY" in (''|*[!0-9]*) RESULTS_EVERY=0 ;; esac

# --- hub fail-fast + acceleration (incidents 2026-07-08 + w11 p5 2026-07-09) --
# The hub's default timeouts let a throttled connection crawl for hours while
# looking alive; 60s/30s make hub ops fail FAST so the existing retry loops
# (here and in hf_channel.py / matrix_pod.sh) handle it instead. Exported
# BEFORE any hub work - the inline status pushes below inherit them, and so
# does every payload download.
# ACCELERATION (w11 p5 incident): this huggingface_hub is xet-based and
# DEPRECATED the hf_transfer flag into a NO-OP ("hf_transfer is not used
# anymore") - the pods downloaded the 19.5 GB shiftproject tar single-stream
# at ~1 MB/s and hit the fetch timeout. HF_XET_HIGH_PERFORMANCE is the
# current knob (multi-stream xet); the legacy flag stays exported for any
# older hub that might land in a future image (harmless warning otherwise).
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_ETAG_TIMEOUT=30
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1
# hf_xet is the native engine behind HF_XET_HIGH_PERFORMANCE - some hub
# installs ship without it and silently fall back to single-stream HTTP
# (w12 p1/p2: 24 GB of tars at ~2-3 MB/s). Install is idempotent/cheap.
python -m pip install -q --no-cache-dir hf_xet \
  || echo "[bootstrap] WARNING: hf_xet install failed - downloads may be single-stream" >&2
# Guard: huggingface_hub versions that still USE hf_transfer error HARD when
# the flag is set but the package is missing - install it and prove the
# import, else drop the legacy flag (xet path is unaffected).
python -m pip install -q --no-cache-dir hf_transfer \
  || echo "[bootstrap] WARNING: hf_transfer install failed - continuing (xet path unaffected)" >&2
if ! python -c 'import hf_transfer' >/dev/null 2>&1; then
  echo "[bootstrap] WARNING: hf_transfer not importable - unsetting the legacy flag (xet path unaffected)" >&2
  unset HF_HUB_ENABLE_HF_TRANSFER
fi

# RunPod injects RUNPOD_POD_ID into the container env; /etc/rp_environment is
# the fallback the SSH-era scripts already rely on.
if [ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ]; then
  set +u
  # shellcheck disable=SC1091
  . /etc/rp_environment || true
  set -u
fi
POD_ID="${RUNPOD_POD_ID:-}"

self_stop_pod() {
  if [ "$SELF_STOP" != "1" ]; then
    echo "[bootstrap] self-stop disabled (DOCROBUST_SELF_STOP=$SELF_STOP) - pod keeps running"
    return 0
  fi
  if [ -z "$POD_ID" ]; then
    echo "[bootstrap] WARNING: no pod id (RUNPOD_POD_ID unset, no /etc/rp_environment) - stop the pod manually" >&2
    return 0
  fi
  echo "[bootstrap] self-stop: stopping pod $POD_ID"
  runpodctl pod stop "$POD_ID" || runpodctl stop pod "$POD_ID" \
    || echo "[bootstrap] WARNING: self-stop failed - stop the pod via launch_pod_run.py --stop" >&2
}

# --- HF push helpers ----------------------------------------------------------
# The inline pusher works BEFORE the code tarball exists (huggingface_hub is
# guaranteed by the start command); once /workspace/docrobust is unpacked,
# hf_channel.py (retries, shared schema) takes over, inline as fallback.
push_status_inline() {  # <phase> [detail] [rc]
  PHASE="$1" DETAIL="${2:-}" STATUS_RC="${3:-}" RUN_NAME="$RUN" HF_REPO_ID="$HF_REPO" \
  python - <<'PY' || echo "[bootstrap] WARNING: inline status push failed" >&2
import json, os
from datetime import datetime, timezone

from huggingface_hub import HfApi

rc = os.environ.get("STATUS_RC", "")
payload = {
    "schema": "docrobust.pod_run_status.v1",
    "run_name": os.environ["RUN_NAME"],
    "phase": os.environ["PHASE"],
    "ts": datetime.now(timezone.utc).isoformat(),
    "detail": os.environ.get("DETAIL", ""),
    "rc": int(rc) if rc.lstrip("-").isdigit() else None,
    "pod_id": os.environ.get("RUNPOD_POD_ID"),
    "mode": os.environ.get("DOCROBUST_RUN_MODE"),
}
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=json.dumps(payload, indent=1).encode("utf-8"),
    path_in_repo="_ops/runs/%s/status.json" % os.environ["RUN_NAME"],
    repo_id=os.environ["HF_REPO_ID"],
    repo_type="dataset",
    commit_message="ops: status %s (%s)" % (os.environ["PHASE"], os.environ["RUN_NAME"]),
)
PY
}

push_status() {  # <phase> [detail] [rc]
  local phase="$1" detail="${2:-}" rc="${3:-}"
  echo "[bootstrap] status: $phase${detail:+ - $detail}${rc:+ (rc=$rc)}"
  if [ -f "$HF_CHANNEL" ]; then
    local args=(--push-status "$RUN" --phase "$phase")
    [ -n "$detail" ] && args+=(--detail "$detail")
    [ -n "$rc" ] && args+=(--rc "$rc")
    python "$HF_CHANNEL" "${args[@]}" && return 0
    echo "[bootstrap] WARNING: hf_channel status push failed - falling back to inline" >&2
  fi
  push_status_inline "$phase" "$detail" "$rc"
}

push_file() {  # <local> <dest under _ops/runs/<run>/>
  [ -f "$1" ] || { echo "[bootstrap] push_file: $1 missing - skipped" >&2; return 0; }
  python "$HF_CHANNEL" --push-file "$RUN" --path "$1" --dest "$2" \
    || echo "[bootstrap] WARNING: push of $1 -> $2 failed (file remains on the volume)" >&2
}

finish() {  # <rc> [detail] - terminal status, stop billing, keep PID 1 alive
  local rc="$1" detail="${2:-payload finished (mode=$MODE)}" phase
  if [ "$rc" -eq 0 ]; then phase=done; else phase=failed; fi
  echo "$phase $rc" > "$DONE_MARKER"
  push_status "$phase" "$detail" "$rc"
  [ -n "${HB_PID:-}" ] && kill "$HB_PID" 2>/dev/null
  self_stop_pod
  # Never exit: if the container start command returns, RunPod restarts the
  # container and this script would run again in a loop. The stop request
  # above (or launch_pod_run.py --stop) is what ends billing.
  echo "[bootstrap] finished (rc=$rc) - idling until the pod stops"
  sleep infinity
  exit "$rc"  # unreachable; documents intent
}

echo "[bootstrap] run=$RUN mode=$MODE pod=${POD_ID:-<unset>} code=$CODE_PATH"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# Debug fallback ONLY: keep the image's stock services (sshd etc.) if the
# image ships /start.sh - nothing in the SSH-free flow depends on this.
if [ -x /start.sh ]; then
  bash /start.sh > /workspace/start_sh.log 2>&1 &
  echo "[bootstrap] /start.sh backgrounded (debug fallback services)"
fi

# --- restart-after-completion guard -------------------------------------------
if [ -f "$DONE_MARKER" ]; then
  MARK_PHASE=$(cut -d' ' -f1 "$DONE_MARKER")
  MARK_RC=$(cut -d' ' -f2 "$DONE_MARKER")
  echo "[bootstrap] done marker present ($MARK_PHASE $MARK_RC) - NOT re-running; re-issuing self-stop"
  push_status_inline "$MARK_PHASE" "container restarted after completion; payload NOT re-run" "$MARK_RC"
  self_stop_pod
  sleep infinity
fi

push_status_inline bootstrap "container up; fetching code tarball"

# --- code: download + unpack (idempotent; untracked volume state survives) ----
GOT_CODE=0
for attempt in 1 2 3 4 5; do
  if CODE_PATH="$CODE_PATH" HF_REPO_ID="$HF_REPO" python - <<'PY'
import os, shutil
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    os.environ["HF_REPO_ID"], os.environ["CODE_PATH"],
    repo_type="dataset", token=os.environ["HF_TOKEN"],
)
shutil.copyfile(path, "/workspace/code.tar.gz")
PY
  then GOT_CODE=1; break; fi
  echo "[bootstrap] code download failed (attempt $attempt/5) - retrying in 30s" >&2
  sleep 30
done
if [ "$GOT_CODE" != "1" ]; then
  finish 3 "could not download the code tarball ($CODE_PATH)"
fi
mkdir -p "$REPO"
if ! tar -xzf "$CODE_TARBALL" -C "$REPO"; then
  finish 3 "code tarball unpack failed"
fi
echo "[bootstrap] code unpacked -> $REPO"
push_status setup "code unpacked; starting heartbeat + payload"

# --- heartbeat loop (every 5 min; host stall alarm at >15 min) -----------------
# Fleet incident 2026-07-08: tqdm writes \r-terminated progress on ONE line,
# so a newline-based tail kept resending stale early lines for 45 min while
# the payload crawled under an HF rate limit - fresh timestamps hid a full
# stall. The tail is therefore captured through tr "\r" "\n" | tail -n 30
# (every progress-bar update becomes a line; the LAST is the current state),
# and --raw-log reports the raw log's byte size as heartbeat log_bytes: a
# frozen size under fresh timestamps is the cheap host-side stall alarm.
HB_TAIL=/workspace/heartbeat_tail.txt
RESULTS_LIVE="$REPO/results/results.jsonl"
heartbeat_loop() {
  local beat=0 last_size="" size
  while :; do
    date +%s > "$ALIVE_FILE" 2>/dev/null || true
    if [ -f "$RUN_LOG" ]; then
      tr "\r" "\n" < "$RUN_LOG" | tail -n 30 > "$HB_TAIL" || true
    else
      : > "$HB_TAIL"
    fi
    python "$HF_CHANNEL" --push-heartbeat "$RUN" --log "$HB_TAIL" --raw-log "$RUN_LOG" \
      || echo "[bootstrap] WARNING: heartbeat push failed (retrying next beat)" >&2
    beat=$((beat + 1))
    if [ "$RESULTS_EVERY" -gt 0 ] && [ $((beat % RESULTS_EVERY)) -eq 0 ] && [ -f "$RESULTS_LIVE" ]; then
      size=$(wc -c < "$RESULTS_LIVE" | tr -d '[:space:]')
      if [ "$size" != "$last_size" ]; then
        # A torn final line is possible mid-append; host parsers count and
        # skip it (fleet.parse_results_rows), and the segment push follows.
        python "$HF_CHANNEL" --push-file "$RUN" --path "$RESULTS_LIVE" --dest results/results.jsonl \
          && last_size="$size" \
          || echo "[bootstrap] WARNING: periodic results push failed (retrying later)" >&2
      fi
    fi
    sleep "$HB_INTERVAL"
  done
}
heartbeat_loop &
HB_PID=$!

# --- payload dispatch (FOREGROUND - this process IS the container) -------------
case "$MODE" in
  validate)             PAYLOAD_SRC="$REPO/scripts/pod_validate.sh" ;;
  matrix|matrix-fleet)  PAYLOAD_SRC="$REPO/scripts/matrix_pod.sh" ;;
  *) finish 2 "unknown DOCROBUST_RUN_MODE '$MODE' (expected validate|matrix|matrix-fleet)" ;;
esac
if [ ! -f "$PAYLOAD_SRC" ]; then
  finish 3 "payload script missing: $PAYLOAD_SRC"
fi
tr -d '\r' < "$PAYLOAD_SRC" > /workspace/pod_payload.sh  # bash chokes on CRLF

touch "$RUN_LOG"

if [ "$MODE" = "matrix-fleet" ]; then
  # --- matrix-fleet: TWO-PHASE gated run (scripts/fleet.py protocol) -----------
  ASSIGNMENT=/workspace/assignment.json
  GO_FLAG_PATH="_ops/runs/$RUN/go.flag"
  GO_POLL_S=60
  GO_TIMEOUT_S="${DOCROBUST_GO_TIMEOUT_S:-86400}"
  PHASE1_MARKER="/workspace/.docrobust_fleet_${RUN}.phase1.done"

  # assignment.json is pushed BEFORE the pod is created (fleet.py --launch),
  # so retries here only cover network blips, never a race.
  GOT_ASSIGNMENT=0
  for attempt in 1 2 3 4 5; do
    if HF_REPO_ID="$HF_REPO" ASSIGN_PATH="_ops/runs/$RUN/assignment.json" python - <<'PY'
import os, shutil
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    os.environ["HF_REPO_ID"], os.environ["ASSIGN_PATH"],
    repo_type="dataset", token=os.environ["HF_TOKEN"], force_download=True,
)
shutil.copyfile(path, "/workspace/assignment.json")
PY
    then GOT_ASSIGNMENT=1; break; fi
    echo "[bootstrap] assignment download failed (attempt $attempt/5) - retrying in 20s" >&2
    sleep 20
  done
  if [ "$GOT_ASSIGNMENT" != "1" ]; then
    finish 3 "could not download _ops/runs/$RUN/assignment.json"
  fi
  export MATRIX_ASSIGNMENT_FILE="$ASSIGNMENT"

  # Execution-stamp attribution: launcher env wins; assignment.json fallback.
  if [ -z "${DOCROBUST_CODE_COMMIT:-}" ]; then
    DOCROBUST_CODE_COMMIT=$(python -c 'import json; print(json.load(open("/workspace/assignment.json")).get("code_commit") or "")' 2>/dev/null || true)
    [ -n "$DOCROBUST_CODE_COMMIT" ] && export DOCROBUST_CODE_COMMIT
  fi

  # --- campaign controls (v1.1 assignments; absent keys = v1.0 behaviour) -------
  # wall_budget_h: hard wall budget for this pod, counted in RUNNING time from
  # the first start (downtime between a stop and a resume is not charged);
  # on expiry the payload is killed (timeout, whole process group), results
  # are pushed, status failed rc 25, self-stop. go_timeout_s: go-flag wait.
  # prebuild: start scripts/pod_prebuild.sh in the background (phase-2
  # exports + this pod's shard cells while phase 1 runs).
  eval "$(python - <<'PY' 2>/dev/null || true
import json, shlex
a = json.load(open("/workspace/assignment.json", encoding="utf-8"))
wb = a.get("wall_budget_h")
print("WALL_BUDGET_H=%s" % shlex.quote("" if wb in (None, "") else str(float(wb))))
print("ASSIGN_GO_TIMEOUT_S=%s" % shlex.quote(str(int(a["go_timeout_s"])) if a.get("go_timeout_s") else ""))
print("ASSIGN_PREBUILD=%s" % ("1" if a.get("prebuild") else "0"))
PY
)"
  if [ -z "${DOCROBUST_GO_TIMEOUT_S:-}" ] && [ -n "${ASSIGN_GO_TIMEOUT_S:-}" ]; then
    GO_TIMEOUT_S="$ASSIGN_GO_TIMEOUT_S"
  fi
  WALL_BUDGET_S=0
  if [ -n "${WALL_BUDGET_H:-}" ]; then
    WALL_BUDGET_S=$(python -c "import sys; print(int(float(sys.argv[1]) * 3600))" "$WALL_BUDGET_H" 2>/dev/null || echo 0)
  fi
  WALL_START_FILE="/workspace/.docrobust_wall_start_${RUN}"
  STARTS_FILE="/workspace/.docrobust_starts_${RUN}"
  STARTS=$(( $(cat "$STARTS_FILE" 2>/dev/null || echo 0) + 1 ))
  echo "$STARTS" > "$STARTS_FILE"
  NOW=$(date +%s)
  if [ ! -f "$WALL_START_FILE" ]; then
    echo "$NOW" > "$WALL_START_FILE"
  elif [ -n "$PREV_ALIVE" ]; then
    DOWN=$(( NOW - PREV_ALIVE ))
    if [ "$DOWN" -gt 900 ]; then  # stopped/resumed: do not charge the downtime
      echo $(( $(cat "$WALL_START_FILE") + DOWN )) > "$WALL_START_FILE"
      echo "[bootstrap] resumed after ${DOWN}s down - wall budget clock shifted by the downtime"
    fi
  fi
  wall_remaining() {  # seconds left (large when no budget)
    if [ "$WALL_BUDGET_S" -le 0 ]; then echo 999999999; return; fi
    echo $(( $(cat "$WALL_START_FILE") + WALL_BUDGET_S - $(date +%s) ))
  }
  WALL_START_UTC=$(date -u -d "@$(cat "$WALL_START_FILE")" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo "")
  printf '{"schema": "degradis.pod_wall.v1", "run_name": "%s", "first_start_utc": "%s", "budget_hours": %s, "starts": %s}\n' \
    "$RUN" "$WALL_START_UTC" "${WALL_BUDGET_H:-null}" "$STARTS" > /workspace/wall.json
  push_file /workspace/wall.json results/wall.json
  if [ "$WALL_BUDGET_S" -gt 0 ]; then
    echo "[bootstrap] wall budget ${WALL_BUDGET_H} h from ${WALL_START_UTC} (start #$STARTS; $(( $(wall_remaining) / 60 )) min left)"
    if [ "$STARTS" -gt "${DOCROBUST_MAX_STARTS:-4}" ]; then
      finish 26 "container started $STARTS times - giving up (restart loop); results so far are pushed"
    fi
    if [ "$(wall_remaining)" -le 0 ]; then
      finish 25 "WALL BUDGET EXCEEDED before start #$STARTS (${WALL_BUDGET_H} h)"
    fi
  fi
  run_payload_phase() {  # <phase> -> payload rc (124 = wall budget hit)
    local rem
    rem=$(wall_remaining)
    if [ "$rem" -le 0 ]; then return 124; fi
    if [ "$WALL_BUDGET_S" -gt 0 ]; then
      # timeout (not --foreground) signals its whole process group, so the
      # run_matrix / build workers die with the payload.
      DOCROBUST_FOREGROUND=1 MATRIX_PHASE="$1" timeout -k 120 "${rem}s" bash /workspace/pod_payload.sh 2>&1 | tee -a "$RUN_LOG"
      return "${PIPESTATUS[0]}"
    fi
    DOCROBUST_FOREGROUND=1 MATRIX_PHASE="$1" bash /workspace/pod_payload.sh 2>&1 | tee -a "$RUN_LOG"
    return "${PIPESTATUS[0]}"
  }
  push_wall_exceeded() {  # <where>
    push_file "$REPO/results/results.jsonl" results/results.jsonl
    tail -n 20000 "$RUN_LOG" > /workspace/run_log_tail.txt 2>/dev/null || true
    push_file /workspace/run_log_tail.txt results/run_log_tail.txt
    [ -f /workspace/prebuild.log ] && push_file /workspace/prebuild.log results/prebuild_log.txt
    finish 25 "WALL BUDGET EXCEEDED during $1 (${WALL_BUDGET_H} h since ${WALL_START_UTC}); results so far are pushed"
  }

  # --- background prebuild (phase-2 exports + this pod's shard cells) ----------
  if [ "${ASSIGN_PREBUILD:-0}" = "1" ] \
     && [ "$(cut -d' ' -f1 /workspace/.docrobust_prebuild.status 2>/dev/null)" != "done" ]; then
    tr -d '\r' < "$REPO/scripts/pod_prebuild.sh" > /workspace/pod_prebuild.sh
    MATRIX_ASSIGNMENT_FILE="$ASSIGNMENT" nohup nice -n 10 bash /workspace/pod_prebuild.sh \
      >> /workspace/prebuild.log 2>&1 < /dev/null &
    echo "$!" > /workspace/.docrobust_prebuild.pid
    echo "[bootstrap] background prebuild started (pid $!): phase-2 exports + shard cells"
  fi

  # --- phase 1: smoke slice (skipped after a restart once the marker exists) ---
  if [ -f "$PHASE1_MARKER" ]; then
    echo "[bootstrap] phase-1 marker present - smoke slice already pushed; skipping to the go-flag poll"
  else
    push_status running "phase 1 (smoke slice) started; log tail flows via heartbeat.json"
    run_payload_phase 1
    PHASE1_RC=$?
    echo "[bootstrap] phase-1 payload exited rc=$PHASE1_RC"
    if [ "$PHASE1_RC" -eq 124 ] || { [ "$WALL_BUDGET_S" -gt 0 ] && [ "$(wall_remaining)" -le 0 ]; }; then
      push_wall_exceeded "phase 1"
    fi
    # rc 10 = PARTIAL (matrix_pod per-unit containment, incident 2026-07-09):
    # a contained unit failure must not cost the pod its phase-2 partition.
    # Push the full phase-1 artifacts and keep polling for the go-flag - the
    # operator sees the failed unit via --verify-smoke before deciding.
    if [ "$PHASE1_RC" -ne 0 ] && [ "$PHASE1_RC" -ne 10 ]; then
      push_file "$REPO/results/results.jsonl" results/results.jsonl
      tail -n 20000 "$RUN_LOG" > /workspace/run_log_tail.txt 2>/dev/null || true
      push_file /workspace/run_log_tail.txt results/run_log_tail.txt
      finish "$PHASE1_RC" "phase 1 (smoke slice) FAILED"
    fi
    # Phase-1 artifacts for fleet.py --verify-smoke: results rows + a
    # deterministic matrices tarball (tiny: one row x tabfquad x 2 conditions).
    push_file "$REPO/results/results.jsonl" results/results.jsonl
    if [ -d "$REPO/results/matrices" ]; then
      if tar -czf /workspace/matrices_phase1.tar.gz -C "$REPO/results" matrices; then
        push_file /workspace/matrices_phase1.tar.gz results/matrices_phase1.tar.gz
      else
        echo "[bootstrap] WARNING: phase-1 matrices tarball failed (verify will flag it)" >&2
      fi
    fi
    tail -n 20000 "$RUN_LOG" > /workspace/run_log_tail.txt 2>/dev/null || true
    push_file /workspace/run_log_tail.txt results/run_log_tail.txt
    touch "$PHASE1_MARKER"
    if [ "$PHASE1_RC" -eq 10 ]; then
      push_status phase1_done "smoke slice PARTIAL (unit failure contained, rc 10); verify before go - polling $GO_FLAG_PATH every ${GO_POLL_S}s"
    else
      push_status phase1_done "smoke slice pushed; polling $GO_FLAG_PATH every ${GO_POLL_S}s (timeout ${GO_TIMEOUT_S}s)"
    fi
  fi

  # --- gate: poll for the go-flag (fleet.py --go) -------------------------------
  go_flag_present() {
    HF_REPO_ID="$HF_REPO" GO_PATH="$GO_FLAG_PATH" python - <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

try:
    hf_hub_download(
        os.environ["HF_REPO_ID"], os.environ["GO_PATH"],
        repo_type="dataset", token=os.environ["HF_TOKEN"], force_download=True,
    )
except EntryNotFoundError:
    sys.exit(1)
except Exception as exc:  # transient hub/network error: NOT a go, NOT fatal
    print("[bootstrap] go-flag poll error: %s: %s" % (type(exc).__name__, exc),
          file=sys.stderr)
    sys.exit(2)
sys.exit(0)
PY
  }
  GO_WAITED=0
  GOT_GO=0
  while :; do
    if go_flag_present; then GOT_GO=1; break; fi
    if [ "$GO_WAITED" -ge "$GO_TIMEOUT_S" ]; then break; fi
    if [ "$(wall_remaining)" -le 0 ]; then
      push_wall_exceeded "the go-flag wait"
    fi
    if [ $(( GO_WAITED % 1800 )) -eq 0 ]; then
      echo "[bootstrap] awaiting go.flag (${GO_WAITED}s elapsed; heartbeats continue)"
    fi
    sleep "$GO_POLL_S"
    GO_WAITED=$(( GO_WAITED + GO_POLL_S ))
  done
  if [ "$GOT_GO" != "1" ]; then
    finish 4 "go.flag never arrived within ${GO_TIMEOUT_S}s - phase 2 NOT run (matrices persisted; a fresh run on this volume resumes cleanly)"
  fi

  # --- phase 2: the pod's full partition ----------------------------------------
  push_status running "go.flag received - phase 2 (full partition) started"
  run_payload_phase 2
  PAYLOAD_RC=$?
  echo "[bootstrap] phase-2 payload exited rc=$PAYLOAD_RC"
  if [ "$PAYLOAD_RC" -eq 124 ] || { [ "$PAYLOAD_RC" -ne 0 ] && [ "$WALL_BUDGET_S" -gt 0 ] && [ "$(wall_remaining)" -le 0 ]; }; then
    push_wall_exceeded "phase 2"
  fi
else
  push_status running "payload started ($MODE); log tail flows via heartbeat.json"
  # No --self-stop: the bootstrap stops the pod AFTER pushing results. tee keeps
  # the log in the container output (RunPod console) AND in $RUN_LOG for the
  # heartbeat tail + final results push.
  DOCROBUST_FOREGROUND=1 bash /workspace/pod_payload.sh 2>&1 | tee -a "$RUN_LOG"
  PAYLOAD_RC=${PIPESTATUS[0]}
  echo "[bootstrap] payload exited rc=$PAYLOAD_RC"
fi

# --- results push (per-segment/merge hooks already pushed incrementals) --------
push_status pushing "payload rc=$PAYLOAD_RC; uploading result files" "$PAYLOAD_RC"
if [ "$MODE" = "validate" ]; then
  push_file /workspace/pod_validation.json results/pod_validation.json
else
  push_file "$REPO/results/results.jsonl" results/results.jsonl
fi
tail -n 20000 "$RUN_LOG" > /workspace/run_log_tail.txt 2>/dev/null || true
push_file /workspace/run_log_tail.txt results/run_log_tail.txt
[ -f /workspace/prebuild.log ] && push_file /workspace/prebuild.log results/prebuild_log.txt

finish "$PAYLOAD_RC"
