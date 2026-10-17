#!/usr/bin/env bash
# Background PREBUILD for v1.1 campaign pods (scripts/campaign_plan.py cell blocks).
#
# Started by scripts/pod_bootstrap.sh (matrix-fleet mode) when the pod's
# assignment carries "prebuild": true. It runs WHILE phase 1 (venvs, model
# downloads, the tabfquad smoke) and the go-flag wait run, and prepares what
# phase 2 needs on this pod:
#
#   1. waits until phase 1 has installed the pinned system corruption stack
#      (marker + import probe) - it NEVER runs pip itself, so it cannot race
#      matrix_pod.sh's step 2;
#   2. exports every phase-2 loader-tier subset at its pinned revision
#      (scripts/export_corpus.py --skip-audit; subsets in parallel);
#   3. builds this pod's shard cells per subset (scripts/pod_build_shards.sh
#      with the phase's corruption x severity product; clean-only subsets
#      need no shard).
#
# Everything is restart-safe and skip-if-present (export sentinel =
# corpus_manifest.csv + queries; shard sentinel = manifest.jsonl covering the
# cells), so matrix_pod.sh phase 2 - which waits for a live prebuild - builds
# whatever the prebuild did not finish, and a container restart simply starts
# it again. Pixels are identical either way (seeded per image/type/severity).
#
# Status: /workspace/.docrobust_prebuild.status (running | done | failed <step>),
# log /workspace/prebuild.log; milestone lines are also appended to the run log
# (/workspace/pod_run.log) so the heartbeat tail shows them.
#
# Env: MATRIX_ASSIGNMENT_FILE (required), SHARD_WORKERS (default: effective
# vCPUs - 1, at least 2), PREBUILD_STACK_WAIT_S (default 7200).
set -uo pipefail

REPO=/workspace/docrobust
CORPORA=/workspace/corpora
SHARDS=/workspace/shards
RUN_LOG=/workspace/pod_run.log
STATUS=/workspace/.docrobust_prebuild.status
SYS_MARKER=/workspace/.docrobust_shard_stack_v1.installed   # written by matrix_pod.sh step 2
ASSIGNMENT="${MATRIX_ASSIGNMENT_FILE:?MATRIX_ASSIGNMENT_FILE is required}"
STACK_WAIT_S="${PREBUILD_STACK_WAIT_S:-7200}"
TIER1_SUBSETS=" shiftproject tatdqa tabfquad "

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/workspace/hf
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
# One OpenBLAS thread per prebuild process (v11a1e-p2, 2026-09-26): the background shard build runs
# ~VCPUS worker processes WHILE phase 1 builds its venvs, and each numpy import started one OpenBLAS thread
# per host CPU (64) - the container hit its pid limit ("pthread_create failed", then pip/venv EAGAIN).
# The corruption code makes no BLAS calls (no matmul/dot/linalg; no parallel numba), so the shard bytes do
# not depend on this; the foreground builders of matrix_pod.sh keep their v1.0 defaults.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

say() {
  local line
  line="[prebuild $(date -u +%H:%M:%SZ)] $*"
  echo "$line"
  echo "$line" >> "$RUN_LOG" 2>/dev/null || true
}

fail() {  # <step> <message>
  echo "failed $1" > "$STATUS"
  say "FAILED at $1: $2 (phase 2 builds what is missing in the foreground)"
  exit 1
}

echo "running" > "$STATUS"
[ -d "$REPO" ] || fail setup "$REPO missing"
[ -f "$ASSIGNMENT" ] || fail setup "assignment $ASSIGNMENT missing"
cd "$REPO" || fail setup "cannot cd $REPO"

# Effective vCPUs (cgroup v2 quota, else nproc); leave one for phase 1.
VCPUS=$(python3 - <<'PY' 2>/dev/null || nproc
import math, os
n = len(os.sched_getaffinity(0))
try:
    quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
    if quota != "max":
        n = min(n, max(1, math.ceil(int(quota) / int(period))))
except OSError:
    pass
print(n)
PY
)
case "$VCPUS" in (''|*[!0-9]*) VCPUS=4 ;; esac
DEFAULT_WORKERS=$(( VCPUS > 3 ? VCPUS - 1 : 2 ))
# At most 8 workers, the v1.0 foreground builder's default (matrix_pod.sh SHARD_WORKERS): the prebuild runs
# WHILE phase 1 loads models, and VCPUS can be the host's full CPU count (47 workers on a Secure pod with
# ~31 GB RAM) - two v11a1 p1 pods (D1 full pages) died in phase 1 that way. Shard bytes do not depend on
# the worker count (per-image seeds; B1 matched every v1.0 digest with 7 workers).
[ "$DEFAULT_WORKERS" -gt 8 ] && DEFAULT_WORKERS=8
WORKERS="${SHARD_WORKERS:-$DEFAULT_WORKERS}"
say "start: effective vCPUs $VCPUS, shard workers $WORKERS"

# --- 1. wait for phase 1's pinned system stack (never pip here) ---------------
stack_ok() {
  [ -f "$SYS_MARKER" ] && python - <<'PY' >/dev/null 2>&1
import augraphy, cv2, datasets, numpy, skimage  # noqa: F401
import docrobust.corruptions  # noqa: F401
PY
}
WAITED=0
until stack_ok; do
  if [ "$WAITED" -ge "$STACK_WAIT_S" ]; then
    fail stack "system stack not ready after ${STACK_WAIT_S}s"
  fi
  sleep 20
  WAITED=$((WAITED + 20))
done
say "system stack ready after ${WAITED}s"

# --- 2. phase-2 subsets and their shard cells (same rule as matrix_pod.sh) ----
PLAN=$(ASSIGNMENT="$ASSIGNMENT" python - <<'PY'
import json, os

payload = json.load(open(os.environ["ASSIGNMENT"], encoding="utf-8"))
assert payload.get("schema") == "docrobust.fleet_assignment.v1", payload.get("schema")
COMPOUND = {"dim_scan"}
subsets, types, sevs = [], {}, {}
for unit in payload["phase2"]["units"]:
    for s in unit["subsets"]:
        if s not in subsets:
            subsets.append(s)
        for label in unit["conditions"]:
            name, _, sev = label.partition(":")
            if label == "clean" or name in COMPOUND:
                continue
            types.setdefault(s, set()).add(name)
            sevs.setdefault(s, set()).add(int(sev))
print(" ".join(subsets))
print(" ".join("%s=%s:%s" % (s, ",".join(sorted(types[s])), ",".join(str(v) for v in sorted(sevs[s])))
               for s in subsets if s in types))
print(" ".join(sorted(s for s in (payload.get("generated_corpora") or {}) if s in subsets)))
PY
) || fail plan "could not parse $ASSIGNMENT"
SUBSETS=$(printf '%s\n' "$PLAN" | sed -n 1p)
SHARD_PLAN=$(printf '%s\n' "$PLAN" | sed -n 2p)
GENERATED=$(printf '%s\n' "$PLAN" | sed -n 3p)
say "phase-2 subsets [$SUBSETS]; shard cells [${SHARD_PLAN:-none}]; generated corpora [${GENERATED:-none}]"

# --- 2b. generated corpora (template collapse): fetch + pixel-pin verification --
if [ -n "${GENERATED// /}" ]; then
  say "generated corpora: fetching $GENERATED (tar sha256 + decoded-pixel pin)"
  python scripts/generated_corpus.py fetch --assignment "$ASSIGNMENT" --corpora "$CORPORA" \
    > /workspace/prebuild_generated.log 2>&1 \
    || fail generated "fetch/verification failed (see /workspace/prebuild_generated.log)"
  say "generated corpora verified"
fi

# --- 3. exports (parallel; loader-tier only - Tier-1 subsets come as tars) ----
exported() {
  [ -f "$CORPORA/$1/corpus_manifest.csv" ] && { [ -f "$CORPORA/$1/queries.jsonl" ] || [ -f "$CORPORA/$1/queries.json" ]; }
}
PIDS=()
for s in $SUBSETS; do
  case "$TIER1_SUBSETS" in *" $s "*) continue ;; esac
  case " $GENERATED " in *" $s "*) continue ;; esac
  if exported "$s"; then
    say "export: $s already present"
    continue
  fi
  say "export: $s (pinned revision, --skip-audit)"
  python scripts/export_corpus.py --subsets "$s" --out-root "$CORPORA" --skip-audit \
    > "/workspace/prebuild_export_$s.log" 2>&1 &
  PIDS+=("$!")
done
EXPORT_RC=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || EXPORT_RC=1
done
for s in $SUBSETS; do
  case "$TIER1_SUBSETS" in *" $s "*) continue ;; esac
  case " $GENERATED " in *" $s "*) continue ;; esac
  exported "$s" || fail export "$s not exported (see /workspace/prebuild_export_$s.log)"
done
[ "$EXPORT_RC" = "0" ] || fail export "an export process exited non-zero"
say "exports done"

# --- 4. this pod's shard cells ------------------------------------------------
covers() {  # <manifest> <types_csv> <sevs_csv>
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
for item in $SHARD_PLAN; do
  s="${item%%=*}"
  spec="${item#*=}"
  types="${spec%%:*}"
  sevs="${spec#*:}"
  case "$TIER1_SUBSETS" in *" $s "*) continue ;; esac
  if [ -f "$SHARDS/$s/manifest.jsonl" ] && covers "$SHARDS/$s/manifest.jsonl" "$types" "$sevs"; then
    say "shards: $s already covers $spec"
    continue
  fi
  say "shards: building $s ($spec) with $WORKERS workers"
  bash scripts/pod_build_shards.sh "$s" "$WORKERS" "$types" "$sevs" \
    > "/workspace/prebuild_shards_$s.log" 2>&1 \
    || fail shards "$s build failed (see /workspace/prebuild_shards_$s.log)"
  say "shards: $s done ($(grep -c . "$SHARDS/$s/manifest.jsonl" 2>/dev/null || echo '?') cells)"
done

echo "done" > "$STATUS"
say "prebuild complete"
exit 0
