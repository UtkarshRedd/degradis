#!/usr/bin/env bash
# Pod-side loader-tier shard generation — runs INSIDE a RunPod pod under bash.
#
# WHY POD-SIDE (licensing + bandwidth rationale):
#   Loader-tier subsets (LICENSING.md tier "loader_only") ship as corruption
#   script + deterministic loader ONLY — their corrupted page images are NEVER
#   redistributed. The corrupted JPEGs exist purely as a transient working set
#   for the embedding matrix, so generating them pod-side onto the working
#   volume (a) avoids a ~96 GB home-uplink upload of artifacts that would never
#   be published anyway, and (b) stays license-clean: pages are downloaded from
#   the upstream HF repos at their PINNED revisions straight into the
#   datacenter, corrupted on the volume, embedded there, and die with the pod —
#   nothing derived from a loader-only page ever leaves RunPod.
#
# Usage (inside the pod, repo already shipped to /workspace/docrobust — e.g.
# by `python scripts/gate_pod.py --run`, or `git archive HEAD | ssh ... tar -x`):
#
#   bash scripts/pod_build_shards.sh <subset> [workers] [corruptions_csv] [severities_csv]
#
#   <subset>   registry subset key (HF-backed; e.g. docvqa, infovqa, arxivqa,
#              syntheticdocqa_energy, vidore_v3_finance_en, ...). Eval-only keys
#              are rejected.
#   [workers]  build_shards.py --max-workers (default 8)
#   [corruptions_csv] [severities_csv]
#              build only this corruption x severity product (v1.1 campaign
#              cell blocks: a pod corrupts only the cells it owns). Default:
#              the full core 12 x 4. Seeds are per (subset, image, type,
#              severity), so a partial build's pixels equal the full build's.
#
# The corpus export is skipped when the subset is already exported
# (corpus_manifest.csv + queries.json(l), the same sentinel matrix_pod.sh
# uses); v1.1 exports run with --skip-audit (no page/query/qrel change).
#
# Steps: pinned corruption-stack install (idempotent: marker file on the
# volume + import probe, so a re-created container reinstalls even though the
# marker survived on /workspace) -> scripts/export_corpus.py at the pinned
# upstream revision (HF download at datacenter speed) -> scripts/build_shards.py
# (JPEG q85, policy band 85-90) -> scripts/verify.py --sample 20 (deterministic
# regeneration check) -> SHARDS_DONE sentinel with counts.
#
# NOTE: build_shard aborts below 40 GB free on the target volume
# (BuildConfig.min_free_gb) — size /workspace for the subset before running.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 4 ]; then
  echo "usage: bash scripts/pod_build_shards.sh <subset> [workers] [corruptions_csv] [severities_csv]" >&2
  exit 2
fi
SUBSET="$1"
WORKERS="${2:-8}"
CORRUPTIONS_CSV="${3:-}"
SEVERITIES_CSV="${4:-}"
case "$WORKERS" in
  '' | *[!0-9]* | 0) echo "[shards] workers must be a positive integer, got: ${WORKERS}" >&2; exit 2 ;;
esac
case "$CORRUPTIONS_CSV" in
  *[!a-z0-9_,]*) echo "[shards] corruptions must be a comma list of type names, got: ${CORRUPTIONS_CSV}" >&2; exit 2 ;;
esac
case "$SEVERITIES_CSV" in
  *[!1-4,]*) echo "[shards] severities must be a comma list of 1..4, got: ${SEVERITIES_CSV}" >&2; exit 2 ;;
esac
SELECT_ARGS=()
if [ -n "$CORRUPTIONS_CSV" ]; then
  # shellcheck disable=SC2206
  SELECT_ARGS+=(--corruptions ${CORRUPTIONS_CSV//,/ })
fi
if [ -n "$SEVERITIES_CSV" ]; then
  # shellcheck disable=SC2206
  SELECT_ARGS+=(--severities ${SEVERITIES_CSV//,/ })
fi

REPO=/workspace/docrobust
CORPORA=/workspace/corpora
SHARDS=/workspace/shards
MARKER=/workspace/.docrobust_shard_stack_v1.installed
PAGES_DIR="$CORPORA/$SUBSET"
SHARD_DIR="$SHARDS/$SUBSET"
MANIFEST="$SHARD_DIR/manifest.jsonl"

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/workspace/hf   # HF cache on the volume, survives a stop

echo "[shards] host: $(hostname)  subset: $SUBSET  workers: $WORKERS"
echo "[shards] python: $(python -V 2>&1)"
[ -d "$REPO" ] || { echo "[shards] FATAL: $REPO missing - ship the repo first (see header)" >&2; exit 3; }

stack_ok() {
  # Marker alone is not enough: it lives on the persistent volume while pip
  # packages live on the container disk, so probe the imports too.
  [ -f "$MARKER" ] && python - <<'PY' >/dev/null 2>&1
import augraphy, cv2, datasets, numpy, skimage  # noqa: F401
import docrobust.corruptions  # noqa: F401
PY
}

if stack_ok; then
  echo "[shards] pinned stack present (marker + import probe) - skipping install"
else
  echo "[shards] installing pinned corruption stack ..."
  # Pins mirror scripts/gate_benchmark.sh (which mirrors pyproject) with the
  # same two documented py3.11-image deviations: opencv-python-headless
  # replaces opencv-python (augraphy goes --no-deps so pip cannot pull full
  # opencv back in), and scipy 1.17.0 on py<3.12 (1.18.0 is py>=3.12-only).
  SCIPY_PIN=$(python -c "import sys; print('1.18.0' if sys.version_info >= (3, 12) else '1.17.0')")
  python -m pip install -q --no-cache-dir \
    numpy==2.4.6 opencv-python-headless==4.13.0.92 scikit-image==0.26.0 \
    pillow==12.3.0 numba==0.65.1 "scipy==${SCIPY_PIN}" pyyaml jiwer \
    pytrec_eval-terrier==0.5.10 datasets==5.0.0 \
    matplotlib==3.11.0 scikit-learn==1.9.0 requests==2.34.2
  python -m pip install -q --no-cache-dir --no-deps augraphy==8.2.6
  # pyproject declares requires-python >=3.12; source is verified py3.11-clean.
  python -m pip install -q --no-cache-dir --no-deps --ignore-requires-python -e "$REPO"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$MARKER"
  echo "[shards] stack installed; marker written -> $MARKER"
fi

# Fail fast on typo'd or eval-only subset keys, and log the pinned revision.
python - "$SUBSET" <<'PY'
import sys

from docrobust.data.registry import get_subset

spec = get_subset(sys.argv[1])
if not spec.has_corpus:
    raise SystemExit(f"[shards] FATAL: subset {spec.key!r} is eval-only (no hf_repo, not generated); nothing to build")
if spec.generated is not None:
    print(f"[shards] subset {spec.key}: tier={spec.tier} GENERATED {spec.generated.revision} "
          f"pages~{spec.approx_corpus_pages} (corpus comes from scripts/generated_corpus.py fetch)")
else:
    print(
        f"[shards] subset {spec.key}: tier={spec.tier} repo={spec.hf_repo} "
        f"rev={spec.hf_revision[:12]} pages~{spec.approx_corpus_pages}"
    )
PY

cd "$REPO"

if [ -f "$PAGES_DIR/corpus_manifest.csv" ] && { [ -f "$PAGES_DIR/queries.jsonl" ] || [ -f "$PAGES_DIR/queries.json" ]; }; then
  echo "[shards] corpus for $SUBSET already exported (corpus_manifest.csv + queries) - skipping the export"
elif [ -f "$PAGES_DIR/.generated_verified.json" ] || python -c "import sys; from docrobust.data.registry import get_subset; sys.exit(0 if get_subset(sys.argv[1]).generated is not None else 1)" "$SUBSET"; then
  # A generated subset (template collapse) is never exported: its pin-verified
  # corpus must already be here (scripts/generated_corpus.py fetch).
  echo "[shards] FATAL: generated subset $SUBSET has no verified corpus at $PAGES_DIR - run scripts/generated_corpus.py fetch first" >&2
  exit 4
else
  echo "[shards] exporting corpus for $SUBSET at its pinned revision -> $PAGES_DIR"
  python scripts/export_corpus.py --subsets "$SUBSET" --out-root "$CORPORA" --skip-audit
fi

echo "[shards] building corrupted shard -> $SHARD_DIR (JPEG q85, $WORKERS workers${CORRUPTIONS_CSV:+, types $CORRUPTIONS_CSV}${SEVERITIES_CSV:+, severities $SEVERITIES_CSV})"
python scripts/build_shards.py \
  --pages-dir "$PAGES_DIR" --subset "$SUBSET" --out-dir "$SHARDS" \
  --jpeg-quality 85 --max-workers "$WORKERS" "${SELECT_ARGS[@]}"

echo "[shards] verifying 20-row deterministic-regeneration sample ..."
python scripts/verify.py --manifest "$MANIFEST" --images-dir "$PAGES_DIR" --sample 20

N_PAGES=$(find "$PAGES_DIR" -maxdepth 1 -type f -name '*.png' | wc -l | tr -d '[:space:]')
N_ROWS=$(wc -l < "$MANIFEST" | tr -d '[:space:]')
N_JPGS=$(find "$SHARD_DIR" -type f -name '*.jpg' | wc -l | tr -d '[:space:]')
SIZE=$(du -sh "$SHARD_DIR" | cut -f1)
echo "SHARDS_DONE subset=$SUBSET pages=$N_PAGES manifest_rows=$N_ROWS jpegs=$N_JPGS size=$SIZE out=$SHARD_DIR"
