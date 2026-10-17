#!/usr/bin/env bash
# W5 throughput-gate benchmark — runs INSIDE a RunPod pod.
#
# Invoked by `python scripts/gate_pod.py --run`, which (1) ships the repo to
# /workspace/docrobust (git archive HEAD | tar -x over proxied SSH) and then
# (2) streams THIS script over ssh stdin:
#     bash -s -- [--self-stop] [--pod-id <id>]
#
# Pod id resolution (self-stop + results stamping): SSH sessions do NOT
# inherit the RunPod-injected environment (verified live 2026-07-02:
# "RUNPOD_POD_ID: unbound variable" over ssh), so the id comes from, in order:
#   1. --pod-id <id>   passed by gate_pod.py --run from its saved state (PRIMARY)
#   2. $RUNPOD_POD_ID  when the session somehow has it
#   3. /etc/rp_environment — RunPod's documented env file for SSH sessions
# Whatever wins is re-exported as RUNPOD_POD_ID so gate_measure.py stamps it
# into gate_results.json (previously null on SSH-driven runs).
#
# Image contract (docs/RUNPOD_SETUP.md): runpod/pytorch:2.8.0-py3.11-cuda12.8.1-
# cudnn-devel-ubuntu22.04 — torch is PREINSTALLED; we ACCEPT the image's torch
# and RECORD its version instead of installing the project's pinned build
# (colpali-engine is installed --no-deps so pip can never replace torch).
#
# Env overrides (all optional):
#   GATE_N_PAGES   pages to benchmark          (default 60)
#   GATE_MODELS    space-separated model ids   (default: the 3 gate models)
#   GATE_BATCHES   space-separated batch sizes (default: 4 8 16)
#   GATE_EXTRA_PIP extra pip specs installed after the pinned stack
#   HF_TOKEN       forwarded automatically by gate_pod.py --deploy when found
#                  (needed only for gated checkpoints, e.g. Qwen-licensed)
#
# Output: /workspace/gate_results.json, also echoed between
# ===GATE_RESULTS_BEGIN=== / ===GATE_RESULTS_END=== sentinels so the caller
# captures results even when --self-stop kills the pod right afterwards.
set -euo pipefail

SELF_STOP=0
POD_ID_ARG=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --self-stop) SELF_STOP=1 ;;
    --pod-id)
      [ "$#" -ge 2 ] || { echo "[gate] --pod-id requires a value" >&2; exit 2; }
      POD_ID_ARG="$2"; shift ;;
    --pod-id=*) POD_ID_ARG="${1#--pod-id=}" ;;
    *) echo "[gate] unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

# Fallback for the pod id (and any other RUNPOD_* vars): RunPod's documented
# env file for SSH sessions. set -u is suspended around the source so a sloppy
# env file can never crash the run; `|| true` keeps set -e out of it too.
if [ -z "${RUNPOD_POD_ID:-}" ] && [ -f /etc/rp_environment ]; then
  set +u
  # shellcheck disable=SC1091
  . /etc/rp_environment || true
  set -u
fi

# Precedence: explicit --pod-id (gate_pod.py --run knows it from state) wins.
POD_ID="${POD_ID_ARG:-${RUNPOD_POD_ID:-}}"
if [ -n "$POD_ID" ]; then
  # Re-export so gate_measure.py stamps pod_id into gate_results.json even
  # though the SSH session never inherited it.
  export RUNPOD_POD_ID="$POD_ID"
fi

self_stop_pod() {
  # EXIT-trap body: must never crash, even under set -eu with no pod id.
  if [ -z "${POD_ID:-}" ]; then
    echo "[gate] WARNING: self-stop requested but no pod id available (pass --pod-id, or ensure /etc/rp_environment exists) - stop the pod manually" >&2
    return 0
  fi
  echo "[gate] self-stop: stopping pod $POD_ID"
  # runpodctl is preinstalled in RunPod pods; current CLI is noun-verb
  # (`runpodctl pod stop`, verified docs 2026-07-02), older is verb-noun.
  runpodctl pod stop "$POD_ID" || runpodctl stop pod "$POD_ID" \
    || echo "[gate] WARNING: self-stop failed - stop the pod manually" >&2
}
if [ "$SELF_STOP" = "1" ]; then
  # Trap EXIT so the pod stops (and stops billing) even if the benchmark fails.
  trap self_stop_pod EXIT
fi

REPO=/workspace/docrobust
PAGES_DIR=/workspace/gate_pages
RESULTS=/workspace/gate_results.json
N_PAGES="${GATE_N_PAGES:-60}"
# shellcheck disable=SC2206  # word-splitting intended; ids/batches have no spaces
MODELS=(${GATE_MODELS:-vidore/colSmol-256M vidore/colqwen2-v1.0 vidore/colqwen2.5-v0.2})
# shellcheck disable=SC2206
BATCHES=(${GATE_BATCHES:-4 8 16})

export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME=/workspace/hf   # model/dataset cache on the volume, survives a stop

echo "[gate] host: $(hostname)  pod: ${RUNPOD_POD_ID:-<unset>}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "[gate] python: $(python -V 2>&1)"
[ -d "$REPO" ] || { echo "[gate] FATAL: $REPO missing - gate_pod.py --run ships it first" >&2; exit 3; }

TORCH_BEFORE=$(python - <<'PY'
import torch
print(torch.__version__)
PY
)
echo "[gate] image torch: $TORCH_BEFORE (accepted + recorded; never reinstalled)"

echo "[gate] installing pinned corruption stack ..."
# Pins mirror pyproject dependencies with two DOCUMENTED deviations for the
# py3.11 pod image (project env is py3.12):
#   * opencv-python-headless replaces opencv-python (same 4.13.0.92 build;
#     no GUI libs in the container), so augraphy goes in --no-deps below to
#     stop pip from pulling full opencv-python back in;
#   * scipy: the project pin 1.18.0 is py>=3.12-only (verified on PyPI
#     2026-07-02); on py3.11 we pin 1.17.0 (newest cp311 line). Recorded in
#     the results JSON.
SCIPY_PIN=$(python -c "import sys; print('1.18.0' if sys.version_info >= (3, 12) else '1.17.0')")
python -m pip install -q --no-cache-dir \
  numpy==2.4.6 opencv-python-headless==4.13.0.92 scikit-image==0.26.0 \
  pillow==12.3.0 numba==0.65.1 "scipy==${SCIPY_PIN}" pyyaml jiwer \
  pytrec_eval-terrier==0.5.10 datasets==5.0.0 \
  matplotlib==3.11.0 scikit-learn==1.9.0 requests==2.34.2
python -m pip install -q --no-cache-dir --no-deps augraphy==8.2.6

echo "[gate] installing docrobust (editable, --no-deps) ..."
# pyproject declares requires-python >=3.12; source verified py3.11-clean
# (no 3.12-only syntax), hence --ignore-requires-python on this image.
python -m pip install -q --no-cache-dir --no-deps --ignore-requires-python -e "$REPO"

echo "[gate] installing retrieval stack (colpali-engine --no-deps + manual deps) ..."
# Mirrors pyproject [retrieval]: colpali-engine 0.3.17 declares torch<2.12.0;
# --no-deps guarantees pip cannot touch the image's torch/torchvision.
python -m pip install -q --no-cache-dir --no-deps colpali-engine==0.3.17
python -m pip install -q --no-cache-dir \
  transformers==5.12.1 peft==0.19.1 accelerate==1.14.0 tokenizers==0.22.2 safetensors==0.8.0

if [ -n "${GATE_EXTRA_PIP:-}" ]; then
  echo "[gate] installing extras: $GATE_EXTRA_PIP"
  # shellcheck disable=SC2086
  python -m pip install -q --no-cache-dir $GATE_EXTRA_PIP
fi

TORCH_AFTER=$(python - <<'PY'
import torch
print(torch.__version__)
PY
)
if [ "$TORCH_BEFORE" != "$TORCH_AFTER" ]; then
  echo "[gate] FATAL: pip replaced torch ($TORCH_BEFORE -> $TORCH_AFTER); aborting" >&2
  exit 4
fi

echo "[gate] writing benchmark driver ..."
cat > /workspace/gate_measure.py <<'PY'
"""W5 throughput-gate measurement (runs in the pod; py3.11-safe).

Downloads ~N shiftproject pages at the registry-pinned revision (public repo,
no token needed), then for each model measures embed pages/s + peak VRAM at
each batch size on clean pages, plus ONE corrupted condition generated on the
fly (CPU) for the corruption-overhead delta. One gated/failed model never
kills the gate: its entry records status gated|failed and the loop continues.

Numbers feed METHODS section 4.3: matrix_hours = 490_000 pages / (pages_per_s
* 3600) per model; the re-derived total authorizes (or gates) the W6-8 spend.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

SHIFT_REPO = "vidore/shiftproject_test"
# Registry pin (data/registry.py _PINNED_REVISIONS, W4 audit 2026-07-01).
SHIFT_REVISION = "6e6223b3839a3f4e62d676e70a1b715ee520cc66"
MATRIX_PAGES_PER_MODEL = 490_000  # METHODS 4.3 grid arithmetic


def log(msg):
    print("[gate] %s" % msg, flush=True)


def download_pages(pages_dir, n):
    """Stream the first n unique pages at the pinned revision; idempotent."""
    pages_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(pages_dir.glob("*.png"))
    if len(existing) >= n:
        log("pages already cached: %d" % len(existing))
        return existing[:n]
    from datasets import load_dataset

    log("streaming %d pages from %s @ %s" % (n, SHIFT_REPO, SHIFT_REVISION[:12]))
    ds = load_dataset(SHIFT_REPO, split="test", revision=SHIFT_REVISION, streaming=True)
    seen = set()
    for row in ds:
        stem = Path(row["image_filename"]).stem
        if stem in seen:
            continue
        seen.add(stem)
        row["image"].convert("RGB").save(pages_dir / (stem + ".png"), format="PNG")
        if len(seen) >= n:
            break
    return sorted(pages_dir.glob("*.png"))[:n]


def load_arrays(paths):
    import numpy as np
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return out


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


def vram_peaks():
    import torch

    if not torch.cuda.is_available():
        return None, None
    return (
        round(torch.cuda.max_memory_allocated() / 2**30, 3),
        round(torch.cuda.max_memory_reserved() / 2**30, 3),
    )


def classify_error(exc):
    text = "%s: %s" % (type(exc).__name__, exc)
    low = text.lower()
    gated_markers = ("gated", "403", "401", "authorized", "access to model", "accept the conditions", "restricted")
    if any(m in low for m in gated_markers):
        return "gated", text
    return "failed", text


def bench_model(model_id, arrays, image_ids, batches, corrupt_name, corrupt_sev):
    import torch
    from docrobust.data.loader import corrupt_page
    from docrobust.retrieval.colpali_family import ColPaliFamilyRetriever

    n = len(arrays)
    entry = {"model": model_id, "status": "ok", "clean": [], "corrupted": None}
    retriever = ColPaliFamilyRetriever(model_id, device="cuda" if torch.cuda.is_available() else "cpu")
    log("%s: loading + warmup (2 pages)" % model_id)
    retriever.embed_pages(arrays[:2], batch_size=2)  # download + kernel warmup
    entry["revision"] = retriever.loaded_revision
    entry["dtype"] = str(retriever.dtype)

    best_ps = None
    for b in batches:
        cuda_reset()
        try:
            cuda_sync()
            t0 = time.perf_counter()
            embs = retriever.embed_pages(arrays, batch_size=b)
            cuda_sync()
            dt = time.perf_counter() - t0
        except torch.cuda.OutOfMemoryError as exc:
            log("%s: batch=%d OOM (%s)" % (model_id, b, exc))
            entry["clean"].append({"batch": b, "status": "oom"})
            cuda_reset()
            continue
        alloc, reserved = vram_peaks()
        mean_tokens = round(sum(int(e.shape[0]) for e in embs) / n, 1)
        del embs
        ps = round(n / dt, 3)
        best_ps = ps if best_ps is None else max(best_ps, ps)
        entry["clean"].append(
            {
                "batch": b,
                "status": "ok",
                "pages_per_s": ps,
                "embed_seconds": round(dt, 2),
                "vram_alloc_gb": alloc,
                "vram_reserved_gb": reserved,
                "mean_tokens_per_page": mean_tokens,
            }
        )
        log("%s: clean batch=%d -> %.3f pages/s, %.2f GB alloc" % (model_id, b, ps, alloc or -1))

    # One corrupted condition, generated on the fly (CPU) at the middle batch:
    # the delta vs clean at the same batch is the CPU-corruption overhead.
    b = batches[len(batches) // 2]
    t0 = time.perf_counter()
    corrupted = [
        corrupt_page("shiftproject", image_id, arr, corrupt_name, corrupt_sev)[0]
        for image_id, arr in zip(image_ids, arrays)
    ]
    cpu_dt = time.perf_counter() - t0
    cuda_reset()
    try:
        cuda_sync()
        t0 = time.perf_counter()
        embs = retriever.embed_pages(corrupted, batch_size=b)
        cuda_sync()
        embed_dt = time.perf_counter() - t0
        alloc, reserved = vram_peaks()
        del embs
    except torch.cuda.OutOfMemoryError:
        entry["corrupted"] = {"condition": "%s:%d" % (corrupt_name, corrupt_sev), "batch": b, "status": "oom"}
        cuda_reset()
        embed_dt = None
    del corrupted
    if embed_dt is not None:
        clean_same = next(
            (r for r in entry["clean"] if r["batch"] == b and r.get("status") == "ok"), None
        )
        end_to_end = round(n / (cpu_dt + embed_dt), 3)
        entry["corrupted"] = {
            "condition": "%s:%d" % (corrupt_name, corrupt_sev),
            "batch": b,
            "status": "ok",
            "corruption_cpu_seconds": round(cpu_dt, 2),
            "corruption_cpu_s_per_page": round(cpu_dt / n, 4),
            "embed_seconds": round(embed_dt, 2),
            "embed_pages_per_s": round(n / embed_dt, 3),
            "end_to_end_pages_per_s": end_to_end,
            "vram_alloc_gb": alloc,
            "vram_reserved_gb": reserved,
            "throughput_cost_vs_clean_pct": (
                None
                if clean_same is None
                else round(100.0 * (clean_same["pages_per_s"] / end_to_end - 1.0), 1)
            ),
        }
    if best_ps:
        entry["matrix_hours_at_best_batch"] = round(MATRIX_PAGES_PER_MODEL / (best_ps * 3600.0), 1)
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
        info["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            info["gpu_count"] = torch.cuda.device_count()
    except Exception as exc:  # noqa: BLE001 - report, never crash the gate here
        info["torch_probe_error"] = str(exc)
    for pkg in (
        "torchvision", "transformers", "colpali-engine", "peft", "accelerate",
        "tokenizers", "safetensors", "numpy", "scipy", "scikit-image",
        "opencv-python-headless", "augraphy", "numba", "datasets", "pillow",
    ):
        info[pkg] = v(pkg)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description="W5 throughput gate (in-pod)")
    parser.add_argument("--pages-dir", type=Path, default=Path("/workspace/gate_pages"))
    parser.add_argument("--out", type=Path, default=Path("/workspace/gate_results.json"))
    parser.add_argument("--n-pages", type=int, default=60)
    parser.add_argument("--batches", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--corrupt", default="defocus_blur:2")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vidore/colSmol-256M", "vidore/colqwen2-v1.0", "vidore/colqwen2.5-v0.2"],
    )
    args = parser.parse_args(argv)

    import docrobust.corruptions  # noqa: F401 - registers the taxonomy
    from docrobust.corruptions import base as corr_base

    corrupt_name, _, sev_text = args.corrupt.partition(":")
    corrupt_sev = int(sev_text or "2")
    corr_base.get(corrupt_name)  # fail fast on typos, with the known-names list

    paths = download_pages(args.pages_dir, args.n_pages)
    image_ids = [p.stem for p in paths]
    arrays = load_arrays(paths)
    log("benchmark corpus: %d pages (decode excluded from timings)" % len(arrays))

    entries = []
    for model_id in args.models:
        try:
            entries.append(
                bench_model(model_id, arrays, image_ids, list(args.batches), corrupt_name, corrupt_sev)
            )
        except Exception as exc:  # noqa: BLE001 - one model never kills the gate
            status, text = classify_error(exc)
            log("%s: %s -> %s" % (model_id, status.upper(), text))
            traceback.print_exc()
            entries.append({"model": model_id, "status": status, "error": text[:800]})
        cuda_reset()

    result = {
        "schema": "docrobust.gate_results.v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "pod_id": os.environ.get("RUNPOD_POD_ID"),
        "subset": "shiftproject",
        "hf_repo": SHIFT_REPO,
        "upstream_revision": SHIFT_REVISION,
        "n_pages": len(arrays),
        "batches": list(args.batches),
        "corrupt_condition": args.corrupt,
        "timing_excludes_page_decode": True,
        "matrix_pages_per_model": MATRIX_PAGES_PER_MODEL,
        "env": env_versions(),
        "models": entries,
    }
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    log("wrote %s" % args.out)
    ok = sum(1 for e in entries if e.get("status") == "ok")
    log("models ok: %d/%d" % (ok, len(entries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY

echo "[gate] running benchmark: ${MODELS[*]} @ batches ${BATCHES[*]} on $N_PAGES pages"
python /workspace/gate_measure.py \
  --pages-dir "$PAGES_DIR" --out "$RESULTS" --n-pages "$N_PAGES" \
  --batches "${BATCHES[@]}" --models "${MODELS[@]}"

echo "===GATE_RESULTS_BEGIN==="
cat "$RESULTS"
echo
echo "===GATE_RESULTS_END==="
echo "[gate] done"
