"""Segmented matrix driver: (model row x subset x condition) over matrix v2.

Drives docrobust.retrieval.runner.evaluate across the 13-result-row system
matrix (METHODS section 4.2) and the 10 HF-backed subsets, conditions =
clean + 12 core corruptions x 4 severities = 49 (+ dim_scan x 4 behind
--dim-scan; reported separately per METHODS section 4.3). Grids are PER ROW:
specs carrying grid="reduced" (the two Surya OCR rows) run clean + 12 x
severities {2,4} = 25 conditions; ocr_bm25_tesseract stays on the full grid
because it is the retr-mCE denominator b needed for every cell (METHODS
section 2.2). An explicit --conditions list overrides every row's grid.

ENCODE GROUPS (dual-write): rows sharing a spec "encode_group" tag (the two
jina-v4 readouts) can run through runner.evaluate_group with --encode-groups:
one shared encode pass per condition writes EVERY grouped row's matrix +
results row (runner docstring, GROUPED DUAL-WRITE). The shared views are
built by the spec's "group_loader" (or the module's load_<group>_dual naming
convention, e.g. multi_vector_v2.load_jina_v4_dual). The segment budget
counts shared passes, not matrices. Without the flag grouped rows run
standalone passes (correct, just without the ~17-31 GPU-h jina saving).

Examples:
  # Print the full launch plan (rows, registry-derived embedding counts, ETA
  # from W5 gate rates) without loading a single model:
  python scripts/run_matrix.py --plan

  # Benchmark-canonical segment on the pod (shards mandatory, 24-condition
  # leak budget):
  python scripts/run_matrix.py --shards-dir /workspace/shards --max-conditions 24

  # Local smoke: one cheap row, one subset, 30 pages, on-the-fly corruption:
  python scripts/run_matrix.py --models colmodernvbert --subsets shiftproject \
      --conditions clean jpeg_compression:2 --max-pages 30

  # Fleet-pod segment (scripts/fleet.py wrote the pod's assignment.json:
  # phase 1 = smoke slice, phase 2 = the pod's full partition):
  python scripts/run_matrix.py --assignment-file /workspace/assignment.json \
      --phase 2 --shards-dir /workspace/shards --max-conditions 24

ASSIGNMENT MODE (fleet partitioning, scripts/fleet.py): --assignment-file
points at a ``docrobust.fleet_assignment.v1`` JSON; --phase selects the
phase1 (smoke slice) or phase2 (full partition) unit list. Each unit carries
its OWN rows / subsets / EXPLICIT condition labels (fleet.py materializes
grids — including the approved nemotron reduced-grid trim — so this driver
never re-derives them), an optional encode_groups flag (the jina dual-write
pair), and per-row batch overrides come from the assignment's top-level
``batch_overrides`` map (an explicit --batch-size still wins). The
--max-conditions segment budget is SHARED across the units of one process,
so the docTR-leak restart contract is unchanged.

SEGMENT SAFETY (docTR-leak pattern, runner docstring): embedding models may
leak native memory per call, so --max-conditions bounds how many conditions
are EMBEDDED in one process; persisted matrices are checkpoints, so a restart
loop (scripts/matrix_pod.sh) resumes exactly where the budget ran out.
(The --python-override / --no-reexec child-process routing for non-default
"env" rows was DELETED 2026-07-08 with the nemo-legacy env retirement:
models.py now validates every spec against ENVS = ("default",), so the
routing could never fire again. Git history preserves it should an isolated
env ever return.)

Between model rows the retriever is dropped and the CUDA cache cleared, so a
segment that spans rows never stacks two checkpoints in VRAM.

Exit codes: 0 = everything requested is persisted; 3 = --max-conditions
budget exhausted with conditions remaining (drive the restart loop off this);
2 = usage/configuration error.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from docrobust.data.registry import SUBSETS, get_subset  # noqa: E402
from docrobust.retrieval import matrices as mat  # noqa: E402
from docrobust.retrieval import models as model_registry  # noqa: E402
from docrobust.retrieval.matrices import CLEAN, Condition  # noqa: E402

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_BUDGET = 3
#: One or more units crashed but the rest COMPLETED (per-unit containment,
#: matrix-w8 incident 2026-07-09: a single row whose remote code cannot even
#: import must not cost the pod its whole partition). Healthy units' matrices
#: and rows are already persisted/pushed when this returns; the failed unit
#: labels are also written to results/failed_units.json for the ops channel.
EXIT_UNIT_FAILED = 6


def _is_cuda_oom(exc: BaseException) -> bool:
    """True for torch.cuda.OutOfMemoryError without requiring torch upfront."""
    try:
        import torch  # noqa: PLC0415 - lazy, mirrors the driver convention

        return isinstance(exc, torch.cuda.OutOfMemoryError)
    except Exception:  # noqa: BLE001 - no torch = no CUDA OOM
        return False

#: Fleet assignment contract shared with scripts/fleet.py (writer) and
#: scripts/matrix_pod.sh / pod_bootstrap.sh (transport + phase selection).
ASSIGNMENT_SCHEMA = "docrobust.fleet_assignment.v1"

# Registry order (Tier-1 redistributable first == released-shard subsets).
# v1.0 grid only: the v1.1 hard-split subsets (registry ``grid="v1.1"``, PS-D)
# are never run or pooled by default — select them with --grid v1.1 / all or an
# explicit --subsets list.
DEFAULT_SUBSETS = [
    key for key, spec in SUBSETS.items() if spec.hf_repo is not None and spec.grid == "v1.0"
]
GRID_CHOICES = ("v1.0", "v1.1", "all")


def subsets_for_grid(grid: str) -> list[str]:
    """Subset keys with a corpus (HF-backed or generated) of one registry grid ("all" = every grid), registry order."""
    if grid not in GRID_CHOICES:
        raise ValueError(f"unknown grid {grid!r}; expected one of {GRID_CHOICES}")
    return [
        key
        for key, spec in SUBSETS.items()
        if spec.has_corpus and (grid == "all" or spec.grid == grid)
    ]

REDUCED_SEVERITIES = (2, 4)  # OCR reduced grid: clean + 12 x {2,4} (METHODS 4.3)

# Dual-write encode-group contract (coordinated with the runner build): rows
# sharing an "encode_group" spec tag (jina-v4 multi+single) are embedded in
# ONE shared encode pass per condition, with the runner writing every grouped
# row's score matrix (runner docstring, GROUPED DUAL-WRITE). The driver PROBES
# for the API instead of assuming it (the runner is built concurrently).
GROUP_EVALUATE_API = "evaluate_group"


def group_api_landed() -> bool:
    """True when the runner's dual-write group API is importable.

    Lazy import: runner pulls the corruptions stack then torch (repo
    import-order guard), so this is only called when encode_group rows are
    actually in play (--plan note / --encode-groups run mode).
    """
    try:
        runner_mod = importlib.import_module("docrobust.retrieval.runner")
    except Exception:  # noqa: BLE001 — a broken runner just means "not usable"
        return False
    return callable(getattr(runner_mod, GROUP_EVALUATE_API, None))


def _resolve_group_loader(group: str, members: list[tuple[str, dict[str, Any], str | None]]):
    """Shared-views loader for one encode group (runner docstring contract).

    Resolution order: an explicit spec ``group_loader`` (a callable, or the
    name of an attribute on that spec's wrapper module), else the module
    naming convention ``load_<group_slug>_dual`` — which resolves
    encode_group 'jina-v4' to ``multi_vector_v2.load_jina_v4_dual``. The
    loader must return ``{row_key: retriever}`` covering every member row.
    """
    for _, spec, _ in members:
        loader = spec.get("group_loader")
        if loader is None:
            continue
        if callable(loader):
            return loader
        resolved = getattr(importlib.import_module(spec["module"]), str(loader), None)
        if not callable(resolved):
            raise _die(
                f"encode group {group!r}: spec group_loader {loader!r} is not a "
                f"callable attribute of {spec['module']}"
            )
        return resolved
    modules = list(dict.fromkeys(s["module"] for _, s, _ in members))
    convention = "load_" + re.sub(r"[^0-9a-zA-Z]+", "_", group).strip("_") + "_dual"
    for module_name in modules:
        resolved = getattr(importlib.import_module(module_name), convention, None)
        if callable(resolved):
            return resolved
    raise _die(
        f"encode group {group!r}: no member spec carries 'group_loader' and none of "
        f"{modules} exports the conventional loader {convention!r} — cannot build the "
        "shared encode pass; run without --encode-groups"
    )


def _build_group_views(
    group: str,
    members: list[tuple[str, dict[str, Any], str | None]],
    args: argparse.Namespace,
    dtype: Any,
) -> dict[str, Any]:
    """{row_key: retriever} over ONE shared encoder (cheap: checkpoints lazy-load)."""
    loader = _resolve_group_loader(group, members)
    kwargs: dict[str, Any] = {}
    if args.device is not None:
        kwargs["device"] = args.device
    if dtype is not None:
        kwargs["dtype"] = dtype
    try:
        sig = inspect.signature(loader)
    except (TypeError, ValueError):
        sig = None
    if sig is not None and not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    views = loader(**kwargs)
    missing = [key for key, _, _ in members if key not in views]
    if missing:
        raise _die(
            f"encode group {group!r}: loader {getattr(loader, '__name__', loader)!r} "
            f"returned rows {sorted(views)} — selected member rows {missing} are absent"
        )
    return views

# ETA fallbacks: METHODS section 4.3 plausible bands (pages/s), keyed by
# model_id, used only when results/gate_results.json has no measurement for
# the row. The W5-prime remeasure replaces these before launch authority.
FALLBACK_BANDS: dict[str, tuple[float, float]] = {
    "vidore/colpali-v1.3": (4.0, 7.0),
    "vidore/colqwen2-v1.0": (6.0, 8.0),
    "vidore/colqwen2.5-v0.2": (5.0, 6.0),
    "ModernVBERT/colmodernvbert": (8.0, 15.0),
    "MrLight/dse-qwen2-2b-mrl-v1": (6.0, 10.0),
    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": (5.0, 9.0),
    "nvidia/llama-nemotron-colembed-vl-3b-v2": (3.5, 6.5),
    "TomoroAI/tomoro-colqwen3-embed-8b": (1.5, 3.0),
    "jinaai/jina-embeddings-v4": (3.0, 5.5),
    "OpenSearch-AI/Ops-Colqwen3-4B": (3.0, 5.0),
    "Qwen/Qwen3-VL-Embedding-2B": (5.0, 8.0),
}
DEFAULT_BAND = (3.0, 8.0)  # unknown rows (e.g. OCR pipelines): wide, flagged


def _die(message: str) -> SystemExit:
    """Usage/configuration error: message on stderr, exit code 2."""
    print(f"error: {message}", file=sys.stderr)
    return SystemExit(EXIT_USAGE)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="result-row keys (or model ids) to run; default: all registry rows",
    )
    parser.add_argument(
        "--subsets", nargs="+", default=None,
        help="registry subset keys; default: the HF-backed subsets of --grid",
    )
    parser.add_argument(
        "--grid", choices=GRID_CHOICES, default="v1.0",
        help="which registry grid --subsets defaults to: v1.0 (the frozen ten, default), "
        "v1.1 (the PS-D hard split) or all; ignored when --subsets is given",
    )
    parser.add_argument(
        "--conditions", nargs="+", default=None,
        help="explicit condition list ('clean' / '<corruption>:<severity>'); "
        "default: clean + the full 12x4 core grid (per-row reduced grid honored)",
    )
    parser.add_argument(
        "--dim-scan", action="store_true",
        help="append the compound dim_scan x 4 conditions (appendix arm)",
    )
    parser.add_argument(
        "--plan", action="store_true",
        help="print the work plan + registry-derived embedding counts + gate-rate "
        "ETA and exit without loading any model",
    )
    parser.add_argument(
        "--max-conditions", type=positive_int, default=None,
        help="segment budget: embed at most N conditions in THIS process "
        "(exit 3 when exhausted with work remaining)",
    )
    parser.add_argument(
        "--encode-groups", action="store_true",
        help="run rows sharing an encode_group tag (jina-v4 multi+single) through "
        f"runner.{GROUP_EVALUATE_API}: one shared encode pass per condition writes "
        "every grouped row's matrix + results row; the segment budget counts shared "
        "passes, not matrices. Fails loudly if the runner-side API is unavailable; "
        "without this flag grouped rows run standalone passes (correct, just slower)",
    )
    parser.add_argument(
        "--assignment-file", type=Path, default=None,
        help="fleet-pod assignment JSON (docrobust.fleet_assignment.v1, written by "
        "scripts/fleet.py); replaces --models/--subsets/--conditions with the "
        "selected phase's unit list (see ASSIGNMENT MODE in the module docstring)",
    )
    parser.add_argument(
        "--phase", type=int, choices=(1, 2), default=2,
        help="--assignment-file phase: 1 = smoke slice, 2 = full partition (default 2)",
    )
    parser.add_argument(
        "--env-filter", default=None,
        help="--assignment-file: run only units whose env matches (matrix_pod.sh "
        "invokes the driver once per venv: 'default' in the main venv, "
        "'legacy4x' in the isolated transformers-4.57.3 venv); units without "
        "an env field count as 'default'",
    )
    parser.add_argument(
        "--wrapper-modules", nargs="+", default=None,
        help="override the wrapper-module list (testing / partial-registry runs)",
    )
    parser.add_argument("--corpus-root", type=Path, default=REPO_ROOT / "data_cache" / "corpora")
    parser.add_argument(
        "--shards-dir", type=Path, default=None,
        help="pre-built corrupted-JPEG shard root; REQUIRED for benchmark-canonical "
        "rows (a missing subset manifest fails loudly, never silently falls back)",
    )
    parser.add_argument(
        "--shards-dir-compound", type=Path, default=None,
        help="SEPARATE shard tree for compound-family conditions (dim_scan): same "
        "build_shard layout, built pod-side (matrix_pod.sh) because the released "
        "core shards deliberately exclude the compound family. Requires "
        "--shards-dir. Conditions present in this tree's manifests resolve here; "
        "every core condition keeps resolving from --shards-dir unchanged "
        "(ShardSource compound extension; a condition in both trees fails loudly)",
    )
    parser.add_argument("--matrices-dir", type=Path, default=REPO_ROOT / "results" / "matrices")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "results.jsonl")
    parser.add_argument(
        "--gate-results", type=Path, default=REPO_ROOT / "results" / "gate_results.json",
        help="W5 gate measurements for the --plan ETA (bands used when absent)",
    )
    parser.add_argument("--batch-size", type=positive_int, default=None,
                        help="override every row's batch_default")
    parser.add_argument("--query-batch-size", type=positive_int, default=16)
    parser.add_argument("--max-pages", type=positive_int, default=None,
                        help="truncate each corpus (smoke runs only)")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument(
        "--dtype", default=None, choices=[None, "bfloat16", "float16", "float32"],
        help="model compute dtype (default: wrapper's choice)",
    )
    parser.add_argument("--export-if-missing", action="store_true",
                        help="export a subset corpus from HF (pinned revision) when absent")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing matrices")
    parser.add_argument(
        "--ocr-cache-root", type=Path, default=REPO_ROOT / "data_cache" / "ocr_text",
        help="TextExtractionCache root for the OCR pipeline rows (ocr_baselines)",
    )
    parser.add_argument(
        "--ocr-run-engines", nargs="*", default=["tesseract"],
        help="OCR engines run INLINE on cache misses (default: tesseract). Surya is "
        "cache-only by default: its extraction runs in the isolated pod venv that "
        "pre-populates the cache (ocr_baselines driver note 4); pass nothing to make "
        "every engine cache-only strict",
    )
    return parser


# ---------------------------------------------------------------------------
# Work-plan assembly
# ---------------------------------------------------------------------------
def full_grid(include_dim_scan: bool) -> list[Condition]:
    import docrobust.corruptions  # noqa: F401 — registers the taxonomy
    from docrobust.corruptions import base as corr_base

    conditions = [CLEAN]
    for name in corr_base.core_names():
        for severity in range(1, corr_base.N_SEVERITIES + 1):
            conditions.append(Condition(name, severity))
    if include_dim_scan:
        for severity in range(1, corr_base.N_SEVERITIES + 1):
            conditions.append(Condition("dim_scan", severity))
    return conditions


def reduced_grid(include_dim_scan: bool) -> list[Condition]:
    """OCR-row grid: clean + 12 core x severities {2,4} (METHODS section 4.3)."""
    return [
        c
        for c in full_grid(include_dim_scan)
        if c.is_clean or c.severity in REDUCED_SEVERITIES
    ]


def conditions_for(spec: dict[str, Any], args: argparse.Namespace) -> list[Condition]:
    if args.conditions is not None:
        return [Condition.parse(c) for c in args.conditions]
    if spec.get("grid") == "reduced":
        return reduced_grid(args.dim_scan)
    return full_grid(args.dim_scan)


def select_specs(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    specs = model_registry.load_specs(args.wrapper_modules)
    if args.models is None:
        return specs
    selected: dict[str, dict[str, Any]] = {}
    by_model_id = {s["model_id"]: k for k, s in specs.items()}
    for wanted in args.models:
        key = wanted if wanted in specs else by_model_id.get(wanted)
        if key is None:
            raise _die(f"unknown --models entry {wanted!r}; known row keys: {sorted(specs)}")
        selected[key] = specs[key]
    return selected


def unit_list(specs: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any], str | None]]:
    """(row_key, spec, mode) triples.

    Only embedding_type == "dual" specs expand to one unit per mode; the
    landed jina convention instead exports one ALREADY-mode-specific row key
    per readout (each carrying an informational "modes" list plus an
    "encode_group" tag), so those pass through as single units.
    """
    units = []
    for key, spec in specs.items():
        if spec["embedding_type"] == "dual" and spec.get("modes"):
            for mode in spec["modes"]:
                units.append((key, spec, mode))
        else:
            units.append((key, spec, spec.get("mode")))
    return units


def validate_subsets(subset_keys: list[str]) -> None:
    for key in subset_keys:
        spec = get_subset(key)  # raises on unknown keys
        if not spec.has_corpus:
            raise _die(
                f"subset {key!r} is eval-only (no HF repo or generated corpus); it cannot "
                "be part of the corruption matrix"
            )


# ---------------------------------------------------------------------------
# --plan mode
# ---------------------------------------------------------------------------
def load_gate_rates(path: Path) -> dict[str, float]:
    """model_id -> best measured clean pages/s from the W5 gate results."""
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    rates: dict[str, float] = {}
    for entry in payload.get("models", []):
        if entry.get("status") != "ok":
            continue
        best = max(
            (r["pages_per_s"] for r in entry.get("clean", []) if r.get("status") == "ok"),
            default=None,
        )
        if best:
            rates[entry["model"]] = float(best)
    return rates


def _rate_for(model_id: str, gate_rates: dict[str, float]) -> tuple[str, float, float]:
    """(source_label, low_rate, high_rate) for one row's ETA."""
    if model_id in gate_rates:
        rate = gate_rates[model_id]
        return "gate-measured", rate, rate
    low, high = FALLBACK_BANDS.get(model_id, DEFAULT_BAND)
    label = "band" if model_id in FALLBACK_BANDS else "band (assumed)"
    return label, low, high


def print_plan(args: argparse.Namespace) -> int:
    module_status = model_registry.probe_modules(args.wrapper_modules)
    specs = select_specs(args)  # raises with the aggregated-missing-modules error
    validate_subsets(args.subsets)
    units = unit_list(specs)
    gate_rates = load_gate_rates(args.gate_results)

    print(
        "=== DocRobust matrix launch plan (matrix v2: 12 systems / 13 result rows; "
        "+1 harness row: ocr_bm25_tesseract doubles as the retr-mCE baseline b) ==="
    )
    print("\nwrapper modules:")
    for name, status in module_status.items():
        print(f"  {name}: {status}")

    print(f"\nsubsets ({len(args.subsets)}):")
    total_pages = total_queries = 0
    for key in args.subsets:
        sub = get_subset(key)
        total_pages += sub.approx_corpus_pages
        total_queries += sub.approx_queries
        print(
            f"  {key:<42} tier={sub.tier:<15} pages={sub.approx_corpus_pages:>5,} "
            f"queries={sub.approx_queries:>5,}"
        )
    print(f"  {'TOTAL':<42} {'':<20} pages={total_pages:>5,} queries={total_queries:>5,}")

    n_full = len(full_grid(args.dim_scan))
    n_reduced = len(reduced_grid(args.dim_scan))
    if args.conditions is not None:
        explicit = [Condition.parse(c) for c in args.conditions]
        print(f"\nconditions (explicit): {len(explicit)} -> {[c.label for c in explicit]}")
    else:
        print(
            f"\nconditions: full grid = clean + 12 core x 4 severities = {n_full}"
            + (" (incl. dim_scan x 4)" if args.dim_scan else "")
            + f"; reduced grid (OCR rows) = clean + 12 x {list(REDUCED_SEVERITIES)} = {n_reduced}"
        )

    print(f"\nresult rows ({len(units)} evaluation units from {len(specs)} row keys):")
    header = (
        f"  {'row key':<24} {'model_id':<42} {'env':<12} {'type':<7} {'mode':<8} "
        f"{'grid':<8} {'conds':<6} {'batch':<6} {'revision':<12} {'rate p/s':<22} {'ETA h':<12}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    grand_embeddings = 0
    eta_low_total = eta_high_total = 0.0
    resume_lines: list[str] = []
    # encode_group -> per-unit (condition count, low rate, high rate)
    group_info: dict[str, list[tuple[int, float, float]]] = {}
    for key, spec, mode in units:
        conds = conditions_for(spec, args)
        n_conds = len(conds)
        embeddings = total_pages * n_conds
        grand_embeddings += embeddings
        source, low, high = _rate_for(spec["model_id"], gate_rates)
        if spec.get("encode_group"):
            group_info.setdefault(spec["encode_group"], []).append((n_conds, low, high))
        hours_high = embeddings / (low * 3600.0)
        hours_low = embeddings / (high * 3600.0)
        eta_low_total += hours_low
        eta_high_total += hours_high
        rate_text = f"{low:.2f} ({source})" if low == high else f"{low:.1f}-{high:.1f} ({source})"
        eta_text = f"{hours_low:.1f}" if low == high else f"{hours_low:.1f}-{hours_high:.1f}"
        revision = (spec.get("revision") or "UNPINNED")[:12]
        # batch_default None == "whole corpus in one call" (BM25-as-dot contract).
        batch = args.batch_size or spec.get("batch_default", 4) or "corpus"
        print(
            f"  {key:<24} {spec['model_id']:<42} {spec['env']:<12} "
            f"{spec['embedding_type']:<7} {str(mode or '-'):<8} {spec.get('grid', 'full'):<8} "
            f"{n_conds:<6} {str(batch):<6} {revision:<12} {rate_text:<22} {eta_text:<12}"
        )
        if args.matrices_dir.exists():
            done = sum(
                1
                for subset_key in args.subsets
                for c in conds
                if mat.matrix_exists(args.matrices_dir, spec["model_id"], subset_key, c)
            )
            if done:
                resume_lines.append(
                    f"  {key:<24} {done}/{n_conds * len(args.subsets)} matrices persisted"
                )

    print(
        f"\nembedding budget (registry-derived): {total_pages:,} unique pages x "
        f"{n_full} conditions = {total_pages * n_full:,} page-images per full-grid pass"
    )
    print(
        f"  total across {len(units)} evaluation units: {grand_embeddings:,} page-image "
        "embeddings (dual-mode rows counted per mode; a wrapper sharing one encode "
        "pass across modes halves its share)"
    )
    if group_info:
        # One shared pass per group covers the members' (identical, checked at
        # run time) grids, so the saving is sum(counts) - max(counts) per group.
        saved_emb = 0
        saved_h_low = saved_h_high = 0.0
        for rows_g in group_info.values():
            counts = [n for n, _, _ in rows_g]
            extra = total_pages * (sum(counts) - max(counts))
            saved_emb += extra
            low, high = rows_g[0][1], rows_g[0][2]  # members share one checkpoint/rate
            saved_h_low += extra / (high * 3600.0)
            saved_h_high += extra / (low * 3600.0)
        if group_api_landed():
            print(
                f"  encode groups {sorted(group_info)}: dual-write LANDED "
                f"(runner.{GROUP_EVALUATE_API}) — pass --encode-groups to share one "
                f"encode pass per group: saves ~{saved_emb:,} page-image embeddings "
                f"(~{saved_h_low:.0f}-{saved_h_high:.0f} GPU-h) vs the standalone "
                f"counts above; adjusted totals: {grand_embeddings - saved_emb:,} "
                f"embeddings, {eta_low_total - saved_h_low:.0f}-"
                f"{eta_high_total - saved_h_high:.0f} GPU-h"
            )
        else:
            print(
                f"  encode groups {sorted(group_info)}: grouped rows run STANDALONE "
                "passes (conservative count above) — the runner dual-write API "
                f"(runner.{GROUP_EVALUATE_API}) has NOT landed yet; once it does, "
                f"--encode-groups shares one pass per group (~{saved_emb:,} page-image "
                "embeddings saved)"
            )
    print(
        f"  query embeddings: {total_queries:,} per unit (embedded once per "
        "(model, subset); corpus corruption never touches ViDoRe queries)"
    )
    print(f"\nETA from gate rates + METHODS 4.3 bands: {eta_low_total:.0f}-{eta_high_total:.0f} GPU-h")
    print(
        "  (gate-measured rows use W5 measurements; banded rows await the W5-prime "
        "remeasure, which is the budget authority before launch)"
    )
    if resume_lines:
        print("\nresume state (persisted matrices found):")
        for line in resume_lines:
            print(line)
    if args.shards_dir is not None:
        print(f"\nshards: {args.shards_dir} (corrupted conditions read released JPEGs)")
        if args.shards_dir_compound is not None:
            print(
                f"shards-compound: {args.shards_dir_compound} (compound-family "
                "conditions, e.g. dim_scan, read this extension tree)"
            )
    else:
        print(
            "\nshards: NONE — corrupted conditions would corrupt on the fly "
            "(source=on_the_fly, NOT benchmark-canonical; pass --shards-dir for real runs)"
        )
    return EXIT_OK


# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------
def _build_unit_retriever(
    key: str, spec: dict[str, Any], mode: str | None, args: argparse.Namespace, dtype: Any
) -> Any:
    """Construct one evaluation unit's retriever.

    OCR pipeline rows (specs carrying an "engine" label, ocr_baselines
    convention) are built through their module's own ``build_retriever(key,
    cache_root, engine=...)`` hook: engines listed in --ocr-run-engines run
    inline on cache misses; everything else is cache-only STRICT (a miss fails
    loudly instead of silently OCRing with the wrong engine — driver note 4).
    All other rows go through the generic signature-filtered factory call.
    """
    if "engine" in spec:
        provider = importlib.import_module(spec["module"])
        engine = None
        if spec["engine"] in (args.ocr_run_engines or []):
            engine = provider.get_engine(spec["engine"])
        return provider.build_retriever(key, args.ocr_cache_root, engine=engine)
    return model_registry.build_retriever(spec, mode=mode, device=args.device, dtype=dtype)


def _unload(retriever: Any) -> None:
    """Drop a model row and free CUDA cache between rows (leak hygiene)."""
    del retriever
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 — cache clearing must never kill a run
        pass


def run_matrix(args: argparse.Namespace) -> int:
    rc, _remaining = _run_matrix_budgeted(args, args.max_conditions)
    return rc


def _run_matrix_budgeted(
    args: argparse.Namespace, budget: int | None
) -> tuple[int, int | None]:
    """One selection pass under a caller-owned budget.

    Returns ``(exit_code, remaining_budget)`` so assignment mode can thread
    ONE segment budget across several per-unit selections in the same process
    (the leak bound is per PROCESS, not per unit). ``budget`` may be 0: any
    pending work then exits 3 immediately, while fully-persisted selections
    still complete with 0.
    """
    from docrobust.retrieval.corpus import ShardSource, load_dataset_dir
    from docrobust.retrieval.runner import evaluate

    specs = select_specs(args)
    validate_subsets(args.subsets)
    units = unit_list(specs)
    # Every registry row runs in THIS process: models.py validates specs
    # against ENVS = ("default",) (the nemo-legacy child routing was deleted
    # 2026-07-08).
    local_units = units

    # Encode groups: peel grouped rows out of the standalone loop; they run
    # through runner.evaluate_group below (one shared encode pass per
    # condition writes every member row's matrix — GROUPED DUAL-WRITE).
    grouped_units: dict[str, list[tuple[str, dict[str, Any], str | None]]] = {}
    if args.encode_groups:
        for unit in local_units:
            tag = unit[1].get("encode_group")
            if tag:
                grouped_units.setdefault(tag, []).append(unit)
        if not grouped_units:
            print(
                "[matrix] --encode-groups: no selected row carries an encode_group "
                "tag; nothing to group",
                flush=True,
            )
        elif not group_api_landed():
            print(
                f"error: --encode-groups requested for groups {sorted(grouped_units)}, "
                f"but the runner-side dual-write API (runner.{GROUP_EVALUATE_API}) has "
                "not landed yet; rerun WITHOUT --encode-groups — grouped rows then run "
                "standalone encode passes (correct results, just without the "
                "shared-pass saving)",
                file=sys.stderr,
            )
            return EXIT_USAGE, budget
        else:
            local_units = [u for u in local_units if not u[1].get("encode_group")]
            # Grid alignment: evaluate_group shares ONE condition list.
            for group, members in grouped_units.items():
                key0, spec0, _ = members[0]
                base = [c.label for c in conditions_for(spec0, args)]
                for key_i, spec_i, _ in members[1:]:
                    if [c.label for c in conditions_for(spec_i, args)] != base:
                        raise _die(
                            f"encode group {group!r}: members {key0!r} and {key_i!r} "
                            "have different condition grids — evaluate_group shares one "
                            "condition list; align the specs' 'grid' or run without "
                            "--encode-groups"
                        )

    dtype = None
    if args.dtype is not None:
        import torch

        dtype = getattr(torch, args.dtype)

    # Corpus + shard sources are cached across rows (constant per subset).
    datasets: dict[str, Any] = {}
    shard_sources: dict[str, Any] = {}
    # A selection whose EXPLICIT conditions are all clean never reads a shard
    # (runner: clean always comes from the exported corpus), so it must not
    # demand a shard manifest either: a v1.1 campaign pod may own a subset's
    # clean block without building any of that subset's shard cells. The
    # dicts above are local to this call (one assignment unit), so this can
    # never leak into a unit that scores corrupted conditions.
    needs_shards = args.conditions is None or any(
        not Condition.parse(label).is_clean for label in args.conditions
    )

    def _dataset(subset_key: str):
        if subset_key not in datasets:
            try:
                datasets[subset_key] = load_dataset_dir(args.corpus_root, subset_key)
            except FileNotFoundError:
                if not args.export_if_missing:
                    raise
                from docrobust.retrieval.corpus import export_subset

                print(f"[matrix] corpus {subset_key} missing — exporting at pinned revision", flush=True)
                datasets[subset_key] = export_subset(subset_key, args.corpus_root)
            if args.shards_dir is not None and needs_shards:
                # Loud by construction: a missing manifest raises FileNotFoundError
                # here instead of silently downgrading to on-the-fly corruption.
                # With --shards-dir-compound, compound-family conditions
                # (dim_scan) resolve from the extension tree; at least one of
                # the two manifests must exist per subset (ShardSource docstring).
                shard_sources[subset_key] = ShardSource(
                    args.shards_dir, subset_key,
                    compound_root=args.shards_dir_compound,
                )
            else:
                shard_sources[subset_key] = None
        return datasets[subset_key], shard_sources[subset_key]

    remaining = budget
    exhausted = False
    # Config-level failures (missing corpus files, missing shard manifest)
    # stay LOUD and fatal: every subset's dataset + shard source is resolved
    # and cached BEFORE the unit loop, so the per-unit containment below can
    # only ever see unit-specific failures. Skipped when the threaded budget
    # is already spent - the segment-restart fast path must stay cheap.
    if remaining is None or remaining > 0:
        for subset_key in args.subsets:
            _dataset(subset_key)
    # Per-unit containment (matrix-w8 incident 2026-07-09: tomoro's remote
    # code failed at IMPORT and, uncontained, would have killed the whole pod
    # process with every later unit unprocessed). A unit that raises is
    # recorded and skipped; healthy units keep running and their per-segment
    # pushes proceed. KeyboardInterrupt and SystemExit (_die usage errors)
    # still abort. CUDA OOM is treated as TRANSIENT: the segment ends with
    # exit 3 so a FRESH process retries (native-leak accumulation is exactly
    # what the segment budget exists for); a unit that OOMs deterministically
    # stops producing rows and the driver's 3-stall guard ends the run loud.
    failed_units: list[str] = []
    transient_failure = False

    def _contain(label: str, exc: BaseException, embed_scope) -> None:
        nonlocal remaining, transient_failure
        if _is_cuda_oom(exc):
            transient_failure = True
            print(f"[matrix] UNIT OOM {label}: {exc} - segment will restart in a "
                  "fresh process (transient; persisted cells skip on retry)",
                  flush=True)
        else:
            failed_units.append(label)
            print(f"[matrix] UNIT FAILED {label}: {type(exc).__name__}: {exc} - "
                  "continuing with remaining units", flush=True)
        traceback.print_exc()
        if embed_scope and remaining is not None:
            # A mid-evaluate crash consumed an unknown-at-the-time number of
            # conditions - recount EXACTLY: scope entries were pending (no
            # matrix) before the call, so any that exist now were freshly
            # embedded by it. Charging the exact count keeps the leak bound
            # without starving the remaining units (w9 p1 incident: zeroing
            # here converted one broken unit into a fleet-wide 3-stall abort).
            fresh = sum(
                1
                for mids, subset_key, cond in embed_scope
                if any(
                    mat.matrix_exists(args.matrices_dir, m, subset_key, cond)
                    for m in mids
                )
            )
            if fresh:
                remaining -= fresh
                print(f"[matrix] contained crash mid-evaluate: {fresh} freshly "
                      "persisted condition(s) charged to the segment budget",
                      flush=True)
        # A failed dynamic import can leave a half-initialized module behind
        # (transformers inserts into sys.modules before exec); purge so a
        # later unit in this process cannot import through the debris.
        for name in [m for m in sys.modules if m.startswith("transformers_modules")]:
            sys.modules.pop(name, None)
        gc.collect()
        try:  # free what the dead unit held even when retriever never built
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - cleanup must never raise
            pass

    for key, spec, mode in local_units:
        mode_text = f" mode={mode}" if mode else ""
        retriever = None
        embed_scope = None  # pending cells at the moment of an evaluate call
        try:
            for subset_key in args.subsets:
                conditions = conditions_for(spec, args)
                if retriever is None:
                    retriever = _build_unit_retriever(key, spec, mode, args, dtype)
                    expected = model_registry.expected_scoring(spec, mode)
                    actual = getattr(retriever, "scoring", None)
                    if expected is not None and actual != expected:
                        # RuntimeError, not _die: unit-specific spec bug —
                        # contained, so the other rows still run.
                        raise RuntimeError(
                            f"row {key!r}{mode_text}: wrapper scoring {actual!r} contradicts "
                            f"embedding_type {spec['embedding_type']!r} (expected {expected!r})"
                        )
                model_id = retriever.model_id
                pending = [
                    c
                    for c in conditions
                    if args.overwrite
                    or not mat.matrix_exists(args.matrices_dir, model_id, subset_key, c)
                ]
                if not pending:
                    print(f"[matrix] {key}{mode_text} x {subset_key}: complete (all matrices persisted)", flush=True)
                    continue
                if remaining is not None and remaining <= 0:
                    exhausted = True
                    print(
                        f"[matrix] segment budget exhausted before {key}{mode_text} x {subset_key} "
                        f"({len(pending)} conditions pending)",
                        flush=True,
                    )
                    break

                dataset, shard_source = _dataset(subset_key)
                print(
                    f"[matrix] {key}{mode_text} x {subset_key}: {len(pending)}/{len(conditions)} "
                    f"conditions pending (budget: {remaining if remaining is not None else 'unlimited'})",
                    flush=True,
                )
                common = dict(
                    matrices_dir=args.matrices_dir,
                    results_path=args.results,
                    query_batch_size=args.query_batch_size,
                    max_pages=args.max_pages,
                    overwrite=args.overwrite,
                    progress=True,
                    shard_source=shard_source,
                )
                if hasattr(retriever, "begin_condition"):
                    # OCR rows: ONE condition per evaluate() call, ids registered
                    # first so embed_pages can map pixel batches to cache keys
                    # (ocr_baselines driver notes 1-2).
                    image_ids = [p.image_id for p in dataset.pages]
                    if args.max_pages is not None:
                        image_ids = image_ids[: args.max_pages]
                    batch = spec.get("batch_default")
                    # batch_default None == BM25's whole-corpus-in-one-call
                    # contract; it overrides --batch-size by REQUIREMENT.
                    batch = len(image_ids) if batch is None else (args.batch_size or batch)
                    for condition in sorted(pending, key=lambda c: not c.is_clean):
                        if remaining is not None and remaining <= 0:
                            exhausted = True
                            break
                        retriever.begin_condition(subset_key, condition, image_ids)
                        embed_scope = [((model_id,), subset_key, condition)]
                        report = evaluate(
                            dataset, retriever, [condition],
                            batch_size=batch, max_conditions=remaining, **common,
                        )
                        embedded = sum(1 for r in report.results if not r.reused_matrix)
                        if remaining is not None:
                            remaining -= embedded
                        embed_scope = None
                        if report.skipped_conditions:
                            exhausted = True
                            break
                    if exhausted:
                        print(
                            f"[matrix] {key}{mode_text} x {subset_key}: budget exhausted, "
                            "conditions remain",
                            flush=True,
                        )
                        break
                else:
                    embed_scope = [((model_id,), subset_key, c) for c in pending]
                    report = evaluate(
                        dataset, retriever, conditions,
                        batch_size=args.batch_size or spec.get("batch_default") or 4,
                        max_conditions=remaining, **common,
                    )
                    embedded = sum(1 for r in report.results if not r.reused_matrix)
                    if remaining is not None:
                        remaining -= embedded
                    embed_scope = None
                    if report.skipped_conditions:
                        exhausted = True
                        print(
                            f"[matrix] {key}{mode_text} x {subset_key}: budget exhausted, "
                            f"{len(report.skipped_conditions)} conditions remain",
                            flush=True,
                        )
                        break
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 — containment (_contain above)
            _contain(f"{key}{mode_text}", exc, embed_scope)
        finally:
            if retriever is not None:
                _unload(retriever)
                retriever = None
        if exhausted:
            break

    # Encode groups: one shared encode pass per condition writes every member
    # row's matrix + results row (runner.evaluate_group; budget counts PASSES).
    for group, members in grouped_units.items():
        if exhausted:
            break
        evaluate_group = getattr(
            importlib.import_module("docrobust.retrieval.runner"), GROUP_EVALUATE_API
        )
        member_keys = [k for k, _, _ in members]
        label = f"group {group} ({', '.join(member_keys)})"
        _, spec0, _ = members[0]
        batch = args.batch_size or spec0.get("batch_default") or 4
        views = None
        embed_scope = None  # pending cells at the moment of an evaluate call
        try:
            views = _build_group_views(group, members, args, dtype)
            retrievers = [views[k] for k, _, _ in members]
            for (key, spec, mode), retriever in zip(members, retrievers):
                expected = model_registry.expected_scoring(spec, mode)
                actual = getattr(retriever, "scoring", None)
                if expected is not None and actual != expected:
                    # RuntimeError, not _die: unit-specific spec bug — contained.
                    raise RuntimeError(
                        f"group row {key!r}: wrapper scoring {actual!r} contradicts "
                        f"embedding_type {spec['embedding_type']!r} (expected {expected!r})"
                    )
            for subset_key in args.subsets:
                conditions = conditions_for(spec0, args)  # members grid-aligned above
                pending = [
                    c
                    for c in conditions
                    if args.overwrite
                    or any(
                        not mat.matrix_exists(args.matrices_dir, r.model_id, subset_key, c)
                        for r in retrievers
                    )
                ]
                if not pending:
                    print(
                        f"[matrix] {label} x {subset_key}: complete (all matrices persisted)",
                        flush=True,
                    )
                    continue
                if remaining is not None and remaining <= 0:
                    exhausted = True
                    print(
                        f"[matrix] segment budget exhausted before {label} x {subset_key} "
                        f"({len(pending)} conditions pending)",
                        flush=True,
                    )
                    break
                dataset, shard_source = _dataset(subset_key)
                print(
                    f"[matrix] {label} x {subset_key}: {len(pending)}/{len(conditions)} "
                    f"conditions pending (budget: "
                    f"{remaining if remaining is not None else 'unlimited'}; shared encode pass)",
                    flush=True,
                )
                # Scope entries carry the members MISSING before the call: a
                # crash recount charges one shared pass per condition where
                # any of those now exists (mirrors the label-fresh counting
                # below; a member already present pre-call never counts).
                embed_scope = [
                    (
                        tuple(
                            r.model_id
                            for r in retrievers
                            if args.overwrite
                            or not mat.matrix_exists(args.matrices_dir, r.model_id, subset_key, c)
                        ),
                        subset_key,
                        c,
                    )
                    for c in pending
                ]
                reports = evaluate_group(
                    dataset,
                    retrievers,
                    conditions,
                    matrices_dir=args.matrices_dir,
                    results_path=args.results,
                    batch_size=batch,
                    query_batch_size=args.query_batch_size,
                    max_pages=args.max_pages,
                    max_conditions=remaining,
                    overwrite=args.overwrite,
                    progress=True,
                    shard_source=shard_source,
                )
                # The budget counts SHARED encode passes, not per-row matrices
                # (runner docstring BUDGET note): a condition freshly embedded
                # for ANY member cost exactly one pass.
                embedded = len(
                    {
                        r.condition.label
                        for rep in reports
                        for r in rep.results
                        if not r.reused_matrix
                    }
                )
                if remaining is not None:
                    remaining -= embedded
                embed_scope = None
                if any(rep.skipped_conditions for rep in reports):
                    exhausted = True
                    print(
                        f"[matrix] {label} x {subset_key}: budget exhausted, conditions remain",
                        flush=True,
                    )
                    break
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 — containment (_contain above)
            _contain(label, exc, embed_scope)
        finally:
            retrievers = None
            if views is not None:
                _unload(views)
                views = None

    if exhausted or transient_failure:
        # Budget/transient first: the segment driver restarts on 3 in a FRESH
        # process (transient OOM usually clears; persisted cells fast-skip);
        # a deterministic crash re-fails fast and the LAST segment reports 6.
        why = "budget exhausted" if exhausted else "transient failure (OOM)"
        print(f"[matrix] segment done: {why}, work remains (exit 3)", flush=True)
        return EXIT_BUDGET, remaining
    if failed_units:
        _write_failed_units(args, failed_units)
        print(
            f"[matrix] {len(failed_units)} unit(s) FAILED, all other cells persisted "
            f"(exit 6): {', '.join(failed_units)}",
            flush=True,
        )
        return EXIT_UNIT_FAILED, remaining
    print("[matrix] all requested (row x subset x condition) cells persisted", flush=True)
    return EXIT_OK, remaining


def _write_failed_units(args, failed_units: list[str]) -> None:
    """Machine-readable failure record next to results.jsonl (ops channel:
    matrix_pod stamps the count into MATRIX_DONE; accumulates across calls)."""
    try:
        path = Path(args.results).parent / "failed_units.json"
        seen: list[str] = []
        if path.is_file():
            seen = json.loads(path.read_text(encoding="utf-8"))
        merged = sorted(set(seen) | set(failed_units))
        path.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - the record must never kill a run
        print(f"[matrix] WARNING: could not write failed_units.json ({exc})", flush=True)


# ---------------------------------------------------------------------------
# Assignment mode (fleet pods; scripts/fleet.py writes the assignment)
# ---------------------------------------------------------------------------
def load_assignment(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _die(f"assignment file {path}: {type(exc).__name__}: {exc}")
    if payload.get("schema") != ASSIGNMENT_SCHEMA:
        raise _die(
            f"assignment file {path}: schema {payload.get('schema')!r} != "
            f"{ASSIGNMENT_SCHEMA!r} (refusing to guess at an unknown layout)"
        )
    return payload


def assignment_units(payload: dict[str, Any], phase: int) -> list[dict[str, Any]]:
    """Validated unit list for one phase (loud on any malformed unit).

    A unit is ``{"rows": [row_key...], "subsets": [subset_key...],
    "conditions": [label...], "encode_groups": bool?}`` — conditions are
    ALWAYS explicit labels (fleet.py materializes every grid, including the
    approved nemotron reduced trim, at plan time).
    """
    phase_key = f"phase{phase}"
    block = payload.get(phase_key)
    if not isinstance(block, dict) or not isinstance(block.get("units"), list):
        raise _die(f"assignment has no {phase_key}.units list")
    units = block["units"]
    for i, unit in enumerate(units):
        where = f"{phase_key}.units[{i}]"
        if not isinstance(unit, dict):
            raise _die(f"{where} is not an object")
        for field in ("rows", "subsets", "conditions"):
            value = unit.get(field)
            if not isinstance(value, list) or not value or not all(
                isinstance(v, str) for v in value
            ):
                raise _die(f"{where}.{field} must be a non-empty list of strings")
        for label in unit["conditions"]:
            try:
                Condition.parse(label)
            except ValueError as exc:
                raise _die(f"{where}: bad condition {label!r}: {exc}")
    return units


def run_assignment(args: argparse.Namespace) -> int:
    if args.models is not None or args.conditions is not None:
        raise _die(
            "--assignment-file supplies rows/subsets/conditions per unit; "
            "--models/--conditions cannot be combined with it"
        )
    payload = load_assignment(args.assignment_file)
    units = assignment_units(payload, args.phase)
    overrides = payload.get("batch_overrides") or {}
    pod = payload.get("pod") or "?"
    if args.env_filter is not None:
        # Per-environment routing (legacy4x rows, 2026-07-09): matrix_pod.sh
        # invokes this driver once per venv, each pass running only the units
        # whose env matches. Units default to "default" (pre-env assignments).
        before = len(units)
        units = [u for u in units if u.get("env", "default") == args.env_filter]
        print(
            f"[matrix] env filter {args.env_filter!r}: {len(units)}/{before} "
            "unit(s) selected",
            flush=True,
        )
    print(
        f"[matrix] assignment {payload.get('fleet')}/{pod} phase {args.phase}: "
        f"{len(units)} unit(s), segment budget "
        f"{args.max_conditions if args.max_conditions is not None else 'unlimited'}",
        flush=True,
    )
    if not units:
        print("[matrix] assignment phase has no units - nothing to do", flush=True)
        return EXIT_OK

    remaining = args.max_conditions
    any_unit_failed = False
    for i, unit in enumerate(units):
        unit_args = argparse.Namespace(**vars(args))
        unit_args.models = list(unit["rows"])
        unit_args.subsets = list(unit["subsets"])
        unit_args.conditions = list(unit["conditions"])
        unit_args.encode_groups = bool(unit.get("encode_groups", False))
        if args.batch_size is None:
            batches = {int(overrides[r]) for r in unit["rows"] if r in overrides}
            if len(batches) > 1:
                raise _die(
                    f"assignment unit {i} mixes rows with different batch_overrides "
                    f"({sorted(batches)}); one embed batch per unit"
                )
            if batches:
                unit_args.batch_size = batches.pop()
        print(
            f"[matrix] assignment unit {i + 1}/{len(units)}: rows={unit['rows']} "
            f"subsets={len(unit['subsets'])} conditions={len(unit['conditions'])} "
            f"batch={unit_args.batch_size or 'row default'}"
            f"{' encode-groups' if unit_args.encode_groups else ''}",
            flush=True,
        )
        rc, remaining = _run_matrix_budgeted(unit_args, remaining)
        if rc == EXIT_UNIT_FAILED:
            # Containment carries ACROSS assignment units too (incident
            # 2026-07-09): one crashed row must not strand the units after it.
            any_unit_failed = True
            continue
        if rc != EXIT_OK:
            return rc
    return EXIT_UNIT_FAILED if any_unit_failed else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subsets is None:
        args.subsets = subsets_for_grid(args.grid)
    if args.shards_dir_compound is not None and args.shards_dir is None:
        raise _die(
            "--shards-dir-compound requires --shards-dir (the compound tree "
            "EXTENDS the core shard tree; it never replaces it)"
        )
    if args.plan:
        if args.assignment_file is not None:
            raise _die(
                "--plan does not take --assignment-file; plan with the derived "
                "--subsets/--models instead (matrix_pod.sh does exactly that)"
            )
        return print_plan(args)
    if args.assignment_file is not None:
        return run_assignment(args)
    if args.env_filter is not None:
        raise _die("--env-filter requires --assignment-file (per-venv routing "
                   "is an assignment-mode contract)")
    return run_matrix(args)


if __name__ == "__main__":
    raise SystemExit(main())
