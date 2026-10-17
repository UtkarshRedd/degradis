"""5-pod fleet orchestrator for the DocRobust W6-8 matrix run.

Drives the full (15 evaluation units x 10 subsets) matrix as FIVE parallel
SSH-free RunPod pods with a TWO-PHASE gated launch:

  phase 1 (smoke)  every pod runs its first assigned row x tabfquad x
                   [clean, jpeg_compression:2] (70 pages, minutes), pushes
                   results + a matrices tarball, then POLLS its HF run dir
                   for a go-flag (pod_bootstrap.sh, mode matrix-fleet);
  phase 2 (full)   on --go, the pod runs its full partition through the
                   existing segmented matrix_pod.sh loop (per-segment HF
                   pushes, restart-idempotent matrices skip logic).

Launch itself ends with a START GATE (--await-start, automatic under
--launch): create_pod acceptance is only a billing promise, so the gate polls
until every pod proves its payload is executing (heartbeat or pod-side
status) and exits loud - optionally terminating + relaunching never-started
pods under the same run name (--replace-failed) - before anyone waits on
smoke results (incident 2026-07-09: a pod billed >1 h with runtime=None).

Between the phases the HOST verifies every pod's smoke slice from the pushed
artifacts (--verify-smoke): result rows parse, execution stamps are present,
pod-distinct and carry the shipped code commit, the expected smoke cells all
landed with finite metrics, and the matrices tarball unpacks + one matrix
recomputes its results-row nDCG@5 through the eval stack bit-exactly.

PARTITIONING (--plan): loads are measured-rate based — results/
pod_validation.json W5' rates first, results/gate_results.json W5 gate rates
next, METHODS 4.3 bands (low end, conservative) for tomoro / OCR rows —
times registry-exact page counts. Heavy rows (dse, the jina-v4 dual-write
pair, nemotron, tomoro, and anything else that would break balance — in
practice the surya OCR pair) are SUBSET-SPLIT so no pod exceeds ~1.15x the
mean load; pair rows always stay together per subset-slice (the jina pair
shares one encode pass via --encode-groups; the surya pair shares one OCR
text-extraction cache). Approved cost trims baked into the ASSIGNMENT:
nemotron_colembed_3b_v2 runs the reduced grid (clean + 12 x {2,4} = 25
conditions; the registry spec now declares grid="reduced" as well, so the
override below only carries the note), and rows with proven VRAM headroom carry batch
overrides (dse/jina/nemotron -> 16) that the phase-1 smoke validates before
phase 2 relies on them. ocr_bm25_tesseract is marked cpu_parallel
(extraction is CPU-bound; the pod can oversubscribe CPU without touching
VRAM); surya pods get RECOGNITION_BATCH_SIZE / DETECTOR_BATCH_SIZE env bumps
(surya 0.17.1 pydantic settings fields; GPU defaults are 256/32).

Usage::

    python scripts/fleet.py --plan   [--fleet-name w6 --pods 5]
    python scripts/fleet.py --launch [--fleet-name w6 --pods 5] [--dry-run]
    python scripts/fleet.py --await-start [--replace-failed]   # start gate
    python scripts/fleet.py --smoke-status
    python scripts/fleet.py --verify-smoke
    python scripts/fleet.py --go p3        # or: --go all
    python scripts/fleet.py --status
    python scripts/fleet.py --stop all | --terminate p2   # terminate DESTROYS disks

Launch is Community-first: create_pod with cloud_type=COMMUNITY; on a
capacity-shaped failure (HTTP 5xx / "no instances") the SAME payload retries
once with SECURE. Per-pod run names are <fleet>-p1..pN; each pod's
assignment.json is pushed to _ops/runs/<run>/assignment.json BEFORE the pod
is created, so the bootstrap can always find it.

State: .secrets/fleet_state.json (gitignored) remembers the fleet name, code
head and per-pod run/pod ids; launch_pod_run's own state file is ALSO
updated so its --status/--stop keep working per run name. Costs printed at
0.34 (Community) / 0.69 (Secure) USD/h for the RTX 4090.

Exit codes: 0 ok; 1 operation failed / verify found FAILs; 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

import hf_channel  # noqa: E402
import launch_pod_run  # noqa: E402
import run_matrix  # noqa: E402  (grids, bands, assignment schema)
from docrobust.data.registry import get_subset  # noqa: E402
from docrobust.retrieval import matrices as mat  # noqa: E402
from docrobust.retrieval import models as model_registry  # noqa: E402
from docrobust.retrieval.matrices import Condition  # noqa: E402

ASSIGNMENT_SCHEMA = run_matrix.ASSIGNMENT_SCHEMA
GO_SCHEMA = "docrobust.fleet_go.v1"
GO_FLAG_NAME = "go.flag"
MATRICES_PHASE1_TARBALL = "results/matrices_phase1.tar.gz"

DEFAULT_PODS = 5
BALANCE_TOLERANCE = 1.15  # max pod load <= tolerance x mean
#: any task heavier than this fraction of the mean is auto-subset-split even
#: if not on the ALWAYS_SPLIT list (LPT can only balance what fits in a bin).
AUTO_SPLIT_FRACTION = 0.5

COMMUNITY_USD_H = 0.34
SECURE_USD_H = 0.69
#: per-pod non-embedding overhead added to the printed cost (venv builds,
#: corpus export, loader-shard builds, model downloads) - NOT used for balance.
POD_OVERHEAD_H = 2.0

SMOKE_SUBSET = "tabfquad"  # 70 pages - the cheapest Tier-1 (released-shard) subset
SMOKE_CONDITIONS = ("clean", "jpeg_compression:2")
#: --verify-smoke value-sanity floor for NEURAL rows' clean nDCG@5 (ocr_* rows
#: exempt). Random guessing on the 70-page smoke corpus scores ~0.04; every
#: neural matrix row scores >=0.6 on clean tabfquad when healthy. Incident
#: 2026-07-09: jina-v4 pushed perfectly-recorded random-level rows (0.0395)
#: that passed every recording check - values need their own gate.
SMOKE_CLEAN_NDCG_FLOOR = 0.15

#: CPU-fallback tripwire (w14 p5): neural smoke rows below this pages/s rate
#: mean the model ran on CPU (driver/wheel mismatch), not a slow-but-real GPU.
SMOKE_MIN_RATE = 0.1

#: Approved VRAM-headroom batch overrides (smoke validates them in phase 1):
#: dse peaked 5.9 GB @ b4, jina 10.4 GB @ b8, nemotron 10.7 GB @ b8 on the
#: 24 GB card (results/pod_validation.json) - 16 is the proven-headroom bump.
BATCH_OVERRIDES: dict[str, int] = {
    "dse": 16,
    "jina-v4-multi": 16,
    "jina-v4-single": 16,
    "nemotron_colembed_3b_v2": 16,
}

#: Approved cost trim: nemotron runs the reduced grid (clean + 12 x {2,4} =
#: 25 conditions). Originally a fleet-run budget decision applied IN THE
#: ASSIGNMENT with the registry spec left at "full"; since the release
#: hygiene pass the registry spec (retrieval/nemo_colembed.py MODEL_SPECS)
#: declares grid="reduced" too, so the frozen store (250 cells), roster,
#: papers and merge_results.py --check-coverage all agree. The override is
#: kept so the note still travels with the unit + the assignment file.
NEMOTRON_ROW = "nemotron_colembed_3b_v2"
NEMOTRON_TRIM_NOTE = (
    "grid reduced (approved cost trim 2026-07-08, applied in the ASSIGNMENT; "
    "registry spec now also declares grid='reduced')"
)

#: Design-listed heavy rows that are always subset-split (pairs are split as
#: pairs - members stay together per subset-slice).
ALWAYS_SPLIT_ROWS = {"dse", NEMOTRON_ROW, "tomoro_colqwen3_8b"}
ALWAYS_SPLIT_GROUPS = {"jina-v4"}  # the dual-write pair

#: surya 0.17.1 internal batch bumps (pydantic BaseSettings fields read from
#: the environment; verified against surya/settings.py @ v0.17.1 - GPU
#: defaults DETECTOR 32 / RECOGNITION 256). Phase-1 smoke on the surya pod
#: validates them before phase 2.
SURYA_POD_ENV = {"RECOGNITION_BATCH_SIZE": "512", "DETECTOR_BATCH_SIZE": "64"}

CPU_PARALLEL_ROWS = {"ocr_bm25_tesseract"}

FLEET_STATE_PATH = REPO_ROOT / ".secrets" / "fleet_state.json"
POD_VALIDATION_PATH = REPO_ROOT / "results" / "pod_validation.json"
GATE_RESULTS_PATH = REPO_ROOT / "results" / "gate_results.json"
CORPORA_ROOT = REPO_ROOT / "data_cache" / "corpora"

#: --verify-smoke accepts these status phases as "phase 1 finished".
SMOKE_OK_PHASES = ("phase1_done", "running", "pushing", "done")

NDCG_RECOMPUTE_TOL = 1e-6  # both sides read the SAME persisted fp16 values


def go_flag_path(run_name: str) -> str:
    """_ops/runs/<run>/go.flag - the pod-side poll target (pod_bootstrap.sh)."""
    return f"{hf_channel.run_prefix(run_name)}/{GO_FLAG_NAME}"


def pod_run_name(fleet: str, pod_index: int) -> str:
    return hf_channel.validate_run_name(f"{fleet}-p{pod_index}")


# ---------------------------------------------------------------------------
# Rates (measured first, bands last)
# ---------------------------------------------------------------------------
def load_pod_rates(path: Path = POD_VALIDATION_PATH) -> dict[str, float]:
    """row_key -> conservative measured pages/s from the W5' pod validation
    (min of clean and corrupted rates: 48 of 49 grid conditions are corrupted)."""
    if not Path(path).is_file():
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    rates: dict[str, float] = {}
    for key, row in (payload.get("rows") or {}).items():
        clean = row.get("pages_per_s")
        corrupted = row.get("corrupted_pages_per_s")
        candidates = [v for v in (clean, corrupted) if isinstance(v, (int, float)) and v > 0]
        if candidates:
            rates[key] = float(min(candidates))
    return rates


@dataclass(frozen=True)
class Rate:
    pages_per_s: float
    source: str


def resolve_rate(
    row_keys: tuple[str, ...],
    specs: Mapping[str, Mapping[str, Any]],
    pod_rates: Mapping[str, float],
    gate_rates: Mapping[str, float],
) -> Rate:
    """Slowest member's rate; measured beats gate beats band-low (conservative)."""
    best: Rate | None = None
    for key in row_keys:
        spec = specs[key]
        if key in pod_rates:
            rate = Rate(pod_rates[key], "measured (pod-validation)")
        elif spec.get("engine") == "surya" and "surya_extraction" in pod_rates:
            rate = Rate(pod_rates["surya_extraction"], "measured (surya extraction)")
        elif spec["model_id"] in gate_rates:
            rate = Rate(gate_rates[spec["model_id"]], "gate-measured")
        else:
            band = run_matrix.FALLBACK_BANDS.get(spec["model_id"])
            if band is not None:
                rate = Rate(band[0], "band-low (METHODS 4.3)")
            else:
                rate = Rate(run_matrix.DEFAULT_BAND[0], "band-low (assumed)")
        if best is None or rate.pages_per_s < best.pages_per_s:
            best = rate
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Tasks (schedulable groups of result rows) + partitioning
# ---------------------------------------------------------------------------
@dataclass
class FleetTask:
    key: str
    rows: tuple[str, ...]
    conditions: list[str]  # explicit labels (materialized grid)
    rate: float
    rate_source: str
    grid: str = "full"
    encode_groups: bool = False
    cpu_parallel: bool = False
    env: str = "default"  # venv routing (legacy4x = isolated 4.57.3 venv)
    notes: str = ""

    @property
    def n_conditions(self) -> int:
        return len(self.conditions)

    def hours(self, pages: int) -> float:
        return pages * self.n_conditions / self.rate / 3600.0


def grid_labels(grid: str) -> list[str]:
    fn = run_matrix.reduced_grid if grid == "reduced" else run_matrix.full_grid
    return [c.label for c in fn(False)]


def build_tasks(
    specs: Mapping[str, dict[str, Any]] | None = None,
    pod_rates: Mapping[str, float] | None = None,
    gate_rates: Mapping[str, float] | None = None,
    exclude: Sequence[str] = (),
    only: Sequence[str] = (),
) -> list[FleetTask]:
    """The 15 evaluation units folded into schedulable tasks: the jina
    dual-write pair and the surya cache pair each become ONE task (members
    must stay colocated per subset-slice); everything else is one task per
    row. The nemotron reduced-grid trim is applied here.

    ``exclude`` drops row keys from the fleet entirely (e.g. a row whose
    smoke failed the quality gate, run later by a follow-up fleet - jina
    incident 2026-07-09). merge_results --check-coverage keeps reporting the
    dropped cells as incomplete, so the gap stays visible until filled.
    ``only`` keeps ONLY the named rows (the follow-up fleet's flag: e.g.
    matrix-w11 = jina pair + tomoro); an encode group must be all-in or
    all-out so a dual-write pair can never be silently halved.
    """
    specs = dict(specs if specs is not None else model_registry.load_specs())
    if exclude and only:
        raise ValueError("exclude and only are mutually exclusive")
    if only:
        unknown = sorted(set(only) - specs.keys())
        if unknown:
            raise ValueError(
                f"only: unknown row key(s) {unknown}; known: {sorted(specs)}"
            )
        for key in only:
            tag = specs[key].get("encode_group")
            if tag:
                partners = {k for k, s in specs.items() if s.get("encode_group") == tag}
                missing = sorted(partners - set(only))
                if missing:
                    raise ValueError(
                        f"only: row {key!r} belongs to encode group {tag!r}; "
                        f"include its partner(s) {missing} (the pair shares one "
                        "encode pass and must run together)"
                    )
        specs = {k: v for k, v in specs.items() if k in set(only)}
        print(f"[fleet] running ONLY row(s): {', '.join(sorted(only))}")
    if exclude:
        unknown = sorted(set(exclude) - specs.keys())
        if unknown:
            raise ValueError(
                f"exclude: unknown row key(s) {unknown}; known: {sorted(specs)}"
            )
        if "ocr_bm25_tesseract" in exclude:
            print("[fleet] WARNING: excluding ocr_bm25_tesseract - it is the "
                  "retr-mCE denominator; the metric cannot be computed until "
                  "its cells are filled by a later fleet", file=sys.stderr)
        for key in exclude:
            specs.pop(key)
        print(f"[fleet] excluding row(s) from this fleet: {', '.join(sorted(exclude))}")
    pod_rates = pod_rates if pod_rates is not None else load_pod_rates()
    gate_rates = (
        gate_rates if gate_rates is not None else run_matrix.load_gate_rates(GATE_RESULTS_PATH)
    )

    tasks: list[FleetTask] = []
    consumed: set[str] = set()

    def make(key: str, rows: tuple[str, ...], grid: str, **kwargs: Any) -> FleetTask:
        rate = resolve_rate(rows, specs, pod_rates, gate_rates)
        envs = {specs[r].get("env", "default") for r in rows}
        if len(envs) != 1:
            # One venv per driver pass: a task's members must share it.
            raise ValueError(f"task {key!r} mixes envs: {sorted(envs)}")
        return FleetTask(
            key=key, rows=rows, conditions=grid_labels(grid), grid=grid,
            rate=rate.pages_per_s, rate_source=rate.source, env=envs.pop(),
            **kwargs,
        )

    # encode-group pairs (jina-v4): one shared encode pass writes both rows.
    groups: dict[str, list[str]] = {}
    for key, spec in specs.items():
        tag = spec.get("encode_group")
        if tag:
            groups.setdefault(tag, []).append(key)
    for tag, members in groups.items():
        grids = {specs[m].get("grid", "full") for m in members}
        if len(grids) != 1:
            raise ValueError(f"encode group {tag!r} members disagree on grid: {grids}")
        tasks.append(
            make(
                f"pair:{tag}", tuple(members), grids.pop(), encode_groups=True,
                notes="dual-write pair: ONE encode pass per condition writes every "
                "member row (runner.evaluate_group); members always colocated",
            )
        )
        consumed.update(members)

    # surya cache pair: both rows read one OCR text-extraction cache, and
    # extraction (0.396 p/s measured) dominates - keeping them on the same
    # pod per subset-slice pays for extraction exactly once.
    surya_rows = tuple(k for k, s in specs.items() if s.get("engine") == "surya")
    if surya_rows:
        grids = {specs[m].get("grid", "full") for m in surya_rows}
        if len(grids) != 1:
            raise ValueError(f"surya rows disagree on grid: {grids}")
        tasks.append(
            make(
                "pair:ocr-surya", surya_rows, grids.pop(),
                notes="cache pair: shared surya text-extraction cache (extraction "
                "dominates; scoring is cheap) - members always colocated; pod env "
                "bumps RECOGNITION_BATCH_SIZE/DETECTOR_BATCH_SIZE",
            )
        )
        consumed.update(surya_rows)

    for key, spec in specs.items():
        if key in consumed:
            continue
        grid = spec.get("grid", "full")
        notes = ""
        if key == NEMOTRON_ROW:
            grid, notes = "reduced", NEMOTRON_TRIM_NOTE
        tasks.append(
            make(key, (key,), grid, cpu_parallel=key in CPU_PARALLEL_ROWS,
                 notes=notes or ("CPU-parallel: tesseract extraction is CPU-bound"
                                 if key in CPU_PARALLEL_ROWS else ""))
        )
    return tasks


@dataclass
class Atom:
    """One schedulable piece: a task restricted to a subset slice."""

    task: FleetTask
    subsets: tuple[str, ...]
    hours: float


@dataclass
class PodPlan:
    index: int  # 1-based
    atoms: list[Atom] = field(default_factory=list)

    @property
    def hours(self) -> float:
        return sum(a.hours for a in self.atoms)


def default_pages() -> dict[str, int]:
    return {
        key: get_subset(key).approx_corpus_pages for key in run_matrix.DEFAULT_SUBSETS
    }


def _lpt(atoms: list[Atom], n_pods: int) -> list[PodPlan]:
    pods = [PodPlan(index=i + 1) for i in range(n_pods)]
    for atom in sorted(atoms, key=lambda a: (-a.hours, a.task.key, a.subsets)):
        target = min(pods, key=lambda p: (p.hours, p.index))
        target.atoms.append(atom)
    return pods


def partition_fleet(
    tasks: list[FleetTask],
    pages: Mapping[str, int] | None = None,
    n_pods: int = DEFAULT_PODS,
    tolerance: float = BALANCE_TOLERANCE,
) -> list[PodPlan]:
    """Balanced pod assignment: LPT over atoms, subset-splitting heavy tasks.

    The design-listed heavy rows (dse, jina pair, nemotron, tomoro) always
    split; any other task heavier than AUTO_SPLIT_FRACTION x mean splits too
    (the surya pair triggers this). If the LPT result still exceeds
    tolerance x mean, the largest still-whole task on the heaviest pod is
    split and packing repeats - deterministic, terminates when every task is
    split or the balance holds.
    """
    pages = dict(pages if pages is not None else default_pages())
    subset_order = [s for s in run_matrix.DEFAULT_SUBSETS if s in pages]
    subset_order += sorted(s for s in pages if s not in subset_order)  # mock/test keys
    total = sum(t.hours(sum(pages.values())) for t in tasks)
    mean = total / n_pods

    split_keys = {
        t.key
        for t in tasks
        if set(t.rows) & ALWAYS_SPLIT_ROWS
        or any(f"pair:{g}" == t.key for g in ALWAYS_SPLIT_GROUPS)
        or t.hours(sum(pages.values())) > AUTO_SPLIT_FRACTION * mean
    }

    while True:
        atoms: list[Atom] = []
        for task in tasks:
            if task.key in split_keys:
                atoms.extend(
                    Atom(task, (s,), task.hours(pages[s])) for s in subset_order
                )
            else:
                atoms.append(Atom(task, tuple(subset_order), task.hours(sum(pages.values()))))
        pods = _lpt(atoms, n_pods)
        heaviest = max(pods, key=lambda p: p.hours)
        if heaviest.hours <= tolerance * mean or len(split_keys) == len(tasks):
            return pods
        whole = [a for a in heaviest.atoms if a.task.key not in split_keys]
        if not whole:
            return pods  # nothing left to split anywhere useful
        split_keys.add(max(whole, key=lambda a: a.hours).task.key)


# ---------------------------------------------------------------------------
# Assignment JSON
# ---------------------------------------------------------------------------
def pod_units(pod: PodPlan) -> list[dict[str, Any]]:
    """Merge a pod's atoms per task into assignment units; batch-override rows
    FIRST so the phase-1 smoke (first unit) validates the override."""
    by_task: dict[str, tuple[FleetTask, list[str], float]] = {}
    for atom in pod.atoms:
        task, subsets, hours = by_task.setdefault(atom.task.key, (atom.task, [], 0.0))
        subsets.extend(atom.subsets)
        by_task[atom.task.key] = (task, subsets, hours + atom.hours)

    units = []
    for task, subsets, hours in by_task.values():
        ordered = [s for s in run_matrix.DEFAULT_SUBSETS if s in set(subsets)]
        ordered += [s for s in subsets if s not in set(ordered)]  # non-registry (tests)
        units.append(
            {
                "task": task.key,
                "rows": list(task.rows),
                "subsets": ordered,
                "conditions": list(task.conditions),
                "grid": task.grid,
                "encode_groups": task.encode_groups,
                "cpu_parallel": task.cpu_parallel,
                "env": task.env,
                "est_hours": round(hours, 2),
                "rate_pages_per_s": task.rate,
                "rate_source": task.rate_source,
                "notes": task.notes,
            }
        )
    units.sort(
        key=lambda u: (
            not any(r in BATCH_OVERRIDES for r in u["rows"]),  # overrides first
            -u["est_hours"],
            u["task"],
        )
    )
    return units


def smoke_units(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Phase 1: EVERY assigned unit x tabfquad x clean+jpeg2.

    Full coverage, not just the first unit (jina/tomoro incidents 2026-07-09:
    both bombs sat in units no pod's smoke exercised): each pod value-tests
    every model it owns - env, batch override, stamps, push path AND
    clean-nDCG sanity - before the go-flag can release its partition. Model
    downloads land here too, pre-warming the volume cache for phase 2.
    """
    return [
        {
            "task": f"smoke:{u['task']}",
            "rows": list(u["rows"]),
            "subsets": [SMOKE_SUBSET],
            "conditions": list(SMOKE_CONDITIONS),
            "grid": "smoke",
            "encode_groups": u["encode_groups"],
            "cpu_parallel": u["cpu_parallel"],
            "env": u.get("env", "default"),
            "notes": "phase-1 full-coverage smoke slice: validates env, batch "
            "override, stamps, push path and clean_sanity for every pod row "
            "before the go-flag gates phase 2",
        }
        for u in units
    ]


def build_assignment(
    fleet: str,
    pod: PodPlan,
    units: list[dict[str, Any]] | None = None,
    code_commit: str | None = None,
) -> dict[str, Any]:
    units = pod_units(pod) if units is None else units
    rows = {r for u in units for r in u["rows"]}
    has_surya = any("surya" in r for r in rows)
    return {
        "schema": ASSIGNMENT_SCHEMA,
        "fleet": fleet,
        "pod": f"p{pod.index}",
        "run_name": pod_run_name(fleet, pod.index),
        "code_commit": code_commit,
        "created_utc": hf_channel.iso_ts(),
        "batch_overrides": {r: BATCH_OVERRIDES[r] for r in sorted(rows) if r in BATCH_OVERRIDES},
        "pod_env": dict(SURYA_POD_ENV) if has_surya else {},
        "est_hours": round(pod.hours, 2),
        "phase1": {"units": smoke_units(units)},
        "phase2": {"units": units},
    }


def runtime_model_id(row_key: str, spec: Mapping[str, Any]) -> str:
    """The model_id this row's results/matrices persist under.

    merge_results.expected_model_ids is authoritative when importable (it is
    being edited concurrently, so it is probed lazily and defensively); the
    fallback replicates its rule for the jina mode-suffixed readout rows
    ('<model_id>#<mode>', multi_vector_v2.JinaV4View convention).
    """
    try:  # lazy + defensive: merge_results is in flux
        import merge_results  # noqa: PLC0415

        ids = merge_results.expected_model_ids(dict(spec))
        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str):
            return ids[0]
    except Exception:  # noqa: BLE001 - fall back to the local rule
        pass
    mid = spec["model_id"]
    if spec.get("encode_group") and spec.get("modes"):
        for mode in spec["modes"]:
            if row_key.endswith(f"-{mode}"):
                return f"{mid}#{mode}"
    return mid


# ---------------------------------------------------------------------------
# Plan printing
# ---------------------------------------------------------------------------
def print_plan(fleet: str, pods: list[PodPlan], tasks: list[FleetTask]) -> None:
    total = sum(p.hours for p in pods)
    mean = total / len(pods)
    print(f"=== DocRobust matrix FLEET plan: {len(pods)} pods, fleet '{fleet}' ===")
    print(
        f"\ntasks ({len(tasks)}; pairs colocated per subset-slice; rates are "
        "measured-first, band-low conservative):"
    )
    header = (
        f"  {'task':<26} {'rows':<44} {'grid':<8} {'conds':<6} "
        f"{'rate p/s':<9} {'source':<28} {'total h':<8}"
    )
    print(header + "\n  " + "-" * (len(header) - 2))
    pages_total = sum(default_pages().values())
    for t in sorted(tasks, key=lambda t: -t.hours(pages_total)):
        print(
            f"  {t.key:<26} {'+'.join(t.rows):<44} {t.grid:<8} {t.n_conditions:<6} "
            f"{t.rate:<9.3f} {t.rate_source:<28} {t.hours(pages_total):<8.1f}"
            + (f"  [{t.notes.splitlines()[0][:60]}]" if t.notes else "")
        )

    print(f"\npod assignments (balance: max <= {BALANCE_TOLERANCE:.2f} x mean):")
    for pod in pods:
        units = pod_units(pod)
        smoke_rows = [r for u in smoke_units(units) for r in u["rows"]]
        cost_c = (pod.hours + POD_OVERHEAD_H) * COMMUNITY_USD_H
        cost_s = (pod.hours + POD_OVERHEAD_H) * SECURE_USD_H
        print(
            f"\n  pod p{pod.index}: {pod.hours:.1f} GPU-h embed "
            f"(+{POD_OVERHEAD_H:.0f} h setup) ~ ${cost_c:.0f} Community / "
            f"${cost_s:.0f} Secure   [{pod.hours / mean:.2f} x mean]"
        )
        print(
            f"    smoke (full coverage): {'+'.join(smoke_rows)} x {SMOKE_SUBSET} x "
            f"{list(SMOKE_CONDITIONS)}"
        )
        for u in units:
            marks = []
            if any(r in BATCH_OVERRIDES for r in u["rows"]):
                marks.append(f"batch->{BATCH_OVERRIDES[[r for r in u['rows'] if r in BATCH_OVERRIDES][0]]}")
            if u["encode_groups"]:
                marks.append("encode-groups")
            if u["cpu_parallel"]:
                marks.append("cpu-parallel")
            if u["grid"] == "reduced":
                marks.append("reduced-grid")
            print(
                f"    {u['task']:<26} {len(u['subsets']):>2} subset(s) x "
                f"{len(u['conditions'])} conds  {u['est_hours']:>6.1f} h"
                + (f"  [{', '.join(marks)}]" if marks else "")
            )

    max_pod = max(pods, key=lambda p: p.hours)
    ok = max_pod.hours <= BALANCE_TOLERANCE * mean
    grand = total + POD_OVERHEAD_H * len(pods)
    print(
        f"\nbalance: mean {mean:.1f} h, max p{max_pod.index} {max_pod.hours:.1f} h "
        f"({max_pod.hours / mean:.3f} x mean) -> {'OK' if ok else 'VIOLATED'}"
    )
    print(
        f"totals: {total:.0f} GPU-h embed + {POD_OVERHEAD_H * len(pods):.0f} h setup "
        f"= {grand:.0f} pod-h ~ ${grand * COMMUNITY_USD_H:.0f} Community / "
        f"${grand * SECURE_USD_H:.0f} Secure; wall clock ~ "
        f"{(max_pod.hours + POD_OVERHEAD_H) / 24.0:.1f} days"
    )
    print(
        "notes: nemotron reduced-grid trim + dse/jina/nemotron batch->16 are "
        "assignment-level approved trims (smoke-validated); surya pods export "
        + "/".join(sorted(SURYA_POD_ENV))
        + "; tesseract row is CPU-parallel (GPU idles - candidate overlap)."
    )


# ---------------------------------------------------------------------------
# Fleet state
# ---------------------------------------------------------------------------
#: --state-file override (v1.1 campaigns keep their own state file so a
#: launch never overwrites another fleet's .secrets/fleet_state.json).
_STATE_PATH_OVERRIDE: Path | None = None


def fleet_state_path() -> Path:
    return _STATE_PATH_OVERRIDE if _STATE_PATH_OVERRIDE is not None else FLEET_STATE_PATH


def load_fleet_state(path: Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else fleet_state_path()
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {}


def save_fleet_state(state: dict[str, Any], path: Path | None = None) -> None:
    path = Path(path) if path is not None else fleet_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1), encoding="utf-8")


def resolve_fleet(args) -> str:
    if args.fleet_name:
        return hf_channel.validate_run_name(args.fleet_name)
    state = load_fleet_state()
    if state.get("fleet"):
        return state["fleet"]
    raise SystemExit(f"error: no --fleet-name given and no fleet in {fleet_state_path()}")


def fleet_pod_labels(state: dict[str, Any]) -> list[str]:
    return sorted(state.get("pods", {}), key=lambda p: int(p.lstrip("p") or 0))


def parse_pod_target(target: str, labels: list[str]) -> list[str]:
    if not labels:
        raise SystemExit(f"error: no launched fleet in {fleet_state_path()}")
    if target == "all":
        return labels
    label = target if target.startswith("p") else f"p{target}"
    if label not in labels:
        raise SystemExit(f"error: unknown pod {target!r}; known: {labels}")
    return [label]


# ---------------------------------------------------------------------------
# Launch (Community first, Secure fallback)
# ---------------------------------------------------------------------------
def is_capacity_error(exc: Exception) -> bool:
    status = getattr(exc, "status", None)
    if isinstance(status, int) and status >= 500:
        return True
    text = str(exc).lower()
    return any(s in text for s in ("capacity", "no longer any instances", "not enough"))


def launch_with_fallback(
    create_fn: Callable[..., dict[str, Any]],
    pod_name: str,
    kwargs: dict[str, Any],
    *,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, Any], str]:
    """create_pod COMMUNITY; retry the same payload once on SECURE when the
    failure looks like capacity (5xx / 'no instances'). Anything else raises."""
    try:
        return create_fn(pod_name, **kwargs), kwargs.get("cloud_type", "COMMUNITY")
    except Exception as exc:  # noqa: BLE001 - classified below
        if not is_capacity_error(exc):
            raise
        log(
            f"[fleet] WARNING: Community create failed for {pod_name} "
            f"({type(exc).__name__}: {exc}) - retrying on SECURE"
        )
        secure = dict(kwargs)
        secure["cloud_type"] = "SECURE"
        return create_fn(pod_name, **secure), "SECURE"


def do_launch(args) -> int:
    fleet = args.fleet_name or hf_channel.validate_run_name(
        "mx" + hf_channel.utc_now().strftime("%Y%m%d")
    )
    hf_channel.validate_run_name(fleet)
    tasks = build_tasks(exclude=parse_row_list(args.exclude_rows),
                        only=parse_row_list(args.only_rows))
    pods = partition_fleet(tasks, n_pods=args.pods, tolerance=args.balance_tolerance)
    print_plan(fleet, pods, tasks)

    if args.dry_run:
        head = hf_channel.head_hash()
        print(f"\n[fleet] DRY RUN (code would ship as {hf_channel.code_path_for(head)}):")
        for pod in pods:
            assignment = build_assignment(fleet, pod, code_commit=head)
            print(f"\n--- assignment {assignment['run_name']} ---")
            print(json.dumps(assignment, indent=1))
        return 0

    token = hf_channel.load_token(args.env_file)
    info = hf_channel.upload_code(token=token, allow_dirty=args.allow_dirty,
                                  repo_id=args.repo_id)
    api = hf_channel.get_api(token)

    # Assignments FIRST: a pod that boots before its assignment lands would
    # fail its bootstrap; push order removes the race entirely.
    assignments = {}
    for pod in pods:
        assignment = build_assignment(fleet, pod, code_commit=info["head"])
        run_name = assignment["run_name"]
        hf_channel.push_json(
            run_name, "assignment.json", assignment, api=api, repo_id=args.repo_id,
            commit_message=f"ops: fleet assignment ({run_name})",
        )
        print(f"[fleet] pushed assignment: _ops/runs/{run_name}/assignment.json "
              f"({len(assignment['phase2']['units'])} phase-2 units)")
        assignments[run_name] = assignment

    from docrobust.cloud.runpod_api import RunPodClient  # noqa: PLC0415

    client = RunPodClient()
    launch_state = launch_pod_run.load_state()
    fleet_state: dict[str, Any] = {
        "fleet": fleet,
        "head": info["head"],
        "code_path": info["code_path"],
        "created_utc": hf_channel.iso_ts(),
        "pods": {},
    }
    failures = 0
    for pod in pods:
        run_name = pod_run_name(fleet, pod.index)
        assignment = assignments[run_name]
        extra_env: dict[str, str] = {"DOCROBUST_CODE_COMMIT": info["head"]}
        extra_env.update({k: str(v) for k, v in assignment["pod_env"].items()})
        kwargs = launch_pod_run.build_create_kwargs(
            mode="matrix-fleet", run_name=run_name, code_path=info["code_path"],
            hf_token=token, cloud_type=getattr(args, "cloud", None) or "COMMUNITY", gpu_type_id=args.gpu_type, allowed_cuda_versions=launch_pod_run.parse_allowed_cuda(getattr(args, "allowed_cuda", None)), min_ram_per_gpu=getattr(args, "min_ram_gb", None), data_center_ids=launch_pod_run.parse_allowed_cuda(getattr(args, "data_centers", None)), image=getattr(args, "image", None) or launch_pod_run.DEFAULT_IMAGE,
            volume=args.volume, disk=args.disk, extra_env=extra_env,
            repo_id=args.repo_id,
        )
        pod_name = launch_pod_run.pod_name_for("matrix-fleet", run_name)
        try:
            pod_obj, cloud = launch_with_fallback(client.create_pod, pod_name, kwargs)
        except Exception as exc:  # noqa: BLE001 - keep launching the rest
            print(f"[fleet] ERROR: could not create {pod_name}: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1
            continue
        pod_id = (pod_obj or {}).get("id")
        print(f"[fleet] p{pod.index} created on {cloud}: "
              f"{json.dumps(launch_pod_run.redact_pod(pod_obj))}")
        if not pod_id:
            print(f"[fleet] ERROR: create_pod returned no id for {pod_name}", file=sys.stderr)
            failures += 1
            continue
        fleet_state["pods"][f"p{pod.index}"] = {
            "run_name": run_name, "pod_id": pod_id, "cloud_type": cloud,
        }
        launch_state.setdefault("runs", {})[run_name] = {
            "pod_id": pod_id, "mode": "matrix-fleet",
            "pod_name": pod_name, "code_path": info["code_path"], "head": info["head"],
        }
        launch_state["last_run"] = run_name
        try:
            hf_channel.push_status(
                run_name, "launching",
                detail=f"fleet {fleet} p{pod.index} pod {pod_id} created on {cloud} "
                f"(code {info['head'][:12]})",
                pod_id=pod_id, mode="matrix-fleet", api=api, repo_id=args.repo_id,
            )
        except hf_channel.HfChannelError as exc:
            print(f"[fleet] WARNING: initial status push failed ({exc})")

    launch_pod_run.save_state(launch_state)
    save_fleet_state(fleet_state)
    print(f"\n[fleet] launched {len(fleet_state['pods'])}/{len(pods)} pods "
          f"(state: {fleet_state_path()})")
    print(f"[fleet] next: python scripts/fleet.py --smoke-status; then "
          f"--verify-smoke; then --go all")
    if not fleet_state["pods"]:
        return 1
    if args.no_await_start:
        print("[fleet] start gate SKIPPED (--no-await-start): confirm every pod "
              "shows life yourself before waiting on smoke")
        return 1 if failures else 0
    # Start gate by default: a created pod is only a BILLING promise, not a
    # running one (incident 2026-07-09: matrix-w7 p1 billed >1 h with
    # runtime=None and no heartbeat). Block here until every pod proves life.
    gate_rc = do_await_start(args)
    return gate_rc or (1 if failures else 0)


# ---------------------------------------------------------------------------
# Launch from PRE-PLANNED assignments (v1.1 campaigns; scripts/campaign_plan.py)
#
# The v1.1 campaign planner partitions by (subset, corruption-type) cell
# blocks and writes one docrobust.fleet_assignment.v1 file per pod; this path
# launches exactly those files instead of re-deriving a v1.0 row partition.
# Safety differences from the v1.0 path: an explicit --state-file is REQUIRED
# (a campaign never overwrites another fleet's .secrets/fleet_state.json) and
# an existing state file with pods is refused (fresh run names only); the pod
# bootstrap is content-addressed (_ops/code/pod_bootstrap.<sha12>.sh) so a pod
# that restarts mid-campaign re-fetches the SAME bootstrap it started with and
# the shared _ops/code/pod_bootstrap.sh is never touched; the Secure fallback
# is opt-in (--secure-fallback; Secure costs ~2x).
# ---------------------------------------------------------------------------
def load_assignments_dir(path: Path) -> list[dict[str, Any]]:
    """assignment.<run>.json files of one fleet, ordered p1..pN, validated."""
    files = sorted(Path(path).glob("assignment.*.json"))
    if not files:
        raise SystemExit(f"error: no assignment.*.json files in {path}")
    assignments = []
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        if payload.get("schema") != ASSIGNMENT_SCHEMA:
            raise SystemExit(f"error: {f.name}: schema {payload.get('schema')!r} != {ASSIGNMENT_SCHEMA!r}")
        for key in ("fleet", "pod", "run_name", "phase1", "phase2"):
            if key not in payload:
                raise SystemExit(f"error: {f.name}: missing {key!r}")
        hf_channel.validate_run_name(payload["run_name"])
        if payload["run_name"] != pod_run_name(payload["fleet"], int(str(payload["pod"]).lstrip("p"))):
            raise SystemExit(f"error: {f.name}: run_name {payload['run_name']!r} does not match "
                             f"fleet {payload['fleet']!r} / pod {payload['pod']!r}")
        for phase in (1, 2):
            run_matrix.assignment_units(payload, phase)  # SystemExit(2) on a malformed unit
        assignments.append(payload)
    fleets = {a["fleet"] for a in assignments}
    if len(fleets) != 1:
        raise SystemExit(f"error: {path} mixes fleets {sorted(fleets)}")
    labels = [a["pod"] for a in assignments]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"error: duplicate pod labels in {path}: {labels}")
    return sorted(assignments, key=lambda a: int(str(a["pod"]).lstrip("p")))


def pinned_bootstrap_path(data: bytes) -> str:
    import hashlib  # noqa: PLC0415

    return f"{hf_channel.OPS_CODE_PREFIX}/pod_bootstrap.{hashlib.sha256(data).hexdigest()[:12]}.sh"


def campaign_pod_env(assignment: Mapping[str, Any], head: str,
                     bootstrap_path: str | None) -> dict[str, str]:
    env = {"DOCROBUST_CODE_COMMIT": head}
    env.update({str(k): str(v) for k, v in (assignment.get("pod_env") or {}).items()})
    if bootstrap_path:
        env["DOCROBUST_BOOTSTRAP_PATH"] = bootstrap_path
    return env


def assignments_drift(assignments_dir: Path, commit: str, pods: Sequence[str]) -> list[str]:
    """Assignment files of ``pods`` whose content differs from their copy at
    ``commit`` (missing there counts as drift). A later funding wave must run
    exactly the plan the fleet was launched with."""
    import subprocess  # noqa: PLC0415

    root = Path(assignments_dir).resolve()
    try:
        rel = root.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return [f"{root} is outside the repository"]
    drift = []
    for f in sorted(root.glob("assignment.*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        if payload.get("pod") not in set(pods):
            continue
        res = subprocess.run(["git", "show", f"{commit}:{rel}/{f.name}"], cwd=REPO_ROOT,
                             capture_output=True, check=False)
        if res.returncode != 0 or res.stdout.replace(b"\r\n", b"\n") != f.read_bytes().replace(b"\r\n", b"\n"):
            drift.append(f.name)
    return drift


def stamp_assignment(assignment: Mapping[str, Any], head: str) -> dict[str, Any]:
    stamped = json.loads(json.dumps(assignment))
    stamped["code_commit"] = head
    stamped["created_utc"] = hf_channel.iso_ts()
    return stamped


def print_assignment_summary(assignments: Sequence[Mapping[str, Any]]) -> None:
    print(f"=== {assignments[0]['fleet']}: {len(assignments)} pre-planned pod(s) "
          f"(variant {assignments[0].get('variant', '-')}) ===")
    tot_est = tot_wall = 0.0
    for a in assignments:
        units = a["phase2"]["units"]
        cells = sum(len(u["rows"]) * len(u["subsets"]) * len(u["conditions"]) for u in units)
        tot_est += float(a.get("est_hours") or 0)
        tot_wall += float(a.get("predicted_wall_h") or 0)
        print(f"  {a['run_name']:<14} blocks={','.join(a.get('blocks', [])) or '-'}")
        print(f"      {len(units)} units / {cells} cells, payload {a.get('est_hours')} h, predicted wall "
              f"{a.get('predicted_wall_h')} h, wall budget {a.get('wall_budget_h')} h, smoke "
              f"{len(a['phase1']['units'])} task(s) x {SMOKE_SUBSET}")
    print(f"  total payload {tot_est:.1f} h, predicted pod-hours {tot_wall:.1f} h")


def generated_uploads(assignments: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """{path_in_repo: descriptor} of every generated-corpus tar the pods fetch
    (scripts/generated_corpus.py pack wrote them locally; one per subset)."""
    out: dict[str, dict[str, Any]] = {}
    for a in assignments:
        for subset, desc in (a.get("generated_corpora") or {}).items():
            prev = out.get(desc["path_in_repo"])
            if prev is not None and prev["sha256"] != desc["sha256"]:
                raise SystemExit(f"error: {desc['path_in_repo']} pinned to two different sha256 values")
            out[desc["path_in_repo"]] = {"subset": subset, **desc}
    return out


def check_local_tar(desc: Mapping[str, Any]) -> tuple[Path | None, str]:
    """(path, problem) - the local tar must exist and match the pinned sha256."""
    import hashlib  # noqa: PLC0415

    path = Path(desc["local_tar"])
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        return None, f"local tar {path} missing - run: python scripts/generated_corpus.py pack --subset {desc['subset']}"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != desc["sha256"]:
        return None, f"local tar {path} sha256 {h.hexdigest()[:12]} != pinned {desc['sha256'][:12]}"
    return path, ""


def do_launch_assignments(args) -> int:
    from docrobust.cloud.runpod_api import build_create_pod_payload  # noqa: PLC0415

    assignments = load_assignments_dir(args.assignments_dir)
    fleet = assignments[0]["fleet"]
    if args.fleet_name and args.fleet_name != fleet:
        raise SystemExit(f"error: --fleet-name {args.fleet_name!r} != assignments' fleet {fleet!r}")
    if args.only_pods:
        wanted = [p.strip() if p.strip().startswith("p") else f"p{p.strip()}"
                  for p in args.only_pods.split(",") if p.strip()]
        unknown = sorted(set(wanted) - {a["pod"] for a in assignments})
        if unknown:
            raise SystemExit(f"error: --only-pods {unknown} not in {args.assignments_dir}")
        assignments = [a for a in assignments if a["pod"] in set(wanted)]
    head = hf_channel.head_hash()
    boot_bytes = hf_channel.normalized_bootstrap_bytes()
    boot_path = pinned_bootstrap_path(boot_bytes) if args.pin_bootstrap else None
    print_assignment_summary(assignments)
    state_path = fleet_state_path()
    uploads = generated_uploads(assignments)

    if args.dry_run:
        for path_in_repo, desc in uploads.items():
            local, problem = check_local_tar(desc)
            print(f"[fleet]   generated corpus {desc['subset']}: would upload {local or desc['local_tar']} "
                  f"-> {path_in_repo} ({desc['bytes']:,} bytes) unless already present"
                  + (f"  <- PROBLEM: {problem}" if problem else "  (local tar sha256 verified)"))
        dirty = hf_channel.working_tree_dirty()
        print(f"\n[fleet] DRY RUN - nothing uploaded, no pod created, no state written.")
        print(f"[fleet]   code would ship as {hf_channel.code_path_for(head)} (HEAD {head[:12]}"
              f"{', DIRTY tree: a real launch refuses without --allow-dirty' if dirty else ''})")
        print(f"[fleet]   bootstrap would ship as {boot_path or hf_channel.BOOTSTRAP_PATH_IN_REPO} "
              f"({len(boot_bytes):,} bytes)")
        print(f"[fleet]   state file would be {state_path}"
              + ("" if _STATE_PATH_OVERRIDE is not None else "  <- a real launch REFUSES without --state-file"))
        print(f"[fleet]   Cloud: {getattr(args, 'cloud', None) or 'COMMUNITY'}; Secure fallback: "
              f"{'ON' if args.secure_fallback else 'off'}")
        for a in assignments:
            env = campaign_pod_env(a, head, boot_path)
            kwargs = launch_pod_run.build_create_kwargs(
                mode="matrix-fleet", run_name=a["run_name"], code_path=hf_channel.code_path_for(head),
                hf_token="DRY-RUN-PLACEHOLDER", cloud_type=getattr(args, "cloud", None) or "COMMUNITY", gpu_type_id=args.gpu_type, allowed_cuda_versions=launch_pod_run.parse_allowed_cuda(getattr(args, "allowed_cuda", None)), min_ram_per_gpu=getattr(args, "min_ram_gb", None), data_center_ids=launch_pod_run.parse_allowed_cuda(getattr(args, "data_centers", None)), image=getattr(args, "image", None) or launch_pod_run.DEFAULT_IMAGE,
                volume=args.volume, disk=args.disk, extra_env=env, repo_id=args.repo_id,
            )
            pod_name = launch_pod_run.pod_name_for("matrix-fleet", a["run_name"])
            payload = build_create_pod_payload(pod_name, **kwargs)
            print(f"\n--- create_pod payload {a['run_name']} (redacted) ---")
            print(json.dumps(launch_pod_run.redact_payload(payload), indent=1))
        return 0

    if _STATE_PATH_OVERRIDE is None:
        raise SystemExit("error: --assignments-dir launches need an explicit --state-file (e.g. "
                         f".secrets/fleet_state.{fleet}.json) so no other fleet's state is overwritten")
    existing = load_fleet_state()
    if existing.get("pods") and not args.missing_only:
        raise SystemExit(f"error: {state_path} already records pods for fleet {existing.get('fleet')!r} - "
                         "use a FRESH fleet name and state file (never relaunch into pod-side state), or "
                         "--missing-only to create just the pods that were never created")
    reuse_code: dict[str, str] | None = None
    if args.missing_only:
        if existing.get("fleet") not in (None, fleet):
            raise SystemExit(f"error: {state_path} belongs to fleet {existing.get('fleet')!r}, not {fleet!r}")
        assignments = [a for a in assignments if a["pod"] not in (existing.get("pods") or {})]
        if not assignments:
            print("[fleet] --missing-only: every pod of the fleet already exists - nothing to launch")
            return 0
        if existing.get("head") and existing["head"] != head:
            # A later funding wave (after a top-up): main has moved on, but a
            # fleet must run ONE commit. Reuse the launched code bundle and
            # pinned bootstrap (both already in the ops repo); refuse unless the
            # plan files are byte-identical to the launched commit's.
            if not existing.get("bootstrap_path") or not existing.get("code_path"):
                raise SystemExit(f"error: HEAD {head[:12]} != the fleet's launched code "
                                 f"{str(existing['head'])[:12]} and the fleet has no pinned bootstrap to reuse - "
                                 "a fleet must run one commit")
            drift = assignments_drift(args.assignments_dir, existing["head"], [a["pod"] for a in assignments])
            if drift:
                raise SystemExit(f"error: {drift} differ from the launched commit {str(existing['head'])[:12]} - "
                                 "a later wave must launch the plan the fleet started with")
            reuse_code = {"head": existing["head"], "code_path": existing["code_path"]}
            boot_path = existing["bootstrap_path"]
            print(f"[fleet] --missing-only: HEAD moved to {head[:12]}; the new pods run the fleet's launched code "
                  f"{reuse_code['head'][:12]} and bootstrap {boot_path} (nothing re-uploaded)")
        print(f"[fleet] --missing-only: launching {', '.join(a['pod'] for a in assignments)} "
              "(never created: no pod-side state exists under these run names)")

    local_tars = {}
    for path_in_repo, desc in uploads.items():
        local, problem = check_local_tar(desc)
        if problem:
            raise SystemExit(f"error: generated corpus {desc['subset']}: {problem}")
        local_tars[path_in_repo] = local

    token = hf_channel.load_token(args.env_file)
    api = hf_channel.get_api(token)
    hf_channel.check_ops_repo_writable(api, args.repo_id)  # private ops repo only (risk check 2026-10-17)
    if reuse_code is not None:
        for path_in_repo in (reuse_code["code_path"], boot_path):
            if not api.file_exists(args.repo_id, path_in_repo, repo_type=hf_channel.REPO_TYPE):
                raise SystemExit(f"error: {path_in_repo} is not in {args.repo_id} - cannot reuse the launched code")
        info = reuse_code
    else:
        info = hf_channel.upload_code(token=token, allow_dirty=args.allow_dirty, repo_id=args.repo_id,
                                      include_bootstrap=not args.pin_bootstrap)
    # Generated-subset corpora (Degradis-authored, redistributable pages) go up
    # BEFORE any pod exists: every pod's prebuild fetches and pin-verifies them.
    for path_in_repo, local in local_tars.items():
        if api.file_exists(args.repo_id, path_in_repo, repo_type=hf_channel.REPO_TYPE):
            print(f"[fleet] generated corpus already present: {path_in_repo}")
            continue
        hf_channel._with_retries(  # noqa: SLF001 - same retry policy as upload_code
            lambda: api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                                    repo_id=args.repo_id, repo_type=hf_channel.REPO_TYPE,
                                    commit_message=f"ops: generated corpus for {fleet} ({Path(path_in_repo).name})"),
            what=f"generated corpus upload ({path_in_repo})",
        )
        print(f"[fleet] uploaded generated corpus {path_in_repo}")
    if args.pin_bootstrap and reuse_code is None:
        hf_channel._with_retries(  # noqa: SLF001 - same retry policy as upload_code
            lambda: api.upload_file(path_or_fileobj=boot_bytes, path_in_repo=boot_path,
                                    repo_id=args.repo_id, repo_type=hf_channel.REPO_TYPE,
                                    commit_message=f"ops: pinned pod_bootstrap for {fleet}"),
            what=f"bootstrap upload ({boot_path})",
        )
        print(f"[fleet] uploaded pinned bootstrap {boot_path}")
    stamped = {}
    for a in assignments:
        s = stamp_assignment(a, info["head"])
        hf_channel.push_json(s["run_name"], "assignment.json", s, api=api, repo_id=args.repo_id,
                             commit_message=f"ops: campaign assignment ({s['run_name']})")
        stamped[s["run_name"]] = s
        print(f"[fleet] pushed assignment: _ops/runs/{s['run_name']}/assignment.json")

    from docrobust.cloud.runpod_api import RunPodClient  # noqa: PLC0415

    client = RunPodClient()
    launch_state = launch_pod_run.load_state()
    fleet_state: dict[str, Any] = {"fleet": fleet, "head": info["head"], "code_path": info["code_path"],
                                   "bootstrap_path": boot_path, "created_utc": hf_channel.iso_ts(),
                                   "assignments_dir": str(args.assignments_dir), "pods": {}}
    if args.missing_only and existing.get("pods"):
        fleet_state = existing  # add the new pods next to the running ones
    failures = 0
    for run_name, a in stamped.items():
        kwargs = launch_pod_run.build_create_kwargs(
            mode="matrix-fleet", run_name=run_name, code_path=info["code_path"], hf_token=token,
            cloud_type=getattr(args, "cloud", None) or "COMMUNITY", gpu_type_id=args.gpu_type, allowed_cuda_versions=launch_pod_run.parse_allowed_cuda(getattr(args, "allowed_cuda", None)), min_ram_per_gpu=getattr(args, "min_ram_gb", None), data_center_ids=launch_pod_run.parse_allowed_cuda(getattr(args, "data_centers", None)), image=getattr(args, "image", None) or launch_pod_run.DEFAULT_IMAGE, volume=args.volume, disk=args.disk,
            extra_env=campaign_pod_env(a, info["head"], boot_path), repo_id=args.repo_id,
        )
        pod_name = launch_pod_run.pod_name_for("matrix-fleet", run_name)
        try:
            if args.secure_fallback:
                pod_obj, cloud = launch_with_fallback(client.create_pod, pod_name, kwargs)
            else:
                pod_obj, cloud = client.create_pod(pod_name, **kwargs), kwargs["cloud_type"]
        except Exception as exc:  # noqa: BLE001 - keep launching the rest
            print(f"[fleet] ERROR: could not create {pod_name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1
            continue
        pod_id = (pod_obj or {}).get("id")
        print(f"[fleet] {a['pod']} created on {cloud}: {json.dumps(launch_pod_run.redact_pod(pod_obj))}")
        if not pod_id:
            failures += 1
            continue
        fleet_state["pods"][a["pod"]] = {"run_name": run_name, "pod_id": pod_id, "cloud_type": cloud,
                                         "gpu_type": args.gpu_type, "min_ram_gb": getattr(args, "min_ram_gb", None),
                                         "data_centers": getattr(args, "data_centers", None),
                                         "image": getattr(args, "image", None) or launch_pod_run.DEFAULT_IMAGE}
        launch_state.setdefault("runs", {})[run_name] = {
            "pod_id": pod_id, "mode": "matrix-fleet", "pod_name": pod_name,
            "code_path": info["code_path"], "head": info["head"]}
        launch_state["last_run"] = run_name
        save_fleet_state(fleet_state)  # after EVERY pod: a crash mid-launch keeps what exists
        try:
            hf_channel.push_status(run_name, "launching", detail=f"campaign {fleet} {a['pod']} pod {pod_id} "
                                   f"created on {cloud} (code {info['head'][:12]})", pod_id=pod_id,
                                   mode="matrix-fleet", api=api, repo_id=args.repo_id)
        except hf_channel.HfChannelError as exc:
            print(f"[fleet] WARNING: initial status push failed ({exc})")
    launch_pod_run.save_state(launch_state)
    save_fleet_state(fleet_state)
    print(f"\n[fleet] launched {len(fleet_state['pods'])}/{len(stamped)} pods (state: {state_path})")
    if not fleet_state["pods"]:
        return 1
    if args.no_await_start:
        return 1 if failures else 0
    gate_rc = do_await_start(args)
    return gate_rc or (1 if failures else 0)


# ---------------------------------------------------------------------------
# Start gate (--await-start; run by --launch automatically)
#
# RunPod's create_pod is a promise, not a start: matrix-w7 p1 (2026-07-09)
# sat at desiredStatus=RUNNING with runtime=None and no heartbeat for >1 h,
# billing the whole time, while the fleet looked merely "launching". This
# gate polls until EVERY pod proves its payload is executing (a heartbeat, or
# a pod-side status phase beyond the host-pushed "launching"), and exits loud
# when one does not within the timeout. --replace-failed terminates such a
# pod and relaunches the SAME run name - safe exactly and only because a
# never-started pod has pushed nothing to its _ops run dir.
# ---------------------------------------------------------------------------
START_STARTED = "started"
START_CONTAINER_UP = "container_up_no_signal"
START_NOT_STARTED = "not_started"

#: status phases the HOST pushes; anything else in status.json came from the
#: pod itself and therefore proves the payload is executing.
HOST_PUSHED_PHASES = (None, "launching")


def classify_start(
    pod_obj: Mapping[str, Any] | None,
    status: Mapping[str, Any] | None,
    heartbeat: Mapping[str, Any] | None,
) -> str:
    """Strongest-evidence-first start classification for one pod.

    - any heartbeat, or a status phase beyond ``HOST_PUSHED_PHASES``
      -> ``started`` (both are written by pod-side code; a pod that FAILED
      its smoke still counts as started - the smoke gate owns that verdict);
    - a live container (``runtime`` present) with neither signal
      -> ``container_up_no_signal`` (image pull / bootstrap still warming, or
      bootstrap died before its first push - keep waiting);
    - no ``runtime`` -> ``not_started`` (the p1 failure mode: billing, no
      container).
    """
    if heartbeat is not None:
        return START_STARTED
    if (status or {}).get("phase") not in HOST_PUSHED_PHASES:
        return START_STARTED
    if (pod_obj or {}).get("runtime"):
        return START_CONTAINER_UP
    return START_NOT_STARTED


def replace_never_started_pod(
    label: str,
    state: dict[str, Any],
    args,
    *,
    client,
    api,
    reader: Callable[[str], dict | None],
    log: Callable[[str], None] = print,
) -> bool:
    """Terminate a pod that never showed life and relaunch the SAME run name.

    Refuses (returns False) when the run dir shows ANY pod-side progress -
    then the pod ran at some point, its run dir is not clean, and reusing the
    name could double-write results; that case needs a fresh fleet name
    (relaunch policy, PROJECT_LOG 2026-07-08) and a human decision.
    """
    pod = state["pods"][label]
    run_name = pod["run_name"]
    status = hf_channel.read_status(run_name, reader=reader)
    heartbeat = hf_channel.read_heartbeat(run_name, reader=reader)
    if heartbeat is not None or (status or {}).get("phase") not in HOST_PUSHED_PHASES:
        log(f"[fleet] {label}: NOT replacing - pod-side progress exists "
            f"(phase={(status or {}).get('phase')!r}); reuse would risk "
            "double-writes, needs a human decision")
        return False
    assignment = reader(f"{hf_channel.run_prefix(run_name)}/assignment.json")
    if assignment is None:
        log(f"[fleet] {label}: NOT replacing - assignment.json missing from "
            f"_ops/runs/{run_name}")
        return False
    try:
        client.terminate_pod(pod["pod_id"])
        log(f"[fleet] {label}: terminated never-started pod {pod['pod_id']}")
    except Exception as exc:  # noqa: BLE001 - an already-gone pod must not block
        log(f"[fleet] {label}: terminate_pod({pod['pod_id']}) failed "
            f"({type(exc).__name__}: {exc}); continuing with the relaunch")
    token = hf_channel.load_token(args.env_file)
    # Campaign fleets (launched from --assignments-dir) pin a content-addressed
    # bootstrap; v1.0 fleet states carry no bootstrap_path -> unchanged env.
    extra_env = campaign_pod_env(assignment, state["head"], state.get("bootstrap_path"))
    kwargs = launch_pod_run.build_create_kwargs(
        mode="matrix-fleet", run_name=run_name, code_path=state["code_path"],
        hf_token=token, cloud_type=getattr(args, "cloud", None) or "COMMUNITY", gpu_type_id=args.gpu_type, allowed_cuda_versions=launch_pod_run.parse_allowed_cuda(getattr(args, "allowed_cuda", None)), min_ram_per_gpu=getattr(args, "min_ram_gb", None), data_center_ids=launch_pod_run.parse_allowed_cuda(getattr(args, "data_centers", None)), image=getattr(args, "image", None) or launch_pod_run.DEFAULT_IMAGE,
        volume=args.volume, disk=args.disk, extra_env=extra_env,
        repo_id=args.repo_id,
    )
    pod_name = launch_pod_run.pod_name_for("matrix-fleet", run_name)
    try:
        if state.get("assignments_dir") and not getattr(args, "secure_fallback", False):
            pod_obj, cloud = client.create_pod(pod_name, **kwargs), kwargs["cloud_type"]
        else:
            pod_obj, cloud = launch_with_fallback(
                client.create_pod, pod_name, kwargs, log=log
            )
    except Exception as exc:  # noqa: BLE001 - report, let the gate fail loud
        log(f"[fleet] {label}: replacement create failed "
            f"({type(exc).__name__}: {exc})")
        return False
    pod_id = (pod_obj or {}).get("id")
    if not pod_id:
        log(f"[fleet] {label}: replacement create returned no pod id")
        return False
    state["pods"][label] = {
        "run_name": run_name, "pod_id": pod_id, "cloud_type": cloud,
    }
    save_fleet_state(state)
    launch_state = launch_pod_run.load_state()
    launch_state.setdefault("runs", {})[run_name] = {
        "pod_id": pod_id, "mode": "matrix-fleet", "pod_name": pod_name,
        "code_path": state["code_path"], "head": state["head"],
    }
    launch_pod_run.save_state(launch_state)
    log(f"[fleet] {label}: REPLACED on {cloud} -> pod {pod_id} "
        f"(same run {run_name})")
    try:
        hf_channel.push_status(
            run_name, "launching",
            detail=f"replacement pod {pod_id} created on {cloud} by "
            "--await-start --replace-failed (previous pod never started)",
            pod_id=pod_id, mode="matrix-fleet", api=api, repo_id=args.repo_id,
        )
    except hf_channel.HfChannelError as exc:
        log(f"[fleet] WARNING: replacement status push failed ({exc})")
    return True


def do_await_start(
    args,
    *,
    client=None,
    api=None,
    reader: Callable[[str], dict | None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> int:
    """Block until every fleet pod proves it started; 0 = all alive.

    Exit 1 lists the pods that never showed life within --start-timeout-min
    (with --replace-failed each such pod is terminated + relaunched under the
    same run name once per --max-replacements, and the clock restarts for the
    replacements). Only START evidence is checked here - smoke correctness
    stays with --verify-smoke.
    """
    state = load_fleet_state()
    labels = fleet_pod_labels(state)
    if not labels:
        print(f"error: no launched fleet in {fleet_state_path()}", file=sys.stderr)
        return 2
    if reader is None or api is None:
        api = api or hf_channel.get_api(env_file=args.env_file)
        reader = reader or hf_channel._default_reader(api, args.repo_id)
    if client is None:
        from docrobust.cloud.runpod_api import RunPodClient  # noqa: PLC0415

        client = RunPodClient()

    t0 = monotonic_fn()
    deadline = t0 + args.start_timeout_min * 60.0
    replaced: dict[str, int] = {}
    pending = list(labels)
    print(f"[fleet] start gate: waiting for {len(pending)} pod(s) to prove "
          f"life (timeout {args.start_timeout_min:g} min, poll "
          f"{args.start_poll_s:g}s)")
    while True:
        still_pending: list[str] = []
        for label in pending:
            pod = state["pods"][label]
            run_name = pod["run_name"]
            try:
                pod_obj = client.get_pod(pod["pod_id"])
            except Exception as exc:  # noqa: BLE001 - API blip: retry next sweep
                print(f"[fleet] {label}: get_pod({pod['pod_id']}) failed "
                      f"({type(exc).__name__}: {exc}); retrying next sweep")
                still_pending.append(label)
                continue
            status = hf_channel.read_status(run_name, reader=reader)
            heartbeat = hf_channel.read_heartbeat(run_name, reader=reader)
            verdict = classify_start(pod_obj, status, heartbeat)
            if verdict == START_STARTED:
                print(f"[fleet] {label}: STARTED "
                      f"(phase={(status or {}).get('phase')!r}, "
                      f"heartbeat={'yes' if heartbeat is not None else 'not yet'})")
            else:
                still_pending.append(label)
                print(f"[fleet] {label}: waiting - {verdict} "
                      f"(pod {pod['pod_id']}, "
                      f"desired={(pod_obj or {}).get('desiredStatus')}, "
                      f"{(monotonic_fn() - t0) / 60.0:.1f} min elapsed)")
        pending = still_pending
        if not pending:
            print(f"\n[fleet] START GATE PASSED: all {len(labels)} pods alive - "
                  "next: --smoke-status / --verify-smoke / --go all")
            return 0
        if monotonic_fn() >= deadline:
            if args.replace_failed:
                progressed = False
                for label in list(pending):
                    if replaced.get(label, 0) >= args.max_replacements:
                        continue
                    if replace_never_started_pod(
                        label, state, args, client=client, api=api, reader=reader
                    ):
                        replaced[label] = replaced.get(label, 0) + 1
                        progressed = True
                if progressed:
                    deadline = monotonic_fn() + args.start_timeout_min * 60.0
                    continue
            print(f"\n[fleet] START GATE FAILED: {len(pending)} pod(s) show no "
                  f"life after {args.start_timeout_min:g} min: "
                  f"{', '.join(pending)}", file=sys.stderr)
            print("  runtime=None means the container never came up - it BILLS "
                  "anyway; --terminate it, or rerun with --await-start "
                  "--replace-failed (relaunches the same run name; safe only "
                  "while the pod has pushed nothing)", file=sys.stderr)
            return 1
        sleep_fn(args.start_poll_s)


# ---------------------------------------------------------------------------
# Smoke verification (host side, between the phases)
# ---------------------------------------------------------------------------
def expected_smoke_cells(
    assignment: Mapping[str, Any], specs: Mapping[str, dict[str, Any]]
) -> list[tuple[str, str, str, str]]:
    """(row_key, runtime model_id, subset, condition label) per expected cell."""
    cells = []
    for unit in assignment["phase1"]["units"]:
        for row in unit["rows"]:
            mid = runtime_model_id(row, specs[row])
            for subset in unit["subsets"]:
                for label in unit["conditions"]:
                    cells.append((row, mid, subset, label))
    return cells


def parse_results_rows(text: str) -> tuple[list[dict[str, Any]], int]:
    """(parsed rows, unparseable line count) - torn tails are counted, not fatal."""
    rows, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _commit_matches(stamp_commit: Any, expected: str | None) -> bool:
    """Stamp git_commit vs the shipped code head. Exact match, or the stamp
    is a PREFIX of the head (>= 12 hex: the tarball's short-hash spelling).
    A full-length stamp that diverges after 12 chars is a DIFFERENT commit."""
    if not expected:
        return True  # nothing to compare against (pre-launch fixtures)
    if not isinstance(stamp_commit, str) or len(stamp_commit) < 12:
        return False
    return stamp_commit == expected or expected.startswith(stamp_commit)


def evaluate_smoke(
    pod_label: str,
    cells: list[tuple[str, str, str, str]],
    status: Mapping[str, Any] | None,
    results_rows: list[dict[str, Any]],
    expected_commit: str | None,
    *,
    bad_lines: int = 0,
) -> tuple[list[tuple[str, bool, str]], set[str]]:
    """Pure per-pod verdict logic (I/O-free; fixtures in tests/test_fleet.py).

    Returns ``(checks, pod_ids_seen)`` where checks are (name, ok, detail).
    Cross-pod pod_id distinctness is checked by the caller over all pods.
    """
    checks: list[tuple[str, bool, str]] = []
    phase = (status or {}).get("phase")
    checks.append(
        ("status", phase in SMOKE_OK_PHASES,
         f"phase={phase!r}" + ("" if status else " (no status.json)"))
    )
    checks.append(
        ("results_parse", bool(results_rows) and bad_lines == 0,
         f"{len(results_rows)} rows parsed, {bad_lines} unparseable line(s)")
    )

    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in results_rows:
        index[(row.get("model_id"), row.get("subset"), row.get("condition"))] = row

    missing = [c for c in cells if (c[1], c[2], c[3]) not in index]
    checks.append(
        ("smoke_cells",
         not missing,
         "all expected cells present" if not missing else "missing: "
         + ", ".join(f"{m[0]}/{m[2]}/{m[3]}" for m in missing))
    )

    present = [(c, index[(c[1], c[2], c[3])]) for c in cells if (c[1], c[2], c[3]) in index]
    bad_metrics = [
        f"{c[0]}/{c[3]}"
        for c, row in present
        if not isinstance(row.get("metrics"), dict)
        or not row["metrics"]
        or not all(_finite(v) for v in row["metrics"].values())
    ]
    checks.append(
        ("metrics_finite", not bad_metrics,
         "all metrics finite" if not bad_metrics else "non-finite/missing metrics: "
         + ", ".join(bad_metrics))
    )

    # Value sanity, not just recording sanity (incident 2026-07-09: jina-v4
    # pushed perfectly-recorded rows whose clean nDCG@5 was 0.0395 - the
    # random-guessing rate for the 70-page smoke corpus - while the public
    # leaderboard has it ~0.95; every recording check above passed). Any
    # neural row scoring near-random on CLEAN tabfquad is malfunctioning;
    # OCR-pipeline rows are exempt (legitimately weak on hard subsets).
    weak = [
        f"{c[0]}/{c[2]}: clean nDCG@5={row['metrics']['ndcg@5']:.4f}"
        for c, row in present
        if c[3] == "clean"
        and not c[0].startswith("ocr_")
        and isinstance(row.get("metrics"), dict)
        and _finite(row["metrics"].get("ndcg@5"))
        and row["metrics"]["ndcg@5"] < SMOKE_CLEAN_NDCG_FLOOR
    ]
    checks.append(
        ("clean_sanity", not weak,
         f"clean nDCG@5 above the {SMOKE_CLEAN_NDCG_FLOOR} sanity floor"
         if not weak else "NEAR-RANDOM clean scores (model malfunctioning, "
         "not merely weak): " + "; ".join(weak))
    )

    # CPU-fallback tripwire (w14 p5 incident 2026-07-09: a driver too old for
    # the venv's CUDA build made cuda.is_available() False - the pod produced
    # CORRECT scores at 0.011 pages/s, ~200x slow, silently billing). The
    # slowest healthy GPU smoke rate measured is ~1.5 pages/s (nemotron);
    # SMOKE_MIN_RATE sits 15x under that and 10x above the CPU crawl.
    # OCR rows are exempt (CPU-paced by design).
    slow = [
        f"{c[0]}/{c[3]}: {row['pages_per_second']:.3f} pages/s"
        for c, row in present
        if not c[0].startswith("ocr_")
        and _finite(row.get("pages_per_second"))
        and row["pages_per_second"] < SMOKE_MIN_RATE
    ]
    checks.append(
        ("gpu_rate", not slow,
         f"neural rows above the {SMOKE_MIN_RATE} pages/s floor"
         if not slow else "CPU-FALLBACK-SLOW rows (driver/wheel mismatch?): "
         + "; ".join(slow))
    )

    pod_ids: set[str] = set()
    stamp_problems: list[str] = []
    for c, row in present:
        exe = row.get("execution") or {}
        if exe.get("pod_id"):
            pod_ids.add(str(exe["pod_id"]))
        else:
            stamp_problems.append(f"{c[0]}/{c[3]}: no pod_id")
        if not exe.get("gpu_name"):
            stamp_problems.append(f"{c[0]}/{c[3]}: no gpu_name")
        if not _commit_matches(exe.get("git_commit"), expected_commit):
            stamp_problems.append(
                f"{c[0]}/{c[3]}: git_commit {exe.get('git_commit')!r} != shipped "
                f"{(expected_commit or '')[:12]}"
            )
    checks.append(
        ("stamps", bool(present) and not stamp_problems,
         f"pod_id(s) {sorted(pod_ids)}" if not stamp_problems
         else "; ".join(stamp_problems[:4]))
    )
    return checks, pod_ids


def load_qrels(subset_key: str, corpora_root: Path = CORPORA_ROOT) -> dict[str, dict[str, int]]:
    path = Path(corpora_root) / subset_key / "qrels.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"local qrels missing: {path} (export the corpus first)")
    qrels: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        qrels.setdefault(row["qid"], {})[row["image_id"]] = int(row.get("rel", 1))
    return qrels


def verify_matrix_tarball(
    tar_path: Path,
    cells: list[tuple[str, str, str, str]],
    results_rows: list[dict[str, Any]],
    corpora_root: Path = CORPORA_ROOT,
) -> tuple[bool, str]:
    """Unpack the phase-1 matrices tarball and recompute ONE smoke cell's
    nDCG@5 from the persisted fp16 matrix via the eval stack; it must equal
    the pushed results row's value (both read the same persisted values)."""
    import numpy as np  # noqa: PLC0415
    from docrobust.eval.metrics import ndcg_at_k  # noqa: PLC0415

    index = {
        (r.get("model_id"), r.get("subset"), r.get("condition")): r for r in results_rows
    }
    with tempfile.TemporaryDirectory() as tmp:
        try:
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(tmp, filter="data")
        except (OSError, tarfile.TarError) as exc:
            return False, f"tarball unusable: {type(exc).__name__}: {exc}"
        root = Path(tmp) / "matrices"
        if not root.is_dir():  # tolerate a tarball rooted at the tree itself
            root = Path(tmp)
        for _row_key, mid, subset, label in cells:
            condition = Condition.parse(label)
            if not mat.matrix_exists(root, mid, subset, condition):
                continue
            matrix = mat.load_score_matrix(root, mid, subset, condition)
            if not np.all(np.isfinite(matrix.scores)):
                return False, f"{mid}/{subset}/{label}: non-finite scores in the matrix"
            row = index.get((mid, subset, label))
            if row is None:
                return False, f"{mid}/{subset}/{label}: matrix present but no results row"
            try:
                qrels = load_qrels(subset, corpora_root)
            except FileNotFoundError as exc:
                return False, str(exc)
            _, recomputed = ndcg_at_k(mat.run_from_matrix(matrix), qrels, 5)
            reported = (row.get("metrics") or {}).get("ndcg@5")
            if not _finite(reported) or abs(recomputed - reported) > NDCG_RECOMPUTE_TOL:
                return False, (
                    f"{mid}/{subset}/{label}: recomputed nDCG@5 {recomputed:.6f} != "
                    f"reported {reported!r}"
                )
            return True, (
                f"{mid}/{subset}/{label}: nDCG@5 recomputed {recomputed:.6f} == reported"
            )
    return False, "no expected smoke matrix found in the tarball"


def _downloader(api, repo_id: str = hf_channel.REPO_ID):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from huggingface_hub.utils import EntryNotFoundError  # noqa: PLC0415

    token = getattr(api, "token", None)

    def download(path_in_repo: str) -> Path | None:
        try:
            return Path(
                hf_hub_download(
                    repo_id, path_in_repo, repo_type=hf_channel.REPO_TYPE,
                    token=token, force_download=True,
                )
            )
        except EntryNotFoundError:
            return None

    return download


def do_verify_smoke(args) -> int:
    state = load_fleet_state()
    labels = fleet_pod_labels(state)
    if not labels:
        print(f"error: no launched fleet in {fleet_state_path()}", file=sys.stderr)
        return 2
    specs = model_registry.load_specs()
    api = hf_channel.get_api(env_file=args.env_file)
    reader = hf_channel._default_reader(api, args.repo_id)
    download = _downloader(api, args.repo_id)
    expected_commit = state.get("head")

    all_ok = True
    pod_id_sets: dict[str, set[str]] = {}
    for label in labels:
        run_name = state["pods"][label]["run_name"]
        print(f"\n=== {label} ({run_name}) ===")
        assignment = reader(f"{hf_channel.run_prefix(run_name)}/assignment.json")
        if not assignment:
            print("  FAIL assignment: _ops/runs/<run>/assignment.json missing")
            all_ok = False
            continue
        cells = expected_smoke_cells(assignment, specs)
        status = hf_channel.read_status(run_name, reader=reader)
        results_path = download(hf_channel.results_path(run_name, "results.jsonl"))
        rows, bad = ([], 0)
        if results_path is not None:
            rows, bad = parse_results_rows(results_path.read_text(encoding="utf-8"))
        checks, pod_ids = evaluate_smoke(
            label, cells, status, rows, expected_commit, bad_lines=bad
        )
        if results_path is None:
            checks.insert(1, ("results_file", False, "results/results.jsonl not pushed"))

        tar_path = download(f"{hf_channel.run_prefix(run_name)}/{MATRICES_PHASE1_TARBALL}")
        if tar_path is None:
            checks.append(("matrix_recompute", False,
                           f"{MATRICES_PHASE1_TARBALL} not downloadable"))
        else:
            ok, detail = verify_matrix_tarball(tar_path, cells, rows)
            checks.append(("matrix_recompute", ok, detail))

        pod_id_sets[label] = pod_ids
        pod_ok = all(ok for _, ok, _ in checks)
        for name, ok, detail in checks:
            print(f"  {'PASS' if ok else 'FAIL'} {name}: {detail}")
        print(f"  => {label}: {'PASS' if pod_ok else 'FAIL'}")
        all_ok = all_ok and pod_ok

    # Cross-pod: every pod must have run on its OWN pod (distinct stamps).
    seen: dict[str, str] = {}
    distinct_ok = True
    for label, ids in pod_id_sets.items():
        for pid in ids:
            if pid in seen and seen[pid] != label:
                print(f"\nFAIL pod_distinct: pod_id {pid} appears in both "
                      f"{seen[pid]} and {label}")
                distinct_ok = False
            seen[pid] = label
    if distinct_ok and pod_id_sets:
        print(f"\nPASS pod_distinct: {sum(bool(v) for v in pod_id_sets.values())} pod(s) "
              "with non-overlapping pod_id stamps")
    all_ok = all_ok and distinct_ok

    print(f"\n=== fleet smoke verdict: {'PASS - safe to --go all' if all_ok else 'FAIL'} ===")
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Status / go / stop
# ---------------------------------------------------------------------------
def _print_pod_status(label: str, run_name: str, reader) -> None:
    status = hf_channel.read_status(run_name, reader=reader)
    heartbeat = hf_channel.read_heartbeat(run_name, reader=reader)
    age = hf_channel.heartbeat_age_s(heartbeat)
    stale = hf_channel.heartbeat_is_stale(heartbeat)
    age_txt = "-" if age is None else f"{age / 60.0:.1f} min"
    print(
        f"  {label} ({run_name}): phase={(status or {}).get('phase')} "
        f"rc={(status or {}).get('rc')} detail={(status or {}).get('detail') or '-'}"
    )
    print(
        f"      heartbeat: {age_txt} old"
        + (" [STALE - pod presumed stalled/dead]" if stale else "")
        + f"  disk_free_gb={(heartbeat or {}).get('disk_free_gb')} "
        f"gpu_util={(heartbeat or {}).get('gpu_util')} "
        # log_bytes = the raw run log's byte size (incident 2026-07-08):
        # frozen across two --status calls under fresh heartbeats = stalled
        f"log_bytes={(heartbeat or {}).get('log_bytes')}"
    )


def do_status(args, *, smoke_focus: bool = False) -> int:
    state = load_fleet_state()
    labels = fleet_pod_labels(state)
    if not labels:
        print(f"error: no launched fleet in {fleet_state_path()}", file=sys.stderr)
        return 2
    api = hf_channel.get_api(env_file=args.env_file)
    reader = hf_channel._default_reader(api, args.repo_id)
    print(f"fleet '{state.get('fleet')}' (code {str(state.get('head'))[:12]}):")
    waiting = 0
    for label in labels:
        run_name = state["pods"][label]["run_name"]
        _print_pod_status(label, run_name, reader)
        if smoke_focus:
            status = hf_channel.read_status(run_name, reader=reader)
            phase = (status or {}).get("phase")
            if phase == "phase1_done":
                waiting += 1
                print(f"      smoke: DONE - awaiting go-flag ({go_flag_path(run_name)})")
            elif phase in ("done", "failed"):
                print(f"      smoke: terminal phase {phase!r}")
            else:
                print("      smoke: still running phase 1 (or bootstrapping)")
    if smoke_focus:
        print(f"\n{waiting}/{len(labels)} pods at phase1_done; verify with "
              "--verify-smoke, then release with --go all")
    print("\n(stall check: log_bytes UNCHANGED between two --status calls under "
          "fresh heartbeats = payload stalled; hf_channel.py --watch <run> "
          "tracks it automatically)")
    return 0


def do_go(args) -> int:
    state = load_fleet_state()
    labels = parse_pod_target(args.go, fleet_pod_labels(state))
    api = hf_channel.get_api(env_file=args.env_file)
    for label in labels:
        run_name = state["pods"][label]["run_name"]
        payload = {
            "schema": GO_SCHEMA,
            "ts": hf_channel.iso_ts(),
            "fleet": state.get("fleet"),
            "pod": label,
            "issued_by": "scripts/fleet.py --go",
        }
        hf_channel.push_json(
            run_name, GO_FLAG_NAME, payload, api=api, repo_id=args.repo_id,
            commit_message=f"ops: go-flag ({run_name})",
        )
        print(f"[fleet] GO issued: {go_flag_path(run_name)} "
              f"(pod polls every 60s; phase 2 starts on next poll)")
    return 0


def do_stop(args, *, terminate: bool = False) -> int:
    from docrobust.cloud.runpod_api import RunPodClient  # noqa: PLC0415

    state = load_fleet_state()
    target = args.terminate if terminate else args.stop
    labels = parse_pod_target(target, fleet_pod_labels(state))
    client = RunPodClient()
    rc = 0
    for label in labels:
        pod_id = state["pods"][label]["pod_id"]
        try:
            if terminate:
                client.terminate_pod(pod_id)
                print(f"[fleet] {label}: TERMINATED pod {pod_id} (disks destroyed)")
            else:
                client.stop_pod(pod_id)
                print(f"[fleet] {label}: stop requested for pod {pod_id} "
                      "(volume persists; billing stops)")
        except Exception as exc:  # noqa: BLE001 - keep going over the fleet
            print(f"[fleet] ERROR: {label} ({pod_id}): {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            rc = 1
    return rc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fleet.py", description=__doc__.splitlines()[0], allow_abbrev=False
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true",
                        help="print the balanced 5-pod partition + hours + cost")
    action.add_argument("--launch", action="store_true",
                        help="push assignments + launch the pods (Community->Secure); "
                        "blocks on the start gate unless --no-await-start")
    action.add_argument("--await-start", action="store_true",
                        help="start gate: wait until EVERY pod proves life "
                        "(heartbeat or pod-side status); exit 1 lists dead pods")
    action.add_argument("--smoke-status", action="store_true",
                        help="per-pod phase-1 progress (status + heartbeat)")
    action.add_argument("--verify-smoke", action="store_true",
                        help="pull + verify every pod's phase-1 artifacts (PASS/FAIL)")
    action.add_argument("--go", metavar="POD|all",
                        help="write the go-flag releasing phase 2 (e.g. p3 or all)")
    action.add_argument("--status", action="store_true",
                        help="all pods' status + heartbeat staleness")
    action.add_argument("--stop", metavar="POD|all",
                        help="stop pod(s): volume persists, billing stops")
    action.add_argument("--terminate", metavar="POD|all",
                        help="terminate pod(s) - DESTROYS their disks")
    parser.add_argument("--fleet-name", default=None,
                        help="fleet name -> runs <fleet>-p1..pN (default: remembered "
                        "state, or mx<YYYYMMDD> for --launch)")
    parser.add_argument("--pods", type=int, default=DEFAULT_PODS,
                        help=f"number of pods to partition into (default {DEFAULT_PODS})")
    parser.add_argument("--balance-tolerance", type=float, default=BALANCE_TOLERANCE,
                        help=f"max pod load as a multiple of the mean (default {BALANCE_TOLERANCE})")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="--launch: ship HEAD even if the working tree is dirty")
    parser.add_argument("--dry-run", action="store_true",
                        help="--launch: print assignments only; no uploads, no pods")
    parser.add_argument("--start-timeout-min", type=float, default=20.0,
                        help="start gate: minutes each pod gets to prove life "
                        "(default 20; pods normally heartbeat within ~10)")
    parser.add_argument("--start-poll-s", type=float, default=60.0,
                        help="start gate: seconds between sweeps (default 60; "
                        "each sweep reads status+heartbeat per pending pod)")
    parser.add_argument("--replace-failed", action="store_true",
                        help="start gate: terminate pods that never started and "
                        "relaunch the SAME run name (refused if the pod pushed "
                        "anything; --max-replacements attempts per pod)")
    parser.add_argument("--max-replacements", type=int, default=1,
                        help="start gate: replacement attempts per pod with "
                        "--replace-failed (default 1)")
    parser.add_argument("--no-await-start", action="store_true",
                        help="--launch: skip the automatic start gate (NOT "
                        "recommended - a created pod bills even if its "
                        "container never comes up)")
    parser.add_argument("--gpu-type", default=None)
    parser.add_argument("--cloud", choices=("COMMUNITY", "SECURE"), default="COMMUNITY",
                        help="RunPod cloud for new pods (default COMMUNITY; the v1.0 fleets ran on SECURE). "
                        "--secure-fallback still means: try COMMUNITY first, then SECURE")
    parser.add_argument("--image", default=None,
                        help="container image for new pods (default: launch_pod_run.DEFAULT_IMAGE); recorded per pod "
                        "in the fleet state")
    parser.add_argument("--allowed-cuda", default=None, metavar="V1,V2",
                        help="only hosts whose driver reports one of these CUDA versions, e.g. 12.8,12.9 "
                        "(2026-09-26: CUDA init failed inside the container on 580-driver hosts)")
    parser.add_argument("--data-centers", default=None, metavar="DC1,DC2",
                        help="only create pods in these RunPod data centres (2026-09-28: pods in EUR-IS-2 stalled at "
                        "the pinned pip install)")
    parser.add_argument("--min-ram-gb", type=int, default=None, metavar="GB",
                        help="only hosts with at least this much RAM per GPU (2026-09-27: a D1 pod on a 60 GB host "
                        "ran out of RAM, rc 137)")
    parser.add_argument("--volume", type=int, default=None)
    parser.add_argument("--disk", type=int, default=None)
    parser.add_argument("--env-file", default=None, help="HF token env file override")
    parser.add_argument("--repo-id", default=hf_channel.REPO_ID)
    parser.add_argument("--exclude-rows", default="",
                        help="--plan/--launch: comma-separated row keys to drop from "
                        "this fleet (e.g. a quality-gate-failed row awaiting a fix; "
                        "coverage keeps reporting the gap until a later fleet fills it)")
    parser.add_argument("--only-rows", default="",
                        help="--plan/--launch: comma-separated row keys - run ONLY "
                        "these (the follow-up mini-fleet's flag; encode-group pairs "
                        "must be included whole)")
    parser.add_argument("--assignments-dir", type=Path, default=None,
                        help="--plan/--launch: use the PRE-PLANNED assignment.<run>.json files "
                        "in this directory (scripts/campaign_plan.py) instead of deriving the "
                        "v1.0 row partition; --launch then requires --state-file")
    parser.add_argument("--state-file", type=Path, default=None,
                        help="fleet state file for every command (default "
                        ".secrets/fleet_state.json); campaigns use their own")
    parser.add_argument("--secure-fallback", action="store_true",
                        help="--assignments-dir launches: retry SECURE on a Community capacity "
                        "error (off by default: Secure costs ~2x; the v1.0 path always falls back)")
    parser.add_argument("--pin-bootstrap", action=argparse.BooleanOptionalAction, default=True,
                        help="--assignments-dir launches: ship the bootstrap content-addressed "
                        "(_ops/code/pod_bootstrap.<sha12>.sh; default on)")
    parser.add_argument("--missing-only", action="store_true",
                        help="--assignments-dir launches: create only the pods the state file does "
                        "not record (e.g. after a Community capacity error); same run names, same commit")
    parser.add_argument("--only-pods", default="",
                        help="--assignments-dir launches: create only these pods (e.g. p1,p2 for a staged "
                        "start); the rest follow later with --missing-only")
    return parser


def parse_row_list(raw: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in (raw or "").split(",") if s.strip())


#: Back-compat alias (pre---only-rows name; tests + scratch tooling use it).
parse_excluded_rows = parse_row_list


def main(argv: list[str] | None = None) -> int:
    global _STATE_PATH_OVERRIDE
    args = build_parser().parse_args(argv)
    _STATE_PATH_OVERRIDE = args.state_file
    if args.gpu_type is None:
        from docrobust.cloud.runpod_api import RTX_4090  # noqa: PLC0415

        args.gpu_type = RTX_4090
    try:
        if args.plan:
            if args.assignments_dir is not None:
                print_assignment_summary(load_assignments_dir(args.assignments_dir))
                return 0
            fleet = args.fleet_name or "fleet"
            tasks = build_tasks(exclude=parse_row_list(args.exclude_rows),
                                only=parse_row_list(args.only_rows))
            pods = partition_fleet(tasks, n_pods=args.pods, tolerance=args.balance_tolerance)
            print_plan(fleet, pods, tasks)
            return 0
        if args.launch:
            if args.assignments_dir is not None:
                return do_launch_assignments(args)
            return do_launch(args)
        if args.await_start:
            return do_await_start(args)
        if args.smoke_status:
            return do_status(args, smoke_focus=True)
        if args.verify_smoke:
            return do_verify_smoke(args)
        if args.go:
            return do_go(args)
        if args.status:
            return do_status(args)
        if args.stop:
            return do_stop(args)
        if args.terminate:
            return do_stop(args, terminate=True)
    except hf_channel.HfChannelUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except hf_channel.HfChannelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
