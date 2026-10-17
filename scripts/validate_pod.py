"""W5' pod-validation lifecycle: deploy -> run -> follow -> collect -> stop.

Orchestrates the ONE disposable RunPod RTX 4090 session that gates the W6-8
matrix (the ~$3 W5' remeasure): scripts/pod_validate.sh runs in the pod and
(a) GPU-validates the locally-unvalidatable rows (jina-v4 both rows,
ops-colqwen3, nemo, colpali-v1.3 at full resolution), (b) runs the BLOCKING
Nemo get_scores-vs-score_maxsim equivalence check (nemo_colembed.py
docstring; remote exit 5 on failure), (c) measures real 4090 pages/s for
every row lacking a W5 gate measurement plus the Surya extraction rate in
its isolated venv, and (d) emits /workspace/pod_validation.json, captured
here into results/pod_validation.json for the final ETA derivation.

DETACHED EXECUTION (SSH-drop lesson, 2026-07-08): --run only LAUNCHES.
It ships the repo, uploads pod_validate.sh to /workspace, and starts it -
the script detaches its own payload via setsid+nohup and returns
immediately, so a dropped SSH session can no longer kill the run. The
payload logs to /workspace/pod_validate.log and writes
/workspace/pod_validate.status (running | done <rc> | failed <rc>) on real
completion.

Typical sequence (each step is a separate invocation; NOTHING deploys
implicitly):

  python scripts/validate_pod.py --deploy --wait   # create the pod (~$0.34/h)
  python scripts/validate_pod.py --run --self-stop # ship + upload + DETACHED launch
  python scripts/validate_pod.py --follow          # reconnect-safe tail until done/failed
  python scripts/validate_pod.py --collect         # fetch results JSON (status-aware)
  python scripts/validate_pod.py --terminate       # destroy the pod + disks

All SSH/lifecycle plumbing is IMPORTED from scripts/gate_pod.py (SshTarget,
resolve_ssh_target, ship_repo, build_ssh_cmd, run_streaming, ...): one
implementation, two front-ends. Only the validation-specific pieces live
here - the remote command (VAL_* env + the same fixed --pod-id plumbing),
the status-file polling, the ===POD_VALIDATION_BEGIN/END=== sentinel
parsing, the summary table, and the re-derived matrix ETA (measured rates x
registry pages via the run_matrix plan math). State lives in
.secrets/validate_pod_state.json so the gate pod's state is never clobbered.

Remote exit codes surfaced by --follow / --collect (read from the status
file): 5 = Nemo equivalence FAILED (BLOCKING - the nemo row must not launch
in the matrix); 6 = a stage runner crashed (failed rows are recorded
validated=false in the results JSON).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))  # sibling-script imports: gate_pod, run_matrix

# Reused gate plumbing (do NOT fork: gate_pod.py owns the ssh/lifecycle logic).
import gate_pod  # noqa: E402
from gate_pod import (  # noqa: E402
    _POD_ID_RE,
    _require_ssh_exe,
    build_ssh_cmd,
    collect_pod_env,
    read_benchmark_script,
    redacted_pod,
    resolve_ssh_target,
    run_streaming,
    save_results,
    ship_repo,
    ssh_key_help,
)
from docrobust.cloud.runpod_api import (  # noqa: E402
    DEFAULT_IMAGE,
    RTX_4090,
    RunPodClient,
    RunPodError,
)

DEFAULT_SSH_KEY = REPO_ROOT / ".secrets" / "runpod_ed25519"
STATE_PATH = REPO_ROOT / ".secrets" / "validate_pod_state.json"
VALIDATION_SCRIPT = REPO_ROOT / "scripts" / "pod_validate.sh"
DEFAULT_RESULTS_OUT = REPO_ROOT / "results" / "pod_validation.json"
RUN_LOG = REPO_ROOT / "results" / "pod_validation_run.log"
RESULTS_BEGIN = "===POD_VALIDATION_BEGIN==="
RESULTS_END = "===POD_VALIDATION_END==="
DEFAULT_POD_NAME = "docrobust-validate-w5p"
REMOTE_RESULTS = "/workspace/pod_validation.json"
# Detached-execution contract (scripts/pod_validate.sh launcher/payload split).
REMOTE_SCRIPT = "/workspace/pod_validate.sh"
REMOTE_LOG = "/workspace/pod_validate.log"
REMOTE_STATUS = "/workspace/pod_validate.status"
DEFAULT_POLL_SECONDS = 20.0

# Remote exit codes (scripts/pod_validate.sh contract).
REMOTE_RC_EQUIVALENCE_FAILED = 5
REMOTE_RC_STAGE_CRASHED = 6

# The default-env rows lacking a W5 gate measurement (colqwen2/colqwen2.5
# are gate-proven); nemo + surya run in their own pod stages regardless.
# env=legacy4x rows (jina-v4 pair + tomoro) REMOVED 2026-07-09: this tool's
# venv is the pinned transformers 5.12.1 stack, under which both checkpoints
# are broken (jina silently - random-but-finite embeddings would PASS the
# shape/finiteness checks here); they are validated by the local 4.57.3
# gold-rank checks and the fleet's clean_sanity smoke gate instead.
DEFAULT_ROWS = (
    "colpali-v1.3",
    "colmodernvbert",
    "ops-colqwen3",
    "dse",
    "gme",
    "qwen3_vl_embedding",
)

# Grid sizes used as ETA fallbacks when run_matrix is not importable
# (clean + 12 core x 4 severities; OCR reduced grid clean + 12 x {2,4}).
FULL_GRID_CONDITIONS = 49
REDUCED_GRID_CONDITIONS = 25
DEFAULT_BAND = (3.0, 8.0)  # mirrors run_matrix.DEFAULT_BAND

_ROW_KEY_RE = re.compile(r"[A-Za-z0-9._-]+")
_CONDITION_RE = re.compile(r"clean|[a-z0-9_]+:[0-9]")


# ---------------------------------------------------------------------------
# pure helpers (unit-tested; no I/O beyond what their args imply)
# ---------------------------------------------------------------------------
def remote_validation_command(
    *,
    self_stop: bool = False,
    pod_id: str | None = None,
    n_pages: int | None = None,
    corrupt_pages: int | None = None,
    models: Sequence[str] | None = None,
    condition: str | None = None,
    skip_nemo: bool = False,
) -> str:
    """Remote LAUNCH command: runs the uploaded {REMOTE_SCRIPT} (launch-and-return).

    The script's launcher branch detaches the real payload via setsid+nohup
    and exits immediately, so this command survives being run from a fragile
    SSH session. Same contract as gate_pod.remote_benchmark_command:
    ``pod_id`` travels as an explicit script argument because SSH sessions do
    not inherit RunPod's env (the payload needs it to self-stop AND to stamp
    pod_id into the results JSON); VAL_* overrides travel as an env prefix
    and are inherited by the detached payload. Everything interpolated into
    the shell line is validated against conservative character classes first.
    """
    env_prefix: list[str] = []
    if n_pages is not None:
        env_prefix.append(f"VAL_N_PAGES={int(n_pages)}")
    if corrupt_pages is not None:
        env_prefix.append(f"VAL_CORRUPT_PAGES={int(corrupt_pages)}")
    if models:
        for m in models:
            if not _ROW_KEY_RE.fullmatch(m):
                raise ValueError(f"row key {m!r} is not shell-safe (expected [A-Za-z0-9._-]+)")
        env_prefix.append("VAL_MODELS='" + " ".join(models) + "'")
    if condition is not None:
        if not _CONDITION_RE.fullmatch(condition):
            raise ValueError(
                f"condition {condition!r} is not shell-safe (expected 'clean' or "
                "'<corruption>:<severity>')"
            )
        env_prefix.append(f"VAL_CONDITION={condition}")
    if skip_nemo:
        env_prefix.append("VAL_SKIP_NEMO=1")
    script_args: list[str] = []
    if self_stop:
        script_args.append("--self-stop")
    if pod_id:
        if not _POD_ID_RE.fullmatch(pod_id):
            raise ValueError(f"pod id {pod_id!r} is not shell-safe (expected [A-Za-z0-9_-]+)")
        script_args += ["--pod-id", pod_id]
    cmd = " ".join(env_prefix + ["bash", REMOTE_SCRIPT])
    if script_args:
        cmd += " " + " ".join(script_args)
    return cmd


def read_validation_script() -> bytes:
    """pod_validate.sh bytes, CRLF-normalized (bash chokes on CRLF)."""
    return read_benchmark_script(VALIDATION_SCRIPT)


# ---------------------------------------------------------------------------
# detached-run plumbing: status file + reconnect-safe log following
# ---------------------------------------------------------------------------
def parse_status(text: str | None) -> tuple[str, int | None]:
    """('running'|'done'|'failed'|'missing'|'unknown', rc) from the status file.

    The payload writes 'running' at launch and 'done <rc>' / 'failed <rc>' from
    its EXIT trap (real completion - never SSH death).
    """
    if text is None:
        return "missing", None
    parts = text.split()
    if not parts:
        return "missing", None
    state = parts[0].lower()
    if state not in ("running", "done", "failed", "missing"):
        return "unknown", None
    rc: int | None = None
    if len(parts) > 1:
        try:
            rc = int(parts[1])
        except ValueError:
            rc = None
    return state, rc


def follow_poll_command(offset: int) -> str:
    """One poll: status file (first line, STATUS:-prefixed) + log tail from byte offset."""
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    return (
        f'printf "STATUS:%s\\n" "$(cat {REMOTE_STATUS} 2>/dev/null || echo missing)"; '
        f"tail -c +{offset + 1} {REMOTE_LOG} 2>/dev/null"
    )


def split_follow_output(raw: bytes) -> tuple[str | None, bytes]:
    """(status text, log chunk) from a poll's stdout; (None, b'') if malformed."""
    head, _, rest = raw.partition(b"\n")
    text = head.decode("utf-8", errors="replace")
    if not text.startswith("STATUS:"):
        return None, b""
    return text[len("STATUS:"):].strip(), rest


def follow_remote(
    target: Any,
    ssh_key: Path,
    *,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    runner: Callable[..., Any] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    max_missing_polls: int = 15,
) -> tuple[str, int | None, str]:
    """Tail {REMOTE_LOG} until {REMOTE_STATUS} flips to done/failed.

    RECONNECT-SAFE: every poll is its own short ssh exec, so a dropped
    connection (or pod hiccup) just retries; the byte offset only advances on
    successfully received chunks, so nothing is lost or duplicated. Returns
    (state, rc, captured_log_text) - the capture always starts at byte 0, so
    the sentinel-delimited results block is parseable from it.
    """
    offset = 0
    captured: list[str] = []
    missing = 0
    while True:
        cmd = build_ssh_cmd(
            target, ssh_key, remote_command=follow_poll_command(offset), batch_mode=True
        )
        try:
            proc = runner(cmd, capture_output=True, timeout=180)
            raw = (proc.stdout or b"") if proc.returncode == 0 else None
        except (subprocess.TimeoutExpired, OSError):
            raw = None
        if raw is None:
            print("[validate] follow: ssh poll failed - reconnecting ...", flush=True)
            sleep(poll_seconds)
            continue
        status_text, chunk = split_follow_output(raw)
        if status_text is None:
            print("[validate] follow: malformed poll output - retrying ...", flush=True)
            sleep(poll_seconds)
            continue
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            captured.append(text)
            offset += len(chunk)  # byte offset: tail -c anchors on bytes
        state, rc = parse_status(status_text)
        if state in ("done", "failed"):
            return state, rc, "".join(captured)
        if state == "missing":
            missing += 1
            if missing >= max_missing_polls:
                raise SystemExit(
                    f"no status file at {REMOTE_STATUS} after {missing} polls - "
                    "launch the run first: python scripts/validate_pod.py --run"
                )
        else:
            missing = 0
        sleep(poll_seconds)


def fetch_remote_status(target: Any, ssh_key: Path) -> tuple[str, int | None]:
    """One-shot status-file read (--collect reads this FIRST)."""
    cmd = build_ssh_cmd(
        target, ssh_key,
        remote_command=f"cat {REMOTE_STATUS} 2>/dev/null || echo missing",
        batch_mode=True,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return "unknown", None
    return parse_status(proc.stdout.strip())


def upload_validation_script(target: Any, ssh_key: Path) -> None:
    """Upload pod_validate.sh to {REMOTE_SCRIPT} (CRLF-normalized bytes).

    The launcher re-invokes the UPLOADED file for its detached payload, so
    the payload always matches the local script - even when scripts/ has
    uncommitted edits that `git archive HEAD` (ship_repo) would not carry.
    """
    cmd = build_ssh_cmd(target, ssh_key, remote_command=f"cat > {REMOTE_SCRIPT}", batch_mode=True)
    proc = subprocess.run(cmd, input=read_validation_script(), capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise SystemExit(
            f"failed to upload {REMOTE_SCRIPT}: "
            + proc.stderr.decode("utf-8", errors="replace").strip()
        )
    print(f"[validate] pod_validate.sh uploaded -> {REMOTE_SCRIPT}")


def parse_validation_results(output: str) -> dict[str, Any] | None:
    """Extract the sentinel-delimited results JSON from captured run output."""
    if RESULTS_BEGIN not in output or RESULTS_END not in output:
        return None
    segment = output.split(RESULTS_BEGIN, 1)[1].split(RESULTS_END, 1)[0]
    try:
        return json.loads(segment)
    except ValueError:
        return None


def measured_rates(results: dict[str, Any]) -> dict[str, float]:
    """row_key -> measured clean pages/s, VALIDATED rows only.

    An unvalidated row's rate is never trusted for the ETA (it falls back to
    the gate measurement or the METHODS 4.3 band instead).
    """
    out: dict[str, float] = {}
    for key, row in (results.get("rows") or {}).items():
        rate = row.get("pages_per_s")
        if row.get("validated") and isinstance(rate, (int, float)) and rate > 0:
            out[key] = float(rate)
    return out


def registry_corpus_pages() -> int:
    """Unique registry pages across the v1.0-grid redistributable + loader_only subsets.

    The v1.1 hard-split subsets (registry ``grid="v1.1"``) run on their own
    enlarged grid and are excluded from this v1.0 pod budget.
    """
    from docrobust.data import registry

    return sum(
        spec.approx_corpus_pages
        for spec in registry.SUBSETS.values()
        if spec.tier != "eval_only" and spec.grid == "v1.0"
    )


@dataclass(frozen=True)
class EtaRow:
    """One evaluation unit's ETA line (run_matrix plan math)."""

    row_key: str
    model_id: str
    grid: str
    n_conditions: int
    source: str  # "pod-measured" | "gate-measured" | "band" | "band (assumed)"
    rate_low: float
    rate_high: float
    hours_low: float
    hours_high: float


def derive_eta(
    units: Sequence[tuple[str, str, str]],
    corpus_pages: int,
    pod_rates: dict[str, float],
    gate_rates: dict[str, float],
    bands: dict[str, tuple[float, float]],
    *,
    default_band: tuple[float, float] = DEFAULT_BAND,
    full_conditions: int = FULL_GRID_CONDITIONS,
    reduced_conditions: int = REDUCED_GRID_CONDITIONS,
) -> list[EtaRow]:
    """Per-unit ETA rows from (row_key, model_id, grid) units.

    Rate precedence per unit: W5' pod measurement (keyed by ROW KEY - the
    jina-v4 rows share a model_id but were measured separately) beats the W5
    gate measurement (keyed by model_id) beats the METHODS 4.3 band. Hours =
    corpus_pages * n_conditions / (rate * 3600), exactly the run_matrix
    --plan arithmetic.
    """
    rows: list[EtaRow] = []
    for row_key, model_id, grid in units:
        n_conds = reduced_conditions if grid == "reduced" else full_conditions
        if row_key in pod_rates:
            source, low, high = "pod-measured", pod_rates[row_key], pod_rates[row_key]
        elif model_id in gate_rates:
            source, low, high = "gate-measured", gate_rates[model_id], gate_rates[model_id]
        elif model_id in bands:
            source, (low, high) = "band", bands[model_id]
        else:
            source, (low, high) = "band (assumed)", default_band
        embeddings = corpus_pages * n_conds
        rows.append(
            EtaRow(
                row_key=row_key,
                model_id=model_id,
                grid=grid,
                n_conditions=n_conds,
                source=source,
                rate_low=low,
                rate_high=high,
                hours_low=embeddings / (high * 3600.0),
                hours_high=embeddings / (low * 3600.0),
            )
        )
    return rows


def eta_totals(rows: Sequence[EtaRow]) -> tuple[float, float]:
    return sum(r.hours_low for r in rows), sum(r.hours_high for r in rows)


# ---------------------------------------------------------------------------
# state (SEPARATE from the gate pod's: .secrets/validate_pod_state.json)
# ---------------------------------------------------------------------------
def load_state() -> dict[str, Any]:
    if STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=1), encoding="utf-8")


def resolve_pod_id(args: argparse.Namespace) -> str:
    if args.pod_id:
        return args.pod_id
    pod_id = load_state().get("pod_id")
    if not pod_id:
        raise SystemExit(
            "no pod id: run --deploy first or pass --pod-id "
            "(state: .secrets/validate_pod_state.json)"
        )
    return pod_id


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_summary(results: dict[str, Any]) -> None:
    env = results.get("env") or {}
    print("\n=== W5' pod validation summary ===")
    print(
        f"gpu: {env.get('gpu_name')}  torch: {env.get('torch')}  "
        f"transformers: {env.get('transformers')}  pages: {results.get('n_pages')}  "
        f"corrupted: {results.get('n_corrupt_pages')} @ {results.get('condition')}"
    )
    stage_rc = results.get("stage_rc") or {}
    crashed = {k: v for k, v in stage_rc.items() if v}
    if crashed:
        print(f"stage crashes: {crashed} (rows recorded validated=false)")
    eq = results.get("nemo_equivalence") or {}
    if eq.get("passed"):
        print(
            f"nemo equivalence: PASSED (max_rel_diff={eq.get('max_rel_diff')} "
            f"<= tol={eq.get('tolerance')})"
        )
    else:
        print(
            "nemo equivalence: FAILED/MISSING - the nemo row is BLOCKED "
            f"({json.dumps(eq)[:160]})"
        )
    header = f"{'row':<20} {'batch':>5} {'pages/s':>9} {'vram GB':>8} {'valid':<6} notes"
    print(header)
    print("-" * len(header))
    for key, row in (results.get("rows") or {}).items():
        batch = row.get("batch")
        rate = row.get("pages_per_s")
        vram = row.get("vram_peak_gb")
        flag = "OK" if row.get("validated") else "FAIL"
        notes = str(row.get("notes") or "")[:70]
        print(
            f"{key:<20} {str(batch if batch is not None else '?'):>5} "
            f"{str(rate if rate is not None else '?'):>9} "
            f"{str(vram if vram is not None else '?'):>8} {flag:<6} {notes}"
        )
    n_ok = sum(1 for r in (results.get("rows") or {}).values() if r.get("validated"))
    print(f"rows validated: {n_ok}/{len(results.get('rows') or {})}")


def _assemble_plan_inputs(gate_results_path: Path):
    """(units, bands, default_band, gate_rates, n_full, n_reduced) via run_matrix.

    Imports the sibling run_matrix script + the full wrapper-module registry;
    callers guard with try/except so a partial local stack degrades to a
    warning instead of killing the summary.
    """
    import run_matrix  # sibling script; SCRIPTS_DIR is on sys.path

    from docrobust.retrieval import models as model_registry

    specs = model_registry.load_specs()
    units = [
        (key, spec["model_id"], spec.get("grid", "full"))
        for key, spec, _mode in run_matrix.unit_list(specs)
    ]
    return (
        units,
        dict(run_matrix.FALLBACK_BANDS),
        tuple(run_matrix.DEFAULT_BAND),
        run_matrix.load_gate_rates(Path(gate_results_path)),
        len(run_matrix.full_grid(False)),
        len(run_matrix.reduced_grid(False)),
    )


def print_matrix_eta(results: dict[str, Any], gate_results_path: Path) -> None:
    """Re-derived total matrix ETA: measured rates x registry pages."""
    pod_rates = measured_rates(results)
    try:
        units, bands, default_band, gate_rates, n_full, n_reduced = _assemble_plan_inputs(
            gate_results_path
        )
        corpus_pages = registry_corpus_pages()
    except Exception as exc:  # noqa: BLE001 - a partial local stack degrades gracefully
        print(
            f"\n[validate] ETA derivation unavailable ({type(exc).__name__}: {exc}); "
            "re-run where the wrapper modules import (or use scripts/run_matrix.py --plan)"
        )
        return
    rows = derive_eta(
        units, corpus_pages, pod_rates, gate_rates, bands,
        default_band=default_band, full_conditions=n_full, reduced_conditions=n_reduced,
    )
    print("\n=== re-derived matrix ETA (W5' measured rates x registry pages) ===")
    print(
        f"basis: {corpus_pages:,} unique registry pages (redistributable + loader_only) "
        f"x {n_full} conditions (reduced grid {n_reduced} for OCR rows); "
        "hours = pages * conditions / (rate * 3600)"
    )
    header = f"{'row':<20} {'conds':>5} {'rate p/s':<24} {'ETA h':<12}"
    print(header)
    print("-" * len(header))
    for r in rows:
        rate_text = (
            f"{r.rate_low:.2f} ({r.source})"
            if r.rate_low == r.rate_high
            else f"{r.rate_low:.1f}-{r.rate_high:.1f} ({r.source})"
        )
        eta_text = (
            f"{r.hours_low:.1f}"
            if r.rate_low == r.rate_high
            else f"{r.hours_low:.1f}-{r.hours_high:.1f}"
        )
        print(f"{r.row_key:<20} {r.n_conditions:>5} {rate_text:<24} {eta_text:<12}")
    low, high = eta_totals(rows)
    print(f"TOTAL: {low:.0f}-{high:.0f} GPU-h across {len(rows)} evaluation units")
    surya = (results.get("rows") or {}).get("surya_extraction") or {}
    if surya.get("pages_per_s"):
        print(
            f"(surya extraction measured at {surya['pages_per_s']} pages/s in its "
            "isolated venv - OCR-row wall-clock adds extraction time on top of the "
            "banded scoring rates above)"
        )
    unmeasured = [r.row_key for r in rows if r.source not in ("pod-measured", "gate-measured")]
    if unmeasured:
        print(f"still banded (no measurement): {unmeasured}")


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------
def cmd_deploy(args: argparse.Namespace) -> int:
    client = RunPodClient()
    env = collect_pod_env()
    print(
        f"[validate] creating pod name={args.name!r} gpu={args.gpu_type!r} "
        f"cloud={args.cloud_type} image={args.image}"
    )
    pod = client.create_pod(
        args.name,
        image_name=args.image,
        gpu_type_id=args.gpu_type,
        cloud_type=args.cloud_type,
        container_disk_in_gb=args.container_disk,
        volume_in_gb=args.volume,
        env=env or None,
        # Same rationale as gate_pod.cmd_deploy: expose sshd + request a
        # public IP so the direct-TCP fallback is available.
        ports=["22/tcp"],
        support_public_ip=True,
    )
    pod_id = pod.get("id")
    print(
        f"[validate] pod created: id={pod_id} status={pod.get('desiredStatus')} "
        f"costPerHr={pod.get('costPerHr')}"
    )
    save_state(
        {
            "pod_id": pod_id,
            "name": args.name,
            "image": args.image,
            "cloud_type": args.cloud_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    print(f"[validate] pod id saved -> {STATE_PATH}")
    if args.wait:
        print("[validate] waiting for RUNNING ...")
        client.wait_for_running(
            pod_id, on_poll=lambda p: print(f"  status={p.get('desiredStatus')}", flush=True)
        )
        print("[validate] pod RUNNING (image pull may still be in progress; "
              "--run retries ssh while it settles)")
    print("next: python scripts/validate_pod.py --run [--self-stop]")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    pod = RunPodClient().get_pod(resolve_pod_id(args))
    print(json.dumps(redacted_pod(pod), indent=1))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """LAUNCH-AND-RETURN: ship + upload + start the detached run, then exit.

    The work itself survives SSH loss (pod_validate.sh detaches its payload
    via setsid+nohup); progress is watched with --follow and results are
    fetched with --collect.
    """
    _require_ssh_exe()
    pod_id = resolve_pod_id(args)
    ssh_key = Path(args.ssh_key)
    if not ssh_key.is_file():
        raise SystemExit(f"ssh private key not found: {ssh_key}")

    target = resolve_ssh_target(RunPodClient(), pod_id, ssh_key)
    ship_repo(target, ssh_key)
    upload_validation_script(target, ssh_key)

    remote = remote_validation_command(
        self_stop=args.self_stop,
        pod_id=pod_id,  # SSH sessions lack RunPod env; the script needs the id explicitly
        n_pages=args.n_pages,
        corrupt_pages=args.corrupt_pages,
        models=args.models,
        condition=args.condition,
        skip_nemo=args.skip_nemo,
    )
    print(f"[validate] launching DETACHED validation (remote: {remote!r})")
    if args.self_stop:
        print(
            "[validate] --self-stop: the pod stops itself when the DETACHED payload "
            "exits (real completion - not SSH death)"
        )
    rc, _output = run_streaming(
        build_ssh_cmd(target, ssh_key, remote_command=remote), stdin_bytes=None
    )
    if rc != 0:
        print(f"[validate] launch failed (rc={rc}); nothing is running")
        return 4
    print("[validate] launch OK - the run now survives SSH loss")
    print("[validate] follow:  python scripts/validate_pod.py --follow")
    print("[validate] collect: python scripts/validate_pod.py --collect   (once status=done/failed)")
    return 0


def cmd_follow(args: argparse.Namespace) -> int:
    """Reconnect-safe tail of the detached run; exits when the status file flips."""
    _require_ssh_exe()
    pod_id = resolve_pod_id(args)
    ssh_key = Path(args.ssh_key)
    target = resolve_ssh_target(RunPodClient(), pod_id, ssh_key)
    print(
        f"[validate] following {REMOTE_LOG} (poll {args.poll_seconds:g}s; Ctrl-C "
        "detaches - the pod run keeps going)"
    )
    state, remote_rc, output = follow_remote(target, ssh_key, poll_seconds=args.poll_seconds)
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    RUN_LOG.write_text(output, encoding="utf-8")
    print(f"\n[validate] run finished: status={state} rc={remote_rc}; full log -> {RUN_LOG}")

    results = parse_validation_results(output)
    if results is not None:
        save_results(results, Path(args.out))
        print_summary(results)
        print_matrix_eta(results, Path(args.gate_results))
    else:
        print(
            "[validate] no results block in the log; if the run reached the merge "
            "step, fetch with: python scripts/validate_pod.py --collect"
        )
    if remote_rc == REMOTE_RC_EQUIVALENCE_FAILED:
        print(
            "[validate] BLOCKING: Nemo equivalence check FAILED on the pod (rc=5) - "
            "the nemo row must NOT launch in the matrix until resolved"
        )
        return 5
    if state != "done" or remote_rc != 0:
        print(f"[validate] remote validation exited rc={remote_rc}")
        return 4
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    _require_ssh_exe()
    pod_id = resolve_pod_id(args)
    ssh_key = Path(args.ssh_key)
    target = resolve_ssh_target(RunPodClient(), pod_id, ssh_key)
    # Status FIRST: results are only trustworthy once the detached payload
    # finished (a mid-run pod_validation.json is a stale checkpoint).
    state, remote_rc = fetch_remote_status(target, ssh_key)
    if state == "running":
        print(
            "[validate] run still in progress (status=running) - watch it with: "
            "python scripts/validate_pod.py --follow"
        )
        return 3
    if state == "missing":
        print(
            f"[validate] WARNING: no status file at {REMOTE_STATUS} (pre-detach run "
            "or never launched); trying to fetch results anyway"
        )
    elif state == "failed":
        print(f"[validate] status=failed rc={remote_rc} - fetching whatever was merged")
    cmd = build_ssh_cmd(target, ssh_key, remote_command=f"cat {REMOTE_RESULTS}", batch_mode=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print(proc.stderr.strip())
        print(
            "[validate] collect failed. If the pod self-stopped, start it again first "
            "(python scripts/validate_pod.py --start) - results live on the /workspace "
            "volume and survive a stop. If ssh keeps failing:"
        )
        print(ssh_key_help(ssh_key))
        return 3
    try:
        results = json.loads(proc.stdout)
    except ValueError:
        print("[validate] pod returned unparseable JSON; raw output follows:")
        print(proc.stdout[:2000])
        return 4
    save_results(results, Path(args.out))
    print_summary(results)
    print_matrix_eta(results, Path(args.gate_results))
    if remote_rc == REMOTE_RC_EQUIVALENCE_FAILED:
        print(
            "[validate] BLOCKING: Nemo equivalence check FAILED on the pod (rc=5) - "
            "the nemo row must NOT launch in the matrix until resolved"
        )
        return 5
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    pod_id = resolve_pod_id(args)
    RunPodClient().start_pod(pod_id)
    print(f"[validate] start requested for {pod_id}. NOTE (Community Cloud): the host's "
          "GPU may be unavailable after a stop; --status shows the outcome.")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    pod_id = resolve_pod_id(args)
    RunPodClient().stop_pod(pod_id)
    print(f"[validate] stop requested for {pod_id} (GPU billing ends; /workspace volume "
          "still bills ~$0.20/GB/mo until --terminate)")
    return 0


def cmd_terminate(args: argparse.Namespace) -> int:
    pod_id = resolve_pod_id(args)
    RunPodClient().terminate_pod(pod_id)
    print(f"[validate] pod {pod_id} terminated (disks destroyed)")
    state = load_state()
    if state.get("pod_id") == pod_id:
        state["terminated_at"] = datetime.now(timezone.utc).isoformat()
        save_state(state)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--deploy", action="store_true", help="create the validation pod (nothing else)")
    action.add_argument("--status", action="store_true", help="show pod status (env redacted)")
    action.add_argument(
        "--run", action="store_true",
        help="ship repo + upload pod_validate.sh + LAUNCH the detached run (returns "
        "immediately; the run survives SSH loss - watch with --follow)",
    )
    action.add_argument(
        "--follow", action="store_true",
        help=f"reconnect-safe tail of {REMOTE_LOG}; exits when {REMOTE_STATUS} "
        "says done/failed",
    )
    action.add_argument("--collect", action="store_true",
                        help=f"fetch {REMOTE_RESULTS} (reads {REMOTE_STATUS} first)")
    action.add_argument("--start", action="store_true", help="start a stopped pod (to --collect)")
    action.add_argument("--stop", action="store_true", help="stop the pod (billing off)")
    action.add_argument("--terminate", action="store_true", help="terminate the pod (destroys disks)")

    parser.add_argument("--pod-id", default=None, help="override the remembered pod id")
    parser.add_argument("--name", default=DEFAULT_POD_NAME, help="pod name for --deploy")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="container image for --deploy")
    parser.add_argument("--gpu-type", default=RTX_4090, help="gpuTypeId for --deploy")
    parser.add_argument(
        "--cloud-type", default="COMMUNITY", choices=["COMMUNITY", "SECURE"],
        help="cloud tier for --deploy (default: COMMUNITY ~$0.34/h)",
    )
    parser.add_argument(
        "--container-disk", type=int, default=60,
        help="containerDiskInGb (pip stacks + scratch)",
    )
    parser.add_argument(
        "--volume", type=int, default=80,
        help="volumeInGb at /workspace (HF_HOME: ~50 GB of checkpoints across the 10 rows)",
    )
    parser.add_argument("--wait", action="store_true", help="with --deploy: poll until RUNNING")
    parser.add_argument("--self-stop", action="store_true",
                        help="with --run: pod stops itself when validation exits (even on failure)")
    parser.add_argument("--n-pages", type=int, default=None, help="with --run: override VAL_N_PAGES")
    parser.add_argument("--corrupt-pages", type=int, default=None,
                        help="with --run: override VAL_CORRUPT_PAGES")
    parser.add_argument(
        "--models", nargs="+", default=None,
        help=f"with --run: override the default-env row list (default: {' '.join(DEFAULT_ROWS)})",
    )
    parser.add_argument("--condition", default=None,
                        help="with --run: override VAL_CONDITION (e.g. defocus_blur:2)")
    parser.add_argument(
        "--skip-nemo", action="store_true",
        help="with --run: set VAL_SKIP_NEMO=1 (skip the nemo stage AND its blocking "
        "equivalence gate - for when the nemo row's DROP decision lands)",
    )
    parser.add_argument(
        "--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS,
        help="with --follow: seconds between reconnect-safe log polls",
    )
    parser.add_argument("--ssh-key", default=str(DEFAULT_SSH_KEY), help="ssh private key path")
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_OUT), help="local results JSON path")
    parser.add_argument(
        "--gate-results", default=str(REPO_ROOT / "results" / "gate_results.json"),
        help="W5 gate results JSON (rate source for rows the validation did not measure)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")  # Windows console safety
    except Exception:
        pass
    args = build_parser().parse_args(argv)
    try:
        if args.deploy:
            return cmd_deploy(args)
        if args.status:
            return cmd_status(args)
        if args.run:
            return cmd_run(args)
        if args.follow:
            return cmd_follow(args)
        if args.collect:
            return cmd_collect(args)
        if args.start:
            return cmd_start(args)
        if args.stop:
            return cmd_stop(args)
        if args.terminate:
            return cmd_terminate(args)
    except RunPodError as err:
        print(f"[validate] RunPod API error: {err}")
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
