"""HF-based control/telemetry channel for SSH-free pod runs (library + CLI).

SSH access to RunPod pods has been unreliable (proxy auth, flaky direct-TCP
port mappings, API 500s), so pod control and telemetry flow through the
PRIVATE HF ops repo named by ``DEGRADIS_OPS_REPO`` (or ``--repo-id``; there is no default)
instead: the host uploads a code tarball, the pod (scripts/pod_bootstrap.sh,
launched by scripts/launch_pod_run.py) downloads it, pushes status /
heartbeat / result files back, and the host watches those files. No inbound
connection to the pod is ever needed.

Repo layout (everything under ``_ops/`` - away from the dataset shards):

    _ops/code/<shorthash>.tar.gz    ``git archive HEAD`` code tarball
    _ops/code/pod_bootstrap.sh      pod-side bootstrap (LF-normalized)
    _ops/runs/<run>/status.json     {schema, run_name, phase, ts, detail, rc,
                                    pod_id, mode}; phase: launching |
                                    bootstrap | setup | running | pushing |
                                    done | failed
    _ops/runs/<run>/heartbeat.json  {schema, ts, disk_free_gb, gpu_util,
                                    last_log_tail, log_bytes} every ~5 min
                                    (pod-side; log_bytes = raw log size, the
                                    cheap growth indicator - frozen size at
                                    fresh ts = stall, incident 2026-07-08)
    _ops/runs/<run>/results/...     results.jsonl / pod_validation.json /
                                    matrices_*.tar.gz / run_log_tail.txt

Host-side CLI::

    python scripts/hf_channel.py --upload-code [--allow-dirty]
    python scripts/hf_channel.py --status <run>
    python scripts/hf_channel.py --watch <run> [--interval 120] [--strict-stall]

``--watch`` prints status/heartbeat changes, exits 0 on phase=done, 3 on
phase=failed, and WARNS while the heartbeat is >15 min stale - the stall
detector that replaces SSH probing. It ALSO tracks heartbeat log_bytes
between polls: a FRESH heartbeat whose log_bytes stays frozen across >= 3
consecutive polls (or >= 15 min) gets a loud "STALLED?" warning (incident
2026-07-08: fresh timestamps hid a rate-limited crawl for 45 min);
``--strict-stall`` turns that warning into exit code 5. ``--status`` prints
log_bytes at the top level so a human can compare two one-shot calls.

Pod-side CLI (used by pod_bootstrap.sh and the DOCROBUST_HF_RUN hooks in
matrix_pod.sh / pod_validate.sh; needs only huggingface_hub + stdlib, no
docrobust import)::

    python scripts/hf_channel.py --push-status <run> --phase running [--detail D] [--rc N]
    python scripts/hf_channel.py --push-file <run> --path <local> [--dest results/name]
    python scripts/hf_channel.py --push-heartbeat <run> [--log /workspace/heartbeat_tail.txt]
                                 [--raw-log /workspace/pod_run.log]

Token: ``HF_TOKEN`` from the environment first, else ``.secrets/hf.env``
(same contract as upload_release.py; ``DOCROBUST_HF_ENV`` overrides the
path, ``--env-file`` overrides both). The token value is never printed.

Write guard (risk check 2026-10-17): every write (code upload, status, heartbeat,
result file) is refused unless the target repo is named, is not one of the
dataset repos that are or will become public (``DATASET_REPO_IDS``), and is
private on the hub (checked once per process). Reads of old runs still work.

Exit codes: 0 = success / phase=done; 1 = upload/push error; 2 = usage or
preflight error (missing token, dirty tree, bad run name); 3 = --watch saw
phase=failed; 4 = --watch hit --max-polls without a terminal phase; 5 =
--watch --strict-stall saw fresh heartbeats with frozen log_bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# The private ops channel. v1.0 and v1.1 pods used the staging dataset repo; that repo is (or is
# renamed to) the dataset repo that becomes public, so there is no default any more: set
# DEGRADIS_OPS_REPO (or pass --repo-id) to a PRIVATE repo. Writes check it (check_ops_repo_writable).
REPO_ID = os.environ.get("DEGRADIS_OPS_REPO", "")
#: Dataset repos that are or will become public: never a target for ops writes (the staging id, its
#: planned new name, and DEGRADIS_HF_ID when set).
DATASET_REPO_IDS = frozenset(
    {"utkarsh-lal/docrobust-corrupted-core", "utkarsh-lal/degradis"}
    | ({os.environ["DEGRADIS_HF_ID"]} if os.environ.get("DEGRADIS_HF_ID") else set())
)
REPO_TYPE = "dataset"
OPS_CODE_PREFIX = "_ops/code"
OPS_RUNS_PREFIX = "_ops/runs"
BOOTSTRAP_PATH_IN_REPO = f"{OPS_CODE_PREFIX}/pod_bootstrap.sh"

STATUS_SCHEMA = "docrobust.pod_run_status.v1"
HEARTBEAT_SCHEMA = "docrobust.pod_run_heartbeat.v1"
#: Pod-side heartbeat cadence (pod_bootstrap.sh sleeps this between pushes).
HEARTBEAT_INTERVAL_S = 300
#: Host-side stall alarm: heartbeat older than this = the pod is presumed
#: stalled/dead (3 missed beats). This replaces SSH liveness probing.
HEARTBEAT_STALE_S = 900
#: Host-side PAYLOAD stall alarm (incident 2026-07-08): a heartbeat can stay
#: FRESH while the payload crawls under a rate limit - the tell is log_bytes
#: freezing. --watch alarms when a fresh heartbeat's log_bytes is unchanged
#: across this many consecutive polls, or for this long, whichever first.
STALL_UNCHANGED_POLLS = 3
STALL_UNCHANGED_S = 900.0
#: --watch --strict-stall exit code when the log_bytes stall alarm fires.
EXIT_STALLED = 5
LOG_TAIL_LINES = 30

#: phase -> --watch exit code.
TERMINAL_PHASES = {"done": 0, "failed": 3}

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = _REPO_ROOT / ".secrets" / "hf.env"
ENV_FILE_OVERRIDE_VAR = "DOCROBUST_HF_ENV"

#: Run names become HF path components + shell-interpolated env values.
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class HfChannelError(RuntimeError):
    """Upload/push/read failure. Never contains the token."""


class HfChannelUsageError(HfChannelError):
    """Preflight/usage failure (missing token, dirty tree, bad run name)."""


# --------------------------------------------------------------------------- token
def load_token(env_file: str | Path | None = None) -> str:
    """Resolve the HF token (env first, then .secrets/hf.env). Never printed."""
    tok = os.environ.get("HF_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    path = Path(env_file) if env_file else Path(
        os.environ.get(ENV_FILE_OVERRIDE_VAR, str(DEFAULT_ENV_FILE))
    )
    if not path.is_file():
        raise HfChannelUsageError(
            f"HF token not found: {path} does not exist and $HF_TOKEN is unset "
            f"(set {ENV_FILE_OVERRIDE_VAR} or pass --env-file)"
        )
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("HF_TOKEN="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    raise HfChannelUsageError(f"no HF_TOKEN=... line in {path}")


def get_api(token: str | None = None, env_file: str | Path | None = None):
    from huggingface_hub import HfApi

    return HfApi(token=token or load_token(env_file))


_CONFIRMED_PRIVATE: set[str] = set()


def resolve_repo_id(repo_id: str | None) -> str:
    """``repo_id`` or the module's ``REPO_ID``; refuses when neither names a repo."""
    rid = repo_id or REPO_ID
    if not rid:
        raise HfChannelUsageError(
            "no ops repo: set DEGRADIS_OPS_REPO (or pass --repo-id) to the PRIVATE ops repo")
    return rid


def check_ops_repo_writable(api, repo_id: str | None) -> str:
    """Return the repo id if ops data may be written there; refuse otherwise.

    Refused: no repo named; a dataset repo that is or will become public
    (``DATASET_REPO_IDS``); a repo the hub does not report as private. The hub
    check runs once per process and repo."""
    rid = resolve_repo_id(repo_id)
    if rid in DATASET_REPO_IDS:
        raise HfChannelUsageError(
            f"refusing to write ops data to {rid}: it is a dataset repo that is or will become "
            "public; use a separate PRIVATE ops repo (DEGRADIS_OPS_REPO)")
    if rid in _CONFIRMED_PRIVATE:
        return rid
    try:
        info = api.repo_info(rid, repo_type=REPO_TYPE)
    except Exception as exc:  # noqa: BLE001 - hub raises many shapes
        raise HfChannelError(f"cannot confirm that {rid} is private: {type(exc).__name__}") from None
    if getattr(info, "private", None) is not True:
        raise HfChannelUsageError(f"refusing to write ops data to {rid}: the repo is not private")
    _CONFIRMED_PRIVATE.add(rid)
    return rid


# --------------------------------------------------------------------------- paths
def validate_run_name(run_name: str) -> str:
    if not run_name or not _RUN_NAME_RE.match(run_name):
        raise HfChannelUsageError(
            f"invalid run name {run_name!r}: must match {_RUN_NAME_RE.pattern} "
            "(it becomes an HF path component and a pod env value)"
        )
    return run_name


def run_prefix(run_name: str) -> str:
    return f"{OPS_RUNS_PREFIX}/{validate_run_name(run_name)}"


def status_path(run_name: str) -> str:
    return f"{run_prefix(run_name)}/status.json"


def heartbeat_path(run_name: str) -> str:
    return f"{run_prefix(run_name)}/heartbeat.json"


def results_path(run_name: str, name: str) -> str:
    return f"{run_prefix(run_name)}/results/{name}"


def code_path_for(head: str) -> str:
    return f"{OPS_CODE_PREFIX}/{head[:12]}.tar.gz"


# --------------------------------------------------------------------------- git
def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise HfChannelError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def head_hash() -> str:
    return _git("rev-parse", "HEAD").strip()


def working_tree_dirty() -> str:
    """Non-empty ``git status --porcelain`` output when the tree is dirty."""
    return _git("status", "--porcelain").strip()


def build_code_archive(dest: Path) -> None:
    """LF-clean ``git archive HEAD`` regardless of local git eol config.

    w12/w13 incident 2026-07-09: with Windows ``core.autocrlf=true``,
    ``git archive`` smudges every text blob to CRLF on export - the pod
    bootstrap normalizes ITS payload (``tr -d '\\r'`` on matrix_pod.sh), but
    scripts the payload invokes from the extracted tree (pod_build_shards.sh,
    first exercised by phase-2 loader generation) shipped CRLF and died at
    ``set -euo pipefail\\r``. Forcing autocrlf=false exports the committed
    blobs verbatim (repo blobs are LF - guarded by test).
    """
    _git("-c", "core.autocrlf=false", "-c", "core.eol=lf",
         "archive", "--format=tar.gz", "-o", str(dest), "HEAD")


def normalized_bootstrap_bytes(path: str | Path | None = None) -> bytes:
    """scripts/pod_bootstrap.sh with CRLF normalized to LF (bash chokes on CRLF)."""
    p = Path(path) if path else _REPO_ROOT / "scripts" / "pod_bootstrap.sh"
    return p.read_bytes().replace(b"\r\n", b"\n")


# --------------------------------------------------------------------------- retry
def _with_retries(
    fn: Callable[[], Any],
    *,
    attempts: int = 3,
    base_delay: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    what: str = "upload",
) -> Any:
    """Retry hub ops (transient 5xx / concurrent-commit 412s from the pod's
    own heartbeat loop are expected). Error text never contains the token."""
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - hub raises many shapes
            last = exc
            if attempt < attempts:
                delay = base_delay * attempt
                print(
                    f"[hf-channel] WARNING: {what} attempt {attempt}/{attempts} failed "
                    f"({type(exc).__name__}) - retrying in {delay:.0f}s",
                    flush=True,
                )
                sleep_fn(delay)
    raise HfChannelError(
        f"{what} failed after {attempts} attempts: {type(last).__name__}: {last}"
    ) from last


# --------------------------------------------------------------------------- code upload
def upload_code(
    api=None,
    *,
    token: str | None = None,
    env_file: str | Path | None = None,
    allow_dirty: bool = False,
    repo_id: str | None = None,
    include_bootstrap: bool = True,
) -> dict[str, Any]:
    """``git archive HEAD`` -> ``_ops/code/<shorthash>.tar.gz`` (+ the pod
    bootstrap next to it). Refuses a dirty tree unless ``allow_dirty`` - the
    archive is HEAD-only, so uncommitted changes would silently not ship.

    Returns ``{"head", "code_path", "bootstrap_path", "dirty"}``.
    """
    dirty = working_tree_dirty()
    if dirty and not allow_dirty:
        raise HfChannelUsageError(
            "refusing to upload code from a DIRTY working tree (the pod runs the "
            "`git archive HEAD` tarball, so uncommitted changes would silently "
            "not ship). Commit first or pass --allow-dirty.\n" + dirty
        )
    head = head_hash()
    code_path = code_path_for(head)
    if api is None:
        api = get_api(token, env_file)
    repo_id = check_ops_repo_writable(api, repo_id)

    with tempfile.TemporaryDirectory() as tmp:
        tarball = Path(tmp) / "code.tar.gz"
        build_code_archive(tarball)
        size = tarball.stat().st_size
        _with_retries(
            lambda: api.upload_file(
                path_or_fileobj=str(tarball),
                path_in_repo=code_path,
                repo_id=repo_id,
                repo_type=REPO_TYPE,
                commit_message=f"ops: code tarball @ {head[:12]}",
            ),
            what=f"code upload ({code_path})",
        )
    print(f"[hf-channel] uploaded {code_path} ({size:,} bytes, HEAD {head[:12]})",
          flush=True)

    if include_bootstrap:
        data = normalized_bootstrap_bytes()
        _with_retries(
            lambda: api.upload_file(
                path_or_fileobj=data,
                path_in_repo=BOOTSTRAP_PATH_IN_REPO,
                repo_id=repo_id,
                repo_type=REPO_TYPE,
                commit_message=f"ops: pod_bootstrap.sh @ {head[:12]}",
            ),
            what=f"bootstrap upload ({BOOTSTRAP_PATH_IN_REPO})",
        )
        print(f"[hf-channel] uploaded {BOOTSTRAP_PATH_IN_REPO} ({len(data):,} bytes)",
              flush=True)

    return {
        "head": head,
        "code_path": code_path,
        "bootstrap_path": BOOTSTRAP_PATH_IN_REPO,
        "dirty": bool(dirty),
    }


# --------------------------------------------------------------------------- reading
def _default_reader(api, repo_id: str | None = None) -> Callable[[str], dict | None]:
    """Reader closure: path-in-repo -> parsed JSON dict, or None if absent."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    repo_id = resolve_repo_id(repo_id)

    token = getattr(api, "token", None)

    def read(path_in_repo: str) -> dict | None:
        try:
            local = hf_hub_download(
                repo_id,
                path_in_repo,
                repo_type=REPO_TYPE,
                token=token,
                force_download=True,  # status/heartbeat mutate in place; tiny files
            )
        except EntryNotFoundError:
            return None
        return json.loads(Path(local).read_text(encoding="utf-8"))

    return read


def read_status(run_name: str, *, reader: Callable[[str], dict | None]) -> dict | None:
    return reader(status_path(run_name))


def read_heartbeat(run_name: str, *, reader: Callable[[str], dict | None]) -> dict | None:
    return reader(heartbeat_path(run_name))


# --------------------------------------------------------------------------- time
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_ts() -> str:
    return utc_now().isoformat()


def parse_ts(text: Any) -> datetime | None:
    """ISO-8601 (Z-suffix tolerated) -> aware datetime; None on garbage."""
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def heartbeat_age_s(heartbeat: dict | None, now: datetime | None = None) -> float | None:
    ts = parse_ts((heartbeat or {}).get("ts"))
    if ts is None:
        return None
    return ((now or utc_now()) - ts).total_seconds()


def heartbeat_is_stale(
    heartbeat: dict | None,
    now: datetime | None = None,
    stale_after_s: float = HEARTBEAT_STALE_S,
) -> bool:
    age = heartbeat_age_s(heartbeat, now)
    return age is not None and age > stale_after_s


# --------------------------------------------------------------------------- pushing
def push_json(
    run_name: str,
    filename: str,
    payload: dict,
    *,
    api=None,
    token: str | None = None,
    env_file: str | Path | None = None,
    repo_id: str | None = None,
    commit_message: str | None = None,
) -> str:
    path = f"{run_prefix(run_name)}/{filename}"
    if api is None:
        api = get_api(token, env_file)
    repo_id = check_ops_repo_writable(api, repo_id)
    data = json.dumps(payload, indent=1).encode("utf-8")
    _with_retries(
        lambda: api.upload_file(
            path_or_fileobj=data,
            path_in_repo=path,
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            commit_message=commit_message or f"ops: {filename} ({run_name})",
        ),
        what=f"push {path}",
    )
    return path


def build_status(
    run_name: str,
    phase: str,
    *,
    detail: str = "",
    rc: int | None = None,
    pod_id: str | None = None,
    mode: str | None = None,
) -> dict:
    return {
        "schema": STATUS_SCHEMA,
        "run_name": run_name,
        "phase": phase,
        "ts": iso_ts(),
        "detail": detail,
        "rc": rc,
        "pod_id": pod_id or os.environ.get("RUNPOD_POD_ID"),
        "mode": mode or os.environ.get("DOCROBUST_RUN_MODE"),
    }


def push_status(
    run_name: str,
    phase: str,
    *,
    detail: str = "",
    rc: int | None = None,
    pod_id: str | None = None,
    mode: str | None = None,
    api=None,
    token: str | None = None,
    env_file: str | Path | None = None,
    repo_id: str | None = None,
) -> str:
    payload = build_status(run_name, phase, detail=detail, rc=rc, pod_id=pod_id, mode=mode)
    return push_json(
        run_name, "status.json", payload,
        api=api, token=token, env_file=env_file, repo_id=repo_id,
        commit_message=f"ops: status {phase} ({run_name})",
    )


def gpu_utilization() -> Any:
    """First GPU's utilization %% via nvidia-smi; None when unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
        if proc.returncode != 0:
            return None
        vals = [int(v.strip()) for v in proc.stdout.strip().splitlines() if v.strip()]
        if not vals:
            return None
        return vals[0] if len(vals) == 1 else vals
    except Exception:  # noqa: BLE001 - heartbeat must never crash on probing
        return None


def disk_free_gb(path: str = "/workspace") -> float | None:
    try:
        return round(shutil.disk_usage(path).free / 2**30, 1)
    except OSError:
        return None


def log_tail(path: str | Path | None, lines: int = LOG_TAIL_LINES,
             max_bytes: int = 65536) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    with open(p, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - max_bytes))
        data = fh.read()
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


def log_size_bytes(path: str | Path | None) -> int | None:
    """Raw log file size - the cheap growth indicator (incident 2026-07-08):
    a frozen size under fresh heartbeat timestamps means the payload stalled.
    None when the path is unset or missing; never raises."""
    if not path:
        return None
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def build_heartbeat(*, log_path: str | Path | None = None,
                    workspace: str = "/workspace",
                    raw_log_path: str | Path | None = None) -> dict:
    # log_path may be a pre-normalized tail file (pod_bootstrap.sh pipes the
    # raw log through `tr "\r" "\n" | tail -n 30` so tqdm's \r-terminated
    # progress shows its CURRENT state); raw_log_path is the raw run log
    # whose byte size becomes log_bytes (defaults to log_path).
    return {
        "schema": HEARTBEAT_SCHEMA,
        "ts": iso_ts(),
        "disk_free_gb": disk_free_gb(workspace),
        "gpu_util": gpu_utilization(),
        "last_log_tail": log_tail(log_path),
        "log_bytes": log_size_bytes(raw_log_path or log_path),
    }


def push_heartbeat(
    run_name: str,
    *,
    log_path: str | Path | None = None,
    workspace: str = "/workspace",
    raw_log_path: str | Path | None = None,
    api=None,
    token: str | None = None,
    env_file: str | Path | None = None,
    repo_id: str | None = None,
) -> str:
    payload = build_heartbeat(log_path=log_path, workspace=workspace,
                              raw_log_path=raw_log_path)
    return push_json(
        run_name, "heartbeat.json", payload,
        api=api, token=token, env_file=env_file, repo_id=repo_id,
        commit_message=f"ops: heartbeat ({run_name})",
    )


def push_file(
    run_name: str,
    local_path: str | Path,
    *,
    dest: str | None = None,
    api=None,
    token: str | None = None,
    env_file: str | Path | None = None,
    repo_id: str | None = None,
) -> str:
    """Upload a result file to ``_ops/runs/<run>/<dest>`` (default
    ``results/<basename>``)."""
    local = Path(local_path)
    if not local.is_file():
        raise HfChannelError(f"push-file: {local} does not exist")
    rel = (dest or f"results/{local.name}").lstrip("/")
    path = f"{run_prefix(run_name)}/{rel}"
    if api is None:
        api = get_api(token, env_file)
    repo_id = check_ops_repo_writable(api, repo_id)
    _with_retries(
        lambda: api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=path,
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            commit_message=f"ops: {rel} ({run_name})",
        ),
        what=f"push {path}",
    )
    print(f"[hf-channel] pushed {local} -> {path} ({local.stat().st_size:,} bytes)",
          flush=True)
    return path


# --------------------------------------------------------------------------- watch
def format_status_line(status: dict) -> str:
    return (
        f"[watch] status: phase={status.get('phase')} rc={status.get('rc')} "
        f"ts={status.get('ts')} pod={status.get('pod_id')} "
        f"detail={status.get('detail') or '-'}"
    )


def watch(
    run_name: str,
    *,
    interval: float = 120.0,
    read_status_fn: Callable[[], dict | None],
    read_heartbeat_fn: Callable[[], dict | None],
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], datetime] = utc_now,
    print_fn: Callable[[str], None] = print,
    stale_after_s: float = HEARTBEAT_STALE_S,
    max_polls: int | None = None,
    strict_stall: bool = False,
    stall_polls: int = STALL_UNCHANGED_POLLS,
    stall_after_s: float = STALL_UNCHANGED_S,
) -> int:
    """Poll status/heartbeat, print changes, alarm on stale heartbeats AND on
    frozen log_bytes under fresh heartbeats (the 2026-07-08 stall signature).

    Returns 0 on phase=done, 3 on phase=failed, 4 when ``max_polls`` runs out
    first, 5 when ``strict_stall`` and the log_bytes stall alarm fires
    (default: warn-only). Transient read errors are warned about and retried -
    a multi-day watch must survive network blips. Stall state is in-memory
    per invocation; nothing is persisted.
    """
    validate_run_name(run_name)
    last_status_key: tuple | None = None
    last_hb_ts: Any = None
    # log_bytes stall tracking: value last seen, consecutive unchanged polls,
    # and when the current value was FIRST seen (for the time-based trigger).
    last_log_bytes: Any = None
    unchanged_polls = 0
    frozen_since: datetime | None = None
    polls = 0
    while True:
        polls += 1
        status = heartbeat = None
        try:
            status = read_status_fn()
        except Exception as exc:  # noqa: BLE001 - keep watching through blips
            print_fn(f"[watch] WARNING: status read failed ({type(exc).__name__}: {exc})"
                     " - retrying next poll")
        try:
            heartbeat = read_heartbeat_fn()
        except Exception as exc:  # noqa: BLE001
            print_fn(f"[watch] WARNING: heartbeat read failed ({type(exc).__name__}: {exc})"
                     " - retrying next poll")

        if status:
            key = (status.get("phase"), status.get("detail"), status.get("rc"))
            if key != last_status_key:
                last_status_key = key
                print_fn(format_status_line(status))
        elif last_status_key is None and polls == 1:
            print_fn(f"[watch] no status yet for run '{run_name}' "
                     "(pod may still be provisioning / pulling the image)")

        if heartbeat:
            ts = heartbeat.get("ts")
            if ts != last_hb_ts:
                last_hb_ts = ts
                age = heartbeat_age_s(heartbeat, now_fn())
                age_txt = f"{age/60.0:.1f} min ago" if age is not None else "unparseable ts"
                print_fn(
                    f"[watch] heartbeat: {age_txt} disk_free_gb="
                    f"{heartbeat.get('disk_free_gb')} gpu_util={heartbeat.get('gpu_util')}"
                )
            elif heartbeat_is_stale(heartbeat, now_fn(), stale_after_s):
                age = heartbeat_age_s(heartbeat, now_fn())
                print_fn(
                    f"[watch] WARNING: heartbeat STALE ({age/60.0:.1f} min old > "
                    f"{stale_after_s/60.0:.0f} min) - pod presumed stalled or dead; "
                    "check launch_pod_run.py --status"
                )

            # --- payload stall alarm (incident 2026-07-08): the heartbeat
            # loop is independent of the payload, so timestamps stay FRESH
            # while a rate-limited download crawls - the tell is log_bytes
            # (the raw run log's byte size) freezing across polls.
            now = now_fn()
            log_bytes = heartbeat.get("log_bytes")
            hb_age = heartbeat_age_s(heartbeat, now)
            fresh = hb_age is not None and hb_age <= stale_after_s
            if log_bytes is None or not fresh:
                # nothing to compare / not provably fresh (stale is the STALE
                # alarm's job) - reset the episode so recovery re-arms cleanly
                last_log_bytes, unchanged_polls, frozen_since = log_bytes, 0, None
            elif log_bytes != last_log_bytes:
                last_log_bytes, unchanged_polls, frozen_since = log_bytes, 0, now
            else:
                unchanged_polls += 1
                if frozen_since is None:
                    frozen_since = now
                frozen_s = (now - frozen_since).total_seconds()
                if unchanged_polls >= stall_polls or frozen_s >= stall_after_s:
                    print_fn(
                        f"[watch] WARNING: STALLED? heartbeat is FRESH "
                        f"({hb_age/60.0:.1f} min old) but log_bytes is UNCHANGED at "
                        f"{log_bytes} across {unchanged_polls + 1} consecutive polls "
                        f"(~{frozen_s/60.0:.1f} min) - payload presumed stalled "
                        "(rate-limit crawl? incident 2026-07-08); check the "
                        "heartbeat's last_log_tail via --status"
                    )
                    if strict_stall:
                        print_fn(f"[watch] --strict-stall: exiting {EXIT_STALLED}")
                        return EXIT_STALLED

        phase = (status or {}).get("phase")
        if phase in TERMINAL_PHASES:
            print_fn(f"[watch] terminal phase '{phase}' (rc={status.get('rc')})")
            return TERMINAL_PHASES[phase]
        if max_polls is not None and polls >= max_polls:
            print_fn(f"[watch] stopped after {max_polls} polls without a terminal phase")
            return 4
        sleep_fn(interval)


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hf_channel.py",
        description=__doc__.splitlines()[0],
        allow_abbrev=False,
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--upload-code", action="store_true",
                        help="git archive HEAD -> _ops/code/<hash>.tar.gz (+ bootstrap)")
    action.add_argument("--status", metavar="RUN",
                        help="print the run's status + heartbeat JSON once")
    action.add_argument("--watch", metavar="RUN",
                        help="poll until phase=done (exit 0) or failed (exit 3)")
    action.add_argument("--push-status", metavar="RUN",
                        help="(pod-side) upload status.json; requires --phase")
    action.add_argument("--push-file", metavar="RUN",
                        help="(pod-side) upload a result file; requires --path")
    action.add_argument("--push-heartbeat", metavar="RUN",
                        help="(pod-side) upload heartbeat.json (disk/gpu/log tail)")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="--upload-code: ship HEAD even if the tree is dirty")
    parser.add_argument("--interval", type=float, default=120.0,
                        help="--watch poll interval seconds (default 120)")
    parser.add_argument("--max-polls", type=int, default=None,
                        help="--watch: stop (exit 4) after N polls (default: forever)")
    parser.add_argument("--strict-stall", action="store_true",
                        help=f"--watch: exit {EXIT_STALLED} when the log_bytes stall "
                             "alarm fires (default: warn-only)")
    parser.add_argument("--phase", default=None, help="--push-status phase")
    parser.add_argument("--detail", default="", help="--push-status detail text")
    parser.add_argument("--rc", type=int, default=None, help="--push-status payload rc")
    parser.add_argument("--path", default=None, help="--push-file local path")
    parser.add_argument("--dest", default=None,
                        help="--push-file dest under _ops/runs/<run>/ "
                             "(default results/<basename>)")
    parser.add_argument("--log", default=None, help="--push-heartbeat log file to tail")
    parser.add_argument("--raw-log", default=None,
                        help="--push-heartbeat: raw log whose byte size is "
                             "reported as log_bytes (default: the --log file)")
    parser.add_argument("--workspace", default="/workspace",
                        help="--push-heartbeat disk-free probe path")
    parser.add_argument("--repo-id", default=REPO_ID,
                        help="the PRIVATE ops repo (default $DEGRADIS_OPS_REPO; no built-in default)")
    parser.add_argument("--env-file", default=None,
                        help=f"token env file (default .secrets/hf.env or ${ENV_FILE_OVERRIDE_VAR})")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.upload_code:
            info = upload_code(allow_dirty=args.allow_dirty, env_file=args.env_file,
                               repo_id=args.repo_id)
            print(f"[hf-channel] code ready: hf://datasets/{args.repo_id}/{info['code_path']}")
            return 0

        if args.status or args.watch:
            run = args.status or args.watch
            validate_run_name(run)
            reader = _default_reader(get_api(env_file=args.env_file), args.repo_id)
            if args.status:
                status = read_status(run, reader=reader)
                heartbeat = read_heartbeat(run, reader=reader)
                print(json.dumps(
                    {
                        "run_name": run,
                        "status": status,
                        "heartbeat": heartbeat,
                        "heartbeat_age_s": heartbeat_age_s(heartbeat),
                        "heartbeat_stale": heartbeat_is_stale(heartbeat),
                        # hoisted so two one-shot --status calls compare at a
                        # glance: frozen log_bytes under fresh ts = stalled
                        "log_bytes": (heartbeat or {}).get("log_bytes"),
                    },
                    indent=1,
                ))
                return 0
            return watch(
                run,
                interval=args.interval,
                max_polls=args.max_polls,
                strict_stall=args.strict_stall,
                read_status_fn=lambda: read_status(run, reader=reader),
                read_heartbeat_fn=lambda: read_heartbeat(run, reader=reader),
            )

        if args.push_status:
            if not args.phase:
                raise HfChannelUsageError("--push-status requires --phase")
            push_status(args.push_status, args.phase, detail=args.detail, rc=args.rc,
                        env_file=args.env_file, repo_id=args.repo_id)
            return 0

        if args.push_file:
            if not args.path:
                raise HfChannelUsageError("--push-file requires --path")
            push_file(args.push_file, args.path, dest=args.dest,
                      env_file=args.env_file, repo_id=args.repo_id)
            return 0

        if args.push_heartbeat:
            push_heartbeat(args.push_heartbeat, log_path=args.log,
                           raw_log_path=args.raw_log,
                           workspace=args.workspace, env_file=args.env_file,
                           repo_id=args.repo_id)
            return 0
    except HfChannelUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except HfChannelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2  # unreachable: the action group is required


if __name__ == "__main__":
    raise SystemExit(main())
