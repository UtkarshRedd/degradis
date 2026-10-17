"""W5 throughput-gate pod lifecycle: deploy -> run -> collect -> stop/terminate.

Orchestrates a disposable RunPod Community RTX 4090 pod (docs/RUNPOD_SETUP.md,
docs/METHODS.md section 4.3: the gate's measured pages/s re-derives the full
GPU budget before the W6-8 matrix is authorized).

Typical sequence (each step is a separate invocation; nothing deploys
implicitly):

  python scripts/gate_pod.py --deploy --wait     # create the pod (~$0.34/h)
  python scripts/gate_pod.py --run [--self-stop] # ship repo + run benchmark
  python scripts/gate_pod.py --collect           # re-fetch results JSON (fallback)
  python scripts/gate_pod.py --stop              # stop billing (volume persists)
  python scripts/gate_pod.py --terminate         # destroy the pod + disks

Transport: two SSH paths, tried in order by resolve_ssh_target():
  1. proxied SSH (ssh <podid>@ssh.runpod.io) — authenticated at RunPod's edge
     against ACCOUNT-registered keys; works without a public IP.
  2. direct TCP (ssh -p <mapped port> root@<publicIp>) — talks to the pod's
     own sshd, which trusts /root/.ssh/authorized_keys populated from the
     env-injected $PUBLIC_KEY, so it works even when the account-level key
     never reached the proxy. Requires the pod deployed with ports=["22/tcp"]
     and supportPublicIp=true (--deploy always requests both).
Both use the project keypair .secrets/runpod_ed25519. --run ships the
repo as `git archive HEAD | ssh ... tar -x` (proxied SSH has no SCP; piping
stdin/stdout is the supported path) and streams scripts/gate_benchmark.sh
over ssh stdin, so the benchmark script itself never needs to be committed.
Results are captured live from the sentinel-delimited stdout block, so a
--self-stop run still delivers results even though the pod stops right after.

The pod id from --deploy is remembered in .secrets/gate_pod_state.json
(gitignored); every action accepts --pod-id to override.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from docrobust.cloud.runpod_api import (  # noqa: E402
    DEFAULT_IMAGE,
    RTX_4090,
    RunPodClient,
    RunPodError,
    parse_env_file,
)
from docrobust.data import registry  # noqa: E402

SSH_HOST = "ssh.runpod.io"
DEFAULT_SSH_KEY = REPO_ROOT / ".secrets" / "runpod_ed25519"
STATE_PATH = REPO_ROOT / ".secrets" / "gate_pod_state.json"
BENCHMARK_SCRIPT = REPO_ROOT / "scripts" / "gate_benchmark.sh"
DEFAULT_RESULTS_OUT = REPO_ROOT / "results" / "gate_results.json"
RUN_LOG = REPO_ROOT / "results" / "gate_run.log"
RESULTS_BEGIN = "===GATE_RESULTS_BEGIN==="
RESULTS_END = "===GATE_RESULTS_END==="
DEFAULT_POD_NAME = "docrobust-gate-w5"
REMOTE_REPO = "/workspace/docrobust"
REMOTE_RESULTS = "/workspace/gate_results.json"


# ---------------------------------------------------------------------------
# pure helpers (unit-tested; no I/O beyond what their args imply)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SshTarget:
    """One SSH destination: RunPod's proxy or the pod's own sshd over TCP."""

    user: str
    host: str
    port: int | None = None  # None -> ssh default 22 (the proxy case)
    label: str = "proxy"  # "proxy" | "direct" (for [gate] log lines)

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}"

    def describe(self) -> str:
        port = f" -p {self.port}" if self.port is not None else ""
        return f"{self.destination}{port} ({self.label})"


def proxy_target(pod_id: str) -> SshTarget:
    """RunPod's proxied SSH endpoint: <podid>@ssh.runpod.io."""
    return SshTarget(user=pod_id, host=SSH_HOST, port=None, label="proxy")


def direct_target_from_pod(pod: dict[str, Any]) -> SshTarget | None:
    """Direct-TCP target from GET /pods/{id} JSON, or None if not exposed.

    Live shape (verified 2026-07-02): ``publicIp`` is a string ("" while
    initializing or when supportPublicIp was never requested; the key can
    also be absent) and ``portMappings`` is a nullable object mapping the
    PRIVATE port to the externally-mapped one, e.g. {"22": 10341} -> connect
    to <publicIp>:10341. A pod deployed without ports/public-IP support has
    publicIp "" and no portMappings key at all — parse defensively.
    """
    ip = str(pod.get("publicIp") or "").strip()
    mappings = pod.get("portMappings") or {}
    if not isinstance(mappings, dict):
        return None
    port = mappings.get("22", mappings.get(22))
    if not ip or port is None:
        return None
    try:
        return SshTarget(user="root", host=ip, port=int(port), label="direct")
    except (TypeError, ValueError):
        return None


def build_ssh_cmd(
    target: SshTarget,
    ssh_key: Path,
    *,
    remote_command: str | None = None,
    batch_mode: bool = False,
    connect_timeout: int = 20,
) -> list[str]:
    """SSH argv: ssh -i <key> [opts] [-p <port>] <user>@<host> [command]."""
    cmd = [
        "ssh",
        "-i", str(ssh_key),
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ConnectTimeout={connect_timeout}",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=10",
    ]
    if batch_mode:
        cmd += ["-o", "BatchMode=yes"]
    if target.port is not None:
        cmd += ["-p", str(target.port)]
    cmd.append(target.destination)
    if remote_command is not None:
        cmd.append(remote_command)
    return cmd


GRID_CONDITIONS = 49  # 12 core corruption types x 4 severities + clean (METHODS 4.3)

_POD_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def matrix_budget(pages_override: int | None = None) -> tuple[int, str]:
    """(page-images to embed per model, human-readable basis) for the printout.

    Default basis: sum of ``approx_corpus_pages`` over the HF-backed registry
    subsets of the v1.0 grid (redistributable + loader_only with
    ``grid == "v1.0"``; the eval-only placeholders are outside the corruption
    grid and the v1.1 hard-split subsets have their own, enlarged grid) x the
    49 grid conditions — replaces the old
    hardcoded 490 000 plan-table figure, which predated the export-verified
    dedup counts (tatdqa 1663->277, tabfquad 280->70). ``pages_override``
    substitutes the computed total verbatim (e.g. 490000 reproduces the
    original plan arithmetic).
    """
    if pages_override is not None:
        if int(pages_override) < 1:
            raise ValueError(f"pages_override must be >= 1, got {pages_override}")
        return int(pages_override), f"--pages-override {int(pages_override)}"
    corpus_pages = sum(
        spec.approx_corpus_pages
        for spec in registry.SUBSETS.values()
        if spec.tier != "eval_only" and spec.grid == "v1.0"
    )
    basis = (
        f"{corpus_pages} registry corpus pages (v1.0 grid: redistributable + loader_only) "
        f"x {GRID_CONDITIONS} conditions"
    )
    return corpus_pages * GRID_CONDITIONS, basis


def remote_benchmark_command(
    *,
    self_stop: bool = False,
    pod_id: str | None = None,
    n_pages: int | None = None,
    models: Sequence[str] | None = None,
    batches: Sequence[int] | None = None,
) -> str:
    """Remote command that runs gate_benchmark.sh from ssh stdin (bash -s).

    ``pod_id`` is forwarded as ``--pod-id <id>`` whenever known (not just for
    self-stop): SSH sessions do not inherit RunPod's env, so the script needs
    it both to stop the pod AND to stamp pod_id into gate_results.json.
    """
    env_prefix = []
    if n_pages is not None:
        env_prefix.append(f"GATE_N_PAGES={int(n_pages)}")
    if models:
        env_prefix.append("GATE_MODELS='" + " ".join(models) + "'")
    if batches:
        env_prefix.append("GATE_BATCHES='" + " ".join(str(int(b)) for b in batches) + "'")
    script_args: list[str] = []
    if self_stop:
        script_args.append("--self-stop")
    if pod_id:
        if not _POD_ID_RE.fullmatch(pod_id):
            raise ValueError(f"pod id {pod_id!r} is not shell-safe (expected [A-Za-z0-9_-]+)")
        script_args += ["--pod-id", pod_id]
    cmd = " ".join(env_prefix + ["bash", "-s"])
    if script_args:
        cmd += " -- " + " ".join(script_args)
    return cmd


def read_benchmark_script(path: Path = BENCHMARK_SCRIPT) -> bytes:
    """Script bytes with CRLF normalized to LF (bash chokes on CRLF)."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def parse_gate_results(output: str) -> dict[str, Any] | None:
    """Extract the sentinel-delimited results JSON from captured run output."""
    if RESULTS_BEGIN not in output or RESULTS_END not in output:
        return None
    segment = output.split(RESULTS_BEGIN, 1)[1].split(RESULTS_END, 1)[0]
    try:
        return json.loads(segment)
    except ValueError:
        return None


def redacted_pod(pod: dict[str, Any]) -> dict[str, Any]:
    """Pod JSON safe to print: the API echoes back `env` (may hold HF_TOKEN)."""
    out = dict(pod)
    if "env" in out:
        out["env"] = "<redacted>"
    return out


# ---------------------------------------------------------------------------
# state + local env hooks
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
            "no pod id: run --deploy first or pass --pod-id (state: .secrets/gate_pod_state.json)"
        )
    return pod_id


def collect_pod_env() -> dict[str, str]:
    """Env vars forwarded into the pod. HF hook only: the HF org token is not
    available yet, so this stays a pass-through (no HF-dependent behavior)."""
    env: dict[str, str] = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        hf_env = REPO_ROOT / ".secrets" / "hf.env"
        if hf_env.is_file():
            values = parse_env_file(hf_env)
            token = values.get("HF_TOKEN") or values.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        env["HF_TOKEN"] = token
        print("[gate] HF_TOKEN found -> will be set in the pod (value not shown)")
    # Inject the SSH public key directly: the official runpod/pytorch images'
    # start script appends $PUBLIC_KEY to authorized_keys, which removes the
    # dependency on account-level key registration (observed to not reach
    # Secure pods reliably, 2026-07-02).
    pub = REPO_ROOT / ".secrets" / "runpod_ed25519.pub"
    if pub.is_file():
        key_line = pub.read_text(encoding="utf-8").strip()
        # Template start scripts have read either name across image versions.
        env["PUBLIC_KEY"] = key_line
        env["RUNPOD_SSH_PUBLIC_KEY"] = key_line
        print("[gate] SSH public key injected via PUBLIC_KEY + RUNPOD_SSH_PUBLIC_KEY")
    return env


# ---------------------------------------------------------------------------
# ssh plumbing
# ---------------------------------------------------------------------------
def _require_ssh_exe() -> None:
    if shutil.which("ssh") is None:
        raise SystemExit(
            "ssh.exe not found on PATH. Install the Windows OpenSSH Client "
            "(Settings -> System -> Optional features -> OpenSSH Client)."
        )


def ssh_key_help(ssh_key: Path) -> str:
    pub = ssh_key.parent / (ssh_key.name + ".pub")
    key_line = pub.read_text(encoding="utf-8").strip() if pub.is_file() else f"<contents of {pub}>"
    return (
        "SSH to the pod failed. Most likely cause: the SSH PUBLIC key is not "
        "registered in your RunPod account (keys are injected into pods at "
        "DEPLOY time, not retroactively).\n"
        "Fix:\n"
        "  1. Open https://console.runpod.io/user/settings -> SSH Public Keys\n"
        "  2. Paste this line (it is the public half; safe to share):\n"
        f"       {key_line}\n"
        "  3. TERMINATE this pod (python scripts/gate_pod.py --terminate) and "
        "re-deploy (--deploy) so the key is injected.\n"
        "Also check the pod is RUNNING (python scripts/gate_pod.py --status) — "
        "a freshly deployed pod needs a few minutes to pull the image.\n"
        "Direct-TCP fallback: if the account-registered key still fails at the "
        "proxy, the tooling can SSH straight to the pod's sshd — but ONLY if "
        "the pod was deployed with ports 22/tcp exposed AND public-IP support "
        "(--deploy now requests both automatically). Pods deployed before this "
        "must be terminated and re-deployed to gain the direct path."
    )


def ssh_preflight(target: SshTarget, ssh_key: Path) -> tuple[bool, str]:
    cmd = build_ssh_cmd(target, ssh_key, remote_command="true", batch_mode=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    detail = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, detail.strip()


def resolve_ssh_target(client: RunPodClient, pod_id: str, ssh_key: Path) -> SshTarget:
    """Pick a working SSH path: proxy first, then direct TCP to the pod's sshd.

    The proxy authenticates against ACCOUNT-registered keys at RunPod's edge;
    the direct path only needs the env-injected $PUBLIC_KEY that the official
    image's start script writes to /root/.ssh/authorized_keys. Exits with the
    (extended) key help if neither path answers.
    """
    proxy = proxy_target(pod_id)
    print(f"[gate] ssh preflight -> {proxy.describe()}")
    ok, detail = ssh_preflight(proxy, ssh_key)
    if ok:
        print(f"[gate] ssh path: {proxy.describe()}")
        return proxy
    print(detail)
    print("[gate] proxied SSH failed; trying direct TCP to the pod's own sshd ...")
    pod = client.get_pod(pod_id)
    direct = direct_target_from_pod(pod)
    if direct is None:
        print(
            "[gate] pod exposes no public IP / port-22 mapping "
            f"(publicIp={pod.get('publicIp') or '<none>'!r}, "
            f"portMappings={pod.get('portMappings') or '<none>'!r})"
        )
    else:
        print(f"[gate] ssh preflight -> {direct.describe()}")
        ok, detail = ssh_preflight(direct, ssh_key)
        if ok:
            print(f"[gate] ssh path: {direct.describe()}")
            return direct
        print(detail)
    print()
    print(ssh_key_help(ssh_key))
    raise SystemExit(3)


def ship_repo(target: SshTarget, ssh_key: Path) -> None:
    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "src", "pyproject.toml"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if dirty:
        print(
            "[gate] WARNING: uncommitted changes under src/ or pyproject.toml are "
            "NOT shipped (the pod gets `git archive HEAD`):\n" + dirty
        )
    print(f"[gate] shipping repo @ {head[:12]} -> {target.describe()}:{REMOTE_REPO}")
    git_proc = subprocess.Popen(
        ["git", "-C", str(REPO_ROOT), "archive", "HEAD"], stdout=subprocess.PIPE
    )
    ssh_cmd = build_ssh_cmd(
        target, ssh_key,
        remote_command=f"mkdir -p {REMOTE_REPO} && tar -x -C {REMOTE_REPO}",
    )
    ssh_proc = subprocess.Popen(ssh_cmd, stdin=git_proc.stdout)
    git_proc.stdout.close()  # let git see EPIPE if ssh dies
    ssh_rc = ssh_proc.wait()
    git_rc = git_proc.wait()
    if git_rc != 0 or ssh_rc != 0:
        raise SystemExit(f"repo shipping failed (git={git_rc}, ssh={ssh_rc})")
    print("[gate] repo shipped")


def run_streaming(cmd: list[str], stdin_bytes: bytes | None) -> tuple[int, str]:
    """Run a command, stream its combined output live, and return (rc, text)."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_bytes is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if stdin_bytes is not None:
        proc.stdin.write(stdin_bytes)
        proc.stdin.close()
    captured: list[str] = []
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace")
        sys.stdout.write(line)
        sys.stdout.flush()
        captured.append(line)
    rc = proc.wait()
    return rc, "".join(captured)


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_summary(results: dict[str, Any], pages_override: int | None = None) -> None:
    env = results.get("env", {})
    # Per-entry matrix_hours were computed IN THE POD against the page total
    # recorded in the results JSON; label them with that recorded value.
    per_model_pages = results.get("matrix_pages_per_model") or "?"
    print("\n=== W5 gate summary ===")
    print(
        f"gpu: {env.get('gpu_name')}  torch: {env.get('torch')}  "
        f"transformers: {env.get('transformers')}  pages: {results.get('n_pages')}"
    )
    header = f"{'model':<28} {'batch':>5} {'pages/s':>9} {'vram GB':>8}"
    print(header)
    print("-" * len(header))
    for entry in results.get("models", []):
        model = entry.get("model", "?")
        if entry.get("status") != "ok":
            print(f"{model:<28} {entry.get('status', 'failed').upper()}: {str(entry.get('error', ''))[:80]}")
            continue
        for row in entry.get("clean", []):
            if row.get("status") == "ok":
                print(
                    f"{model:<28} {row['batch']:>5} {row['pages_per_s']:>9} "
                    f"{row.get('vram_alloc_gb', '?'):>8}"
                )
            else:
                print(f"{model:<28} {row.get('batch', '?'):>5} {'OOM':>9}")
        corrupted = entry.get("corrupted") or {}
        if corrupted.get("status") == "ok":
            print(
                f"{model:<28}  corrupted {corrupted['condition']} @ batch {corrupted['batch']}: "
                f"{corrupted['end_to_end_pages_per_s']} pages/s end-to-end "
                f"(+{corrupted.get('throughput_cost_vs_clean_pct')}% cost vs clean, "
                f"{corrupted.get('corruption_cpu_s_per_page')} cpu-s/page)"
            )
        if "matrix_hours_at_best_batch" in entry:
            print(
                f"{model:<28}  -> matrix budget at best batch: "
                f"{entry['matrix_hours_at_best_batch']} GPU-h per {per_model_pages}-page model pass"
            )
    total_pages, basis = matrix_budget(pages_override)
    print(
        f"(budget re-derivation per METHODS 4.3: hours = {total_pages} / (pages_per_s * 3600); "
        f"basis: {basis})"
    )


def save_results(results: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"[gate] results saved -> {out_path}")


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------
def cmd_deploy(args: argparse.Namespace) -> int:
    client = RunPodClient()
    env = collect_pod_env()
    print(
        f"[gate] creating pod name={args.name!r} gpu={args.gpu_type!r} "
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
        # Always expose sshd's TCP port and ask for a public IP so the
        # direct-TCP fallback (resolve_ssh_target) is available when the
        # proxy rejects the key. Harmless when unused: publicIp stays ""
        # if the host can't provide one, and the proxy path is unaffected.
        ports=["22/tcp"],
        support_public_ip=True,
        # no dockerStartCmd override: the template's start script injects the
        # account SSH keys and keeps the container alive — replacing it would
        # break proxied SSH.
    )
    pod_id = pod.get("id")
    print(f"[gate] pod created: id={pod_id} status={pod.get('desiredStatus')} "
          f"costPerHr={pod.get('costPerHr')}")
    save_state(
        {
            "pod_id": pod_id,
            "name": args.name,
            "image": args.image,
            "cloud_type": args.cloud_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    print(f"[gate] pod id saved -> {STATE_PATH}")
    if args.wait:
        print("[gate] waiting for RUNNING ...")
        pod = client.wait_for_running(
            pod_id, on_poll=lambda p: print(f"  status={p.get('desiredStatus')}", flush=True)
        )
        print("[gate] pod RUNNING (image pull may still be in progress; "
              "--run retries ssh while it settles)")
    print("next: python scripts/gate_pod.py --run [--self-stop]")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    pod = RunPodClient().get_pod(resolve_pod_id(args))
    print(json.dumps(redacted_pod(pod), indent=1))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    _require_ssh_exe()
    pod_id = resolve_pod_id(args)
    ssh_key = Path(args.ssh_key)
    if not ssh_key.is_file():
        raise SystemExit(f"ssh private key not found: {ssh_key}")

    target = resolve_ssh_target(RunPodClient(), pod_id, ssh_key)
    ship_repo(target, ssh_key)

    remote = remote_benchmark_command(
        self_stop=args.self_stop,
        pod_id=pod_id,  # SSH sessions lack RunPod env; the script needs the id explicitly
        n_pages=args.n_pages,
        models=args.models,
        batches=args.batches,
    )
    script = read_benchmark_script()
    print(f"[gate] running benchmark on pod (remote: {remote!r})")
    if args.self_stop:
        print("[gate] --self-stop: the pod will STOP itself when the benchmark exits")
    rc, output = run_streaming(
        build_ssh_cmd(target, ssh_key, remote_command=remote), stdin_bytes=script
    )
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    RUN_LOG.write_text(output, encoding="utf-8")
    print(f"[gate] full run log -> {RUN_LOG}")

    results = parse_gate_results(output)
    if results is not None:
        save_results(results, Path(args.out))
        print_summary(results, pages_override=args.pages_override)
    else:
        print(
            "[gate] WARNING: no results block captured; if the benchmark reached "
            "the end on the pod, fetch with: python scripts/gate_pod.py --collect"
        )
    if rc != 0:
        print(f"[gate] remote benchmark exited rc={rc}")
        return 4
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    _require_ssh_exe()
    pod_id = resolve_pod_id(args)
    ssh_key = Path(args.ssh_key)
    target = resolve_ssh_target(RunPodClient(), pod_id, ssh_key)
    cmd = build_ssh_cmd(target, ssh_key, remote_command=f"cat {REMOTE_RESULTS}", batch_mode=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print(proc.stderr.strip())
        print(
            "[gate] collect failed. If the pod self-stopped, start it again first "
            "(python scripts/gate_pod.py --start) — gate results live on the "
            "/workspace volume and survive a stop. If ssh keeps failing:"
        )
        print(ssh_key_help(ssh_key))
        return 3
    try:
        results = json.loads(proc.stdout)
    except ValueError:
        print("[gate] pod returned unparseable JSON; raw output follows:")
        print(proc.stdout[:2000])
        return 4
    save_results(results, Path(args.out))
    print_summary(results, pages_override=args.pages_override)
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    pod_id = resolve_pod_id(args)
    RunPodClient().start_pod(pod_id)
    print(f"[gate] start requested for {pod_id}. NOTE (Community Cloud): the host's "
          "GPU may be unavailable after a stop; --status shows the outcome.")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    pod_id = resolve_pod_id(args)
    RunPodClient().stop_pod(pod_id)
    print(f"[gate] stop requested for {pod_id} (GPU billing ends; /workspace volume "
          "still bills ~$0.20/GB/mo until --terminate)")
    return 0


def cmd_terminate(args: argparse.Namespace) -> int:
    pod_id = resolve_pod_id(args)
    RunPodClient().terminate_pod(pod_id)
    print(f"[gate] pod {pod_id} terminated (disks destroyed)")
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
    action.add_argument("--deploy", action="store_true", help="create the gate pod (nothing else)")
    action.add_argument("--status", action="store_true", help="show pod status (env redacted)")
    action.add_argument("--run", action="store_true", help="ship repo + run gate_benchmark.sh over ssh")
    action.add_argument("--collect", action="store_true", help="fetch /workspace/gate_results.json")
    action.add_argument("--start", action="store_true", help="start a stopped pod (to --collect)")
    action.add_argument("--stop", action="store_true", help="stop the pod (billing off)")
    action.add_argument("--terminate", action="store_true", help="terminate the pod (destroys disks)")

    parser.add_argument("--pod-id", default=None, help="override the remembered pod id")
    parser.add_argument("--name", default=DEFAULT_POD_NAME, help="pod name for --deploy")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="container image for --deploy")
    parser.add_argument("--gpu-type", default=RTX_4090, help="gpuTypeId for --deploy")
    parser.add_argument(
        "--cloud-type", default="COMMUNITY", choices=["COMMUNITY", "SECURE"],
        help="cloud tier for --deploy (gate default: COMMUNITY ~$0.34/h)",
    )
    parser.add_argument("--container-disk", type=int, default=60, help="containerDiskInGb (models+pip ~25GB)")
    parser.add_argument("--volume", type=int, default=20, help="volumeInGb mounted at /workspace")
    parser.add_argument("--wait", action="store_true", help="with --deploy: poll until RUNNING")
    parser.add_argument("--self-stop", action="store_true",
                        help="with --run: pod stops itself when the benchmark exits (even on failure)")
    parser.add_argument("--n-pages", type=int, default=None, help="with --run: override GATE_N_PAGES")
    parser.add_argument("--models", nargs="+", default=None, help="with --run: override gate model list")
    parser.add_argument("--batches", type=int, nargs="+", default=None, help="with --run: override batch sizes")
    parser.add_argument("--ssh-key", default=str(DEFAULT_SSH_KEY), help="ssh private key path")
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_OUT), help="local results JSON path")
    parser.add_argument(
        "--pages-override", type=int, default=None,
        help="override the registry-derived matrix page total in the budget printout "
             "(default: sum of registry approx_corpus_pages over the v1.0-grid "
             f"redistributable + loader_only subsets x {GRID_CONDITIONS} conditions)",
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
        if args.collect:
            return cmd_collect(args)
        if args.start:
            return cmd_start(args)
        if args.stop:
            return cmd_stop(args)
        if args.terminate:
            return cmd_terminate(args)
    except RunPodError as err:
        print(f"[gate] RunPod API error: {err}")
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
