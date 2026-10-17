"""SSH-free RunPod launcher for DocRobust pod runs (validate | matrix | matrix-fleet).

Replaces the SSH deploy/ship/run path (validate_pod.py --deploy/--run,
matrix over ssh-stdin) for pods where SSH is unreliable: the pod needs NO
inbound access at all. Code travels via the private HF staging repo
(scripts/hf_channel.py), the pod boots scripts/pod_bootstrap.sh as its
container start command, and all telemetry (status, heartbeat, results)
comes back through ``_ops/runs/<run>/`` in that repo. The SSH scripts remain
as a fallback path - nothing here changes them.

Launch flow (one command):
  1. hf_channel.upload_code(): ``git archive HEAD`` -> _ops/code/<hash>.tar.gz
     (+ scripts/pod_bootstrap.sh -> _ops/code/pod_bootstrap.sh). Refuses a
     dirty tree unless --allow-dirty.
  2. RunPodClient.create_pod with a CONSTANT dockerStartCmd (``bash -c``)
     that installs huggingface_hub, downloads the bootstrap from the repo,
     and execs it. Everything variable (run name, code path, token) travels
     via the pod env - the token is NEVER interpolated into the command.
     Ports/public IP (a DEBUG fallback only) are requested only with --public-ip:
     on 2026-09-26 Community RTX 4090 hosts with a public IP had no stock at all.
  3. Pushes an initial 'launching' status so --watch shows life immediately.

Usage::

    python scripts/launch_pod_run.py --mode validate --run-name val-001
    python scripts/launch_pod_run.py --mode matrix --run-name matrix-w6 \
        --cloud-type SECURE --volume 200
    python scripts/launch_pod_run.py --status [--run-name X | --pod-id ID]
    python scripts/launch_pod_run.py --stop --run-name X
    python scripts/launch_pod_run.py --terminate --run-name X   # DESTROYS disks
    ... --dry-run prints the create payload (secrets redacted), no network.

Then watch from anywhere (no SSH)::

    python scripts/hf_channel.py --watch <run-name> [--interval 120]

Payload env overrides travel via repeatable ``--pod-env KEY=VALUE``, e.g.
``--pod-env VAL_SKIP_NEMO=1`` or ``--pod-env MATRIX_SEGMENT_BUDGET=24``.

Self-stop: pod_bootstrap.sh stops the pod itself (runpodctl) after pushing
results; ``--no-self-stop`` keeps it running for debugging. RUNPOD_POD_ID is
injected by RunPod into the container env (with the /etc/rp_environment
fallback kept pod-side).

State: the created pod id is remembered per run name in
``.secrets/launch_pod_state.json`` (gitignored); --pod-id always overrides.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))  # sibling-script import: hf_channel

import hf_channel  # noqa: E402
from docrobust.cloud.runpod_api import (  # noqa: E402
    DEFAULT_IMAGE,
    RTX_4090,
    RunPodClient,
    build_create_pod_payload,
)

STATE_PATH = REPO_ROOT / ".secrets" / "launch_pod_state.json"
MODES = ("validate", "matrix", "matrix-fleet")

#: Per-mode create_pod defaults (overridable via --volume/--disk):
#: validate = the ~1-GPU-hour W5' session; matrix = the multi-day W6-8 run
#: (10 subsets of shards + corpora + HF model cache on the volume);
#: matrix-fleet = one pod of the 5-pod fleet (scripts/fleet.py): same needs
#: as matrix, plus the two-phase assignment/go-flag protocol in
#: pod_bootstrap.sh (the pod reads _ops/runs/<run>/assignment.json).
MODE_DEFAULTS = {
    "validate": {"volume_in_gb": 60, "container_disk_in_gb": 60},
    "matrix": {"volume_in_gb": 200, "container_disk_in_gb": 60},
    "matrix-fleet": {"volume_in_gb": 200, "container_disk_in_gb": 60},
}

#: Fields safe to print from a pod dict (NEVER print the raw pod: the API
#: echoes ``env`` back, which contains HF_TOKEN).
POD_PRINT_FIELDS = (
    "id", "name", "desiredStatus", "imageName", "machineId", "costPerHr",
    "gpuCount", "publicIp", "portMappings", "lastStartedAt",
)

_SECRET_KEY_RE = re.compile(r"TOKEN|SECRET|PASSWORD|API_KEY", re.IGNORECASE)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# The python one-liner the start command runs to fetch the bootstrap. Double
# quotes ONLY inside (the bash snippet wraps it in single quotes); everything
# variable comes from the pod env, so the command itself is a CONSTANT and
# can never leak a secret via the RunPod console/API.
_FETCH_BOOTSTRAP_PY = (
    "import os, shutil; "
    "from huggingface_hub import hf_hub_download; "
    'p = hf_hub_download(os.environ["DOCROBUST_HF_REPO"], '
    'os.environ["DOCROBUST_BOOTSTRAP_PATH"], repo_type="dataset", '
    'token=os.environ["HF_TOKEN"]); '
    'shutil.copyfile(p, "/workspace/pod_bootstrap.sh")'
)


# ---------------------------------------------------------------------------
# pure helpers (unit-tested; no I/O)
# ---------------------------------------------------------------------------
def build_start_cmd() -> list[str]:
    """The constant ``dockerStartCmd``: fetch pod_bootstrap.sh from the HF
    repo (retrying - the pod may come up before its network does) and exec
    it. No secrets, no run-specific values: those travel via the pod env."""
    snippet = "\n".join(
        [
            "set -u",
            "mkdir -p /workspace",
            "cd /workspace",
            "export HF_HOME=/workspace/hf",
            "python -m pip install -q --no-cache-dir huggingface_hub || true",
            "ok=0",
            "for i in 1 2 3 4 5 6; do",
            f"  if python -c '{_FETCH_BOOTSTRAP_PY}'; then ok=1; break; fi",
            '  echo "[start-cmd] bootstrap download failed (attempt $i/6) - retrying in 20s" >&2',
            "  sleep 20",
            "done",
            'if [ "$ok" != "1" ]; then',
            '  echo "[start-cmd] FATAL: could not download pod_bootstrap.sh" >&2',
            "  sleep 120",  # damp the container restart loop
            "  exit 3",
            "fi",
            "tr -d '\\r' < /workspace/pod_bootstrap.sh > /workspace/pod_bootstrap.lf.sh",
            "exec bash /workspace/pod_bootstrap.lf.sh",
        ]
    )
    return ["bash", "-c", snippet]


def build_pod_env(
    *,
    run_name: str,
    mode: str,
    code_path: str,
    hf_token: str,
    self_stop: bool = True,
    extra_env: Mapping[str, str] | None = None,
    repo_id: str | None = None,
) -> dict[str, str]:
    """The pod env: token + the run contract pod_bootstrap.sh reads."""
    env = {
        "HF_TOKEN": hf_token,
        "DOCROBUST_HF_REPO": repo_id or hf_channel.REPO_ID,
        "DOCROBUST_BOOTSTRAP_PATH": hf_channel.BOOTSTRAP_PATH_IN_REPO,
        "DOCROBUST_RUN_NAME": run_name,
        "DOCROBUST_RUN_MODE": mode,
        "DOCROBUST_CODE_PATH": code_path,
        "DOCROBUST_SELF_STOP": "1" if self_stop else "0",
    }
    for key, value in (extra_env or {}).items():
        env[str(key)] = str(value)
    return env


def build_create_kwargs(
    *,
    mode: str,
    run_name: str,
    code_path: str,
    hf_token: str,
    cloud_type: str = "COMMUNITY",
    gpu_type_id: str = RTX_4090,
    gpu_count: int = 1,
    volume: int | None = None,
    disk: int | None = None,
    image: str = DEFAULT_IMAGE,
    self_stop: bool = True,
    extra_env: Mapping[str, str] | None = None,
    repo_id: str | None = None,
    public_ip: bool = False,
    allowed_cuda_versions: Sequence[str] | None = None,
    min_ram_per_gpu: int | None = None,
    data_center_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """kwargs for RunPodClient.create_pod (see runpod_api.build_create_pod_payload)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    hf_channel.validate_run_name(run_name)
    defaults = MODE_DEFAULTS[mode]
    kwargs: dict[str, Any] = {
        "image_name": image,
        "gpu_type_id": gpu_type_id,
        "cloud_type": cloud_type,
        "gpu_count": gpu_count,
        "container_disk_in_gb": disk or defaults["container_disk_in_gb"],
        "volume_in_gb": volume or defaults["volume_in_gb"],
        "volume_mount_path": "/workspace",
        "env": build_pod_env(
            run_name=run_name, mode=mode, code_path=code_path, hf_token=hf_token,
            self_stop=self_stop, extra_env=extra_env, repo_id=repo_id,
        ),
        "docker_start_cmd": build_start_cmd(),
    }
    if public_ip:
        # DEBUG fallback only - nothing in the SSH-free path needs these. Opt-in since
        # 2026-09-26: requiring a public IP left no Community RTX 4090 host to create on.
        kwargs["ports"] = ["22/tcp"]
        kwargs["support_public_ip"] = True
    if allowed_cuda_versions:
        # Host filter by the driver's CUDA version (2026-09-26: on some 580-driver hosts, which report
        # CUDA 13.0, nvidia-smi works but CUDA initialisation fails inside the container).
        kwargs["allowed_cuda_versions"] = [str(v) for v in allowed_cuda_versions]
    if min_ram_per_gpu:
        # Host RAM floor (2026-09-27: on a 60 GB host, Nemotron's D1 page embeddings - ~11 MB per page in
        # float16, ~32 GB for 2,942 pages - plus the next unit exhausted RAM and the payload was killed, rc 137).
        kwargs["min_ram_per_gpu"] = int(min_ram_per_gpu)
    if data_center_ids:
        # Data-centre allowlist (2026-09-28: three pods in EUR-IS-2 stalled at the pinned pip install while the
        # same step took ~10 min elsewhere). Host selection only; nothing the pods compute changes.
        kwargs["data_center_ids"] = [str(d) for d in data_center_ids]
    return kwargs


def parse_allowed_cuda(text: str | None) -> list[str] | None:
    """'12.8,12.9' -> ['12.8', '12.9'] (None or '' -> None: any host)."""
    if not text:
        return None
    return [v.strip() for v in text.split(",") if v.strip()]


def pod_name_for(mode: str, run_name: str) -> str:
    return f"docrobust-{mode}-{run_name}"[:63]


def parse_pod_env(items: list[str] | None) -> dict[str, str]:
    """--pod-env KEY=VALUE list -> dict, with conservative key validation."""
    out: dict[str, str] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not _ENV_KEY_RE.match(key):
            raise ValueError(
                f"--pod-env expects KEY=VALUE with an identifier key, got {item!r}"
            )
        out[key] = value
    return out


def redact_env(env: Mapping[str, str]) -> dict[str, str]:
    return {
        k: ("<redacted>" if _SECRET_KEY_RE.search(k) else v) for k, v in env.items()
    }


def redact_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    if isinstance(out.get("env"), Mapping):
        out["env"] = redact_env(out["env"])
    return out


def redact_pod(pod: Mapping[str, Any] | None) -> dict[str, Any]:
    """Whitelisted pod fields only - the API echoes env (token!) back."""
    pod = pod or {}
    return {k: pod.get(k) for k in POD_PRINT_FIELDS if k in pod}


# ---------------------------------------------------------------------------
# state file (.secrets/launch_pod_state.json)
# ---------------------------------------------------------------------------
def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {"runs": {}}


def save_state(state: dict[str, Any], path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1), encoding="utf-8")


def resolve_pod_id(args, state: dict[str, Any]) -> str:
    if args.pod_id:
        return args.pod_id
    runs = state.get("runs", {})
    if args.run_name and args.run_name in runs:
        return runs[args.run_name]["pod_id"]
    if args.run_name:
        raise SystemExit(
            f"error: no remembered pod for run '{args.run_name}' - pass --pod-id"
        )
    if state.get("last_run") and state["last_run"] in runs:
        return runs[state["last_run"]]["pod_id"]
    raise SystemExit("error: pass --run-name (remembered) or --pod-id")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch_pod_run.py",
        description=__doc__.splitlines()[0],
        allow_abbrev=False,
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mode", choices=MODES,
                        help="LAUNCH an SSH-free pod run in this mode")
    action.add_argument("--status", action="store_true",
                        help="print the pod's REST status (redacted)")
    action.add_argument("--stop", action="store_true",
                        help="stop the pod (volume persists, billing stops)")
    action.add_argument("--terminate", action="store_true",
                        help="terminate the pod - DESTROYS its disks")
    parser.add_argument("--run-name", default=None,
                        help="run name -> _ops/runs/<name>/ (required for --mode)")
    parser.add_argument("--pod-id", default=None,
                        help="explicit pod id for --status/--stop/--terminate")
    parser.add_argument("--cloud-type", default="COMMUNITY",
                        help="COMMUNITY (default) or SECURE (recommended for matrix)")
    parser.add_argument("--gpu-type", default=RTX_4090)
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--volume", type=int, default=None,
                        help=f"volume GB (default per mode: {MODE_DEFAULTS})")
    parser.add_argument("--disk", type=int, default=None,
                        help="container disk GB (default 60)")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--pod-name", default=None,
                        help="pod name (default docrobust-<mode>-<run-name>)")
    parser.add_argument("--pod-env", action="append", default=[], metavar="KEY=VALUE",
                        help="extra pod env (repeatable), e.g. VAL_SKIP_NEMO=1")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="upload code even if the working tree is dirty")
    parser.add_argument("--self-stop", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="pod stops itself after pushing results (default on)")
    parser.add_argument("--wait", action="store_true",
                        help="after create, poll until desiredStatus=RUNNING")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the redacted create payload; no uploads, no pod")
    parser.add_argument("--env-file", default=None, help="HF token env file override")
    parser.add_argument("--repo-id", default=hf_channel.REPO_ID)
    parser.add_argument("--public-ip", action="store_true",
                        help="also request 22/tcp + a public IP (DEBUG fallback; far fewer Community hosts)")
    parser.add_argument("--allowed-cuda", default=None, metavar="V1,V2",
                        help="only hosts whose driver reports one of these CUDA versions, e.g. 12.8,12.9")
    return parser


def do_launch(args) -> int:
    if not args.run_name:
        print("error: --mode requires --run-name", file=sys.stderr)
        return 2
    hf_channel.validate_run_name(args.run_name)
    extra_env = parse_pod_env(args.pod_env)
    pod_name = args.pod_name or pod_name_for(args.mode, args.run_name)

    if args.dry_run:
        head = hf_channel.head_hash()
        dirty = hf_channel.working_tree_dirty()
        if dirty:
            print("[launch] NOTE: working tree is dirty - a real launch would "
                  "refuse without --allow-dirty")
        kwargs = build_create_kwargs(
            mode=args.mode, run_name=args.run_name,
            code_path=hf_channel.code_path_for(head),
            hf_token="DRY-RUN-PLACEHOLDER",
            cloud_type=args.cloud_type, gpu_type_id=args.gpu_type,
            gpu_count=args.gpu_count, volume=args.volume, disk=args.disk,
            image=args.image, self_stop=args.self_stop, extra_env=extra_env,
            repo_id=args.repo_id, public_ip=args.public_ip, allowed_cuda_versions=parse_allowed_cuda(args.allowed_cuda),
        )
        payload = build_create_pod_payload(pod_name, **kwargs)
        print(json.dumps(redact_payload(payload), indent=1))
        print(f"[launch] dry run: nothing uploaded, no pod created "
              f"(code would ship as {hf_channel.code_path_for(head)})")
        return 0

    token = hf_channel.load_token(args.env_file)
    info = hf_channel.upload_code(token=token, allow_dirty=args.allow_dirty,
                                  repo_id=args.repo_id)
    kwargs = build_create_kwargs(
        mode=args.mode, run_name=args.run_name, code_path=info["code_path"],
        hf_token=token, cloud_type=args.cloud_type, gpu_type_id=args.gpu_type,
        gpu_count=args.gpu_count, volume=args.volume, disk=args.disk,
        image=args.image, self_stop=args.self_stop, extra_env=extra_env,
        repo_id=args.repo_id, public_ip=args.public_ip, allowed_cuda_versions=parse_allowed_cuda(args.allowed_cuda),
    )
    client = RunPodClient()
    pod = client.create_pod(pod_name, **kwargs)
    pod_id = (pod or {}).get("id")
    print(f"[launch] pod created: {json.dumps(redact_pod(pod))}")
    if not pod_id:
        print("error: create_pod returned no pod id", file=sys.stderr)
        return 1

    state = load_state()
    state.setdefault("runs", {})[args.run_name] = {
        "pod_id": pod_id,
        "mode": args.mode,
        "pod_name": pod_name,
        "code_path": info["code_path"],
        "head": info["head"],
    }
    state["last_run"] = args.run_name
    save_state(state)

    try:
        hf_channel.push_status(
            args.run_name, "launching",
            detail=f"pod {pod_id} created (mode={args.mode}, code {info['head'][:12]})",
            pod_id=pod_id, mode=args.mode, token=token, repo_id=args.repo_id,
        )
    except hf_channel.HfChannelError as exc:
        print(f"[launch] WARNING: initial status push failed ({exc}) - "
              "the pod will overwrite status.json anyway")

    if args.wait:
        pod = client.wait_for_running(
            pod_id,
            on_poll=lambda p: print(f"[launch] status: {p.get('desiredStatus')}"),
        )
        print(f"[launch] running: {json.dumps(redact_pod(pod))}")

    print(f"[launch] watch:  python scripts/hf_channel.py --watch {args.run_name}")
    print(f"[launch] status: python scripts/launch_pod_run.py --status "
          f"--run-name {args.run_name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.mode:
            return do_launch(args)
        state = load_state()
        pod_id = resolve_pod_id(args, state)
        client = RunPodClient()
        if args.status:
            print(json.dumps(redact_pod(client.get_pod(pod_id)), indent=1))
            return 0
        if args.stop:
            client.stop_pod(pod_id)
            print(f"[launch] stop requested for pod {pod_id} "
                  "(volume persists; GPU billing stops)")
            return 0
        if args.terminate:
            client.terminate_pod(pod_id)
            print(f"[launch] TERMINATED pod {pod_id} (disks destroyed)")
            return 0
    except hf_channel.HfChannelUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except hf_channel.HfChannelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
