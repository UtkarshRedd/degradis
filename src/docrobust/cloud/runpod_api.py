"""Thin typed client for the RunPod REST API (pod lifecycle only).

stdlib-only (urllib) — no new dependencies. Endpoints and field names were
verified against the live API on 2026-07-02 (docs.runpod.io/api-reference and
the OpenAPI spec at rest.runpod.io/v1/openapi.json; auth + response shape
confirmed with a real ``GET /pods`` -> 200):

    POST   /pods                create (201; body fields in
                                :func:`build_create_pod_payload`)
    GET    /pods                list
    GET    /pods/{podId}        inspect (``desiredStatus``:
                                RUNNING | EXITED | TERMINATED)
    POST   /pods/{podId}/start  start a stopped pod
    POST   /pods/{podId}/stop   stop (GPU billing stops; volume storage bills)
    DELETE /pods/{podId}        terminate (DESTROYS the pod's disk)

Payload facts from the spec: ``env`` is an object (not a name/value array),
``ports`` is an array of ``"<port>/<protocol>"`` strings, ``dockerStartCmd``
and ``dockerEntrypoint`` are arrays of strings, ``gpuTypeIds`` is an array of
GPU id strings, ``cloudType`` is ``"SECURE" | "COMMUNITY"`` (default SECURE —
COMMUNITY must be passed explicitly). The RTX 4090 GPU id is the literal
``"NVIDIA GeForce RTX 4090"`` (docs.runpod.io/references/gpu-types).

The API key is loaded from ``.secrets/runpod.env`` (``RUNPOD_API_KEY=...``);
override the file path with the ``RUNPOD_ENV_PATH`` environment variable, or
bypass the file entirely by exporting ``RUNPOD_API_KEY``. The key is never
logged, printed, or embedded in error messages.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

DEFAULT_BASE_URL = "https://rest.runpod.io/v1"

#: GPU type id for the W5 gate target (verified docs.runpod.io/references/gpu-types).
RTX_4090 = "NVIDIA GeForce RTX 4090"

#: Official RunPod PyTorch template used by the gate (docs/RUNPOD_SETUP.md).
#: NOTE: py3.11 image — torch 2.8.0+cu128 preinstalled; the gate ACCEPTS and
#: records the image torch instead of installing the project's pinned build.
DEFAULT_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

_ENV_PATH_VAR = "RUNPOD_ENV_PATH"
_KEY_VAR = "RUNPOD_API_KEY"
_CLOUD_TYPES = ("COMMUNITY", "SECURE")

#: A paid pod starts only with this set to "1": the author's explicit go for that launch.
POD_GO_VAR = "DEGRADIS_POD_GO"
#: The only Hugging Face token a pod may carry: a separate token limited to the private ops
#: repo. The release token (``.secrets/hf.env``) never goes into a pod env (Community hosts are
#: third-party machines, and the API echoes ``env`` back).
POD_TOKEN_VAR = "DEGRADIS_POD_HF_TOKEN"
_TOKEN_ENV_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def check_pod_launch_allowed(env: Mapping[str, Any] | None) -> None:
    """Raise :class:`RunPodError` unless a pod launch is allowed (see :data:`POD_GO_VAR` and
    :data:`POD_TOKEN_VAR`). Token values are compared, never printed."""
    if os.environ.get(POD_GO_VAR) != "1":
        raise RunPodError(f"refused: no pod is created unless {POD_GO_VAR}=1 "
                          "(the author's explicit go for a paid pod)")
    pod_token = os.environ.get(POD_TOKEN_VAR)
    for key in _TOKEN_ENV_KEYS:
        value = (env or {}).get(key)
        if value is not None and (not pod_token or value != pod_token):
            raise RunPodError(f"refused: the pod env carries {key}, which is not the ops-only token in "
                              f"{POD_TOKEN_VAR}; pods never receive the release token")


class RunPodError(RuntimeError):
    """API/auth/configuration failure. Never contains the API key."""

    def __init__(self, message: str, *, status: int | None = None, body: str | None = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _repo_root() -> Path:
    # src/docrobust/cloud/runpod_api.py -> cloud -> docrobust -> src -> repo
    return Path(__file__).resolve().parents[3]


def default_env_path() -> Path:
    """.secrets/runpod.env, overridable via $RUNPOD_ENV_PATH."""
    override = os.environ.get(_ENV_PATH_VAR)
    return Path(override) if override else _repo_root() / ".secrets" / "runpod.env"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines (comments/blank lines ignored, CRLF-safe)."""
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def load_api_key(env_path: str | Path | None = None) -> str:
    """Resolve the RunPod API key without ever printing it.

    Order: explicit ``env_path`` arg -> ``$RUNPOD_API_KEY`` (direct) ->
    ``$RUNPOD_ENV_PATH`` file -> ``<repo>/.secrets/runpod.env``.
    """
    if env_path is None:
        direct = os.environ.get(_KEY_VAR)
        if direct:
            return direct.strip()
    path = Path(env_path) if env_path is not None else default_env_path()
    if not path.is_file():
        raise RunPodError(
            f"RunPod API key not found: {path} does not exist and ${_KEY_VAR} is unset. "
            "Create the file with a single line 'RUNPOD_API_KEY=<key>' "
            "(console.runpod.io -> Settings -> API Keys; see docs/RUNPOD_SETUP.md step 4)."
        )
    values = parse_env_file(path)
    key = values.get(_KEY_VAR, "").strip()
    if not key:
        raise RunPodError(
            f"{path} exists but has no {_KEY_VAR}=<key> line (see docs/RUNPOD_SETUP.md step 4)."
        )
    return key


def build_create_pod_payload(
    name: str,
    *,
    image_name: str = DEFAULT_IMAGE,
    gpu_type_id: str = RTX_4090,
    cloud_type: str = "COMMUNITY",
    gpu_count: int = 1,
    container_disk_in_gb: int = 60,
    volume_in_gb: int = 20,
    volume_mount_path: str = "/workspace",
    env: Mapping[str, str] | None = None,
    ports: Sequence[str] | None = None,
    docker_start_cmd: Sequence[str] | None = None,
    docker_entrypoint: Sequence[str] | None = None,
    interruptible: bool = False,
    support_public_ip: bool | None = None,
    allowed_cuda_versions: Sequence[str] | None = None,
    min_ram_per_gpu: int | None = None,
    data_center_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """POST /pods body (field names verified against the live spec, 2026-07-02).

    Only non-default optional fields are emitted, so the payload stays minimal
    and the server-side defaults documented in the spec apply. ``env`` must be
    a str->str mapping; ``dockerStartCmd``/``dockerEntrypoint`` must be
    sequences of strings (a bare string is rejected — it would be sent as-is
    and split by the API in surprising ways).
    """
    cloud = cloud_type.upper()
    if cloud not in _CLOUD_TYPES:
        raise ValueError(f"cloud_type must be one of {_CLOUD_TYPES}, got {cloud_type!r}")
    if gpu_count < 1:
        raise ValueError(f"gpu_count must be >= 1, got {gpu_count}")

    payload: dict[str, Any] = {
        "name": name,
        "imageName": image_name,
        "cloudType": cloud,
        "computeType": "GPU",
        "gpuTypeIds": [gpu_type_id],
        "gpuCount": gpu_count,
        "containerDiskInGb": container_disk_in_gb,
        "volumeInGb": volume_in_gb,
        "volumeMountPath": volume_mount_path,
    }
    if env:
        bad = {k: v for k, v in env.items() if not isinstance(k, str) or not isinstance(v, str)}
        if bad:
            raise ValueError(f"env must map str->str; offending entries: {sorted(bad)}")
        payload["env"] = dict(env)
    for field_name, value in (
        ("ports", ports),
        ("dockerStartCmd", docker_start_cmd),
        ("dockerEntrypoint", docker_entrypoint),
    ):
        if value is not None:
            if isinstance(value, (str, bytes)):
                raise ValueError(f"{field_name} must be a sequence of strings, not a bare string")
            payload[field_name] = [str(v) for v in value]
    if interruptible:
        payload["interruptible"] = True
    if support_public_ip is not None:
        payload["supportPublicIp"] = bool(support_public_ip)
    if allowed_cuda_versions is not None:
        payload["allowedCudaVersions"] = [str(v) for v in allowed_cuda_versions]
    if min_ram_per_gpu is not None:
        if int(min_ram_per_gpu) < 1:
            raise ValueError(f"min_ram_per_gpu must be >= 1 GB, got {min_ram_per_gpu}")
        payload["minRAMPerGPU"] = int(min_ram_per_gpu)
    if data_center_ids is not None:
        if not data_center_ids:
            raise ValueError("data_center_ids must name at least one data centre")
        payload["dataCenterIds"] = [str(d) for d in data_center_ids]
    return payload


class RunPodClient:
    """Minimal pod-lifecycle client over the REST API (Bearer auth)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_api_key()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def __repr__(self) -> str:  # never leak the key via repr/logging
        return f"RunPodClient(base_url={self.base_url!r})"

    # -- transport -----------------------------------------------------------
    def _request(self, method: str, path: str, payload: Mapping[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": "docrobust-gate/0.1",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                body = resp.read()
        except urllib.error.HTTPError as err:
            err_body = ""
            try:
                err_body = err.read().decode("utf-8", errors="replace")
            except Exception:  # pragma: no cover - defensive
                pass
            raise RunPodError(
                f"{method} {path} -> HTTP {err.code}: {err_body[:500]}",
                status=err.code,
                body=err_body,
            ) from None  # drop the urllib chain: its request repr carries headers
        except urllib.error.URLError as err:
            raise RunPodError(f"{method} {path} failed: {err.reason}") from None
        if not body:
            return None
        return json.loads(body.decode("utf-8"))

    # -- pod lifecycle ---------------------------------------------------------
    def create_pod(self, name: str, **kwargs: Any) -> dict[str, Any]:
        """Create a pod (POST /pods). kwargs as in :func:`build_create_pod_payload`.

        Refuses without the pod go and with any token other than the ops-only pod token
        (:func:`check_pod_launch_allowed`); dry runs build the payload without calling this."""
        payload = build_create_pod_payload(name, **kwargs)
        check_pod_launch_allowed(payload.get("env"))
        return self._request("POST", "/pods", payload)

    def list_pods(self) -> list[dict[str, Any]]:
        return self._request("GET", "/pods") or []

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._request("GET", f"/pods/{pod_id}")

    def start_pod(self, pod_id: str) -> dict[str, Any] | None:
        """Start a stopped pod (GPU billing resumes): refused without the pod go."""
        if os.environ.get(POD_GO_VAR) != "1":
            raise RunPodError(f"refused: no pod is started unless {POD_GO_VAR}=1 "
                              "(the author's explicit go for a paid pod)")
        return self._request("POST", f"/pods/{pod_id}/start")

    def stop_pod(self, pod_id: str) -> dict[str, Any] | None:
        return self._request("POST", f"/pods/{pod_id}/stop")

    def terminate_pod(self, pod_id: str) -> None:
        """DELETE /pods/{podId} — irreversible; destroys the pod's disks."""
        self._request("DELETE", f"/pods/{pod_id}")

    # -- helpers ---------------------------------------------------------------
    def wait_for_running(
        self,
        pod_id: str,
        *,
        timeout: float = 900.0,
        poll_seconds: float = 10.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        on_poll: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll GET /pods/{id} until desiredStatus == RUNNING.

        Note this is control-plane state: the container may still be pulling
        the image afterwards, so SSH readiness needs its own retry loop.
        Raises RunPodError on TERMINATED and TimeoutError on timeout.
        """
        deadline = clock() + timeout
        while True:
            pod = self.get_pod(pod_id)
            status = pod.get("desiredStatus")
            if on_poll is not None:
                on_poll(pod)
            if status == "RUNNING":
                return pod
            if status == "TERMINATED":
                raise RunPodError(f"pod {pod_id} was terminated while waiting")
            if clock() >= deadline:
                raise TimeoutError(
                    f"pod {pod_id} not RUNNING after {timeout:.0f}s (last status: {status})"
                )
            sleep_fn(poll_seconds)


def iter_pods_by_name(client: RunPodClient, name: str) -> Iterator[dict[str, Any]]:
    """Yield pods whose name matches exactly (list_pods is small; O(n) is fine)."""
    for pod in client.list_pods():
        if pod.get("name") == name:
            yield pod
