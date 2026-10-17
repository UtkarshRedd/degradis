"""Tests for the W5 gate tooling: docrobust.cloud.runpod_api + scripts/gate_pod.py.

No network anywhere: the client takes an injectable ``opener`` (fake urlopen),
key loading runs against tmp_path files, and gate_pod is exercised only through
its pure helpers (ssh argv construction, remote-command building, sentinel
parsing, CRLF normalization, registry-derived budget math) — no pod is ever
contacted. The pod-side shell scripts get ``bash -n`` syntax checks (skipped
when bash is absent) plus byte-level contract assertions.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from docrobust.cloud.runpod_api import (
    DEFAULT_BASE_URL,
    DEFAULT_IMAGE,
    RTX_4090,
    RunPodClient,
    RunPodError,
    build_create_pod_payload,
    default_env_path,
    load_api_key,
    parse_env_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# payload construction (field names verified against the live spec 2026-07-02)
# ---------------------------------------------------------------------------
class TestCreatePodPayload:
    def test_gate_defaults(self):
        p = build_create_pod_payload("docrobust-gate-w5")
        assert p["name"] == "docrobust-gate-w5"
        assert p["imageName"] == DEFAULT_IMAGE
        assert p["cloudType"] == "COMMUNITY"  # REST default is SECURE; must be explicit
        assert p["computeType"] == "GPU"
        assert p["gpuTypeIds"] == [RTX_4090] == ["NVIDIA GeForce RTX 4090"]
        assert p["gpuCount"] == 1
        assert p["containerDiskInGb"] == 60
        assert p["volumeInGb"] == 20
        assert p["volumeMountPath"] == "/workspace"
        # optional fields stay absent so server-side defaults apply
        for absent in ("env", "ports", "dockerStartCmd", "dockerEntrypoint",
                       "interruptible", "supportPublicIp", "templateId"):
            assert absent not in p

    def test_env_is_an_object_not_a_list(self):
        p = build_create_pod_payload("x", env={"HF_TOKEN": "t", "A": "1"})
        assert p["env"] == {"HF_TOKEN": "t", "A": "1"}
        assert isinstance(p["env"], dict)

    def test_env_rejects_non_string_values(self):
        with pytest.raises(ValueError, match="env must map str->str"):
            build_create_pod_payload("x", env={"N": 3})

    def test_cloud_type_normalized_and_validated(self):
        assert build_create_pod_payload("x", cloud_type="secure")["cloudType"] == "SECURE"
        with pytest.raises(ValueError, match="cloud_type"):
            build_create_pod_payload("x", cloud_type="ON_PREM")

    def test_docker_start_cmd_must_be_a_sequence(self):
        p = build_create_pod_payload("x", docker_start_cmd=["bash", "-c", "sleep infinity"])
        assert p["dockerStartCmd"] == ["bash", "-c", "sleep infinity"]
        with pytest.raises(ValueError, match="dockerStartCmd"):
            build_create_pod_payload("x", docker_start_cmd="bash -c 'sleep infinity'")

    def test_ports_format_passthrough(self):
        assert build_create_pod_payload("x", ports=["22/tcp", "8888/http"])["ports"] == [
            "22/tcp",
            "8888/http",
        ]

    def test_optional_flags(self):
        p = build_create_pod_payload(
            "x", interruptible=True, support_public_ip=True, allowed_cuda_versions=["12.8"]
        )
        assert p["interruptible"] is True
        assert p["supportPublicIp"] is True
        assert p["allowedCudaVersions"] == ["12.8"]

    def test_gpu_count_validated(self):
        with pytest.raises(ValueError, match="gpu_count"):
            build_create_pod_payload("x", gpu_count=0)

    def test_payload_is_json_serializable(self):
        json.dumps(build_create_pod_payload("x", env={"A": "b"}, ports=["22/tcp"]))


# ---------------------------------------------------------------------------
# API-key loading (.secrets/runpod.env contract)
# ---------------------------------------------------------------------------
class TestLoadApiKey:
    def test_reads_key_from_file(self, tmp_path):
        env = tmp_path / "runpod.env"
        env.write_text("RUNPOD_API_KEY=rpa_test_key_123\n", encoding="utf-8")
        assert load_api_key(env) == "rpa_test_key_123"

    def test_crlf_comments_and_quotes_tolerated(self, tmp_path):
        env = tmp_path / "runpod.env"
        env.write_bytes(b"# comment\r\n\r\nRUNPOD_API_KEY='rpa_x'\r\n")
        assert load_api_key(env) == "rpa_x"

    def test_direct_env_var_wins_over_default_file(self, monkeypatch):
        monkeypatch.setenv("RUNPOD_API_KEY", "rpa_from_env")
        assert load_api_key() == "rpa_from_env"

    def test_env_path_var_overrides_default_location(self, tmp_path, monkeypatch):
        env = tmp_path / "elsewhere.env"
        env.write_text("RUNPOD_API_KEY=rpa_elsewhere\n", encoding="utf-8")
        monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
        monkeypatch.setenv("RUNPOD_ENV_PATH", str(env))
        assert default_env_path() == env
        assert load_api_key() == "rpa_elsewhere"

    def test_missing_file_raises_actionable_error(self, tmp_path, monkeypatch):
        monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
        with pytest.raises(RunPodError, match="RUNPOD_SETUP"):
            load_api_key(tmp_path / "nope.env")

    def test_file_without_key_line_raises(self, tmp_path):
        env = tmp_path / "runpod.env"
        env.write_text("OTHER=1\n", encoding="utf-8")
        with pytest.raises(RunPodError, match="no RUNPOD_API_KEY"):
            load_api_key(env)

    def test_parse_env_file_multiple_keys(self, tmp_path):
        env = tmp_path / "hf.env"
        env.write_text('HF_TOKEN="hf_abc"\nHF_ORG=someorg\n', encoding="utf-8")
        assert parse_env_file(env) == {"HF_TOKEN": "hf_abc", "HF_ORG": "someorg"}


# ---------------------------------------------------------------------------
# client transport (fake opener; zero network)
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


class FakeOpener:
    """Records urllib Requests and replays queued responses/exceptions."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append((req, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(json.dumps(outcome).encode("utf-8") if outcome is not None else b"")


def make_client(*outcomes) -> tuple[RunPodClient, FakeOpener]:
    opener = FakeOpener(*outcomes)
    return RunPodClient(api_key="rpa_secret", opener=opener), opener


@pytest.fixture
def pod_go(monkeypatch):
    """The author's pod go plus the ops-only pod token "t" (what a real launch needs)."""
    monkeypatch.setenv("DEGRADIS_POD_GO", "1")
    monkeypatch.setenv("DEGRADIS_POD_HF_TOKEN", "t")


class TestPodLaunchGuard:
    """No paid pod without the go; a pod never carries a token other than the ops-only one."""

    def test_create_refused_without_go(self, monkeypatch):
        monkeypatch.delenv("DEGRADIS_POD_GO", raising=False)
        client, opener = make_client({"id": "abc123"})
        with pytest.raises(RunPodError, match="DEGRADIS_POD_GO"):
            client.create_pod("x")
        assert opener.requests == []

    def test_start_refused_without_go(self, monkeypatch):
        monkeypatch.delenv("DEGRADIS_POD_GO", raising=False)
        client, opener = make_client({})
        with pytest.raises(RunPodError, match="DEGRADIS_POD_GO"):
            client.start_pod("p1")
        assert opener.requests == []

    @pytest.mark.parametrize("key", ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"])
    def test_create_refused_with_other_token(self, monkeypatch, key):
        monkeypatch.setenv("DEGRADIS_POD_GO", "1")
        monkeypatch.setenv("DEGRADIS_POD_HF_TOKEN", "hf_OPS_value_456")
        client, opener = make_client({"id": "abc123"})
        with pytest.raises(RunPodError, match="DEGRADIS_POD_HF_TOKEN") as excinfo:
            client.create_pod("x", env={key: "hf_RELEASE_value_123"})
        assert "hf_RELEASE_value_123" not in str(excinfo.value) and "hf_OPS_value_456" not in str(excinfo.value)
        assert opener.requests == []

    def test_create_refused_with_token_but_no_pod_token(self, monkeypatch):
        monkeypatch.setenv("DEGRADIS_POD_GO", "1")
        monkeypatch.delenv("DEGRADIS_POD_HF_TOKEN", raising=False)
        client, opener = make_client({"id": "abc123"})
        with pytest.raises(RunPodError):
            client.create_pod("x", env={"HF_TOKEN": "t"})
        assert opener.requests == []

    def test_create_allowed_without_token(self, monkeypatch):
        monkeypatch.setenv("DEGRADIS_POD_GO", "1")
        monkeypatch.delenv("DEGRADIS_POD_HF_TOKEN", raising=False)
        client, opener = make_client({"id": "abc123"})
        assert client.create_pod("x", env={"A": "1"})["id"] == "abc123"
        assert len(opener.requests) == 1

    def test_stop_and_terminate_need_no_go(self, monkeypatch):
        monkeypatch.delenv("DEGRADIS_POD_GO", raising=False)
        client, opener = make_client({}, None)
        client.stop_pod("p1")
        client.terminate_pod("p1")
        assert len(opener.requests) == 2


class TestRunPodClient:
    def test_create_pod_posts_verified_payload(self, pod_go):
        client, opener = make_client({"id": "abc123", "desiredStatus": "RUNNING"})
        pod = client.create_pod("docrobust-gate-w5", env={"HF_TOKEN": "t"})
        assert pod["id"] == "abc123"
        req, timeout = opener.requests[0]
        assert req.get_method() == "POST"
        assert req.full_url == f"{DEFAULT_BASE_URL}/pods"
        assert req.get_header("Authorization") == "Bearer rpa_secret"
        assert req.get_header("Content-type") == "application/json"
        body = json.loads(req.data.decode("utf-8"))
        assert body["gpuTypeIds"] == ["NVIDIA GeForce RTX 4090"]
        assert body["cloudType"] == "COMMUNITY"
        assert body["imageName"] == DEFAULT_IMAGE
        assert body["env"] == {"HF_TOKEN": "t"}
        assert timeout == client.timeout

    @pytest.mark.parametrize(
        ("call", "method", "path", "has_body"),
        [
            (lambda c: c.list_pods(), "GET", "/pods", False),
            (lambda c: c.get_pod("p1"), "GET", "/pods/p1", False),
            (lambda c: c.start_pod("p1"), "POST", "/pods/p1/start", False),
            (lambda c: c.stop_pod("p1"), "POST", "/pods/p1/stop", False),
            (lambda c: c.terminate_pod("p1"), "DELETE", "/pods/p1", False),
        ],
    )
    def test_lifecycle_endpoints(self, call, method, path, has_body, pod_go):
        client, opener = make_client({} if method != "DELETE" else None)
        call(client)
        req, _ = opener.requests[0]
        assert req.get_method() == method
        assert req.full_url == f"{DEFAULT_BASE_URL}{path}"
        assert (req.data is not None) == has_body

    def test_list_pods_empty_body_is_empty_list(self):
        client, _ = make_client(None)  # rest API may return an empty body
        assert client.list_pods() == []

    def test_http_error_maps_to_runpod_error_without_leaking_key(self):
        err = urllib.error.HTTPError(
            url=f"{DEFAULT_BASE_URL}/pods", code=401, msg="unauthorized",
            hdrs=None, fp=io.BytesIO(b'{"error":"unauthorized"}'),
        )
        client, _ = make_client(err)
        with pytest.raises(RunPodError) as excinfo:
            client.list_pods()
        assert excinfo.value.status == 401
        assert "unauthorized" in str(excinfo.value)
        assert "rpa_secret" not in str(excinfo.value)

    def test_url_error_maps_to_runpod_error(self):
        client, _ = make_client(urllib.error.URLError("dns failure"))
        with pytest.raises(RunPodError, match="dns failure"):
            client.list_pods()

    def test_repr_never_contains_key(self):
        client, _ = make_client()
        assert "rpa_secret" not in repr(client)

    def test_wait_for_running_polls_until_running(self):
        client, opener = make_client(
            {"desiredStatus": "EXITED"},
            {"desiredStatus": "EXITED"},
            {"desiredStatus": "RUNNING", "id": "p1"},
        )
        sleeps: list[float] = []
        ticks = iter(range(100))
        pod = client.wait_for_running(
            "p1", poll_seconds=5, sleep_fn=sleeps.append, clock=lambda: float(next(ticks))
        )
        assert pod["desiredStatus"] == "RUNNING"
        assert sleeps == [5, 5]
        assert len(opener.requests) == 3

    def test_wait_for_running_terminated_raises(self):
        client, _ = make_client({"desiredStatus": "TERMINATED"})
        with pytest.raises(RunPodError, match="terminated"):
            client.wait_for_running("p1", sleep_fn=lambda s: None)

    def test_wait_for_running_times_out(self):
        client, _ = make_client(*[{"desiredStatus": "EXITED"}] * 50)
        clock_values = iter([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
        with pytest.raises(TimeoutError, match="not RUNNING"):
            client.wait_for_running(
                "p1", timeout=250.0, sleep_fn=lambda s: None, clock=lambda: next(clock_values)
            )


# ---------------------------------------------------------------------------
# gate_pod CLI wiring (pure helpers only; no ssh, no API)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def gate_pod():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "gate_pod", REPO_ROOT / "scripts" / "gate_pod.py"
    )
    module = importlib.util.module_from_spec(spec)
    # Must be registered BEFORE exec_module: @dataclass under
    # `from __future__ import annotations` resolves string annotations via
    # sys.modules[cls.__module__] and crashes on an unregistered module.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestGatePodCLI:
    def test_actions_are_mutually_exclusive_and_required(self, gate_pod, capsys):
        parser = gate_pod.build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])  # an action is required
        with pytest.raises(SystemExit):
            parser.parse_args(["--deploy", "--run"])
        capsys.readouterr()

    def test_defaults_match_the_gate_plan(self, gate_pod):
        args = gate_pod.build_parser().parse_args(["--deploy"])
        assert args.deploy is True
        assert args.name == "docrobust-gate-w5"
        assert args.cloud_type == "COMMUNITY"
        assert args.gpu_type == "NVIDIA GeForce RTX 4090"
        assert args.image == DEFAULT_IMAGE
        assert args.container_disk == 60
        assert args.volume == 20
        assert args.self_stop is False

    def test_run_flags(self, gate_pod):
        args = gate_pod.build_parser().parse_args(
            ["--run", "--self-stop", "--n-pages", "80", "--models", "vidore/colSmol-256M"]
        )
        assert args.run and args.self_stop
        assert args.n_pages == 80
        assert args.models == ["vidore/colSmol-256M"]

    def test_build_ssh_cmd_proxy_target(self, gate_pod, tmp_path):
        key = tmp_path / "runpod_ed25519"
        target = gate_pod.proxy_target("podabc")
        assert target.label == "proxy" and target.port is None
        cmd = gate_pod.build_ssh_cmd(target, key, remote_command="true", batch_mode=True)
        assert cmd[0] == "ssh"
        assert cmd[cmd.index("-i") + 1] == str(key)
        assert "podabc@ssh.runpod.io" in cmd
        assert cmd[-1] == "true"  # remote command is the final argv entry
        assert "BatchMode=yes" in cmd
        assert "StrictHostKeyChecking=accept-new" in cmd
        assert "-p" not in cmd  # proxy uses ssh's default port

    def test_build_ssh_cmd_direct_target_has_port_flag(self, gate_pod, tmp_path):
        key = tmp_path / "runpod_ed25519"
        target = gate_pod.SshTarget(user="root", host="203.0.113.7", port=10341, label="direct")
        cmd = gate_pod.build_ssh_cmd(target, key, remote_command="true")
        assert cmd[cmd.index("-p") + 1] == "10341"
        # -p must come before the destination, and the destination before the command
        assert cmd.index("-p") < cmd.index("root@203.0.113.7") < cmd.index("true")
        assert "BatchMode=yes" not in cmd

    def test_ssh_target_describe(self, gate_pod):
        assert gate_pod.proxy_target("p1").describe() == "p1@ssh.runpod.io (proxy)"
        direct = gate_pod.SshTarget(user="root", host="1.2.3.4", port=999, label="direct")
        assert direct.describe() == "root@1.2.3.4 -p 999 (direct)"

    def test_remote_benchmark_command_wiring(self, gate_pod):
        assert gate_pod.remote_benchmark_command() == "bash -s"
        with_stop = gate_pod.remote_benchmark_command(self_stop=True)
        assert with_stop.endswith("bash -s -- --self-stop")
        full = gate_pod.remote_benchmark_command(
            self_stop=True, n_pages=80,
            models=["vidore/colSmol-256M", "vidore/colqwen2-v1.0"], batches=[4, 8],
        )
        assert "GATE_N_PAGES=80" in full
        assert "GATE_MODELS='vidore/colSmol-256M vidore/colqwen2-v1.0'" in full
        assert "GATE_BATCHES='4 8'" in full
        assert full.endswith("bash -s -- --self-stop")

    def test_remote_command_pod_id_plumbing(self, gate_pod):
        # SSH sessions do not inherit RunPod env, so the pod id must travel as
        # an explicit script argument — with self-stop AND without (the script
        # also stamps it into gate_results.json).
        assert gate_pod.remote_benchmark_command(self_stop=True, pod_id="podabc") == (
            "bash -s -- --self-stop --pod-id podabc"
        )
        assert gate_pod.remote_benchmark_command(pod_id="podabc") == "bash -s -- --pod-id podabc"
        assert gate_pod.remote_benchmark_command(pod_id=None) == "bash -s"
        full = gate_pod.remote_benchmark_command(self_stop=True, pod_id="p-1_X", n_pages=80)
        assert full.startswith("GATE_N_PAGES=80 ")
        assert full.endswith("bash -s -- --self-stop --pod-id p-1_X")

    def test_remote_command_rejects_shell_unsafe_pod_id(self, gate_pod):
        for bad in ("pod; rm -rf /", "pod id", "pod'id", "$(boom)"):
            with pytest.raises(ValueError, match="not shell-safe"):
                gate_pod.remote_benchmark_command(pod_id=bad)

    def test_benchmark_script_exists_and_is_normalized_to_lf(self, gate_pod):
        script = gate_pod.read_benchmark_script()
        assert script.startswith(b"#!/usr/bin/env bash")
        assert b"\r\n" not in script  # CRLF would break bash on the pod
        assert b"runpodctl pod stop" in script  # self-stop path present
        assert b"===GATE_RESULTS_BEGIN===" in script

    def test_benchmark_script_self_stop_survives_missing_env(self, gate_pod):
        # SSH sessions do not inherit RunPod env (verified live: unbound
        # RUNPOD_POD_ID) — the script must take --pod-id, fall back to
        # /etc/rp_environment, and re-export the id for results stamping.
        script = gate_pod.read_benchmark_script()
        assert b"--pod-id" in script
        assert b"/etc/rp_environment" in script
        assert b'export RUNPOD_POD_ID="$POD_ID"' in script
        assert b"self_stop_pod" in script  # trap calls the guarded function
        # the trap body must not expand a bare $RUNPOD_POD_ID (set -u crash)
        assert b'trap self_stop_pod EXIT' in script
        assert b'runpodctl pod stop "$RUNPOD_POD_ID"' not in script

    def test_parse_gate_results_roundtrip(self, gate_pod):
        payload = {"schema": "docrobust.gate_results.v1", "models": []}
        output = (
            "[gate] noise\n===GATE_RESULTS_BEGIN===\n"
            + json.dumps(payload)
            + "\n===GATE_RESULTS_END===\n[gate] done\n"
        )
        assert gate_pod.parse_gate_results(output) == payload
        assert gate_pod.parse_gate_results("no sentinels here") is None
        assert gate_pod.parse_gate_results("===GATE_RESULTS_BEGIN===garbage===GATE_RESULTS_END===") is None

    def test_redacted_pod_hides_env(self, gate_pod):
        pod = {"id": "p1", "env": {"HF_TOKEN": "hf_secret"}}
        redacted = gate_pod.redacted_pod(pod)
        assert redacted["env"] == "<redacted>"
        assert "hf_secret" not in json.dumps(redacted)
        assert pod["env"] == {"HF_TOKEN": "hf_secret"}  # original untouched

    def test_summary_prints_budget_derivation(self, gate_pod, capsys):
        results = {
            "n_pages": 60,
            "matrix_pages_per_model": 490000,  # what the POD computed against
            "env": {"gpu_name": "NVIDIA GeForce RTX 4090", "torch": "2.8.0"},
            "models": [
                {
                    "model": "vidore/colSmol-256M",
                    "status": "ok",
                    "clean": [
                        {"batch": 4, "status": "ok", "pages_per_s": 12.0, "vram_alloc_gb": 4.0},
                        {"batch": 8, "status": "oom"},
                    ],
                    "corrupted": {
                        "condition": "defocus_blur:2", "batch": 8, "status": "ok",
                        "end_to_end_pages_per_s": 10.0, "throughput_cost_vs_clean_pct": 20.0,
                        "corruption_cpu_s_per_page": 0.02,
                    },
                    "matrix_hours_at_best_batch": 11.3,
                },
                {"model": "vidore/colqwen2.5-v0.2", "status": "gated", "error": "403 gated repo"},
            ],
        }
        gate_pod.print_summary(results)
        out = capsys.readouterr().out
        assert "vidore/colSmol-256M" in out
        assert "11.3" in out
        assert "OOM" in out
        assert "GATED" in out
        # per-entry hours are labelled with the page total the POD recorded ...
        assert "per 490000-page model pass" in out
        # ... while the budget formula uses the registry-derived total + basis
        total, basis = gate_pod.matrix_budget()
        assert f"hours = {total} / (pages_per_s * 3600)" in out
        assert f"basis: {basis}" in out
        # an explicit override replaces the registry figure verbatim
        gate_pod.print_summary(results, pages_override=123456)
        out = capsys.readouterr().out
        assert "hours = 123456 /" in out
        assert "--pages-override 123456" in out


# ---------------------------------------------------------------------------
# direct-TCP fallback: pod JSON parsing + target resolution (no ssh, no API)
# ---------------------------------------------------------------------------
class TestDirectTargetFromPod:
    def test_full_mapping_parses(self, gate_pod):
        pod = {"publicIp": "203.0.113.7", "portMappings": {"22": 10341}}
        target = gate_pod.direct_target_from_pod(pod)
        assert target == gate_pod.SshTarget(
            user="root", host="203.0.113.7", port=10341, label="direct"
        )

    def test_live_pod_shape_without_public_ip_is_none(self, gate_pod):
        # Exact shape of the W5 gate pod (deployed without supportPublicIp,
        # 2026-07-02): publicIp is "" and there is NO portMappings key at all.
        pod = {"publicIp": "", "ports": ["8888/http", "22/tcp"], "desiredStatus": "RUNNING"}
        assert gate_pod.direct_target_from_pod(pod) is None

    def test_missing_keys_entirely_is_none(self, gate_pod):
        assert gate_pod.direct_target_from_pod({}) is None

    def test_null_port_mappings_is_none(self, gate_pod):
        # spec: portMappings is nullable while the pod initializes
        pod = {"publicIp": "203.0.113.7", "portMappings": None}
        assert gate_pod.direct_target_from_pod(pod) is None

    def test_mapping_without_port_22_is_none(self, gate_pod):
        pod = {"publicIp": "203.0.113.7", "portMappings": {"8888": 20000}}
        assert gate_pod.direct_target_from_pod(pod) is None

    def test_string_public_port_and_int_key_tolerated(self, gate_pod):
        assert gate_pod.direct_target_from_pod(
            {"publicIp": "1.2.3.4", "portMappings": {"22": "10341"}}
        ).port == 10341
        assert gate_pod.direct_target_from_pod(
            {"publicIp": "1.2.3.4", "portMappings": {22: 555}}
        ).port == 555


class FakePodClient:
    """get_pod-only stand-in for RunPodClient (records calls)."""

    def __init__(self, pod):
        self.pod = pod
        self.get_pod_calls = []

    def get_pod(self, pod_id):
        self.get_pod_calls.append(pod_id)
        return self.pod


class TestResolveSshTarget:
    KEY = Path("unused_key")

    def test_proxy_works_pod_never_fetched(self, gate_pod, monkeypatch, capsys):
        monkeypatch.setattr(gate_pod, "ssh_preflight", lambda target, key: (True, ""))
        client = FakePodClient({"publicIp": "", "ports": []})
        target = gate_pod.resolve_ssh_target(client, "podabc", self.KEY)
        assert target == gate_pod.proxy_target("podabc")
        assert client.get_pod_calls == []  # no API round-trip on the happy path
        assert "[gate] ssh path: podabc@ssh.runpod.io (proxy)" in capsys.readouterr().out

    def test_falls_back_to_direct_when_proxy_rejects_key(self, gate_pod, monkeypatch, capsys):
        attempts = []

        def fake_preflight(target, key):
            attempts.append(target.label)
            if target.label == "proxy":
                return False, "Permission denied (publickey)."
            return True, ""

        monkeypatch.setattr(gate_pod, "ssh_preflight", fake_preflight)
        client = FakePodClient({"publicIp": "203.0.113.7", "portMappings": {"22": 10341}})
        target = gate_pod.resolve_ssh_target(client, "podabc", self.KEY)
        assert attempts == ["proxy", "direct"]
        assert client.get_pod_calls == ["podabc"]
        assert target == gate_pod.SshTarget(
            user="root", host="203.0.113.7", port=10341, label="direct"
        )
        assert "[gate] ssh path: root@203.0.113.7 -p 10341 (direct)" in capsys.readouterr().out

    def test_no_direct_endpoint_exits_3_with_extended_help(self, gate_pod, monkeypatch, capsys):
        monkeypatch.setattr(
            gate_pod, "ssh_preflight", lambda target, key: (False, "Permission denied")
        )
        client = FakePodClient({"publicIp": "", "ports": ["8888/http", "22/tcp"]})
        with pytest.raises(SystemExit) as excinfo:
            gate_pod.resolve_ssh_target(client, "podabc", self.KEY)
        assert excinfo.value.code == 3
        out = capsys.readouterr().out
        assert "no public IP / port-22 mapping" in out
        assert "22/tcp" in out  # help now explains the direct-path deploy requirement
        assert "SSH Public Keys" in out  # original console-registration help retained

    def test_direct_endpoint_that_also_fails_exits_3(self, gate_pod, monkeypatch, capsys):
        monkeypatch.setattr(
            gate_pod, "ssh_preflight", lambda target, key: (False, "Connection refused")
        )
        client = FakePodClient({"publicIp": "203.0.113.7", "portMappings": {"22": 10341}})
        with pytest.raises(SystemExit) as excinfo:
            gate_pod.resolve_ssh_target(client, "podabc", self.KEY)
        assert excinfo.value.code == 3
        assert client.get_pod_calls == ["podabc"]
        capsys.readouterr()


class TestCmdDeployWiring:
    def test_deploy_always_requests_tcp22_and_public_ip(self, gate_pod, monkeypatch, capsys):
        created: dict = {}

        class FakeCreateClient:
            def create_pod(self, name, **kwargs):
                created["name"] = name
                created.update(kwargs)
                return {"id": "pod123", "desiredStatus": "RUNNING", "costPerHr": 0.34}

        monkeypatch.setattr(gate_pod, "RunPodClient", FakeCreateClient)
        monkeypatch.setattr(gate_pod, "collect_pod_env", lambda: {})
        monkeypatch.setattr(gate_pod, "save_state", lambda state: None)  # keep .secrets untouched
        args = gate_pod.build_parser().parse_args(["--deploy"])
        assert gate_pod.cmd_deploy(args) == 0
        assert created["ports"] == ["22/tcp"]
        assert created["support_public_ip"] is True
        capsys.readouterr()


# ---------------------------------------------------------------------------
# matrix budget: registry-derived page total (mock registry; no hardcoded 490K)
# ---------------------------------------------------------------------------
class TestMatrixBudget:
    def _fake_registry(self):
        return SimpleNamespace(
            SUBSETS={
                "a": SimpleNamespace(tier="redistributable", approx_corpus_pages=100, grid="v1.0"),
                "b": SimpleNamespace(tier="loader_only", approx_corpus_pages=40, grid="v1.0"),
                "c": SimpleNamespace(tier="loader_only", approx_corpus_pages=10, grid="v1.0"),
                # eval-only placeholders (huge on purpose) must NOT be counted
                "d": SimpleNamespace(tier="eval_only", approx_corpus_pages=400000, grid="v1.0"),
                # v1.1 hard-split subsets run on their own grid: NOT in the v1.0 budget
                "e": SimpleNamespace(tier="loader_only", approx_corpus_pages=2942, grid="v1.1"),
            }
        )

    def test_computed_from_registry_excluding_eval_only(self, gate_pod, monkeypatch):
        monkeypatch.setattr(gate_pod, "registry", self._fake_registry())
        total, basis = gate_pod.matrix_budget()
        assert total == 150 * gate_pod.GRID_CONDITIONS == 150 * 49
        assert "150" in basis and "49" in basis
        assert "400000" not in basis and "2942" not in basis

    def test_real_registry_consistency(self, gate_pod):
        from docrobust.data import registry as real_registry

        expected_pages = sum(
            s.approx_corpus_pages
            for s in real_registry.SUBSETS.values()
            if s.tier != "eval_only" and s.grid == "v1.0"  # v1.0 budget: v1.0 grid only
        )
        total, basis = gate_pod.matrix_budget()
        assert total == expected_pages * gate_pod.GRID_CONDITIONS
        assert str(expected_pages) in basis

    def test_pages_override_wins_and_says_so(self, gate_pod, monkeypatch):
        # override must not even touch the registry
        monkeypatch.setattr(gate_pod, "registry", None)
        total, basis = gate_pod.matrix_budget(490000)
        assert total == 490000
        assert basis == "--pages-override 490000"

    def test_pages_override_validated(self, gate_pod):
        with pytest.raises(ValueError, match="pages_override"):
            gate_pod.matrix_budget(0)
        with pytest.raises(ValueError, match="pages_override"):
            gate_pod.matrix_budget(-5)

    def test_cli_exposes_pages_override(self, gate_pod):
        args = gate_pod.build_parser().parse_args(["--collect", "--pages-override", "490000"])
        assert args.pages_override == 490000
        assert gate_pod.build_parser().parse_args(["--collect"]).pages_override is None


# ---------------------------------------------------------------------------
# cmd_run argv plumbing: pod id + self-stop reach the remote command
# (everything ssh/API-shaped is monkeypatched; nothing leaves the process)
# ---------------------------------------------------------------------------
class TestCmdRunArgvPlumbing:
    def _wire(self, gate_pod, monkeypatch, tmp_path, run_output: str):
        key = tmp_path / "runpod_ed25519"
        key.write_text("fake private key", encoding="utf-8")
        captured: dict = {}
        monkeypatch.setattr(gate_pod, "_require_ssh_exe", lambda: None)
        monkeypatch.setattr(gate_pod, "RunPodClient", lambda: object())
        monkeypatch.setattr(gate_pod, "resolve_pod_id", lambda args: "pod42abc")
        monkeypatch.setattr(
            gate_pod, "resolve_ssh_target",
            lambda client, pod_id, ssh_key: gate_pod.proxy_target(pod_id),
        )
        monkeypatch.setattr(gate_pod, "ship_repo", lambda target, ssh_key: None)
        monkeypatch.setattr(gate_pod, "RUN_LOG", tmp_path / "gate_run.log")

        def fake_run_streaming(cmd, stdin_bytes):
            captured["cmd"] = cmd
            captured["stdin"] = stdin_bytes
            return 0, run_output

        monkeypatch.setattr(gate_pod, "run_streaming", fake_run_streaming)
        return key, captured

    def test_self_stop_run_forwards_pod_id(self, gate_pod, monkeypatch, tmp_path, capsys):
        key, captured = self._wire(gate_pod, monkeypatch, tmp_path, "[gate] done, no sentinels")
        args = gate_pod.build_parser().parse_args(
            ["--run", "--self-stop", "--ssh-key", str(key), "--out", str(tmp_path / "r.json")]
        )
        assert gate_pod.cmd_run(args) == 0
        remote = captured["cmd"][-1]  # remote command is the final ssh argv entry
        assert remote.endswith("bash -s -- --self-stop --pod-id pod42abc")
        assert captured["stdin"].startswith(b"#!/usr/bin/env bash")
        capsys.readouterr()

    def test_pod_id_forwarded_even_without_self_stop(self, gate_pod, monkeypatch, tmp_path, capsys):
        key, captured = self._wire(gate_pod, monkeypatch, tmp_path, "[gate] done, no sentinels")
        args = gate_pod.build_parser().parse_args(
            ["--run", "--ssh-key", str(key), "--out", str(tmp_path / "r.json")]
        )
        assert gate_pod.cmd_run(args) == 0
        assert captured["cmd"][-1].endswith("bash -s -- --pod-id pod42abc")
        capsys.readouterr()

    def test_run_saves_results_and_prints_override_budget(
        self, gate_pod, monkeypatch, tmp_path, capsys
    ):
        payload = {"schema": "docrobust.gate_results.v1", "models": [], "env": {}, "n_pages": 60}
        output = (
            "===GATE_RESULTS_BEGIN===\n" + json.dumps(payload) + "\n===GATE_RESULTS_END===\n"
        )
        key, _ = self._wire(gate_pod, monkeypatch, tmp_path, output)
        out_path = tmp_path / "r.json"
        args = gate_pod.build_parser().parse_args(
            ["--run", "--ssh-key", str(key), "--out", str(out_path),
             "--pages-override", "490000"]
        )
        assert gate_pod.cmd_run(args) == 0
        assert json.loads(out_path.read_text(encoding="utf-8")) == payload
        printed = capsys.readouterr().out
        assert "hours = 490000 /" in printed
        assert "--pages-override 490000" in printed


# ---------------------------------------------------------------------------
# pod-side shell scripts: bash -n syntax gates + byte-level contract checks
# ---------------------------------------------------------------------------
POD_SCRIPTS = ["gate_benchmark.sh", "pod_build_shards.sh"]


def _bash_exe() -> str:
    bash = shutil.which("bash")
    if bash is None:
        # Windows: Git Bash usually is not on PATH, but git.exe is —
        # <git-root>/bin/bash.exe sits one level up from cmd/git.exe.
        git = shutil.which("git")
        if git is not None:
            candidate = Path(git).resolve().parents[1] / "bin" / "bash.exe"
            if candidate.is_file():
                bash = str(candidate)
    if bash is None:
        pytest.skip("bash not on PATH")
    try:
        probe = subprocess.run([bash, "-c", "true"], capture_output=True, timeout=30)
    except OSError:
        pytest.skip("bash exists but cannot be executed")
    if probe.returncode != 0:
        pytest.skip("bash present but not functional (WSL stub without a distro?)")
    return bash


class TestPodShellScripts:
    @pytest.mark.parametrize("script", POD_SCRIPTS)
    def test_bash_syntax_clean(self, script):
        bash = _bash_exe()
        # Feed LF-normalized bytes over stdin (matches how gate_benchmark.sh is
        # shipped, and sidesteps Windows-vs-POSIX path translation entirely).
        source = (REPO_ROOT / "scripts" / script).read_bytes().replace(b"\r\n", b"\n")
        proc = subprocess.run([bash, "-n"], input=source, capture_output=True, timeout=60)
        assert proc.returncode == 0, (
            f"bash -n rejected {script}:\n{proc.stderr.decode('utf-8', errors='replace')}"
        )

    def test_pod_build_shards_contract(self):
        text = (REPO_ROOT / "scripts" / "pod_build_shards.sh").read_bytes().replace(b"\r\n", b"\n")
        assert text.startswith(b"#!/usr/bin/env bash")
        assert b"set -euo pipefail" in text
        # loader-tier rationale is a required doc-comment (licensing decision)
        assert b"never" in text.lower() and b"loader" in text.lower()
        # pipeline stages present and invoked in the contract order
        stages = (
            b"python scripts/export_corpus.py",
            b"python scripts/build_shards.py",
            b"python scripts/verify.py",
        )
        positions = [text.index(s) for s in stages]  # raises if any stage missing
        assert positions == sorted(positions)
        assert b"--jpeg-quality 85" in text
        assert b"--sample 20" in text
        assert b"SHARDS_DONE" in text  # completion sentinel with counts
        assert b"HF_HOME=/workspace/hf" in text
