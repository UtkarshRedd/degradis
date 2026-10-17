"""Tests for the W5' pod-validation tooling: scripts/validate_pod.py +
scripts/pod_validate.sh (+ the detached-execution contract shared with
scripts/matrix_pod.sh).

No network anywhere: validate_pod is exercised through its pure helpers
(remote-command building, status-file parsing, follow polling, sentinel
parsing, summary printing, ETA math) with everything ssh/API-shaped
monkeypatched; the pod-side shell scripts get ``bash -n`` syntax checks
(skipped when bash is absent) plus byte-level contract assertions - the
launcher/payload detach split (SSH-drop lesson 2026-07-08), venv-marker
PARITY with matrix_pod.sh, the surya venv's pinned dep set (no docrobust /
no transformers 5.x - datalab-to/surya#484), the retired nemo-legacy venv,
and the Nemo-equivalence / self-stop plumbing the task calls BLOCKING.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


@pytest.fixture(scope="module")
def validate_pod():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "validate_pod", SCRIPTS_DIR / "validate_pod.py"
    )
    module = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec_module: @dataclass under `from __future__ import
    # annotations` resolves string annotations via sys.modules[cls.__module__]
    # (same rationale as the gate_pod fixture in test_cloud.py).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------
class TestValidatePodCLI:
    def test_actions_are_mutually_exclusive_and_required(self, validate_pod, capsys):
        parser = validate_pod.build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])  # an action is required
        with pytest.raises(SystemExit):
            parser.parse_args(["--deploy", "--run"])
        with pytest.raises(SystemExit):
            parser.parse_args(["--run", "--follow"])  # follow is its own action
        capsys.readouterr()

    def test_defaults_match_the_validation_plan(self, validate_pod):
        args = validate_pod.build_parser().parse_args(["--deploy"])
        assert args.deploy is True
        assert args.name == "docrobust-validate-w5p"
        assert args.cloud_type == "COMMUNITY"
        assert args.gpu_type == "NVIDIA GeForce RTX 4090"
        assert args.container_disk == 60
        # ~50 GB of checkpoints across the 10 rows land in HF_HOME on the volume
        assert args.volume == 80
        assert args.self_stop is False
        assert args.skip_nemo is False
        assert args.poll_seconds == validate_pod.DEFAULT_POLL_SECONDS
        assert args.out.endswith("pod_validation.json")

    def test_run_flags(self, validate_pod):
        args = validate_pod.build_parser().parse_args(
            ["--run", "--self-stop", "--n-pages", "40", "--corrupt-pages", "5",
             "--models", "dse", "gme", "--condition", "jpeg_compression:3",
             "--skip-nemo"]
        )
        assert args.run and args.self_stop and args.skip_nemo
        assert args.n_pages == 40
        assert args.corrupt_pages == 5
        assert args.models == ["dse", "gme"]
        assert args.condition == "jpeg_compression:3"

    def test_follow_flags(self, validate_pod):
        args = validate_pod.build_parser().parse_args(["--follow", "--poll-seconds", "3"])
        assert args.follow is True
        assert args.poll_seconds == 3.0

    def test_state_is_isolated_from_the_gate_pod(self, validate_pod):
        import gate_pod

        assert validate_pod.STATE_PATH != gate_pod.STATE_PATH
        assert validate_pod.STATE_PATH.name == "validate_pod_state.json"
        # results + log paths must not clobber the gate's either
        assert validate_pod.DEFAULT_RESULTS_OUT != gate_pod.DEFAULT_RESULTS_OUT
        assert validate_pod.RUN_LOG != gate_pod.RUN_LOG

    def test_default_rows_are_the_ungated_default_env_registry_rows(self, validate_pod):
        # The default-env rows lacking a W5 gate measurement (colqwen2 and
        # colqwen2.5 are gate-proven; the nemotron + surya rows have dedicated
        # pod stages). env=legacy4x rows are OUT (2026-07-09): under this
        # tool's 5.12.1 venv jina produces random-but-finite embeddings that
        # would PASS its shape checks - quality-blind validation theater.
        assert validate_pod.DEFAULT_ROWS == (
            "colpali-v1.3", "colmodernvbert",
            "ops-colqwen3", "dse", "gme", "qwen3_vl_embedding",
        )
        for staged_elsewhere in ("colqwen2", "colqwen2.5", "nemotron_colembed_3b_v2"):
            assert staged_elsewhere not in validate_pod.DEFAULT_ROWS
        # legacy4x rows must never be silently re-added to this tool:
        from docrobust.retrieval import models as model_registry

        for key, spec in model_registry.load_specs().items():
            if spec["env"] == "legacy4x":
                assert key not in validate_pod.DEFAULT_ROWS, key


# ---------------------------------------------------------------------------
# remote command construction (VAL_* env + the fixed --pod-id plumbing);
# the command now runs the UPLOADED script (launch-and-return), not bash -s
# ---------------------------------------------------------------------------
class TestRemoteValidationCommand:
    def test_bare_default_runs_the_uploaded_script(self, validate_pod):
        assert validate_pod.remote_validation_command() == (
            f"bash {validate_pod.REMOTE_SCRIPT}"
        )

    def test_self_stop_and_pod_id_ordering(self, validate_pod):
        assert validate_pod.remote_validation_command(
            self_stop=True, pod_id="podabc"
        ) == f"bash {validate_pod.REMOTE_SCRIPT} --self-stop --pod-id podabc"
        assert validate_pod.remote_validation_command(pod_id="podabc") == (
            f"bash {validate_pod.REMOTE_SCRIPT} --pod-id podabc"
        )

    def test_env_overrides_travel_as_prefix(self, validate_pod):
        full = validate_pod.remote_validation_command(
            self_stop=True, pod_id="p-1_X", n_pages=40, corrupt_pages=5,
            models=["colpali-v1.3", "dse"], condition="defocus_blur:2",
        )
        assert full.startswith("VAL_N_PAGES=40 ")
        assert "VAL_CORRUPT_PAGES=5" in full
        assert "VAL_MODELS='colpali-v1.3 dse'" in full
        assert "VAL_CONDITION=defocus_blur:2" in full
        assert full.endswith(f"bash {validate_pod.REMOTE_SCRIPT} --self-stop --pod-id p-1_X")

    def test_skip_nemo_env(self, validate_pod):
        assert "VAL_SKIP_NEMO=1" in validate_pod.remote_validation_command(skip_nemo=True)
        assert "VAL_SKIP_NEMO" not in validate_pod.remote_validation_command()

    def test_rejects_shell_unsafe_pod_id(self, validate_pod):
        for bad in ("pod; rm -rf /", "pod id", "pod'id", "$(boom)"):
            with pytest.raises(ValueError, match="not shell-safe"):
                validate_pod.remote_validation_command(pod_id=bad)

    def test_rejects_shell_unsafe_row_keys(self, validate_pod):
        for bad in (["dse; boom"], ["a b"], ["$(x)"], ["k'ey"]):
            with pytest.raises(ValueError, match="not shell-safe"):
                validate_pod.remote_validation_command(models=bad)
        # real row keys (dots + dashes) are accepted
        cmd = validate_pod.remote_validation_command(
            models=["colpali-v1.3", "jina-v4-multi", "qwen3_vl_embedding"]
        )
        assert "VAL_MODELS='colpali-v1.3 jina-v4-multi qwen3_vl_embedding'" in cmd

    def test_rejects_shell_unsafe_condition(self, validate_pod):
        for bad in ("defocus blur:2", "x;y:1", "$(boom):2", "no_severity"):
            with pytest.raises(ValueError, match="not shell-safe"):
                validate_pod.remote_validation_command(condition=bad)
        assert "VAL_CONDITION=clean" in validate_pod.remote_validation_command(condition="clean")


# ---------------------------------------------------------------------------
# status-file parsing (running | done <rc> | failed <rc>)
# ---------------------------------------------------------------------------
class TestParseStatus:
    @pytest.mark.parametrize(
        "text, expected",
        [
            (None, ("missing", None)),
            ("", ("missing", None)),
            ("missing", ("missing", None)),
            ("running", ("running", None)),
            ("done 0", ("done", 0)),
            ("failed 5", ("failed", 5)),
            ("failed 6", ("failed", 6)),
            ("FAILED 5", ("failed", 5)),  # case-insensitive state
            ("failed x", ("failed", None)),  # unparseable rc survives as None
            ("done", ("done", None)),
            ("bogus 1", ("unknown", None)),
        ],
    )
    def test_parse_status(self, validate_pod, text, expected):
        assert validate_pod.parse_status(text) == expected


# ---------------------------------------------------------------------------
# follow plumbing: poll command construction + output splitting + the loop
# ---------------------------------------------------------------------------
class TestFollowPollCommand:
    def test_offset_zero_tails_from_byte_one(self, validate_pod):
        cmd = validate_pod.follow_poll_command(0)
        assert f"tail -c +1 {validate_pod.REMOTE_LOG}" in cmd
        assert validate_pod.REMOTE_STATUS in cmd
        assert 'printf "STATUS:%s\\n"' in cmd

    def test_offset_advances_the_tail_anchor(self, validate_pod):
        assert f"tail -c +101 {validate_pod.REMOTE_LOG}" in validate_pod.follow_poll_command(100)

    def test_negative_offset_rejected(self, validate_pod):
        with pytest.raises(ValueError):
            validate_pod.follow_poll_command(-1)


class TestSplitFollowOutput:
    def test_status_and_chunk(self, validate_pod):
        assert validate_pod.split_follow_output(b"STATUS:running\nline1\nline2\n") == (
            "running", b"line1\nline2\n"
        )

    def test_status_only(self, validate_pod):
        assert validate_pod.split_follow_output(b"STATUS:done 0\n") == ("done 0", b"")

    def test_malformed_output_is_rejected(self, validate_pod):
        assert validate_pod.split_follow_output(b"garbage without a status") == (None, b"")
        assert validate_pod.split_follow_output(b"") == (None, b"")


def _proxy(validate_pod, pod_id="pod42"):
    return validate_pod.gate_pod.proxy_target(pod_id)


class _ScriptedRunner:
    """Fake subprocess.run: pops one scripted (returncode, stdout) per poll."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.commands: list[str] = []

    def __call__(self, cmd, **kwargs):
        self.commands.append(cmd[-1])  # the remote command
        rc, stdout = self.responses.pop(0)
        return types.SimpleNamespace(returncode=rc, stdout=stdout, stderr=b"")


class TestFollowRemote:
    def test_streams_until_done_and_advances_offsets(self, validate_pod, tmp_path, capsys):
        runner = _ScriptedRunner([
            (0, b"STATUS:running\nline1\n"),
            (0, b"STATUS:running\n"),  # no new bytes
            (0, b"STATUS:done 0\nline2\n"),
        ])
        sleeps: list[float] = []
        state, rc, captured = validate_pod.follow_remote(
            _proxy(validate_pod), tmp_path / "key",
            poll_seconds=0.01, runner=runner, sleep=sleeps.append,
        )
        assert (state, rc) == ("done", 0)
        assert captured == "line1\nline2\n"
        # Byte offsets: poll 1 from byte 1; polls 2+3 from byte 7 (len 'line1\n').
        assert "tail -c +1 " in runner.commands[0]
        assert "tail -c +7 " in runner.commands[1]
        assert "tail -c +7 " in runner.commands[2]
        assert len(sleeps) == 2  # slept between polls, not after the final one
        assert "line1" in capsys.readouterr().out

    def test_reconnects_after_ssh_failure_without_losing_bytes(
        self, validate_pod, tmp_path, capsys
    ):
        runner = _ScriptedRunner([
            (0, b"STATUS:running\npartial\n"),
            (255, b""),  # dropped connection
            (0, b"STATUS:done 0\nrest\n"),
        ])
        state, rc, captured = validate_pod.follow_remote(
            _proxy(validate_pod), tmp_path / "key",
            poll_seconds=0.01, runner=runner, sleep=lambda s: None,
        )
        assert (state, rc) == ("done", 0)
        assert captured == "partial\nrest\n"
        # The failed poll did NOT advance the offset: the retry re-tails +9.
        assert "tail -c +9 " in runner.commands[1]
        assert "tail -c +9 " in runner.commands[2]
        assert "reconnecting" in capsys.readouterr().out

    def test_failed_status_surfaces_rc(self, validate_pod, tmp_path, capsys):
        runner = _ScriptedRunner([(0, b"STATUS:failed 5\nboom\n")])
        state, rc, captured = validate_pod.follow_remote(
            _proxy(validate_pod), tmp_path / "key",
            poll_seconds=0.01, runner=runner, sleep=lambda s: None,
        )
        assert (state, rc) == ("failed", 5)
        assert "boom" in captured
        capsys.readouterr()

    def test_persistently_missing_status_file_aborts(self, validate_pod, tmp_path, capsys):
        runner = _ScriptedRunner([(0, b"STATUS:missing\n")] * 3)
        with pytest.raises(SystemExit, match="no status file"):
            validate_pod.follow_remote(
                _proxy(validate_pod), tmp_path / "key",
                poll_seconds=0.01, runner=runner, sleep=lambda s: None,
                max_missing_polls=3,
            )
        capsys.readouterr()


# ---------------------------------------------------------------------------
# sentinel parsing
# ---------------------------------------------------------------------------
class TestParseValidationResults:
    def test_roundtrip(self, validate_pod):
        payload = {"schema": "docrobust.pod_validation.v1", "rows": {}}
        output = (
            "[validate] noise\n===POD_VALIDATION_BEGIN===\n"
            + json.dumps(payload)
            + "\n===POD_VALIDATION_END===\n[validate] done\n"
        )
        assert validate_pod.parse_validation_results(output) == payload

    def test_missing_or_garbage_is_none(self, validate_pod):
        assert validate_pod.parse_validation_results("no sentinels here") is None
        assert validate_pod.parse_validation_results(
            "===POD_VALIDATION_BEGIN===garbage===POD_VALIDATION_END==="
        ) is None

    def test_sentinels_are_not_the_gate_sentinels(self, validate_pod):
        import gate_pod

        assert validate_pod.RESULTS_BEGIN != gate_pod.RESULTS_BEGIN
        assert validate_pod.RESULTS_END != gate_pod.RESULTS_END


# ---------------------------------------------------------------------------
# results parsing / summary printing
# ---------------------------------------------------------------------------
def _fake_results(eq_passed=True):
    return {
        "schema": "docrobust.pod_validation.v1",
        "n_pages": 30,
        "n_corrupt_pages": 10,
        "condition": "defocus_blur:2",
        "stage_rc": {"measure": 0, "nemo": 0, "surya": 0},
        "env": {"gpu_name": "NVIDIA GeForce RTX 4090", "torch": "2.8.0"},
        "nemo_equivalence": {
            "passed": eq_passed, "max_rel_diff": 2.1e-4, "tolerance": 1e-3,
            "n_pages": 8, "n_queries": 4,
        },
        "rows": {
            "colpali-v1.3": {
                "pages_per_s": 5.1, "vram_peak_gb": 9.2, "batch": 4,
                "validated": True, "notes": "GPU-validated on real full-res registry pages",
            },
            "ops-colqwen3": {
                "pages_per_s": None, "vram_peak_gb": None, "batch": 4,
                "validated": False, "notes": "failed: OutOfMemoryError: CUDA out of memory",
            },
            "nemotron_colembed_3b_v2": {
                "pages_per_s": 6.0, "vram_peak_gb": 7.7, "batch": 8,
                "validated": eq_passed, "notes": "BLOCKING equivalence PASSED",
            },
            "surya_extraction": {
                "pages_per_s": 1.9, "vram_peak_gb": 4.0, "batch": 4,
                "validated": True, "notes": "extraction + cache-only strict re-read OK",
            },
        },
    }


class TestMeasuredRates:
    def test_only_validated_positive_rates(self, validate_pod):
        rates = validate_pod.measured_rates(_fake_results())
        assert rates == {
            "colpali-v1.3": 5.1,
            "nemotron_colembed_3b_v2": 6.0,
            "surya_extraction": 1.9,
        }
        # the failed ops-colqwen3 row (rate None) never contributes

    def test_unvalidated_rate_is_dropped(self, validate_pod):
        results = _fake_results()
        results["rows"]["colpali-v1.3"]["validated"] = False
        assert "colpali-v1.3" not in validate_pod.measured_rates(results)

    def test_empty_results(self, validate_pod):
        assert validate_pod.measured_rates({}) == {}


class TestPrintSummary:
    def test_prints_rows_and_equivalence(self, validate_pod, capsys):
        validate_pod.print_summary(_fake_results())
        out = capsys.readouterr().out
        assert "W5' pod validation summary" in out
        assert "nemo equivalence: PASSED" in out
        assert "colpali-v1.3" in out and "OK" in out
        assert "ops-colqwen3" in out and "FAIL" in out
        assert "surya_extraction" in out
        assert "rows validated: 3/4" in out

    def test_failed_equivalence_prints_blocked(self, validate_pod, capsys):
        validate_pod.print_summary(_fake_results(eq_passed=False))
        out = capsys.readouterr().out
        assert "nemo equivalence: FAILED/MISSING" in out
        assert "BLOCKED" in out

    def test_stage_crash_surfaces(self, validate_pod, capsys):
        results = _fake_results()
        results["stage_rc"]["surya"] = 90
        validate_pod.print_summary(results)
        assert "stage crashes" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# ETA math (pure; run_matrix plan arithmetic with injected inputs)
# ---------------------------------------------------------------------------
class TestDeriveEta:
    UNITS = [
        ("colpali-v1.3", "vidore/colpali-v1.3", "full"),
        ("colqwen2", "vidore/colqwen2-v1.0", "full"),
        ("jina-v4-multi", "jinaai/jina-embeddings-v4", "full"),
        ("jina-v4-single", "jinaai/jina-embeddings-v4", "full"),
        ("ocr_bm25_tesseract", "ocr/bm25-tesseract", "reduced"),
        ("mystery", "no/such-model", "full"),
    ]

    def _rows(self, validate_pod, pod_rates=None, gate_rates=None):
        return validate_pod.derive_eta(
            self.UNITS,
            corpus_pages=1000,
            pod_rates=pod_rates or {},
            gate_rates=gate_rates or {},
            bands={"vidore/colpali-v1.3": (4.0, 7.0), "jinaai/jina-embeddings-v4": (3.0, 5.5)},
            default_band=(3.0, 8.0),
            full_conditions=49,
            reduced_conditions=25,
        )

    def test_pod_measurement_beats_gate_beats_band(self, validate_pod):
        rows = self._rows(
            validate_pod,
            pod_rates={"colpali-v1.3": 5.0, "jina-v4-multi": 4.0},
            gate_rates={"vidore/colqwen2-v1.0": 7.5, "vidore/colpali-v1.3": 99.0},
        )
        by_key = {r.row_key: r for r in rows}
        # pod measurement (keyed by row key) wins even when a gate rate exists
        assert by_key["colpali-v1.3"].source == "pod-measured"
        assert by_key["colpali-v1.3"].rate_low == by_key["colpali-v1.3"].rate_high == 5.0
        assert by_key["colqwen2"].source == "gate-measured"
        assert by_key["colqwen2"].rate_low == 7.5
        # jina rows share a model_id but are rated per ROW KEY
        assert by_key["jina-v4-multi"].source == "pod-measured"
        assert by_key["jina-v4-single"].source == "band"
        assert (by_key["jina-v4-single"].rate_low, by_key["jina-v4-single"].rate_high) == (3.0, 5.5)
        assert by_key["mystery"].source == "band (assumed)"
        assert (by_key["mystery"].rate_low, by_key["mystery"].rate_high) == (3.0, 8.0)

    def test_hours_math_is_the_plan_arithmetic(self, validate_pod):
        rows = self._rows(validate_pod, pod_rates={"colpali-v1.3": 5.0})
        row = next(r for r in rows if r.row_key == "colpali-v1.3")
        # hours = pages * conditions / (rate * 3600)
        assert row.hours_low == pytest.approx(1000 * 49 / (5.0 * 3600.0))
        assert row.hours_low == row.hours_high
        banded = next(r for r in rows if r.row_key == "mystery")
        assert banded.hours_low == pytest.approx(1000 * 49 / (8.0 * 3600.0))
        assert banded.hours_high == pytest.approx(1000 * 49 / (3.0 * 3600.0))
        assert banded.hours_low < banded.hours_high

    def test_reduced_grid_rows_use_reduced_conditions(self, validate_pod):
        rows = self._rows(validate_pod)
        ocr = next(r for r in rows if r.row_key == "ocr_bm25_tesseract")
        assert ocr.n_conditions == 25
        assert ocr.hours_high == pytest.approx(1000 * 25 / (3.0 * 3600.0))
        full = next(r for r in rows if r.row_key == "colpali-v1.3")
        assert full.n_conditions == 49

    def test_totals_sum_the_rows(self, validate_pod):
        rows = self._rows(validate_pod)
        low, high = validate_pod.eta_totals(rows)
        assert low == pytest.approx(sum(r.hours_low for r in rows))
        assert high == pytest.approx(sum(r.hours_high for r in rows))
        assert low <= high


class TestRegistryPages:
    def test_matches_the_real_registry(self, validate_pod):
        from docrobust.data import registry as real_registry

        # v1.0 pod budget: the v1.0-grid HF-backed subsets only (the v1.1
        # hard-split subsets, registry grid="v1.1", run on their own grid).
        expected = sum(
            s.approx_corpus_pages
            for s in real_registry.SUBSETS.values()
            if s.tier != "eval_only" and s.grid == "v1.0"
        )
        assert validate_pod.registry_corpus_pages() == expected
        # export-verified v1.0 full-corpus total (registry module docstring)
        assert expected == 6729


# ---------------------------------------------------------------------------
# cmd_run: LAUNCH-AND-RETURN (ship + upload + detached start, no streaming)
# ---------------------------------------------------------------------------
class TestCmdRunLaunchAndReturn:
    def _wire(self, validate_pod, monkeypatch, tmp_path, launch_rc: int = 0):
        key = tmp_path / "runpod_ed25519"
        key.write_text("fake private key", encoding="utf-8")
        captured: dict = {"events": []}
        monkeypatch.setattr(validate_pod, "_require_ssh_exe", lambda: None)
        monkeypatch.setattr(validate_pod, "RunPodClient", lambda: object())
        monkeypatch.setattr(validate_pod, "resolve_pod_id", lambda args: "pod42abc")
        monkeypatch.setattr(
            validate_pod, "resolve_ssh_target",
            lambda client, pod_id, ssh_key: validate_pod.gate_pod.proxy_target(pod_id),
        )
        monkeypatch.setattr(
            validate_pod, "ship_repo",
            lambda target, ssh_key: captured["events"].append("ship"),
        )
        monkeypatch.setattr(
            validate_pod, "upload_validation_script",
            lambda target, ssh_key: captured["events"].append("upload"),
        )

        def fake_run_streaming(cmd, stdin_bytes):
            captured["events"].append("launch")
            captured["cmd"] = cmd
            captured["stdin"] = stdin_bytes
            return launch_rc, "[validate] DETACHED payload pid=123\n"

        monkeypatch.setattr(validate_pod, "run_streaming", fake_run_streaming)
        return key, captured

    def test_launch_forwards_pod_id_and_returns_immediately(
        self, validate_pod, monkeypatch, tmp_path, capsys
    ):
        key, captured = self._wire(validate_pod, monkeypatch, tmp_path)
        args = validate_pod.build_parser().parse_args(
            ["--run", "--self-stop", "--ssh-key", str(key), "--out", str(tmp_path / "r.json")]
        )
        assert validate_pod.cmd_run(args) == 0
        # ship -> upload -> launch, in that order (the launcher runs the upload)
        assert captured["events"] == ["ship", "upload", "launch"]
        remote = captured["cmd"][-1]  # remote command is the final ssh argv entry
        assert remote.endswith(
            f"bash {validate_pod.REMOTE_SCRIPT} --self-stop --pod-id pod42abc"
        )
        # No script on stdin any more: the uploaded file is what runs.
        assert captured["stdin"] is None
        printed = capsys.readouterr().out
        assert "--follow" in printed and "--collect" in printed

    def test_launch_failure_returns_4(self, validate_pod, monkeypatch, tmp_path, capsys):
        key, _ = self._wire(validate_pod, monkeypatch, tmp_path, launch_rc=9)
        args = validate_pod.build_parser().parse_args(
            ["--run", "--ssh-key", str(key), "--out", str(tmp_path / "r.json")]
        )
        assert validate_pod.cmd_run(args) == 4
        assert "launch failed" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# cmd_follow: results parsed from the followed log; rc mapped from the status
# ---------------------------------------------------------------------------
class TestCmdFollow:
    def _wire(self, validate_pod, monkeypatch, tmp_path, state, rc, output):
        key = tmp_path / "runpod_ed25519"
        key.write_text("fake private key", encoding="utf-8")
        monkeypatch.setattr(validate_pod, "_require_ssh_exe", lambda: None)
        monkeypatch.setattr(validate_pod, "RunPodClient", lambda: object())
        monkeypatch.setattr(validate_pod, "resolve_pod_id", lambda args: "pod42abc")
        monkeypatch.setattr(
            validate_pod, "resolve_ssh_target",
            lambda client, pod_id, ssh_key: validate_pod.gate_pod.proxy_target(pod_id),
        )
        monkeypatch.setattr(validate_pod, "RUN_LOG", tmp_path / "pod_validation_run.log")
        monkeypatch.setattr(validate_pod, "print_matrix_eta", lambda results, path: None)
        monkeypatch.setattr(
            validate_pod, "follow_remote",
            lambda target, ssh_key, poll_seconds: (state, rc, output),
        )
        return key

    def test_done_run_saves_results_and_prints_summary(
        self, validate_pod, monkeypatch, tmp_path, capsys
    ):
        payload = _fake_results()
        output = (
            "===POD_VALIDATION_BEGIN===\n" + json.dumps(payload) + "\n===POD_VALIDATION_END===\n"
        )
        key = self._wire(validate_pod, monkeypatch, tmp_path, "done", 0, output)
        out_path = tmp_path / "r.json"
        args = validate_pod.build_parser().parse_args(
            ["--follow", "--ssh-key", str(key), "--out", str(out_path)]
        )
        assert validate_pod.cmd_follow(args) == 0
        assert json.loads(out_path.read_text(encoding="utf-8")) == payload
        # the followed log is persisted locally
        assert (tmp_path / "pod_validation_run.log").read_text(encoding="utf-8") == output
        printed = capsys.readouterr().out
        assert "nemo equivalence: PASSED" in printed
        assert "colpali-v1.3" in printed

    def test_remote_rc5_surfaces_as_blocking_failure(
        self, validate_pod, monkeypatch, tmp_path, capsys
    ):
        payload = _fake_results(eq_passed=False)
        output = (
            "===POD_VALIDATION_BEGIN===\n" + json.dumps(payload) + "\n===POD_VALIDATION_END===\n"
        )
        key = self._wire(validate_pod, monkeypatch, tmp_path, "failed", 5, output)
        out_path = tmp_path / "r.json"
        args = validate_pod.build_parser().parse_args(
            ["--follow", "--ssh-key", str(key), "--out", str(out_path)]
        )
        assert validate_pod.cmd_follow(args) == 5
        printed = capsys.readouterr().out
        assert "BLOCKING" in printed
        # results are still saved for inspection even though the run failed
        assert json.loads(out_path.read_text(encoding="utf-8")) == payload

    def test_other_failure_returns_4(self, validate_pod, monkeypatch, tmp_path, capsys):
        key = self._wire(validate_pod, monkeypatch, tmp_path, "failed", 6, "no sentinels")
        args = validate_pod.build_parser().parse_args(
            ["--follow", "--ssh-key", str(key), "--out", str(tmp_path / "r.json")]
        )
        assert validate_pod.cmd_follow(args) == 4
        capsys.readouterr()


# ---------------------------------------------------------------------------
# cmd_collect: reads the status file FIRST
# ---------------------------------------------------------------------------
class TestCmdCollectStatusFirst:
    def _wire(self, validate_pod, monkeypatch, tmp_path, state, rc):
        key = tmp_path / "runpod_ed25519"
        key.write_text("fake private key", encoding="utf-8")
        monkeypatch.setattr(validate_pod, "_require_ssh_exe", lambda: None)
        monkeypatch.setattr(validate_pod, "RunPodClient", lambda: object())
        monkeypatch.setattr(validate_pod, "resolve_pod_id", lambda args: "pod42abc")
        monkeypatch.setattr(
            validate_pod, "resolve_ssh_target",
            lambda client, pod_id, ssh_key: validate_pod.gate_pod.proxy_target(pod_id),
        )
        monkeypatch.setattr(validate_pod, "print_matrix_eta", lambda results, path: None)
        monkeypatch.setattr(
            validate_pod, "fetch_remote_status", lambda target, ssh_key: (state, rc)
        )
        return key

    def test_running_refuses_to_collect(self, validate_pod, monkeypatch, tmp_path, capsys):
        key = self._wire(validate_pod, monkeypatch, tmp_path, "running", None)

        def boom(*a, **k):
            raise AssertionError("results must not be fetched while status=running")

        monkeypatch.setattr(validate_pod.subprocess, "run", boom)
        args = validate_pod.build_parser().parse_args(
            ["--collect", "--ssh-key", str(key), "--out", str(tmp_path / "r.json")]
        )
        assert validate_pod.cmd_collect(args) == 3
        assert "--follow" in capsys.readouterr().out

    def test_done_fetches_and_saves(self, validate_pod, monkeypatch, tmp_path, capsys):
        key = self._wire(validate_pod, monkeypatch, tmp_path, "done", 0)
        payload = _fake_results()
        monkeypatch.setattr(
            validate_pod.subprocess, "run",
            lambda cmd, **kw: types.SimpleNamespace(
                returncode=0, stdout=json.dumps(payload), stderr=""
            ),
        )
        out_path = tmp_path / "r.json"
        args = validate_pod.build_parser().parse_args(
            ["--collect", "--ssh-key", str(key), "--out", str(out_path)]
        )
        assert validate_pod.cmd_collect(args) == 0
        assert json.loads(out_path.read_text(encoding="utf-8")) == payload
        capsys.readouterr()

    def test_failed_rc5_still_fetches_but_returns_blocking(
        self, validate_pod, monkeypatch, tmp_path, capsys
    ):
        key = self._wire(validate_pod, monkeypatch, tmp_path, "failed", 5)
        payload = _fake_results(eq_passed=False)
        monkeypatch.setattr(
            validate_pod.subprocess, "run",
            lambda cmd, **kw: types.SimpleNamespace(
                returncode=0, stdout=json.dumps(payload), stderr=""
            ),
        )
        out_path = tmp_path / "r.json"
        args = validate_pod.build_parser().parse_args(
            ["--collect", "--ssh-key", str(key), "--out", str(out_path)]
        )
        assert validate_pod.cmd_collect(args) == 5
        assert json.loads(out_path.read_text(encoding="utf-8")) == payload
        assert "BLOCKING" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# pod-side shell scripts: bash -n syntax gate + byte-level contract checks
# ---------------------------------------------------------------------------
def _bash_exe() -> str:
    bash = shutil.which("bash")
    if bash is None:
        # Windows: Git Bash usually is not on PATH, but git.exe is -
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


POD_SCRIPTS = ("pod_validate.sh", "matrix_pod.sh")


def _script_bytes(name: str = "pod_validate.sh") -> bytes:
    return (SCRIPTS_DIR / name).read_bytes().replace(b"\r\n", b"\n")


def _heredoc(script: bytes, path: str) -> bytes:
    """Body of the ``cat > <path> <<'PY'`` heredoc inside a pod script."""
    marker = f"cat > {path} <<'PY'\n".encode()
    start = script.index(marker) + len(marker)
    end = script.index(b"\nPY\n", start)
    return script[start:end]


def _surya_pip_lines(script: bytes) -> list[bytes]:
    return [
        line
        for line in script.splitlines()
        if b'"$SURYA_PY" -m pip install' in line
    ]


class TestPodScriptSyntax:
    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_bash_syntax_clean(self, name):
        bash = _bash_exe()
        proc = subprocess.run(
            [bash, "-n"], input=_script_bytes(name), capture_output=True, timeout=60
        )
        assert proc.returncode == 0, (
            f"bash -n rejected {name}:\n{proc.stderr.decode('utf-8', errors='replace')}"
        )

    def test_read_validation_script_normalizes_crlf(self, validate_pod):
        script = validate_pod.read_validation_script()
        assert script.startswith(b"#!/usr/bin/env bash")
        assert b"\r\n" not in script  # CRLF would break bash on the pod


class TestDetachedExecutionContract:
    """SSH-drop lesson (2026-07-08): the ssh invocation only LAUNCHES; the
    payload runs under setsid+nohup with its own status file + EXIT trap."""

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_launcher_detaches_via_setsid_nohup(self, name):
        text = _script_bytes(name)
        assert b"setsid nohup bash" in text
        assert b"< /dev/null &" in text
        assert b"--payload" in text
        assert b"tr -d '\\r'" in text  # CRLF-normalized payload copy

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_status_file_lifecycle(self, name):
        text = _script_bytes(name)
        assert b'echo "running" > "$STATUS_FILE"' in text
        assert b'echo "done $rc" > "$STATUS_FILE"' in text
        assert b'echo "failed $rc" > "$STATUS_FILE"' in text

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_exit_trap_lives_in_the_payload_not_the_launcher(self, name):
        text = _script_bytes(name)
        # The old top-level trap would fire on SSH death - it must be gone.
        assert b"trap self_stop_pod EXIT" not in text
        assert b"trap payload_exit EXIT" in text
        # self-stop fires INSIDE payload_exit (real completion only).
        body = re.search(
            rb"payload_exit\(\) \{(.*?)\n\}", text, flags=re.DOTALL
        )
        assert body is not None, f"{name}: payload_exit() not found"
        assert b"self_stop_pod" in body.group(1)

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_double_launch_guard(self, name):
        text = _script_bytes(name)
        assert b"kill -0" in text  # refuses to double-launch a live payload
        assert b"exit 9" in text

    def test_log_and_status_paths_match_the_driver_constants(self, validate_pod):
        text = _script_bytes("pod_validate.sh")
        assert f"RUN_LOG={validate_pod.REMOTE_LOG}".encode() in text
        assert f"STATUS_FILE={validate_pod.REMOTE_STATUS}".encode() in text
        # matrix uses its own names (no clobbering between the two runs)
        matrix = _script_bytes("matrix_pod.sh")
        assert b"RUN_LOG=/workspace/matrix_pod.log" in matrix
        assert b"STATUS_FILE=/workspace/matrix_pod.status" in matrix


class TestSuryaVenvContract:
    """W5' failure (datalab-to/surya#484): surya-ocr==0.17.1 leaves
    transformers unbounded above 4.56.1 and 5.x breaks SuryaDecoderConfig.
    The venv gets surya's OWN pinned dep set - transformers<5 co-pinned,
    NEVER docrobust or the main 5.12.1 stack - plus a post-install predictor
    probe so breakage fails setup, not the run."""

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_transformers_pinned_below_5_alongside_surya(self, name):
        lines = _surya_pip_lines(_script_bytes(name))
        assert any(
            b"surya-ocr==0.17.1" in line and b"transformers==4.57.3" in line
            for line in lines
        ), f"{name}: surya pip line must co-pin transformers==4.57.3"

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_no_docrobust_or_main_stack_injection(self, name):
        for line in _surya_pip_lines(_script_bytes(name)):
            assert b"docrobust" not in line, f"{name}: docrobust injected into the surya venv"
            assert b"transformers==5.12.1" not in line, (
                f"{name}: main-stack transformers injected into the surya venv"
            )
            assert b"colpali" not in line
            assert b" -e " not in line

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_post_install_load_probe(self, name):
        text = _script_bytes(name)
        assert b"surya_probe()" in text
        assert b"RecognitionPredictor(FoundationPredictor())" in text
        # both the ok-check and the probe reject a transformers-5.x venv
        assert text.count(b'int(transformers.__version__.split(".")[0]) < 5') >= 2

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_marker_bumped_to_v2(self, name):
        text = _script_bytes(name)
        # v1 volumes may hold the broken transformers-5.x venv: force rebuild.
        assert b".docrobust_matrix_surya_v2.installed" in text
        assert b".docrobust_matrix_surya_v1.installed" not in text

    def test_matrix_probe_failure_is_fatal_when_surya_rows_requested(self):
        text = _script_bytes("matrix_pod.sh")
        assert b"SURYA_ROWS_REQUESTED" in text
        assert b"exit 8" in text

    def test_validate_probe_failure_marks_the_row_failed(self):
        text = _script_bytes("pod_validate.sh")
        assert b"surya load probe FAILED" in text
        assert b"SURYA_VENV_OK=0" in text


class TestNemoLegacyRetired:
    """The nemo-legacy venv + flash-attn wheel step were deleted 2026-07-08
    (Nemotron V2 runs on the default 5.12.1 stack)."""

    @pytest.mark.parametrize("name", POD_SCRIPTS)
    def test_no_nemo_venv_machinery(self, name):
        text = _script_bytes(name)
        assert b"$VENVS/nemo-legacy" not in text
        assert b"NEMO_VENV" not in text
        assert b"NEMO_PY" not in text
        assert b"transformers==4.49.0" not in text
        assert b"flash-attn==2.6.3" not in text
        assert b".docrobust_matrix_nemo_v1.installed" not in text

    def test_matrix_no_longer_passes_python_override(self):
        assert b"--python-override" not in _script_bytes("matrix_pod.sh")

    def test_nemo_stage_runs_in_the_main_venv(self):
        text = _script_bytes("pod_validate.sh")
        assert b'"$MAIN_PY" /workspace/val_nemo.py' in text
        assert b"VAL_SKIP_NEMO" in text  # escape hatch for the DROP decision


class TestTier1TarFirstFetch:
    """Fleet rate-limit incident (2026-07-08): 5 pods snapshot-downloading the
    SAME 3,361-file subset with one token collapsed HF throughput to
    ~205 s/file and hung the payloads ~50 min. The Tier-1 fetch is now
    TAR-FIRST (_ops/shard_tars/<subset>.tar, one request per subset), starts
    with random jitter, is bounded by a timeout with one retry, and verifies
    the on-disk file count against manifest.jsonl."""

    def test_tar_first_with_snapshot_fallback(self):
        text = _script_bytes("matrix_pod.sh")
        assert b"_ops/shard_tars/" in text        # single tar per subset
        assert b"hf_hub_download" in text         # one request, not thousands
        assert b"EntryNotFoundError" in text      # 404 -> per-file fallback
        assert b"snapshot_download" in text       # fallback path preserved
        assert b"fallback" in text
        fetch = _heredoc(text, "/workspace/fetch_tier1_shards.py")
        # the tar path is tried BEFORE the snapshot fallback
        assert fetch.index(b'"_ops/shard_tars/') < fetch.index(b"snapshot_download(")

    def test_untar_verified_against_manifest(self):
        fetch = _heredoc(_script_bytes("matrix_pod.sh"),
                         "/workspace/fetch_tier1_shards.py")
        assert b"tarfile" in fetch
        assert b"manifest.jsonl" in fetch
        assert b"manifest rows" in fetch          # image count vs manifest rows
        assert b"def verify_subset" in fetch
        # manifest extracted LAST: a killed untar can never look complete to
        # the [ -f manifest.jsonl ] restart-skip gate
        assert fetch.index(b"members.sort") < fetch.index(b"extractall")

    def test_start_jitter_before_hf_bulk_fetch(self):
        text = _script_bytes("matrix_pod.sh")
        assert b"RANDOM % 60" in text             # anti-lockstep fleet jitter
        # jitter fires before the corpus-export stage AND the Tier-1 fetch
        assert text.index(b"RANDOM % 60") < text.index(b"--- 4. corpus export")

    def test_timeout_bounds_the_fetch_with_one_jittered_retry(self):
        # Sized timeout since the w11 p5 incident (2026-07-09): 1800s cannot
        # fit the 19.5 GB shiftproject tar on a modest stream.
        text = _script_bytes("matrix_pod.sh")
        assert b'FETCH_TIMEOUT="${MATRIX_FETCH_TIMEOUT:-5400}"' in text
        assert b'timeout "${FETCH_TIMEOUT}s"' in text
        assert b"TIER1_RC" in text
        assert b"-eq 124" in text                 # GNU timeout rc -> retry once
        # a persistent failure is FATAL (exit 5), never silently skipped
        assert b"Tier-1 shard fetch failed" in text


class TestTracebackCapture:
    """The W5' nemo failure lost its per-backend tracebacks: model-load
    failures now persist the full exception chain into the results JSON."""

    def test_stage_drivers_persist_full_tracebacks(self):
        text = _script_bytes("pod_validate.sh")
        assert b"def failure_details(exc):" in text
        assert b"format_exception" in text
        assert b"backend_errors" in text  # per-attention-backend pickup
        assert b'"traceback"' in text
        # both heavy stage drivers carry the helper
        assert b"failure_details" in _heredoc(text, "/workspace/val_measure.py")
        assert b"failure_details" in _heredoc(text, "/workspace/val_nemo.py")


class TestPodValidateScript:
    def test_self_stop_pod_id_plumbing(self):
        # The FIXED plumbing shared with gate_benchmark.sh / matrix_pod.sh:
        # explicit --pod-id, /etc/rp_environment fallback, re-export; the EXIT
        # trap moved into the detached payload (TestDetachedExecutionContract).
        text = _script_bytes()
        assert b"--pod-id" in text
        assert b"/etc/rp_environment" in text
        assert b'export RUNPOD_POD_ID="$POD_ID"' in text
        assert b"runpodctl pod stop" in text

    def test_sentinels_and_results_path(self):
        text = _script_bytes()
        assert b"===POD_VALIDATION_BEGIN===" in text
        assert b"===POD_VALIDATION_END===" in text
        assert b"/workspace/pod_validation.json" in text

    def test_venv_markers_shared_with_matrix_pod(self):
        # Contract: the validation pod and the matrix pod share venv state on
        # the volume - identical venv paths AND marker files in BOTH scripts.
        # main marker v3 = venv-local pinned torch/torchvision AND a
        # TORCHAUDIO-FREE python (jina RCA + w9 p1 ABI incident + w10
        # unsatisfiable-pin incident, 2026-07-09: no torchaudio build matches
        # torch 2.12.1, so the image copy is uninstalled and the probes
        # assert it stays un-importable); the pins must stay byte-identical
        # in both scripts, or the shared marker would let a mismatched venv
        # skip its build.
        val = _script_bytes()
        matrix = _script_bytes("matrix_pod.sh")
        for token in (
            b"VENVS=/workspace/venvs",
            b"$VENVS/main",
            b"$VENVS/surya",
            b".docrobust_shard_stack_v1.installed",
            b".docrobust_matrix_main_v3.installed",
            b".docrobust_matrix_surya_v2.installed",
            b'MAIN_TORCH_PIN="2.12.1"',
            b'MAIN_TORCHVISION_PIN="0.27.1"',
            # Blackwell-aware index (w12 p3 incident): compute_cap >= 12 ->
            # cu130 (sm_120 kernels); else the 4090-validated cu126.
            b"nvidia-smi --query-gpu=compute_cap",
            b'TORCH_INDEX_URL="https://download.pytorch.org/whl/cu130"',
            b'TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"',
            b'"torch==$MAIN_TORCH_PIN" "torchvision==$MAIN_TORCHVISION_PIN"',
            b'torch.__version__.split("+")[0] == os.environ["MAIN_TORCH_PIN"]',
            b"pip uninstall -y -q torchaudio",
            b"torchaudio importable - ABI risk",
            # kernel probe: an arch-mismatched venv must fail the marker
            # probe so the build re-runs with the GPU-aware index.
            b'(torch.zeros(2, device="cuda") + 1).sum().item()',
            b"transformers==5.12.1",
            b"transformers==4.57.3",
            b"surya-ocr==0.17.1",
            b"colpali-engine==0.3.17",
            b"HF_HOME=/workspace/hf",
        ):
            assert token in val, f"pod_validate.sh missing {token!r}"
            assert token in matrix, f"matrix_pod.sh missing {token!r}"
        # the unsatisfiable torchaudio pin must never come back:
        for script, name in ((val, "pod_validate.sh"), (matrix, "matrix_pod.sh")):
            assert b"MAIN_TORCHAUDIO_PIN" not in script, (
                f"{name} pins torchaudio - no build matches torch 2.12.1"
            )
        # stale v1/v2 markers must be gone from both (v1 admits nightly-torch
        # venvs; v2 admits image-torchaudio venvs - the w9 p1 crash):
        for script, name in ((val, "pod_validate.sh"), (matrix, "matrix_pod.sh")):
            for stale in (b".docrobust_matrix_main_v1.installed",
                          b".docrobust_matrix_main_v2.installed"):
                assert stale not in script, f"{name} references stale marker {stale!r}"

    def test_nemo_equivalence_contract(self):
        # The BLOCKING check, delegated to the wrapper's own gate (card-native
        # get_scores vs score_maxsim over one forward pass), 1e-3 relative
        # default tolerance, HARD FAIL via exit 5 - on the Nemotron V2 row.
        text = _script_bytes()
        assert b"run_equivalence_check" in text
        assert b"NemotronColEmbedRetriever" in text
        assert b"nemotron_colembed_3b_v2" in text
        assert b'NEMO_TOL="${VAL_NEMO_TOL:-1e-3}"' in text
        assert b"exit 5" in text
        assert b'VAL_NEMO_PAGES:-8' in text  # ~8 pages per the docstring contract

    def test_surya_shim_never_imports_docrobust(self):
        # The surya venv carries ONLY surya's own dep set, so the extraction
        # shim must be self-contained (page PNGs in, cache JSONL out).
        shim = _heredoc(_script_bytes(), "/workspace/val_surya.py")
        assert b"import docrobust" not in shim
        assert b"from docrobust" not in shim
        assert b"sys.path.insert" not in shim  # no reaching into the repo either
        assert b"clean.jsonl" in shim  # TextExtractionCache layout
        # cache row schema: {image_id, text, engine, ts}
        for field in (b'"image_id"', b'"text"', b'"engine": "surya"', b'"ts"'):
            assert field in shim, f"shim missing cache row field {field!r}"

    def test_surya_reread_proves_the_main_env_flow(self):
        # Driver note 4: the MAIN env re-reads cache-only STRICT (engine=None)
        # through the real TextExtractionCache.
        text = _script_bytes()
        reread = _heredoc(text, "/workspace/val_surya_reread.py")
        assert b"TextExtractionCache" in reread
        assert b'engine_name="surya"' in reread
        assert b'"$MAIN_PY" /workspace/val_surya_reread.py' in text
        assert b'VAL_SURYA_PAGES:-20' in text
        assert b'"surya_extraction"' in text  # merged row key (val_merge.py heredoc)

    def test_registry_pin_not_hardcoded(self):
        # The shiftproject revision must come from docrobust.data.registry -
        # the raw sha appearing here would silently fork the pin.
        text = _script_bytes()
        assert b'get_subset("shiftproject")' in text
        assert b"6e6223b3839a3f4e62d676e70a1b715ee520cc66" not in text

    def test_shard_style_corruption_is_validation_only(self):
        # Corrupted pages are generated on the fly (corrupt_page + JPEG q85
        # round-trip, the build_shards pixel path) - clearly labelled as
        # validation, never canonical results.
        text = _script_bytes()
        assert b"corrupt_page" in text
        assert b"quality=85" in text
        assert b"VALIDATION ONLY" in text or b"not canonical" in text

    def test_required_row_schema_fields_in_merge(self):
        # pod_validation.json rows must carry the schema the task fixes:
        # {pages_per_s, vram_peak_gb, batch, validated, notes}.
        text = _script_bytes()
        for field in (b'"pages_per_s"', b'"vram_peak_gb"', b'"batch"', b'"validated"', b'"notes"'):
            assert field in text
        assert b"docrobust.pod_validation.v1" in text

    def test_stage_rcs_never_hide_each_other(self):
        # Each stage runs under set +e with its rc captured, so a main-venv
        # crash still lets the nemo + surya stages run (and vice versa).
        text = _script_bytes()
        assert text.count(b"set +e") >= 3
        assert b"RC_MEASURE=$?" in text
        assert b"RC_NEMO=$?" in text
        assert b"RC_SURYA=$?" in text
        assert b"exit 6" in text
