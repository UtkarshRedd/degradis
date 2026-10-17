"""Tests for the SSH-free pod pipeline: scripts/hf_channel.py +
scripts/launch_pod_run.py + scripts/pod_bootstrap.sh (+ the ADDITIVE
DOCROBUST_HF_RUN / DOCROBUST_FOREGROUND hooks in matrix_pod.sh /
pod_validate.sh).

Token-free and network-free: HfApi is replaced by a recording fake, git by a
monkeypatched ``_git``, and the watch loop runs on injected readers, clocks
and sleepers. pod_bootstrap.sh and the launcher's dockerStartCmd snippet get
``bash -n`` syntax checks (skipped when bash is absent) plus byte-level
contract assertions - the same pattern as test_pod_validation.py.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

HASH = "abcdef0123456789abcdef0123456789abcdef01"


def _load_module(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec_module (same rationale as the validate_pod fixture).
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def hf_channel():
    return _load_module("hf_channel")


@pytest.fixture(scope="module")
def launch_pod_run(hf_channel):
    # launch_pod_run does `import hf_channel`; loading hf_channel first makes
    # both modules share one instance, so monkeypatching either is coherent.
    return _load_module("launch_pod_run")


OPS_REPO = "someone/private-ops"


@pytest.fixture(autouse=True)
def private_ops_repo(hf_channel, monkeypatch):
    """Every test writes to a named private ops repo (there is no built-in default any more)."""
    monkeypatch.setattr(hf_channel, "REPO_ID", OPS_REPO)
    monkeypatch.setattr(hf_channel, "_CONFIRMED_PRIVATE", set())


class FakeApi:
    """Records upload_file calls; resolves path args to bytes for assertions."""

    def __init__(self, private=True):
        self.uploads = []
        self.private = private
        self.repo_info_calls = []

    def repo_info(self, repo_id, repo_type=None, **kwargs):
        self.repo_info_calls.append(repo_id)
        return SimpleNamespace(private=self.private)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type,
                    commit_message=None, **kwargs):
        if isinstance(path_or_fileobj, (str, Path)):
            data = Path(path_or_fileobj).read_bytes()
        else:
            data = bytes(path_or_fileobj)
        self.uploads.append(SimpleNamespace(
            path_in_repo=path_in_repo, repo_id=repo_id, repo_type=repo_type,
            data=data, commit_message=commit_message,
        ))


@pytest.fixture()
def fake_git(hf_channel, monkeypatch):
    """Fake `git` with a controllable status; archive writes a dummy tarball."""
    state = {"status": "", "archived": []}

    def _git(*args):
        if args[0] == "rev-parse":
            return HASH + "\n"
        if args[0] == "status":
            return state["status"] + "\n"
        if "archive" in args:
            # args may lead with `-c core.autocrlf=false -c core.eol=lf`
            # (LF-clean export, w12/w13 CRLF incident 2026-07-09):
            assert "-c" in args and "core.autocrlf=false" in args, args
            dest = Path(args[args.index("-o") + 1])
            dest.write_bytes(b"fake-tarball-bytes")
            state["archived"].append(dest.name)
            return ""
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(hf_channel, "_git", _git)
    return state


# ---------------------------------------------------------------------------
# code upload: path construction + dirty-tree refusal
# ---------------------------------------------------------------------------
class TestUploadCode:
    def test_path_construction_and_bootstrap(self, hf_channel, fake_git):
        api = FakeApi()
        info = hf_channel.upload_code(api)
        assert info["head"] == HASH
        assert info["code_path"] == f"_ops/code/{HASH[:12]}.tar.gz"
        assert info["bootstrap_path"] == "_ops/code/pod_bootstrap.sh"
        assert info["dirty"] is False

        paths = [u.path_in_repo for u in api.uploads]
        assert paths == [info["code_path"], "_ops/code/pod_bootstrap.sh"]
        assert all(u.repo_id == hf_channel.REPO_ID for u in api.uploads)
        assert all(u.repo_type == "dataset" for u in api.uploads)
        assert api.uploads[0].data == b"fake-tarball-bytes"
        # bootstrap ships LF-normalized (bash on the pod chokes on CRLF)
        assert b"\r\n" not in api.uploads[1].data
        assert api.uploads[1].data.startswith(b"#!/usr/bin/env bash")

    def test_dirty_tree_refused(self, hf_channel, fake_git):
        fake_git["status"] = " M src/docrobust/x.py"
        with pytest.raises(hf_channel.HfChannelUsageError, match="DIRTY"):
            hf_channel.upload_code(FakeApi())

    def test_allow_dirty_overrides(self, hf_channel, fake_git):
        fake_git["status"] = " M src/docrobust/x.py"
        api = FakeApi()
        info = hf_channel.upload_code(api, allow_dirty=True)
        assert info["dirty"] is True
        assert len(api.uploads) == 2

    def test_normalized_bootstrap_bytes_strips_crlf(self, hf_channel, tmp_path):
        crlf = tmp_path / "boot.sh"
        crlf.write_bytes(b"#!/usr/bin/env bash\r\necho hi\r\n")
        out = hf_channel.normalized_bootstrap_bytes(crlf)
        assert out == b"#!/usr/bin/env bash\necho hi\n"


# ---------------------------------------------------------------------------
# run-name validation + ops paths
# ---------------------------------------------------------------------------
class TestPaths:
    def test_run_paths(self, hf_channel):
        assert hf_channel.status_path("r1") == "_ops/runs/r1/status.json"
        assert hf_channel.heartbeat_path("r1") == "_ops/runs/r1/heartbeat.json"
        assert hf_channel.results_path("r1", "results.jsonl") == (
            "_ops/runs/r1/results/results.jsonl"
        )
        assert hf_channel.code_path_for(HASH) == f"_ops/code/{HASH[:12]}.tar.gz"

    @pytest.mark.parametrize("bad", ["", "has space", "../evil", "-lead", "a/b", "a\\b"])
    def test_bad_run_names_rejected(self, hf_channel, bad):
        with pytest.raises(hf_channel.HfChannelUsageError, match="run name"):
            hf_channel.validate_run_name(bad)

    @pytest.mark.parametrize("good", ["val-001", "matrix.w6_8", "A1"])
    def test_good_run_names_accepted(self, hf_channel, good):
        assert hf_channel.validate_run_name(good) == good


# ---------------------------------------------------------------------------
# push API (status / heartbeat / files) against the fake
# ---------------------------------------------------------------------------
class TestPush:
    def test_push_status_payload_and_path(self, hf_channel):
        api = FakeApi()
        path = hf_channel.push_status("r1", "running", detail="seg 3", rc=None,
                                      pod_id="pod9", mode="matrix", api=api)
        assert path == "_ops/runs/r1/status.json"
        payload = json.loads(api.uploads[0].data.decode("utf-8"))
        assert payload["schema"] == hf_channel.STATUS_SCHEMA
        assert payload["phase"] == "running"
        assert payload["detail"] == "seg 3"
        assert payload["pod_id"] == "pod9"
        assert payload["mode"] == "matrix"
        assert hf_channel.parse_ts(payload["ts"]) is not None

    def test_push_file_default_and_explicit_dest(self, hf_channel, tmp_path):
        api = FakeApi()
        f = tmp_path / "pod_validation.json"
        f.write_text("{}", encoding="utf-8")
        assert hf_channel.push_file("r1", f, api=api) == (
            "_ops/runs/r1/results/pod_validation.json"
        )
        assert hf_channel.push_file("r1", f, dest="results/renamed.json", api=api) == (
            "_ops/runs/r1/results/renamed.json"
        )

    def test_push_file_missing_raises(self, hf_channel, tmp_path):
        with pytest.raises(hf_channel.HfChannelError, match="does not exist"):
            hf_channel.push_file("r1", tmp_path / "nope.json", api=FakeApi())

    def test_push_heartbeat_shape(self, hf_channel, tmp_path, monkeypatch):
        monkeypatch.setattr(hf_channel, "gpu_utilization", lambda: 87)
        log = tmp_path / "run.log"
        log.write_text("\n".join(f"line {i}" for i in range(50)), encoding="utf-8")
        api = FakeApi()
        path = hf_channel.push_heartbeat("r1", log_path=log, workspace=str(tmp_path),
                                         api=api)
        assert path == "_ops/runs/r1/heartbeat.json"
        hb = json.loads(api.uploads[0].data.decode("utf-8"))
        assert hb["schema"] == hf_channel.HEARTBEAT_SCHEMA
        assert hb["gpu_util"] == 87
        assert isinstance(hb["disk_free_gb"], float)
        tail = hb["last_log_tail"].splitlines()
        assert len(tail) == hf_channel.LOG_TAIL_LINES
        assert tail[-1] == "line 49"

    def test_heartbeat_log_bytes_growth_indicator(self, hf_channel, tmp_path, monkeypatch):
        # Fleet incident 2026-07-08: the heartbeat carries the RAW log's byte
        # size (log_bytes) - a frozen size under fresh timestamps = stall.
        monkeypatch.setattr(hf_channel, "gpu_utilization", lambda: None)
        tail = tmp_path / "heartbeat_tail.txt"
        tail.write_text("progress 99%\n", encoding="utf-8")
        raw = tmp_path / "run.log"
        raw.write_bytes(b"x" * 12345)
        hb = hf_channel.build_heartbeat(log_path=tail, raw_log_path=raw)
        assert hb["log_bytes"] == 12345  # the RAW log's size, not the tail's
        assert hb["last_log_tail"] == "progress 99%"
        # missing raw log: never crash the heartbeat
        hb = hf_channel.build_heartbeat(log_path=tail,
                                        raw_log_path=tmp_path / "gone.log")
        assert hb["log_bytes"] is None
        # no raw override: fall back to the --log file's own size
        hb = hf_channel.build_heartbeat(log_path=tail)
        assert hb["log_bytes"] == tail.stat().st_size
        assert hf_channel.log_size_bytes(None) is None

    def test_push_heartbeat_cli_wires_raw_log(self, hf_channel):
        args = hf_channel.build_parser().parse_args(
            ["--push-heartbeat", "r1", "--log", "/workspace/heartbeat_tail.txt",
             "--raw-log", "/workspace/pod_run.log"]
        )
        assert args.raw_log == "/workspace/pod_run.log"
        assert hf_channel.build_parser().parse_args(
            ["--push-heartbeat", "r1"]).raw_log is None

    def test_log_tail_surfaces_current_cr_progress(self, hf_channel, tmp_path):
        # tqdm writes \r-terminated updates on ONE line; the tail must surface
        # the LATEST update, never a stale early one (incident 2026-07-08).
        log = tmp_path / "run.log"
        log.write_bytes(
            b"start\n"
            + b"\r".join(b"progress %d%%" % i for i in range(100))
            + b"\n"
        )
        tail = hf_channel.log_tail(log)
        assert tail.splitlines()[-1] == "progress 99%"
        assert "progress 0%" not in tail.splitlines()[-1]

    def test_retries_then_raises(self, hf_channel):
        calls = {"n": 0}
        sleeps = []

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise OSError("transient")
            return "ok"

        assert hf_channel._with_retries(flaky, sleep_fn=sleeps.append) == "ok"
        assert calls["n"] == 3 and len(sleeps) == 2

        with pytest.raises(hf_channel.HfChannelError, match="after 3 attempts"):
            hf_channel._with_retries(
                lambda: (_ for _ in ()).throw(OSError("down")),
                sleep_fn=lambda s: None,
            )


# ---------------------------------------------------------------------------
# staleness math
# ---------------------------------------------------------------------------
class TestStaleness:
    NOW = datetime(2026, 7, 8, 12, 0, 0, tzinfo=timezone.utc)

    def test_parse_ts_variants(self, hf_channel):
        assert hf_channel.parse_ts("2026-07-08T12:00:00+00:00") == self.NOW
        assert hf_channel.parse_ts("2026-07-08T12:00:00Z") == self.NOW
        naive = hf_channel.parse_ts("2026-07-08T12:00:00")
        assert naive == self.NOW  # naive timestamps are assumed UTC
        assert hf_channel.parse_ts("garbage") is None
        assert hf_channel.parse_ts(None) is None

    def test_age_and_stale_boundary(self, hf_channel):
        hb = {"ts": (self.NOW - timedelta(seconds=900)).isoformat()}
        assert hf_channel.heartbeat_age_s(hb, self.NOW) == 900.0
        assert not hf_channel.heartbeat_is_stale(hb, self.NOW)  # exactly 15 min: not yet
        hb = {"ts": (self.NOW - timedelta(seconds=901)).isoformat()}
        assert hf_channel.heartbeat_is_stale(hb, self.NOW)

    def test_missing_or_bad_ts_is_not_stale(self, hf_channel):
        assert hf_channel.heartbeat_age_s(None) is None
        assert not hf_channel.heartbeat_is_stale({"ts": "garbage"}, self.NOW)

    def test_stale_threshold_covers_three_missed_beats(self, hf_channel):
        assert hf_channel.HEARTBEAT_STALE_S == 3 * hf_channel.HEARTBEAT_INTERVAL_S


# ---------------------------------------------------------------------------
# watch loop exit conditions (mocked reads; no network, no real sleeping)
# ---------------------------------------------------------------------------
def _seq(items):
    """Reader that pops through ``items`` and then repeats the last one."""
    remaining = list(items)

    def read():
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    return read


class TestWatch:
    NOW = datetime(2026, 7, 8, 12, 0, 0, tzinfo=timezone.utc)

    def _run(self, hf_channel, statuses, heartbeats, **kwargs):
        printed, sleeps = [], []
        rc = hf_channel.watch(
            "r1",
            interval=120.0,
            read_status_fn=_seq(statuses),
            read_heartbeat_fn=_seq(heartbeats),
            sleep_fn=sleeps.append,
            now_fn=lambda: self.NOW,
            print_fn=printed.append,
            **kwargs,
        )
        return rc, printed, sleeps

    def test_exits_zero_on_done(self, hf_channel):
        statuses = [None, {"phase": "running", "rc": None},
                    {"phase": "done", "rc": 0}]
        rc, printed, sleeps = self._run(hf_channel, statuses, [None])
        assert rc == 0
        assert len(sleeps) == 2  # slept between polls, not after the terminal one
        assert any("phase=running" in line for line in printed)
        assert any("terminal phase 'done'" in line for line in printed)

    def test_exits_nonzero_on_failed(self, hf_channel):
        statuses = [{"phase": "running"}, {"phase": "failed", "rc": 6}]
        rc, printed, _ = self._run(hf_channel, statuses, [None])
        assert rc == 3
        assert any("terminal phase 'failed'" in line and "rc=6" in line
                   for line in printed)

    def test_stale_heartbeat_warns(self, hf_channel):
        old = (self.NOW - timedelta(minutes=30)).isoformat()
        statuses = [{"phase": "running"}]
        heartbeats = [{"ts": old, "disk_free_gb": 12.5, "gpu_util": 0}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats, max_polls=3)
        assert rc == 4  # never terminal: max_polls stops the loop
        stale = [line for line in printed if "STALE" in line]
        assert stale and "30.0 min old" in stale[0]

    def test_fresh_heartbeat_changes_do_not_warn(self, hf_channel):
        fresh = (self.NOW - timedelta(minutes=2)).isoformat()
        statuses = [{"phase": "running"}, {"phase": "done", "rc": 0}]
        heartbeats = [{"ts": fresh, "disk_free_gb": 100.0, "gpu_util": 91}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats)
        assert rc == 0
        assert not any("STALE" in line for line in printed)
        assert any("gpu_util=91" in line for line in printed)

    # --- log_bytes stall alarm (fleet incident 2026-07-08) -------------------
    def test_frozen_log_bytes_under_fresh_heartbeats_warns_stalled(self, hf_channel):
        # The heartbeat loop is independent of the payload, so fresh
        # timestamps hid a fully stalled download for 45 min. A FRESH
        # heartbeat whose log_bytes is frozen across >= 3 consecutive polls
        # must trip the loud STALLED? alarm (warn-only by default).
        fresh = (self.NOW - timedelta(minutes=2)).isoformat()
        heartbeats = [{"ts": fresh, "disk_free_gb": 60.0, "gpu_util": 97,
                       "log_bytes": 1000000}]
        statuses = [{"phase": "running"}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats, max_polls=5)
        assert rc == 4  # default is warn-only: max_polls ends the loop, not the stall
        stalled = [line for line in printed if "STALLED?" in line]
        assert stalled, printed
        assert "UNCHANGED at 1000000" in stalled[0]
        assert "FRESH" in stalled[0]
        assert not any("heartbeat STALE" in line for line in printed)

    def test_growing_log_bytes_never_warns(self, hf_channel):
        fresh = (self.NOW - timedelta(minutes=2)).isoformat()
        heartbeats = [{"ts": fresh, "log_bytes": 1000 * i} for i in range(1, 7)]
        statuses = [{"phase": "running"}] * 5 + [{"phase": "done", "rc": 0}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats)
        assert rc == 0
        assert not any("STALLED?" in line for line in printed)

    def test_strict_stall_exits_5(self, hf_channel):
        fresh = (self.NOW - timedelta(minutes=1)).isoformat()
        heartbeats = [{"ts": fresh, "log_bytes": 777}]
        statuses = [{"phase": "running"}]
        rc, printed, sleeps = self._run(hf_channel, statuses, heartbeats,
                                        strict_stall=True)
        assert rc == 5 == hf_channel.EXIT_STALLED
        assert any("STALLED?" in line for line in printed)
        assert any("--strict-stall" in line for line in printed)
        # polls 1-3 slept; poll 4 (3rd unchanged observation) exits directly
        assert len(sleeps) == 3

    def test_stall_time_trigger_covers_slow_polls(self, hf_channel):
        # The OR leg: >= 15 min frozen fires even before 3 unchanged polls
        # accumulate (slow --interval). Clock advances with each sleep; the
        # pod keeps pushing fresh heartbeats with a frozen log_bytes.
        clock = {"now": self.NOW}
        printed, sleeps = [], []

        def sleep_fn(seconds):
            sleeps.append(seconds)
            clock["now"] += timedelta(seconds=seconds)

        rc = hf_channel.watch(
            "r1", interval=480.0,
            read_status_fn=lambda: {"phase": "running"},
            read_heartbeat_fn=lambda: {
                "ts": (clock["now"] - timedelta(minutes=1)).isoformat(),
                "log_bytes": 555,
            },
            sleep_fn=sleep_fn, now_fn=lambda: clock["now"],
            print_fn=printed.append, max_polls=3,
        )
        assert rc == 4
        stalled = [line for line in printed if "STALLED?" in line]
        # poll 3: only 2 unchanged polls, but 16 min frozen >= 15 min
        assert stalled and "across 3 consecutive polls" in stalled[0]

    def test_stall_alarm_rearms_after_recovery(self, hf_channel):
        fresh = (self.NOW - timedelta(minutes=2)).isoformat()

        def hb(size):
            return {"ts": fresh, "log_bytes": size}

        heartbeats = [hb(100), hb(100), hb(100), hb(100), hb(2000), hb(3000)]
        statuses = [{"phase": "running"}] * 5 + [{"phase": "done", "rc": 0}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats)
        assert rc == 0
        stalled = [line for line in printed if "STALLED?" in line]
        assert len(stalled) == 1  # poll 4 warned; growth at poll 5 reset the episode

    def test_missing_log_bytes_never_warns(self, hf_channel):
        # pre-log_bytes heartbeat schema: nothing to compare, no false alarms
        fresh = (self.NOW - timedelta(minutes=2)).isoformat()
        heartbeats = [{"ts": fresh, "disk_free_gb": 10.0}]
        statuses = [{"phase": "running"}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats, max_polls=6)
        assert rc == 4
        assert not any("STALLED?" in line for line in printed)

    def test_stale_heartbeat_is_the_stale_alarms_job(self, hf_channel):
        # frozen log_bytes on a STALE heartbeat: the STALE warning covers it;
        # the STALLED? alarm is only for the fresh-but-frozen signature
        old = (self.NOW - timedelta(minutes=30)).isoformat()
        heartbeats = [{"ts": old, "log_bytes": 42}]
        statuses = [{"phase": "running"}]
        rc, printed, _ = self._run(hf_channel, statuses, heartbeats, max_polls=5)
        assert rc == 4
        assert any("STALE" in line for line in printed)
        assert not any("STALLED?" in line for line in printed)

    def test_transient_read_errors_are_survived(self, hf_channel):
        calls = {"n": 0}

        def flaky_status():
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("hub 502")
            return {"phase": "done", "rc": 0}

        printed, sleeps = [], []
        rc = hf_channel.watch(
            "r1", interval=60.0,
            read_status_fn=flaky_status, read_heartbeat_fn=lambda: None,
            sleep_fn=sleeps.append, now_fn=lambda: self.NOW,
            print_fn=printed.append,
        )
        assert rc == 0
        assert any("status read failed" in line for line in printed)


# ---------------------------------------------------------------------------
# CLI wiring (no action -> usage error; incomplete pod-side pushes -> exit 2)
# ---------------------------------------------------------------------------
class TestHfChannelCLI:
    def test_action_required_and_mutually_exclusive(self, hf_channel, capsys):
        parser = hf_channel.build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])
        with pytest.raises(SystemExit):
            parser.parse_args(["--watch", "r1", "--status", "r1"])
        capsys.readouterr()

    def test_push_status_requires_phase(self, hf_channel, capsys):
        assert hf_channel.main(["--push-status", "r1"]) == 2
        assert "--phase" in capsys.readouterr().err

    def test_push_file_requires_path(self, hf_channel, capsys):
        assert hf_channel.main(["--push-file", "r1"]) == 2
        assert "--path" in capsys.readouterr().err

    def test_strict_stall_flag_parses(self, hf_channel):
        parser = hf_channel.build_parser()
        assert parser.parse_args(["--watch", "r1", "--strict-stall"]).strict_stall is True
        assert parser.parse_args(["--watch", "r1"]).strict_stall is False

    def test_status_one_shot_hoists_log_bytes(self, hf_channel, monkeypatch, capsys):
        # --status is one-shot (no in-memory poll history), so log_bytes is
        # hoisted to the top level: a human compares two calls by eye.
        heartbeat = {"ts": hf_channel.iso_ts(), "log_bytes": 424242}

        def reader(path):
            return heartbeat if path.endswith("heartbeat.json") else {"phase": "running"}

        monkeypatch.setattr(hf_channel, "get_api",
                            lambda token=None, env_file=None: object())
        monkeypatch.setattr(hf_channel, "_default_reader",
                            lambda api, repo_id: reader)
        assert hf_channel.main(["--status", "r1"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["log_bytes"] == 424242
        assert payload["heartbeat"]["log_bytes"] == 424242
        assert payload["heartbeat_stale"] is False

    def test_token_loading_never_prints_value(self, hf_channel, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        env = tmp_path / "hf.env"
        env.write_text("HF_TOKEN='hf_secret_value'\n", encoding="utf-8")
        assert hf_channel.load_token(env) == "hf_secret_value"
        missing = tmp_path / "absent.env"
        with pytest.raises(hf_channel.HfChannelUsageError) as err:
            hf_channel.load_token(missing)
        assert "hf_secret_value" not in str(err.value)


# ---------------------------------------------------------------------------
# launcher: docker_start_cmd + env construction (token ONLY via env)
# ---------------------------------------------------------------------------
class TestLauncher:
    TOKEN = "hf_FAKE_token_for_tests_only"

    def _kwargs(self, launch_pod_run, mode="matrix", **over):
        return launch_pod_run.build_create_kwargs(
            mode=mode, run_name="matrix-w6", code_path="_ops/code/abcdef012345.tar.gz",
            hf_token=self.TOKEN, **over,
        )

    def test_token_only_in_env_never_in_start_cmd(self, launch_pod_run):
        kwargs = self._kwargs(launch_pod_run)
        snippet = kwargs["docker_start_cmd"][2]
        assert self.TOKEN not in json.dumps(kwargs["docker_start_cmd"])
        assert kwargs["env"]["HF_TOKEN"] == self.TOKEN
        # the snippet reads the token from the pod env inside python, never $HF_TOKEN
        assert 'os.environ["HF_TOKEN"]' in snippet
        assert "$HF_TOKEN" not in snippet
        # nothing run-specific is interpolated either: the command is constant
        assert "matrix-w6" not in snippet

    def test_env_contract_matches_bootstrap(self, launch_pod_run, hf_channel):
        env = self._kwargs(launch_pod_run)["env"]
        assert env["DOCROBUST_RUN_NAME"] == "matrix-w6"
        assert env["DOCROBUST_RUN_MODE"] == "matrix"
        assert env["DOCROBUST_CODE_PATH"] == "_ops/code/abcdef012345.tar.gz"
        assert env["DOCROBUST_HF_REPO"] == hf_channel.REPO_ID
        assert env["DOCROBUST_BOOTSTRAP_PATH"] == hf_channel.BOOTSTRAP_PATH_IN_REPO
        assert env["DOCROBUST_SELF_STOP"] == "1"
        assert self._kwargs(launch_pod_run, self_stop=False)["env"][
            "DOCROBUST_SELF_STOP"] == "0"

    def test_debug_fallback_ports_only_on_request(self, launch_pod_run):
        # a public-IP requirement left no Community RTX 4090 host (2026-09-26): opt-in only
        kwargs = self._kwargs(launch_pod_run)
        assert "ports" not in kwargs and "support_public_ip" not in kwargs
        assert kwargs["docker_start_cmd"][:2] == ["bash", "-c"]
        debug = self._kwargs(launch_pod_run, public_ip=True)
        assert debug["ports"] == ["22/tcp"]
        assert debug["support_public_ip"] is True

    def test_allowed_cuda_versions_filter_hosts_only_on_request(self, launch_pod_run):
        from docrobust.cloud.runpod_api import build_create_pod_payload
        assert "allowed_cuda_versions" not in self._kwargs(launch_pod_run)
        assert launch_pod_run.parse_allowed_cuda(None) is None and launch_pod_run.parse_allowed_cuda("") is None
        versions = launch_pod_run.parse_allowed_cuda(" 12.8, 12.9 ")
        assert versions == ["12.8", "12.9"]
        kwargs = self._kwargs(launch_pod_run, allowed_cuda_versions=versions)
        assert build_create_pod_payload("x", **kwargs)["allowedCudaVersions"] == ["12.8", "12.9"]

    def test_min_ram_per_gpu_only_on_request(self, launch_pod_run):
        # 2026-09-27: a D1 pod on a 60 GB host ran out of RAM (rc 137); hosts can be filtered by RAM per GPU
        from docrobust.cloud.runpod_api import build_create_pod_payload
        plain = self._kwargs(launch_pod_run)
        assert "min_ram_per_gpu" not in plain and "minRAMPerGPU" not in build_create_pod_payload("x", **plain)
        kwargs = self._kwargs(launch_pod_run, min_ram_per_gpu=90)
        assert build_create_pod_payload("x", **kwargs)["minRAMPerGPU"] == 90
        with pytest.raises(ValueError, match="min_ram_per_gpu"):
            build_create_pod_payload("x", min_ram_per_gpu=0)

    def test_data_center_allowlist_only_on_request(self, launch_pod_run):
        # 2026-09-28: three pods in EUR-IS-2 stalled at the pinned pip install; hosts can be limited by data centre
        from docrobust.cloud.runpod_api import build_create_pod_payload
        plain = self._kwargs(launch_pod_run)
        assert "data_center_ids" not in plain and "dataCenterIds" not in build_create_pod_payload("x", **plain)
        dcs = launch_pod_run.parse_allowed_cuda("EU-RO-1, US-TX-4")
        kwargs = self._kwargs(launch_pod_run, data_center_ids=dcs)
        assert build_create_pod_payload("x", **kwargs)["dataCenterIds"] == ["EU-RO-1", "US-TX-4"]
        with pytest.raises(ValueError, match="data_center_ids"):
            build_create_pod_payload("x", data_center_ids=[])

    def test_image_override_reaches_the_payload(self, launch_pod_run):
        from docrobust.cloud.runpod_api import build_create_pod_payload
        assert self._kwargs(launch_pod_run)["image_name"] == launch_pod_run.DEFAULT_IMAGE
        img = "runpod/pytorch:1.3.3-cu1300-torch2121-ubuntu2404"
        assert build_create_pod_payload("x", **self._kwargs(launch_pod_run, image=img))["imageName"] == img

    def test_mode_defaults_and_overrides(self, launch_pod_run):
        assert self._kwargs(launch_pod_run, mode="matrix")["volume_in_gb"] == 200
        assert self._kwargs(launch_pod_run, mode="validate")["volume_in_gb"] == 60
        assert self._kwargs(launch_pod_run, volume=300)["volume_in_gb"] == 300
        with pytest.raises(ValueError, match="mode"):
            launch_pod_run.build_create_kwargs(
                mode="nope", run_name="x", code_path="c", hf_token="t")

    def test_payload_round_trips_through_runpod_api(self, launch_pod_run):
        from docrobust.cloud.runpod_api import build_create_pod_payload

        kwargs = self._kwargs(launch_pod_run)
        payload = build_create_pod_payload("docrobust-matrix-matrix-w6", **kwargs)
        json.dumps(payload)  # serializable
        assert payload["dockerStartCmd"][0] == "bash"
        assert payload["env"]["HF_TOKEN"] == self.TOKEN

    def test_start_cmd_snippet_is_valid_bash(self, launch_pod_run):
        bash = _bash_exe()
        snippet = launch_pod_run.build_start_cmd()[2]
        proc = subprocess.run([bash, "-n"], input=snippet.encode("utf-8"),
                              capture_output=True, timeout=60)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    def test_pod_env_parsing(self, launch_pod_run):
        parsed = launch_pod_run.parse_pod_env(["VAL_SKIP_NEMO=1", "A=b=c"])
        assert parsed == {"VAL_SKIP_NEMO": "1", "A": "b=c"}
        with pytest.raises(ValueError, match="KEY=VALUE"):
            launch_pod_run.parse_pod_env(["notkv"])
        with pytest.raises(ValueError, match="KEY=VALUE"):
            launch_pod_run.parse_pod_env(["BAD KEY=1"])

    def test_redaction(self, launch_pod_run):
        env = {"HF_TOKEN": "sec", "RUNPOD_API_KEY": "sec2", "DOCROBUST_RUN_MODE": "matrix"}
        red = launch_pod_run.redact_env(env)
        assert red["HF_TOKEN"] == "<redacted>"
        assert red["RUNPOD_API_KEY"] == "<redacted>"
        assert red["DOCROBUST_RUN_MODE"] == "matrix"
        pod = {"id": "p1", "env": {"HF_TOKEN": "sec"}, "desiredStatus": "RUNNING"}
        assert "env" not in launch_pod_run.redact_pod(pod)

    def test_parser_actions_mutually_exclusive(self, launch_pod_run, capsys):
        parser = launch_pod_run.build_parser()
        args = parser.parse_args(["--mode", "matrix", "--run-name", "m1"])
        assert args.mode == "matrix" and args.self_stop is True
        args = parser.parse_args(["--mode", "validate", "--run-name", "v1",
                                  "--no-self-stop"])
        assert args.self_stop is False
        with pytest.raises(SystemExit):
            parser.parse_args(["--mode", "validate", "--status"])
        with pytest.raises(SystemExit):
            parser.parse_args([])
        capsys.readouterr()

    def test_resolve_pod_id(self, launch_pod_run):
        state = {"runs": {"r1": {"pod_id": "pod_r1"}}, "last_run": "r1"}
        assert launch_pod_run.resolve_pod_id(
            SimpleNamespace(pod_id="explicit", run_name=None), state) == "explicit"
        assert launch_pod_run.resolve_pod_id(
            SimpleNamespace(pod_id=None, run_name="r1"), state) == "pod_r1"
        assert launch_pod_run.resolve_pod_id(
            SimpleNamespace(pod_id=None, run_name=None), state) == "pod_r1"
        with pytest.raises(SystemExit):
            launch_pod_run.resolve_pod_id(
                SimpleNamespace(pod_id=None, run_name="unknown"), state)


# ---------------------------------------------------------------------------
# pod_bootstrap.sh: bash -n + byte-level contract checks
# ---------------------------------------------------------------------------
def _bash_exe() -> str:
    bash = shutil.which("bash")
    if bash is None:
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
        pytest.skip("bash present but not functional")
    return bash


def _script_bytes(name: str) -> bytes:
    return (SCRIPTS_DIR / name).read_bytes().replace(b"\r\n", b"\n")


class TestPodBootstrapScript:
    def test_bash_syntax_clean(self):
        bash = _bash_exe()
        proc = subprocess.run([bash, "-n"], input=_script_bytes("pod_bootstrap.sh"),
                              capture_output=True, timeout=60)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    def test_foreground_payload_contract(self):
        text = _script_bytes("pod_bootstrap.sh")
        # payload runs in the FOREGROUND under the env flag, rc captured via tee
        # (matrix-fleet phases are indented inside their branch and add
        # MATRIX_PHASE=N after the flag - the flag must still LEAD the line)
        invocations = [line.lstrip() for line in text.splitlines()
                       if b"bash /workspace/pod_payload.sh" in line]
        assert invocations, "payload invocation not found"
        for line in invocations:
            assert line.startswith(b"DOCROBUST_FOREGROUND=1 ")
            # bootstrap owns the stop: --self-stop must NOT reach the payload
            assert b"--self-stop" not in line
        assert b"tee -a" in text
        assert b"PIPESTATUS[0]" in text
        # CRLF-normalized payload copy (same lesson as the SSH launchers)
        assert b"tr -d '\\r'" in text

    def test_env_contract_and_hooks(self, hf_channel):
        text = _script_bytes("pod_bootstrap.sh")
        for var in (b"DOCROBUST_RUN_NAME", b"DOCROBUST_RUN_MODE",
                    b"DOCROBUST_CODE_PATH", b"DOCROBUST_SELF_STOP"):
            assert var in text, var
        assert b'export DOCROBUST_HF_RUN="$RUN"' in text  # enables payload hooks
        # heartbeat loop cadence: the DEFAULT matches the channel constant
        # (v1.1 campaign pods override it via DOCROBUST_HEARTBEAT_S)
        assert f"DOCROBUST_HEARTBEAT_S:-{hf_channel.HEARTBEAT_INTERVAL_S}".encode() in text
        assert b'sleep "$HB_INTERVAL"' in text
        assert b"--push-heartbeat" in text
        # status pushes for every lifecycle phase
        for phase in (b"bootstrap", b"setup", b"running", b"pushing"):
            assert phase in text, phase

    def test_heartbeat_tail_cr_normalized_with_log_bytes(self):
        # Fleet incident 2026-07-08: \r-terminated tqdm progress on ONE line
        # kept a newline-based tail byte-identical for 45 min and hid a stall.
        # The heartbeat tail must be captured through tr "\r" "\n" | tail -n 30
        # and the raw log's byte size must ride along as log_bytes (--raw-log).
        text = _script_bytes("pod_bootstrap.sh")
        assert b'tr "\\r" "\\n"' in text
        assert b"tail -n 30" in text
        assert b"--raw-log" in text
        # the normalized tail file (not the raw log) is what gets tailed
        heartbeat_lines = [line for line in text.splitlines()
                           if b"--push-heartbeat" in line and b"$HF_CHANNEL" in line]
        assert heartbeat_lines, "heartbeat push invocation not found"
        for line in heartbeat_lines:
            assert b'--log "$HB_TAIL"' in line
            assert b'--raw-log "$RUN_LOG"' in line

    def test_hub_timeouts_exported_before_any_hub_work(self):
        # Rate-limit incident 2026-07-08: the hub's default timeouts let a
        # throttled connection crawl for hours while looking alive. Fail-fast
        # timeouts must be exported BEFORE the first hub touch (the inline
        # HfApi status pusher and every hf_hub_download inherit them).
        text = _script_bytes("pod_bootstrap.sh")
        dl = text.index(b"export HF_HUB_DOWNLOAD_TIMEOUT=60")
        etag = text.index(b"export HF_HUB_ETAG_TIMEOUT=30")
        first_hub = min(text.index(b"HfApi"), text.index(b"hf_hub_download"))
        assert max(dl, etag) < first_hub

    def test_code_archive_ships_lf_clean_shell_scripts(self, tmp_path):
        # w12/w13 incident 2026-07-09: Windows core.autocrlf=true made
        # `git archive` smudge every text blob to CRLF; pod_build_shards.sh
        # (invoked from the extracted tree, BYPASSING the bootstrap's
        # tr -d '\r' payload normalization) died at `set -euo pipefail\r`.
        # The archive must be LF-clean no matter the local git config.
        import tarfile

        hf_channel = _load_module("hf_channel")
        dest = tmp_path / "code.tar.gz"
        hf_channel.build_code_archive(dest)
        dirty = []
        with tarfile.open(dest, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".sh"):
                    continue
                data = tf.extractfile(member).read()
                if b"\r" in data:
                    dirty.append(member.name)
        assert not dirty, f"CRLF shell scripts in the code archive: {dirty}"

    def test_bootstrap_installs_hf_xet(self):
        # w12 p1/p2: without the native hf_xet engine the hub silently falls
        # back to single-stream HTTP (~2-3 MB/s; 24 GB of tars blew the fetch
        # window twice).
        text = _script_bytes("pod_bootstrap.sh")
        assert b"pip install -q --no-cache-dir hf_xet" in text

    def test_download_acceleration_xet_and_legacy_guard(self):
        # w11 p5 incident 2026-07-09: this huggingface_hub deprecated the
        # hf_transfer flag into a NO-OP, so the 19.5 GB shiftproject tar
        # downloaded single-stream (~1 MB/s) and blew the fetch timeout.
        # HF_XET_HIGH_PERFORMANCE is the current acceleration knob; the
        # legacy hf_transfer flag stays (older hubs error HARD when it is
        # set without the package, hence the import guard that unsets it).
        text = _script_bytes("pod_bootstrap.sh")
        xet = text.index(b"export HF_XET_HIGH_PERFORMANCE=1")
        assert b"pip install -q --no-cache-dir hf_transfer" in text
        assert b"WARNING: hf_transfer install failed" in text  # install is non-fatal
        exported = text.index(b"export HF_HUB_ENABLE_HF_TRANSFER=1")
        probe = text.index(b"python -c 'import hf_transfer'")
        unset = text.index(b"unset HF_HUB_ENABLE_HF_TRANSFER")
        assert exported < probe < unset  # the guard lives WITH the export
        # both acceleration exports precede the first hub operation
        first_hub = min(text.index(b"HfApi"), text.index(b"hf_hub_download"))
        assert unset < first_hub and xet < first_hub

    def test_tier1_fetch_timeout_sized_for_the_big_tar(self):
        # w11 p5: 1800s cannot fit a 19.5 GB tar on a modest stream; the
        # timeout is env-tunable with a 5400s default (backstop - the real
        # fix is xet high-performance above).
        text = _script_bytes("matrix_pod.sh")
        assert b'FETCH_TIMEOUT="${MATRIX_FETCH_TIMEOUT:-5400}"' in text
        assert b'timeout "${FETCH_TIMEOUT}s"' in text
        assert b"timeout 1800s" not in text

    def test_self_stop_and_pod_id_fallback(self):
        text = _script_bytes("pod_bootstrap.sh")
        assert b'runpodctl pod stop "$POD_ID" || runpodctl stop pod "$POD_ID"' in text
        assert b"/etc/rp_environment" in text

    def test_restart_loop_guards(self):
        text = _script_bytes("pod_bootstrap.sh")
        # a finished start command restarts the container: the done marker
        # prevents a re-run and sleep infinity prevents the exit in the first place
        assert b"DONE_MARKER" in text
        assert text.count(b"sleep infinity") >= 2  # finish() + restart guard
        # no `set -e`: failures must still push a failed status
        assert b"set -uo pipefail" in text
        assert b"set -euo pipefail" not in text


class TestPayloadScriptHooks:
    """The ADDITIVE edits to matrix_pod.sh / pod_validate.sh: foreground flag
    + DOCROBUST_HF_RUN-guarded pushes. The SSH contract tests in
    test_pod_validation.py keep proving the fallback path is untouched."""

    FOREGROUND_LINE = b'[ "${DOCROBUST_FOREGROUND:-0}" = "1" ] && PAYLOAD=1'

    @pytest.mark.parametrize("name", ["matrix_pod.sh", "pod_validate.sh"])
    def test_foreground_flag_present(self, name):
        assert self.FOREGROUND_LINE in _script_bytes(name)

    @pytest.mark.parametrize("name", ["matrix_pod.sh", "pod_validate.sh"])
    def test_still_bash_clean(self, name):
        bash = _bash_exe()
        proc = subprocess.run([bash, "-n"], input=_script_bytes(name),
                              capture_output=True, timeout=60)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    def test_matrix_segment_hook(self):
        text = _script_bytes("matrix_pod.sh")
        # defined once, called after budget-exhausted segments AND at the end
        assert text.count(b"hf_push_segment_results") >= 3
        assert b'[ -n "${DOCROBUST_HF_RUN:-}" ] || return 0' in text
        assert b"--dest results/results.jsonl" in text
        assert b"-newer" in text  # incremental matrices push via the stamp file
        assert b"MATRIX_RUN_EPOCH" in text  # restart-safe tarball names

    def test_validate_results_hook(self):
        text = _script_bytes("pod_validate.sh")
        assert b'if [ -n "${DOCROBUST_HF_RUN:-}" ] && [ -f "$RESULTS" ]' in text
        assert b"--dest results/pod_validation.json" in text

    @pytest.mark.parametrize("name", ["matrix_pod.sh", "pod_validate.sh"])
    def test_hooks_never_hard_fail_the_run(self, name):
        text = _script_bytes(name)
        for line in text.splitlines():
            if b"hf_channel.py" in line and b"--push-file" in line:
                block_start = text.index(line)
                block = text[block_start:block_start + 400]
                assert b"WARNING" in block, (
                    f"{name}: hf_channel push without a || WARNING guard"
                )


def test_repo_id_env_override(monkeypatch):
    """DEGRADIS_OPS_REPO names the ops channel; without it there is no default (risk check 2026-10-17:
    the old default was the staging repo, which becomes the public dataset repo)."""
    monkeypatch.setenv("DEGRADIS_OPS_REPO", "someone/private-ops")
    spec = importlib.util.spec_from_file_location("hf_channel_env_override", SCRIPTS_DIR / "hf_channel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.REPO_ID == "someone/private-ops"
    monkeypatch.delenv("DEGRADIS_OPS_REPO")
    spec2 = importlib.util.spec_from_file_location("hf_channel_env_default", SCRIPTS_DIR / "hf_channel.py")
    module2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(module2)
    assert module2.REPO_ID == ""
    with pytest.raises(module2.HfChannelUsageError, match="DEGRADIS_OPS_REPO"):
        module2.push_json("r1", "status.json", {}, api=FakeApi())


class TestOpsWriteGuard:
    """Ops writes go only to a named, private repo that is not a dataset repo (risk check 2026-10-17)."""

    @pytest.mark.parametrize("repo", ["utkarsh-lal/docrobust-corrupted-core", "utkarsh-lal/degradis"])
    def test_dataset_repo_refused(self, hf_channel, repo, tmp_path):
        api = FakeApi()
        f = tmp_path / "r.jsonl"
        f.write_text("{}", encoding="utf-8")
        with pytest.raises(hf_channel.HfChannelUsageError, match="become public"):
            hf_channel.push_json("r1", "status.json", {}, api=api, repo_id=repo)
        with pytest.raises(hf_channel.HfChannelUsageError, match="become public"):
            hf_channel.push_file("r1", f, api=api, repo_id=repo)
        assert api.uploads == [] and api.repo_info_calls == []

    def test_public_repo_refused(self, hf_channel, fake_git):
        api = FakeApi(private=False)
        with pytest.raises(hf_channel.HfChannelUsageError, match="not private"):
            hf_channel.upload_code(api)
        with pytest.raises(hf_channel.HfChannelUsageError, match="not private"):
            hf_channel.push_status("r1", "running", api=api)
        assert api.uploads == []

    def test_unknown_privacy_refused(self, hf_channel):
        class NoInfo(FakeApi):
            def repo_info(self, repo_id, repo_type=None, **kwargs):
                raise RuntimeError("404")
        api = NoInfo()
        with pytest.raises(hf_channel.HfChannelError, match="cannot confirm"):
            hf_channel.push_status("r1", "running", api=api)
        assert api.uploads == []

    def test_private_repo_checked_once(self, hf_channel):
        api = FakeApi()
        hf_channel.push_status("r1", "running", api=api)
        hf_channel.push_status("r1", "done", api=api)
        assert api.repo_info_calls == [OPS_REPO]
        assert [u.repo_id for u in api.uploads] == [OPS_REPO, OPS_REPO]

    def test_no_repo_named_refused(self, hf_channel, monkeypatch):
        monkeypatch.setattr(hf_channel, "REPO_ID", "")
        with pytest.raises(hf_channel.HfChannelUsageError, match="no ops repo"):
            hf_channel.push_status("r1", "running", api=FakeApi())
        with pytest.raises(hf_channel.HfChannelUsageError, match="no ops repo"):
            hf_channel._default_reader(FakeApi())
