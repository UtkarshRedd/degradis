"""Tests for the 5-pod fleet orchestrator (scripts/fleet.py) and the
assignment-mode plumbing it drives (run_matrix.py --assignment-file, the
matrix_pod.sh surya extraction pre-pass shim, pod_bootstrap.sh matrix-fleet
contracts, launch_pod_run.py's matrix-fleet mode).

Token-free and network-free: partitioning runs on canned rates/pages, launch
fallback on a fake create_pod, and the smoke-verify verdict logic on canned
fixture rows (the same pattern as tests/test_hf_channel.py). Edited shell
scripts get ``bash -n`` syntax checks plus byte-level contract assertions.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

HEAD = "abcdef0123456789abcdef0123456789abcdef01"


def _load_module(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fleet():
    return _load_module("fleet")


@pytest.fixture(scope="module")
def run_matrix():
    return _load_module("run_matrix")


@pytest.fixture(scope="module")
def specs(fleet):
    from docrobust.retrieval import models as model_registry

    return model_registry.load_specs()


#: Canned measured rates (pages/s) - the shape of results/pod_validation.json
#: after load_pod_rates (row_key -> min(clean, corrupted)).
MOCK_POD_RATES = {
    "colpali-v1.3": 8.6,
    "colmodernvbert": 3.1,
    "jina-v4-multi": 2.25,
    "jina-v4-single": 2.29,
    "ops-colqwen3": 3.9,
    "dse": 1.9,
    "gme": 3.7,
    "qwen3_vl_embedding": 5.7,
    "nemotron_colembed_3b_v2": 1.22,
    "surya_extraction": 0.4,
}
MOCK_GATE_RATES = {"vidore/colqwen2-v1.0": 7.5, "vidore/colqwen2.5-v0.2": 5.6}


@pytest.fixture(scope="module")
def tasks(fleet, specs):
    return fleet.build_tasks(specs, MOCK_POD_RATES, MOCK_GATE_RATES)


@pytest.fixture(scope="module")
def pods(fleet, tasks):
    return fleet.partition_fleet(tasks, n_pods=5)


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------
class TestPartition:
    def test_tasks_cover_all_15_units_once(self, fleet, tasks, specs):
        covered = [r for t in tasks for r in t.rows]
        assert sorted(covered) == sorted(specs)  # every row exactly once

    def test_balance_within_tolerance(self, fleet, pods):
        total = sum(p.hours for p in pods)
        mean = total / len(pods)
        assert max(p.hours for p in pods) <= fleet.BALANCE_TOLERANCE * mean

    def test_balance_with_mock_pages(self, fleet, tasks):
        pages = {f"sub{i}": 400 + 60 * i for i in range(10)}  # non-registry keys
        pods = fleet.partition_fleet(tasks, pages=pages, n_pods=5)
        total = sum(p.hours for p in pods)
        mean = total / len(pods)
        assert max(p.hours for p in pods) <= fleet.BALANCE_TOLERANCE * mean
        # every (task x subset) cell scheduled exactly once across the fleet
        seen = set()
        for pod in pods:
            for atom in pod.atoms:
                for subset in atom.subsets:
                    cell = (atom.task.key, subset)
                    assert cell not in seen, f"duplicate cell {cell}"
                    seen.add(cell)
        assert len(seen) == len(tasks) * len(pages)

    def test_dual_write_pair_colocated_per_slice(self, fleet, pods):
        """Both jina rows live in ONE task, so every subset-slice keeps them
        together and runs them through the shared encode pass."""
        for pod in pods:
            for unit in fleet.pod_units(pod):
                rows = set(unit["rows"])
                if rows & {"jina-v4-multi", "jina-v4-single"}:
                    assert rows == {"jina-v4-multi", "jina-v4-single"}
                    assert unit["encode_groups"] is True

    def test_surya_pair_colocated_per_slice(self, fleet, pods):
        for pod in pods:
            for unit in fleet.pod_units(pod):
                rows = set(unit["rows"])
                if rows & {"ocr_bm25_surya", "ocr_dense_surya"}:
                    assert rows == {"ocr_bm25_surya", "ocr_dense_surya"}

    def test_heavy_rows_are_subset_split(self, fleet, pods):
        """dse / jina pair / nemotron / tomoro (+ the surya pair via the auto
        rule) each appear on more than one pod - i.e. they were split."""
        placement: dict[str, set[int]] = {}
        for pod in pods:
            for atom in pod.atoms:
                placement.setdefault(atom.task.key, set()).add(pod.index)
        for key in ("dse", "pair:jina-v4", "nemotron_colembed_3b_v2",
                    "tomoro_colqwen3_8b", "pair:ocr-surya"):
            assert len(placement[key]) > 1, f"{key} was not subset-split"

    def test_nemotron_gets_reduced_grid(self, fleet, tasks, run_matrix):
        task = next(t for t in tasks if t.rows == ("nemotron_colembed_3b_v2",))
        reduced = [c.label for c in run_matrix.reduced_grid(False)]
        assert task.grid == "reduced"
        assert task.conditions == reduced and len(reduced) == 25
        assert "approved cost trim" in task.notes

    def test_full_grid_rows_keep_49_conditions(self, fleet, tasks):
        tesseract = next(t for t in tasks if t.rows == ("ocr_bm25_tesseract",))
        assert len(tesseract.conditions) == 49  # retr-mCE denominator: NEVER reduced
        assert tesseract.cpu_parallel is True

    def test_rate_resolution_precedence(self, fleet, specs):
        measured = fleet.resolve_rate(("dse",), specs, MOCK_POD_RATES, MOCK_GATE_RATES)
        assert measured.pages_per_s == 1.9 and "measured" in measured.source
        gate = fleet.resolve_rate(("colqwen2",), specs, MOCK_POD_RATES, MOCK_GATE_RATES)
        assert gate.pages_per_s == 7.5 and gate.source == "gate-measured"
        band = fleet.resolve_rate(("tomoro_colqwen3_8b",), specs, {}, {})
        assert band.pages_per_s == 1.5 and "band-low" in band.source
        surya = fleet.resolve_rate(("ocr_bm25_surya",), specs, MOCK_POD_RATES, {})
        assert surya.pages_per_s == 0.4 and "surya extraction" in surya.source


# ---------------------------------------------------------------------------
# Assignment JSON
# ---------------------------------------------------------------------------
class TestAssignment:
    def test_schema_round_trip(self, fleet, pods, run_matrix, tmp_path, specs):
        for pod in pods:
            assignment = fleet.build_assignment("w6", pod, code_commit=HEAD)
            path = tmp_path / f"a{pod.index}.json"
            path.write_text(json.dumps(assignment), encoding="utf-8")
            payload = run_matrix.load_assignment(path)  # schema-checked
            assert payload["schema"] == fleet.ASSIGNMENT_SCHEMA
            assert payload["run_name"] == f"w6-p{pod.index}"
            assert payload["code_commit"] == HEAD
            for phase in (1, 2):
                units = run_matrix.assignment_units(payload, phase)
                assert units
                for unit in units:
                    for row in unit["rows"]:
                        assert row in specs
                    for label in unit["conditions"]:
                        run_matrix.Condition.parse(label)  # raises on garbage

    def test_smoke_covers_every_unit_on_tabfquad(self, fleet, pods):
        # Full-coverage smoke (jina/tomoro incidents 2026-07-09: the bombs sat
        # in units no pod's first-unit-only smoke exercised): phase 1 carries
        # one tabfquad x clean+jpeg2 slice per phase-2 unit, same rows, same
        # order, encode_groups/cpu_parallel preserved.
        for pod in pods:
            assignment = fleet.build_assignment("w6", pod)
            units = assignment["phase2"]["units"]
            smoke = assignment["phase1"]["units"]
            assert len(smoke) == len(units)
            for s, u in zip(smoke, units):
                assert s["rows"] == u["rows"]
                assert s["task"] == f"smoke:{u['task']}"
                assert s["subsets"] == [fleet.SMOKE_SUBSET]
                assert s["conditions"] == list(fleet.SMOKE_CONDITIONS)
                assert s["encode_groups"] == u["encode_groups"]
                assert s["cpu_parallel"] == u["cpu_parallel"]
                assert s["grid"] == "smoke"
            # every row the pod owns is quality-gated before its go-flag:
            assert {r for s in smoke for r in s["rows"]} == {
                r for u in units for r in u["rows"]
            }

    def test_batch_override_rows_lead_the_unit_order(self, fleet, pods):
        """Units with approved batch overrides sort first, so the phase-1
        smoke (same unit order) validates the override before phase 2 uses it."""
        for pod in pods:
            assignment = fleet.build_assignment("w6", pod)
            units = assignment["phase2"]["units"]
            has_override = [
                any(r in fleet.BATCH_OVERRIDES for r in u["rows"]) for u in units
            ]
            if any(has_override):
                assert has_override[0], f"p{pod.index}: override unit not first"
                # no override unit after a non-override unit
                first_plain = has_override.index(False) if False in has_override else len(units)
                assert not any(has_override[first_plain:])

    def test_overrides_and_pod_env_scoped_to_pod_rows(self, fleet, pods):
        for pod in pods:
            assignment = fleet.build_assignment("w6", pod)
            rows = {r for u in assignment["phase2"]["units"] for r in u["rows"]}
            assert set(assignment["batch_overrides"]) == {
                r for r in rows if r in fleet.BATCH_OVERRIDES
            }
            expects_surya_env = any("surya" in r for r in rows)
            assert bool(assignment["pod_env"]) == expects_surya_env
            if expects_surya_env:
                assert assignment["pod_env"] == fleet.SURYA_POD_ENV

    def test_runtime_model_id_jina_suffix(self, fleet, specs):
        assert fleet.runtime_model_id("jina-v4-multi", specs["jina-v4-multi"]).endswith("#multi")
        assert fleet.runtime_model_id("jina-v4-single", specs["jina-v4-single"]).endswith("#single")
        assert fleet.runtime_model_id("dse", specs["dse"]) == specs["dse"]["model_id"]
        assert fleet.runtime_model_id("ocr_bm25_surya", specs["ocr_bm25_surya"]) == "ocr/bm25-surya"


# ---------------------------------------------------------------------------
# run_matrix --assignment-file plumbing
# ---------------------------------------------------------------------------
class TestRunMatrixAssignment:
    def _write(self, tmp_path, payload):
        path = tmp_path / "assignment.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _payload(self, fleet):
        return {
            "schema": fleet.ASSIGNMENT_SCHEMA,
            "fleet": "w6",
            "pod": "p1",
            "batch_overrides": {"dse": 16},
            "phase1": {"units": [{"rows": ["dse"], "subsets": ["tabfquad"],
                                  "conditions": ["clean", "jpeg_compression:2"]}]},
            "phase2": {"units": [
                {"rows": ["dse"], "subsets": ["tabfquad", "docvqa"],
                 "conditions": ["clean", "jpeg_compression:2"]},
                {"rows": ["jina-v4-multi", "jina-v4-single"], "subsets": ["tabfquad"],
                 "conditions": ["clean"], "encode_groups": True},
            ]},
        }

    def test_units_propagate_per_unit_args_and_budget(
        self, fleet, run_matrix, tmp_path, monkeypatch
    ):
        calls = []

        def fake_budgeted(args, budget):
            calls.append((args, budget))
            return run_matrix.EXIT_OK, (None if budget is None else budget - 1)

        monkeypatch.setattr(run_matrix, "_run_matrix_budgeted", fake_budgeted)
        path = self._write(tmp_path, self._payload(fleet))
        rc = run_matrix.main(
            ["--assignment-file", str(path), "--phase", "2", "--max-conditions", "24"]
        )
        assert rc == 0
        assert len(calls) == 2
        (a1, b1), (a2, b2) = calls
        assert a1.models == ["dse"] and a1.subsets == ["tabfquad", "docvqa"]
        assert a1.batch_size == 16  # from the assignment's batch_overrides
        assert a1.conditions == ["clean", "jpeg_compression:2"]
        assert b1 == 24 and b2 == 23  # ONE budget threaded across units
        assert a2.models == ["jina-v4-multi", "jina-v4-single"]
        assert a2.encode_groups is True
        assert a2.batch_size is None  # no override for the jina rows here

    def test_budget_exhaustion_stops_after_first_unit(
        self, fleet, run_matrix, tmp_path, monkeypatch
    ):
        calls = []

        def fake_budgeted(args, budget):
            calls.append(budget)
            return run_matrix.EXIT_BUDGET, 0

        monkeypatch.setattr(run_matrix, "_run_matrix_budgeted", fake_budgeted)
        path = self._write(tmp_path, self._payload(fleet))
        rc = run_matrix.main(["--assignment-file", str(path), "--phase", "2"])
        assert rc == run_matrix.EXIT_BUDGET
        assert len(calls) == 1  # exit 3 propagates immediately (segment restart)

    def test_unit_failure_contained_across_assignment_units(
        self, fleet, run_matrix, tmp_path, monkeypatch
    ):
        # Containment carries ACROSS assignment units (incident 2026-07-09):
        # unit 1 crashing must not strand unit 2; the phase still reports 6.
        calls = []

        def fake_budgeted(args, budget):
            calls.append(list(args.models))
            rc = run_matrix.EXIT_UNIT_FAILED if len(calls) == 1 else run_matrix.EXIT_OK
            return rc, budget

        monkeypatch.setattr(run_matrix, "_run_matrix_budgeted", fake_budgeted)
        path = self._write(tmp_path, self._payload(fleet))
        rc = run_matrix.main(["--assignment-file", str(path), "--phase", "2"])
        assert rc == run_matrix.EXIT_UNIT_FAILED
        assert len(calls) == 2  # the second unit STILL ran

    def test_phase1_selects_the_smoke_slice(self, fleet, run_matrix, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(
            run_matrix, "_run_matrix_budgeted",
            lambda args, budget: (calls.append(args), (run_matrix.EXIT_OK, budget))[1],
        )
        path = self._write(tmp_path, self._payload(fleet))
        assert run_matrix.main(["--assignment-file", str(path), "--phase", "1"]) == 0
        assert len(calls) == 1
        assert calls[0].subsets == ["tabfquad"]
        assert calls[0].conditions == ["clean", "jpeg_compression:2"]

    def test_env_filter_selects_matching_units(self, fleet, run_matrix, tmp_path, monkeypatch):
        # matrix_pod.sh runs the driver once per venv; each pass must execute
        # ONLY its env's units (env-less units count as 'default').
        calls = []
        monkeypatch.setattr(
            run_matrix, "_run_matrix_budgeted",
            lambda args, budget: (calls.append(args), (run_matrix.EXIT_OK, budget))[1],
        )
        payload = self._payload(fleet)
        payload["phase2"]["units"][1]["env"] = "legacy4x"  # jina pair unit
        path = self._write(tmp_path, payload)
        assert run_matrix.main(
            ["--assignment-file", str(path), "--phase", "2", "--env-filter", "default"]
        ) == 0
        assert len(calls) == 1 and calls[0].models == ["dse"]
        calls.clear()
        assert run_matrix.main(
            ["--assignment-file", str(path), "--phase", "2", "--env-filter", "legacy4x"]
        ) == 0
        assert len(calls) == 1 and calls[0].models == ["jina-v4-multi", "jina-v4-single"]

    def test_env_filter_requires_assignment_mode(self, fleet, run_matrix):
        with pytest.raises(SystemExit):
            run_matrix.main(["--env-filter", "default", "--models", "dse"])

    def test_phase1_runs_every_smoke_unit(self, fleet, run_matrix, tmp_path, monkeypatch):
        # Full-coverage smoke: phase 1 may carry one slice per phase-2 unit
        # and the driver must execute ALL of them (same loop as phase 2).
        calls = []
        monkeypatch.setattr(
            run_matrix, "_run_matrix_budgeted",
            lambda args, budget: (calls.append(args), (run_matrix.EXIT_OK, budget))[1],
        )
        payload = self._payload(fleet)
        payload["phase1"] = {
            "units": [
                {"rows": ["dse"], "subsets": ["tabfquad"],
                 "conditions": ["clean", "jpeg_compression:2"]},
                {"rows": ["jina-v4-multi", "jina-v4-single"], "subsets": ["tabfquad"],
                 "conditions": ["clean", "jpeg_compression:2"], "encode_groups": True},
            ]
        }
        path = self._write(tmp_path, payload)
        assert run_matrix.main(["--assignment-file", str(path), "--phase", "1"]) == 0
        assert len(calls) == 2
        assert all(c.subsets == ["tabfquad"] for c in calls)
        assert calls[1].encode_groups

    def test_bad_schema_and_units_rejected(self, fleet, run_matrix, tmp_path):
        bad = self._payload(fleet)
        bad["schema"] = "docrobust.other.v1"
        with pytest.raises(SystemExit) as exc:
            run_matrix.load_assignment(self._write(tmp_path, bad))
        assert exc.value.code == run_matrix.EXIT_USAGE

        payload = self._payload(fleet)
        payload["phase2"]["units"][0]["conditions"] = ["jpeg_compression"]  # no severity
        with pytest.raises(SystemExit):
            run_matrix.assignment_units(payload, 2)
        payload = self._payload(fleet)
        payload["phase2"]["units"][0]["rows"] = []
        with pytest.raises(SystemExit):
            run_matrix.assignment_units(payload, 2)

    def test_models_flag_conflicts_with_assignment(self, fleet, run_matrix, tmp_path):
        path = self._write(tmp_path, self._payload(fleet))
        with pytest.raises(SystemExit) as exc:
            run_matrix.main(["--assignment-file", str(path), "--models", "dse"])
        assert exc.value.code == run_matrix.EXIT_USAGE


# ---------------------------------------------------------------------------
# Smoke-verify verdict logic (canned fixtures; no network)
# ---------------------------------------------------------------------------
def _smoke_row(model_id, subset, condition, *, ndcg=0.71, pod_id="podA",
               gpu="NVIDIA GeForce RTX 4090", commit=HEAD, rate=2.0):
    return {
        "model_id": model_id,
        "subset": subset,
        "condition": condition,
        "metrics": {"ndcg@5": ndcg, "recall@5": 0.8, "mrr@10": 0.6},
        "pages_per_second": rate,
        "execution": {"pod_id": pod_id, "gpu_name": gpu, "git_commit": commit},
    }


class TestVerifySmoke:
    @pytest.fixture()
    def cells(self, fleet, specs):
        assignment = {
            "phase1": {"units": [{"rows": ["dse"], "subsets": ["tabfquad"],
                                  "conditions": ["clean", "jpeg_compression:2"]}]}
        }
        return fleet.expected_smoke_cells(assignment, specs)

    def test_pass_verdict(self, fleet, cells):
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", c)
                for c in ("clean", "jpeg_compression:2")]
        checks, pod_ids = fleet.evaluate_smoke(
            "p1", cells, {"phase": "phase1_done"}, rows, HEAD
        )
        assert all(ok for _, ok, _ in checks), checks
        assert pod_ids == {"podA"}

    def test_missing_cell_fails(self, fleet, cells):
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", "clean")]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        by_name = {name: (ok, detail) for name, ok, detail in checks}
        assert by_name["smoke_cells"][0] is False
        assert "jpeg_compression:2" in by_name["smoke_cells"][1]

    def test_stamp_commit_mismatch_fails(self, fleet, cells):
        rows = [
            _smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", c, commit="f" * 40)
            for c in ("clean", "jpeg_compression:2")
        ]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        by_name = {name: ok for name, ok, _ in checks}
        assert by_name["stamps"] is False
        assert by_name["smoke_cells"] is True  # only the stamp is wrong

    def test_missing_pod_id_or_gpu_fails_stamps(self, fleet, cells):
        rows = [
            _smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", c, pod_id=None, gpu=None)
            for c in ("clean", "jpeg_compression:2")
        ]
        checks, pod_ids = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        assert {n: ok for n, ok, _ in checks}["stamps"] is False
        assert pod_ids == set()

    def test_non_finite_metric_fails(self, fleet, cells):
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", "clean"),
                _smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad",
                           "jpeg_compression:2", ndcg=float("nan"))]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        assert {n: ok for n, ok, _ in checks}["metrics_finite"] is False

    def test_cpu_fallback_rate_fails_gpu_rate(self, fleet, cells):
        # w14 p5 incident: CORRECT scores at 0.011 pages/s = CPU fallback
        # (driver too old for the venv's CUDA build). The rate floor must
        # fail the gate even though every value check passes.
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", c, rate=0.011)
                for c in ("clean", "jpeg_compression:2")]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        by = {n: (ok, d) for n, ok, d in checks}
        assert by["clean_sanity"][0] is True   # scores are fine...
        assert by["gpu_rate"][0] is False      # ...but the rate betrays the CPU
        assert "CPU-FALLBACK" in by["gpu_rate"][1]

    def test_healthy_rate_passes_gpu_rate(self, fleet, cells):
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", c)
                for c in ("clean", "jpeg_compression:2")]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        assert {n: ok for n, ok, _ in checks}["gpu_rate"] is True

    def test_failed_status_fails(self, fleet, cells):
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", c)
                for c in ("clean", "jpeg_compression:2")]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "failed"}, rows, HEAD)
        assert {n: ok for n, ok, _ in checks}["status"] is False

    def test_random_level_clean_score_fails_sanity(self, fleet, cells):
        # Incident 2026-07-09: jina pushed perfectly-recorded rows whose clean
        # nDCG@5 was the random-guessing rate (0.0395 at 70 docs). Every
        # recording check passed - the VALUE gate has to catch it.
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", "clean",
                           ndcg=0.0395),
                _smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad",
                           "jpeg_compression:2", ndcg=0.0458)]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        by_name = {name: (ok, detail) for name, ok, detail in checks}
        assert by_name["clean_sanity"][0] is False
        assert "NEAR-RANDOM" in by_name["clean_sanity"][1]
        # corrupted-condition scores are NOT floored (collapse there is science):
        assert "jpeg" not in by_name["clean_sanity"][1]

    def test_corruption_collapse_does_not_trip_sanity(self, fleet, cells):
        # defocus s4 legitimately collapses R to ~0.07 - the floor must apply
        # to CLEAN only, or real corruption science would fail the gate.
        rows = [_smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad", "clean",
                           ndcg=0.93),
                _smoke_row("MrLight/dse-qwen2-2b-mrl-v1", "tabfquad",
                           "jpeg_compression:2", ndcg=0.02)]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        assert {n: ok for n, ok, _ in checks}["clean_sanity"] is True

    def test_ocr_rows_exempt_from_sanity_floor(self, fleet, specs):
        assignment = {
            "phase1": {"units": [{"rows": ["ocr_bm25_tesseract"],
                                  "subsets": ["tabfquad"],
                                  "conditions": ["clean"]}]}
        }
        cells = fleet.expected_smoke_cells(assignment, specs)
        mid = cells[0][1]
        rows = [_smoke_row(mid, "tabfquad", "clean", ndcg=0.05)]
        checks, _ = fleet.evaluate_smoke("p1", cells, {"phase": "phase1_done"}, rows, HEAD)
        assert {n: ok for n, ok, _ in checks}["clean_sanity"] is True

    def test_commit_prefix_accepted(self, fleet):
        assert fleet._commit_matches(HEAD[:12] + "0" * 28, HEAD) is False  # diverges
        assert fleet._commit_matches(HEAD, HEAD) is True
        assert fleet._commit_matches(HEAD[:12], HEAD) is True  # tarball short hash

    def test_parse_results_rows_counts_torn_tails(self, fleet):
        text = json.dumps(_smoke_row("m", "s", "clean")) + "\n{torn"
        rows, bad = fleet.parse_results_rows(text)
        assert len(rows) == 1 and bad == 1


# ---------------------------------------------------------------------------
# Go-flag path + launch fallback
# ---------------------------------------------------------------------------
class TestGoAndLaunch:
    def test_go_flag_path_construction(self, fleet):
        assert fleet.go_flag_path("w6-p3") == "_ops/runs/w6-p3/go.flag"
        with pytest.raises(Exception):
            fleet.go_flag_path("../evil")

    def test_pod_target_parsing(self, fleet):
        assert fleet.parse_pod_target("all", ["p1", "p2"]) == ["p1", "p2"]
        assert fleet.parse_pod_target("p2", ["p1", "p2"]) == ["p2"]
        assert fleet.parse_pod_target("2", ["p1", "p2"]) == ["p2"]
        with pytest.raises(SystemExit):
            fleet.parse_pod_target("p9", ["p1", "p2"])
        with pytest.raises(SystemExit):  # nothing launched: --go all must NOT no-op
            fleet.parse_pod_target("all", [])

    def test_bootstrap_polls_the_same_path(self, fleet):
        text = (SCRIPTS_DIR / "pod_bootstrap.sh").read_text(encoding="utf-8")
        assert 'GO_FLAG_PATH="_ops/runs/$RUN/go.flag"' in text
        assert "phase1_done" in text
        assert "matrices_phase1.tar.gz" in text
        assert "assignment.json" in text
        assert "matrix-fleet" in text

    def test_fleet_pushes_tarball_name_bootstrap_uses(self, fleet):
        text = (SCRIPTS_DIR / "pod_bootstrap.sh").read_text(encoding="utf-8")
        assert fleet.MATRICES_PHASE1_TARBALL.split("/")[-1] in text

    def test_launch_community_success(self, fleet):
        calls = []

        def create(name, **kwargs):
            calls.append((name, kwargs["cloud_type"]))
            return {"id": "pod-1"}

        pod, cloud = fleet.launch_with_fallback(
            create, "docrobust-p1", {"cloud_type": "COMMUNITY"}, log=lambda s: None
        )
        assert cloud == "COMMUNITY" and pod["id"] == "pod-1"
        assert calls == [("docrobust-p1", "COMMUNITY")]

    def test_launch_capacity_500_falls_back_to_secure(self, fleet):
        from docrobust.cloud.runpod_api import RunPodError

        calls = []

        def create(name, **kwargs):
            calls.append(kwargs["cloud_type"])
            if kwargs["cloud_type"] == "COMMUNITY":
                raise RunPodError("POST /pods -> HTTP 500: no instances", status=500)
            return {"id": "pod-2"}

        pod, cloud = fleet.launch_with_fallback(
            create, "docrobust-p2", {"cloud_type": "COMMUNITY"}, log=lambda s: None
        )
        assert cloud == "SECURE" and pod["id"] == "pod-2"
        assert calls == ["COMMUNITY", "SECURE"]

    def test_launch_non_capacity_error_raises(self, fleet):
        from docrobust.cloud.runpod_api import RunPodError

        def create(name, **kwargs):
            raise RunPodError("POST /pods -> HTTP 401: unauthorized", status=401)

        with pytest.raises(RunPodError):
            fleet.launch_with_fallback(
                create, "docrobust-p3", {"cloud_type": "COMMUNITY"}, log=lambda s: None
            )

    def test_capacity_classifier(self, fleet):
        from docrobust.cloud.runpod_api import RunPodError

        assert fleet.is_capacity_error(RunPodError("x", status=500))
        assert fleet.is_capacity_error(RunPodError("x", status=503))
        assert fleet.is_capacity_error(RunPodError("There are no longer any instances available"))
        assert not fleet.is_capacity_error(RunPodError("bad key", status=401))


# ---------------------------------------------------------------------------
# Status printing (stall triage: log_bytes must be visible per --status call,
# so a human can compare two one-shot calls - incident 2026-07-08)
# ---------------------------------------------------------------------------
class TestStatusPrinting:
    def test_pod_status_line_includes_log_bytes(self, fleet, capsys):
        hf_channel = _load_module("hf_channel")
        heartbeat = {"ts": hf_channel.iso_ts(), "disk_free_gb": 55.3,
                     "gpu_util": 88, "log_bytes": 123456}

        def reader(path):
            return heartbeat if path.endswith("heartbeat.json") else {
                "phase": "running", "rc": None, "detail": "seg 2"}

        fleet._print_pod_status("p1", "w6-p1", reader)
        out = capsys.readouterr().out
        assert "log_bytes=123456" in out  # frozen across two calls = stalled
        assert "phase=running" in out
        assert "STALE" not in out

    def test_pod_status_line_survives_missing_heartbeat(self, fleet, capsys):
        fleet._print_pod_status("p1", "w6-p1", lambda path: None)
        out = capsys.readouterr().out
        assert "log_bytes=None" in out
        assert "phase=None" in out


# ---------------------------------------------------------------------------
# Start gate (--await-start): a created pod is a billing promise, not a
# running one - incident 2026-07-09 (matrix-w7 p1: desiredStatus=RUNNING,
# runtime=None, no heartbeat, billing >1 h). Token-free and network-free:
# fake RunPod client, canned reader, injected clock/sleep.
# ---------------------------------------------------------------------------
class _FakeStartClient:
    def __init__(self, pods):
        self.pods = pods  # pod_id -> get_pod payload
        self.terminated = []
        self.created = []

    def get_pod(self, pod_id):
        return self.pods[pod_id]

    def terminate_pod(self, pod_id):
        self.terminated.append(pod_id)

    def create_pod(self, name, **kwargs):
        self.created.append((name, kwargs))
        return {"id": f"pod-new-{len(self.created)}"}


def _gate_state(n=2):
    return {
        "fleet": "w7", "head": HEAD, "code_path": "_ops/code/abc.tar.gz",
        "pods": {
            f"p{i}": {"run_name": f"w7-p{i}", "pod_id": f"pod-{i}",
                      "cloud_type": "SECURE"}
            for i in range(1, n + 1)
        },
    }


class TestStartGate:
    def _args(self, fleet, *extra):
        args = fleet.build_parser().parse_args(["--await-start", *extra])
        args.gpu_type = "NVIDIA GeForce RTX 4090"  # main() default resolution
        return args

    def test_classify_start_evidence_ladder(self, fleet):
        hb = {"ts": "2026-07-09T00:00:00+00:00"}
        # pod-side signals win regardless of the API view:
        assert fleet.classify_start(None, None, hb) == fleet.START_STARTED
        assert fleet.classify_start(
            {"runtime": None}, {"phase": "phase1_done"}, None
        ) == fleet.START_STARTED
        # a FAILED smoke still counts as started (smoke gate owns that verdict):
        assert fleet.classify_start(None, {"phase": "failed"}, None) == fleet.START_STARTED
        # host-pushed "launching" is NOT start evidence:
        assert fleet.classify_start(
            {"runtime": {"gpus": 1}}, {"phase": "launching"}, None
        ) == fleet.START_CONTAINER_UP
        assert fleet.classify_start(
            {"runtime": None, "desiredStatus": "RUNNING"},
            {"phase": "launching"}, None,
        ) == fleet.START_NOT_STARTED
        assert fleet.classify_start(None, None, None) == fleet.START_NOT_STARTED

    def test_gate_passes_when_all_pods_alive(self, fleet, monkeypatch, capsys):
        state = _gate_state()
        monkeypatch.setattr(fleet, "load_fleet_state", lambda: state)
        client = _FakeStartClient({
            "pod-1": {"runtime": {"gpus": 1}}, "pod-2": {"runtime": {"gpus": 1}},
        })
        reader = lambda path: (  # noqa: E731
            {"ts": "x"} if path.endswith("heartbeat.json") else None
        )
        slept = []
        rc = fleet.do_await_start(
            self._args(fleet), client=client, api=object(), reader=reader,
            sleep_fn=slept.append, monotonic_fn=lambda: 0.0,
        )
        assert rc == 0
        assert slept == []  # first sweep settled it
        assert "START GATE PASSED" in capsys.readouterr().out

    def test_gate_fails_loud_on_never_started_pod(self, fleet, monkeypatch, capsys):
        state = _gate_state()
        monkeypatch.setattr(fleet, "load_fleet_state", lambda: state)
        client = _FakeStartClient({
            "pod-1": {"runtime": {"gpus": 1}},
            "pod-2": {"runtime": None, "desiredStatus": "RUNNING"},  # the p1 mode
        })
        def reader(path):
            if "w7-p1" in path and path.endswith("heartbeat.json"):
                return {"ts": "x"}
            return None
        clock = iter([0.0, 0.0, 0.0, 1e9, 1e9, 1e9, 1e9])
        rc = fleet.do_await_start(
            self._args(fleet), client=client, api=object(), reader=reader,
            sleep_fn=lambda s: None, monotonic_fn=lambda: next(clock),
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "START GATE FAILED" in err and "p2" in err and "p1" not in err

    def test_replace_failed_relaunches_same_run_and_gate_passes(
        self, fleet, monkeypatch, capsys
    ):
        state = _gate_state(n=1)
        saved = []
        monkeypatch.setattr(fleet, "load_fleet_state", lambda: state)
        monkeypatch.setattr(fleet, "save_fleet_state", lambda s: saved.append(json.loads(json.dumps(s))))
        hf_channel = _load_module("hf_channel")
        monkeypatch.setattr(hf_channel, "load_token", lambda env_file=None: "tok")
        pushed = []
        monkeypatch.setattr(
            hf_channel, "push_status",
            lambda run, phase, **kw: pushed.append((run, phase, kw.get("pod_id"))),
        )
        launch_pod_run = _load_module("launch_pod_run")
        lp_state = {}
        monkeypatch.setattr(launch_pod_run, "load_state", lambda: lp_state)
        monkeypatch.setattr(launch_pod_run, "save_state", lambda s: None)

        client = _FakeStartClient(
            {"pod-1": {"runtime": None, "desiredStatus": "RUNNING"}}
        )
        alive_after_replace = []

        def reader(path):
            if path.endswith("assignment.json"):
                return {"pod_env": {"RECOGNITION_BATCH_SIZE": "512"}}
            if path.endswith("heartbeat.json") and alive_after_replace:
                return {"ts": "x"}
            return None

        real_create = client.create_pod

        def create_and_revive(name, **kwargs):
            out = real_create(name, **kwargs)
            client.pods[out["id"]] = {"runtime": {"gpus": 1}}
            alive_after_replace.append(True)
            return out

        client.create_pod = create_and_revive

        # deadline expires right after the first sweep, resets after replacing
        clock = iter([0.0, 0.0, 1e9, 1e9, 1e9, 1e9, 2e9, 2e9, 2e9])
        rc = fleet.do_await_start(
            self._args(fleet, "--replace-failed"),
            client=client, api=object(), reader=reader,
            sleep_fn=lambda s: None, monotonic_fn=lambda: next(clock),
        )
        assert rc == 0
        assert client.terminated == ["pod-1"]
        assert len(client.created) == 1
        name, kwargs = client.created[0]
        assert name == "docrobust-matrix-fleet-w7-p1"
        env = kwargs["env"]
        assert env["DOCROBUST_RUN_NAME"] == "w7-p1"  # SAME run name (clean dir)
        assert env["DOCROBUST_CODE_COMMIT"] == HEAD
        assert env["RECOGNITION_BATCH_SIZE"] == "512"  # assignment pod_env kept
        assert state["pods"]["p1"]["pod_id"] == "pod-new-1"
        assert saved and saved[-1]["pods"]["p1"]["pod_id"] == "pod-new-1"
        assert pushed and pushed[-1][2] == "pod-new-1"
        assert "START GATE PASSED" in capsys.readouterr().out

    def test_replace_refused_when_pod_side_progress_exists(
        self, fleet, monkeypatch, capsys
    ):
        state = _gate_state(n=1)
        monkeypatch.setattr(fleet, "save_fleet_state", lambda s: None)
        client = _FakeStartClient({"pod-1": {"runtime": None}})

        def reader(path):
            if path.endswith("status.json"):
                return {"phase": "phase1_done"}  # pod DID run at some point
            if path.endswith("assignment.json"):
                return {"pod_env": {}}
            return None

        ok = fleet.replace_never_started_pod(
            "p1", state, self._args(fleet, "--replace-failed"),
            client=client, api=object(), reader=reader, log=print,
        )
        assert ok is False
        assert client.terminated == []  # refused BEFORE any destructive call
        assert "NOT replacing" in capsys.readouterr().out

    def test_cli_wiring_and_defaults(self, fleet):
        args = fleet.build_parser().parse_args(["--await-start"])
        assert args.await_start and args.start_timeout_min == 20.0
        assert args.start_poll_s == 60.0 and args.max_replacements == 1
        assert not args.replace_failed and not args.no_await_start
        launch_args = fleet.build_parser().parse_args(["--launch", "--no-await-start"])
        assert launch_args.no_await_start


# ---------------------------------------------------------------------------
# Row exclusion (--exclude-rows): quality-gate-failed rows run in a later
# fleet; the current fleet must partition cleanly without them.
# ---------------------------------------------------------------------------
class TestExcludeRows:
    def test_excluded_pair_absent_from_tasks_and_pods(self, fleet, specs):
        tasks = fleet.build_tasks(
            specs, MOCK_POD_RATES, MOCK_GATE_RATES,
            exclude=("jina-v4-multi", "jina-v4-single"),
        )
        rows = {r for t in tasks for r in t.rows}
        assert "jina-v4-multi" not in rows and "jina-v4-single" not in rows
        assert "dse" in rows  # everything else still present
        pods = fleet.partition_fleet(tasks, n_pods=5)
        pod_rows = {r for p in pods for a in p.atoms for r in a.task.rows}
        assert "jina-v4-multi" not in pod_rows

    def test_unknown_exclude_key_raises(self, fleet, specs):
        with pytest.raises(ValueError, match="unknown row key"):
            fleet.build_tasks(specs, MOCK_POD_RATES, MOCK_GATE_RATES,
                              exclude=("not-a-row",))

    def test_parse_excluded_rows(self, fleet):
        assert fleet.parse_excluded_rows("a, b ,c") == ("a", "b", "c")
        assert fleet.parse_excluded_rows("") == ()
        assert fleet.parse_excluded_rows(None) == ()
        assert fleet.parse_row_list is fleet.parse_excluded_rows


# ---------------------------------------------------------------------------
# Row selection (--only-rows) + env routing (legacy4x, 2026-07-09): the
# follow-up mini-fleet runs ONLY the 4.57-era rows, and every task/unit/smoke
# slice carries the env its rows were quality-proven in.
# ---------------------------------------------------------------------------
class TestOnlyRowsAndEnvRouting:
    def test_only_rows_keeps_named_rows_and_whole_pairs(self, fleet, specs):
        tasks = fleet.build_tasks(
            specs, MOCK_POD_RATES, MOCK_GATE_RATES,
            only=("jina-v4-multi", "jina-v4-single", "tomoro_colqwen3_8b"),
        )
        rows = {r for t in tasks for r in t.rows}
        assert rows == {"jina-v4-multi", "jina-v4-single", "tomoro_colqwen3_8b"}
        assert all(t.env == "legacy4x" for t in tasks)

    def test_only_rows_rejects_half_an_encode_group(self, fleet, specs):
        with pytest.raises(ValueError, match="encode group"):
            fleet.build_tasks(specs, MOCK_POD_RATES, MOCK_GATE_RATES,
                              only=("jina-v4-multi",))

    def test_only_and_exclude_mutually_exclusive(self, fleet, specs):
        with pytest.raises(ValueError, match="mutually exclusive"):
            fleet.build_tasks(specs, MOCK_POD_RATES, MOCK_GATE_RATES,
                              only=("dse",), exclude=("gme",))

    def test_unknown_only_key_raises(self, fleet, specs):
        with pytest.raises(ValueError, match="unknown row key"):
            fleet.build_tasks(specs, MOCK_POD_RATES, MOCK_GATE_RATES,
                              only=("not-a-row",))

    def test_tasks_carry_registry_env(self, fleet, tasks):
        by_rows = {t.rows: t.env for t in tasks}
        assert by_rows[("jina-v4-multi", "jina-v4-single")] == "legacy4x"
        assert by_rows[("tomoro_colqwen3_8b",)] == "legacy4x"
        assert by_rows[("dse",)] == "default"

    def test_assignment_units_and_smoke_carry_env(self, fleet, tasks):
        pods = fleet.partition_fleet(tasks, n_pods=5)
        seen_envs = set()
        for pod in pods:
            assignment = fleet.build_assignment("w11", pod)
            for phase in ("phase1", "phase2"):
                for u in assignment[phase]["units"]:
                    assert u["env"] in ("default", "legacy4x")
                    seen_envs.add(u["env"])
            for s, u in zip(assignment["phase1"]["units"],
                            assignment["phase2"]["units"]):
                assert s["env"] == u["env"]
        assert seen_envs == {"default", "legacy4x"}

    def test_mixed_env_task_rejected(self, fleet, specs):
        broken = {k: dict(v) for k, v in specs.items()}
        broken["jina-v4-single"] = dict(broken["jina-v4-single"], env="default")
        with pytest.raises(ValueError, match="mixes envs"):
            fleet.build_tasks(broken, MOCK_POD_RATES, MOCK_GATE_RATES)

    def test_matrix_pod_env_routing_contract(self):
        # Byte-level contract: matrix_pod.sh derives per-env unit presence
        # from the assignment, builds the legacy venv only when needed, and
        # runs one driver loop per env with --env-filter.
        text = (SCRIPTS_DIR / "matrix_pod.sh").read_text(encoding="utf-8")
        for token in (
            'LEGACY4X_MARKER=/workspace/.docrobust_matrix_legacy4x_v1.installed',
            'LEGACY4X_TRANSFORMERS_PIN="4.57.3"',
            '"transformers==$LEGACY4X_TRANSFORMERS_PIN" peft==0.19.1',
            'HAS_LEGACY_UNITS=$(printf',
            'run_driver_loop "$MAIN_PY" default',
            'run_driver_loop "$LEGACY4X_PY" legacy4x',
            '--env-filter $env_filter',
        ):
            assert token in text, f"matrix_pod.sh missing {token!r}"


# ---------------------------------------------------------------------------
# Pod-side contracts (shell scripts + launcher mode)
# ---------------------------------------------------------------------------
BASH = shutil.which("bash")


class TestPodSideContracts:
    def test_launch_pod_run_knows_matrix_fleet(self):
        launch_pod_run = _load_module("launch_pod_run")
        assert "matrix-fleet" in launch_pod_run.MODES
        assert launch_pod_run.MODE_DEFAULTS["matrix-fleet"]["volume_in_gb"] >= 200

    def test_matrix_pod_assignment_contract(self):
        text = (SCRIPTS_DIR / "matrix_pod.sh").read_text(encoding="utf-8")
        assert "MATRIX_ASSIGNMENT_FILE" in text
        assert "--assignment-file $ASSIGNMENT_FILE --phase $MATRIX_PHASE" in text
        assert "fleet_surya_extract.py" in text
        assert "docrobust.fleet_assignment.v1" in text

    def test_matrix_pod_partial_completion_contract(self):
        # run_matrix EXIT_UNIT_FAILED (6) must complete as PARTIAL: push the
        # healthy units' work, stamp the failed-unit COUNT in MATRIX_DONE,
        # exit 10 (9 is the launcher's run-already-active guard), and the
        # N_MATRICES pipeline must survive a missing matrices dir (pipefail).
        text = (SCRIPTS_DIR / "matrix_pod.sh").read_text(encoding="utf-8")
        assert "failed_units.json" in text
        assert "unit_failures=$UNIT_FAILURES" in text
        assert 'if [ "$UNIT_FAILURES" != "0" ]; then' in text
        assert "exit 10" in text
        assert "-name '*.npz' 2>/dev/null || true" in text
        # bootstrap side: rc 10 in phase 1 keeps the go-flag gate alive.
        boot = (SCRIPTS_DIR / "pod_bootstrap.sh").read_text(encoding="utf-8")
        assert '[ "$PHASE1_RC" -ne 0 ] && [ "$PHASE1_RC" -ne 10 ]' in boot
        assert "smoke slice PARTIAL" in boot

    def test_surya_env_bumps_are_the_real_settings_fields(self, fleet):
        # surya 0.17.1 settings.py fields (pydantic BaseSettings, env-loaded):
        # DETECTOR_BATCH_SIZE (GPU default 32), RECOGNITION_BATCH_SIZE (256).
        assert set(fleet.SURYA_POD_ENV) == {"RECOGNITION_BATCH_SIZE", "DETECTOR_BATCH_SIZE"}
        assert all(v.isdigit() for v in fleet.SURYA_POD_ENV.values())

    @pytest.mark.skipif(BASH is None, reason="bash not available")
    @pytest.mark.parametrize("script", ["matrix_pod.sh", "pod_bootstrap.sh"])
    def test_bash_syntax_clean(self, script, tmp_path):
        lf = tmp_path / script
        lf.write_bytes((SCRIPTS_DIR / script).read_bytes().replace(b"\r\n", b"\n"))
        proc = subprocess.run([BASH, "-n", str(lf)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Embedded surya extraction shim (extracted from matrix_pod.sh, no surya import)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def surya_shim():
    text = (SCRIPTS_DIR / "matrix_pod.sh").read_text(encoding="utf-8")
    match = re.search(
        r"cat > /workspace/fleet_surya_extract\.py <<'PY'\n(.*?)\nPY\n", text, re.DOTALL
    )
    assert match, "surya shim heredoc not found in matrix_pod.sh"
    module = types.ModuleType("fleet_surya_extract")
    exec(compile(match.group(1), "fleet_surya_extract.py", "exec"), module.__dict__)
    return module


class TestSuryaShim:
    def test_condition_files_clean_and_shard(self, surya_shim, tmp_path):
        corpora, shards = tmp_path / "corpora", tmp_path / "shards"
        (corpora / "tabfquad" / "pages").mkdir(parents=True)
        (corpora / "tabfquad" / "pages" / "page1.png").write_bytes(b"x")
        (shards / "tabfquad" / "jpeg_compression" / "s2").mkdir(parents=True)
        (shards / "tabfquad" / "jpeg_compression" / "s2" / "page1.jpg").write_bytes(b"x")

        slug, files = surya_shim.condition_files("clean", "tabfquad", corpora, shards)
        assert slug == "clean" and [f.stem for f in files] == ["page1"]
        slug, files = surya_shim.condition_files(
            "jpeg_compression:2", "tabfquad", corpora, shards
        )
        assert slug == "jpeg_compression_s2" and files[0].suffix == ".jpg"
        with pytest.raises(FileNotFoundError):
            surya_shim.condition_files("defocus_blur:4", "tabfquad", corpora, shards)

    def test_read_cached_drops_torn_tail(self, surya_shim, tmp_path):
        cache = tmp_path / "clean.jsonl"
        cache.write_text(
            json.dumps({"image_id": "a", "text": "hello", "engine": "surya", "ts": "t"})
            + "\n{torn",
            encoding="utf-8",
        )
        assert surya_shim.read_cached(cache) == {"a": "hello"}
