"""Tests for scripts/merge_results.py (multi-pod lossless merge).

CI-path: no GPU, no network. Pod run dirs are synthesized with real
matrices.save_score_matrix artifacts and hand-built results rows carrying
execution stamps; the coverage expectation runs against a fake wrapper-module
registry (test_matrix_driver pattern) so the plan math is exact and tiny.

Policy under test (docs/RESULTS_PROVENANCE.md, "Multi-pod merge policy"):
- dedup key (model_id, subset, condition);
- IDENTICAL duplicates (nDCG@5 within 1e-9 + same matrix content hash)
  collapse silently with a count;
- CONFLICTING duplicates are a HARD ERROR listing both execution stamps;
- --check-coverage exits 4 when an expected (row x subset) cell is missing.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from docrobust.retrieval import matrices as mat
from docrobust.retrieval.matrices import Condition

REPO_ROOT = Path(__file__).resolve().parents[1]
MERGE_PATH = REPO_ROOT / "scripts" / "merge_results.py"


@pytest.fixture(scope="module")
def merge():
    spec = importlib.util.spec_from_file_location("merge_results_under_test", MERGE_PATH)
    module = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec: the module defines dataclasses under
    # `from __future__ import annotations`, whose field resolution looks the
    # module up in sys.modules.
    sys.modules["merge_results_under_test"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------
QIDS = ["q0", "q1"]
DOCIDS = ["d0", "d1", "d2"]


def make_stamp(pod: str | None, run: str | None = None) -> dict:
    return {
        "git_commit": f"commit-of-{pod or 'local'}",
        "gpu_name": "NVIDIA H100 80GB HBM3" if pod else None,
        "pod_id": pod,
        "run_name": run,
        "hostname": f"host-{pod or 'local'}",
        "python": "3.12.3",
        "started_utc": "2026-07-08T00:00:00+00:00",
        "finished_utc": "2026-07-08T00:05:00+00:00",
    }


def make_row(
    condition: str = "clean",
    *,
    model_id: str = "stub/mean-color",
    subset: str = "shiftproject",
    ndcg5: float = 0.5,
    pod: str | None = "pod-A",
    run: str | None = "fleet-a",
    execution: bool = True,
) -> dict:
    cond = Condition.parse(condition)
    row = {
        "ts": "2026-07-08T00:05:00+00:00",
        "model_id": model_id,
        "subset": subset,
        "condition": cond.label,
        "corruption": cond.corruption,
        "severity": cond.severity,
        "metrics": {"ndcg@5": ndcg5, "ndcg@10": ndcg5, "recall@1": 0.5, "mrr": 0.5},
        "source": "shard" if not cond.is_clean else "clean_corpus",
    }
    if execution:
        row["execution"] = make_stamp(pod, run)
    return row


def make_run_dir(tmp_path: Path, name: str, rows: list[dict], matrices: list[tuple] = ()):
    """A pod run dir: results.jsonl + matrices/ tree.

    ``matrices`` entries: (model_id, subset, condition_label, scores ndarray[, stamp]).
    """
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    for entry in matrices:
        model_id, subset, label, scores = entry[:4]
        extra = {"execution": entry[4]} if len(entry) > 4 else None
        mat.save_score_matrix(
            run_dir / "matrices",
            model_id=model_id,
            subset_key=subset,
            condition=Condition.parse(label),
            scores=scores,
            qids=QIDS,
            docids=DOCIDS,
            upstream_revision="testrev",
            extra_metadata=extra,
        )
    return run_dir


def scores(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(len(QIDS), len(DOCIDS))).astype(np.float32)


def run_merge(merge, tmp_path: Path, inputs: list[Path], *extra_args: str):
    out = tmp_path / "store"
    argv = [str(p) for p in inputs] + ["--out", str(out), *extra_args]
    code = merge.main(argv)
    report_path = out / "merge_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    return code, out, report


def read_rows(out: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]


# ---------------------------------------------------------------------------
# Identical-duplicate collapse
# ---------------------------------------------------------------------------
class TestCollapse:
    def test_identical_duplicates_collapse_with_count(self, merge, tmp_path):
        s = scores(0)
        row = make_row("jpeg_compression:2", ndcg5=0.5)
        a = make_run_dir(tmp_path, "pod_a", [row], [("stub/mean-color", "shiftproject", "jpeg_compression:2", s)])
        b = make_run_dir(
            tmp_path, "pod_b",
            [make_row("jpeg_compression:2", ndcg5=0.5, pod="pod-B", run="fleet-b")],
            [("stub/mean-color", "shiftproject", "jpeg_compression:2", s)],
        )
        code, out, report = run_merge(merge, tmp_path, [a, b])
        assert code == 0
        merged = read_rows(out)
        assert len(merged) == 1
        assert merged[0]["execution"]["pod_id"] == "pod-A"  # first-seen wins
        assert report["rows_in"] == 2 and report["rows_out"] == 1
        assert report["rows_collapsed_identical"] == 1
        assert report["rows_collapsed_unverified"] == 0
        assert report["conflicts"] == []
        assert report["matrices_in"] == 2 and report["matrices_out"] == 1
        assert report["matrices_collapsed"] == 1
        # The merged matrix landed in the canonical tree, bit-identical.
        loaded = mat.load_score_matrix(
            out / "matrices", "stub/mean-color", "shiftproject",
            Condition.parse("jpeg_compression:2"),
        )
        np.testing.assert_array_equal(loaded.scores, s.astype(np.float16))

    def test_per_pod_contribution_table(self, merge, tmp_path):
        s = scores(1)
        a = make_run_dir(
            tmp_path, "pod_a",
            [make_row("clean", ndcg5=0.6), make_row("jpeg_compression:2", ndcg5=0.5)],
            [
                ("stub/mean-color", "shiftproject", "clean", s),
                ("stub/mean-color", "shiftproject", "jpeg_compression:2", s),
            ],
        )
        b = make_run_dir(
            tmp_path, "pod_b",
            [
                make_row("clean", ndcg5=0.6, pod="pod-B", run="fleet-b"),  # dup
                make_row("defocus_blur:4", ndcg5=0.1, pod="pod-B", run="fleet-b"),  # new
            ],
            [
                ("stub/mean-color", "shiftproject", "clean", s),
                ("stub/mean-color", "shiftproject", "defocus_blur:4", scores(2)),
            ],
        )
        code, out, report = run_merge(merge, tmp_path, [a, b])
        assert code == 0
        by_label = {i["label"]: i for i in report["inputs"]}
        pa, pb = by_label[str(a)], by_label[str(b)]
        assert (pa["rows_contributed"], pa["rows_collapsed"]) == (2, 0)
        assert (pb["rows_contributed"], pb["rows_collapsed"]) == (1, 1)
        assert pa["pod_ids"] == ["pod-A"] and pb["run_names"] == ["fleet-b"]
        assert len(read_rows(out)) == 3

    def test_within_tolerance_without_matrices_collapses_unverified(self, merge, tmp_path):
        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=0.5)])
        b = make_run_dir(tmp_path, "pod_b", [make_row("clean", ndcg5=0.5 + 5e-10, pod="pod-B")])
        code, out, report = run_merge(merge, tmp_path, [a, b])
        assert code == 0
        assert report["rows_out"] == 1
        assert report["rows_collapsed_identical"] == 0
        assert report["rows_collapsed_unverified"] == 1  # no fp16 evidence to check
        assert [list(k) for k in report["rows_without_matrices"]] == [
            ["stub/mean-color", "shiftproject", "clean"]
        ]


# ---------------------------------------------------------------------------
# Conflicts are a hard error with both execution stamps
# ---------------------------------------------------------------------------
class TestConflicts:
    def test_ndcg_conflict_hard_error_lists_both_stamps(self, merge, tmp_path, capsys):
        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=0.612, pod="pod-A")])
        b = make_run_dir(tmp_path, "pod_b", [make_row("clean", ndcg5=0.598, pod="pod-B")])
        code, out, report = run_merge(merge, tmp_path, [a, b])
        assert code == 1
        assert not (out / "results.jsonl").exists()  # NOTHING silently picked
        err = capsys.readouterr().err
        assert "CONFLICT" in err and "ndcg@5" in err
        # Both sides' execution stamps are in the message.
        assert "commit-of-pod-A" in err and "commit-of-pod-B" in err
        assert "pod-A" in err and "pod-B" in err
        # The report still records the conflict for the audit trail.
        assert len(report["conflicts"]) == 1
        conflict = report["conflicts"][0]
        assert conflict["key"] == ["stub/mean-color", "shiftproject", "clean"]
        assert conflict["kept_execution"]["pod_id"] == "pod-A"
        assert conflict["dup_execution"]["pod_id"] == "pod-B"

    def test_matrix_hash_conflict_despite_equal_metrics(self, merge, tmp_path, capsys):
        row_a = make_row("clean", ndcg5=0.5, pod="pod-A")
        row_b = make_row("clean", ndcg5=0.5, pod="pod-B")
        a = make_run_dir(
            tmp_path, "pod_a", [row_a],
            [("stub/mean-color", "shiftproject", "clean", scores(0), make_stamp("pod-A"))],
        )
        b = make_run_dir(
            tmp_path, "pod_b", [row_b],
            [("stub/mean-color", "shiftproject", "clean", scores(99), make_stamp("pod-B"))],
        )
        code, out, report = run_merge(merge, tmp_path, [a, b])
        assert code == 1
        assert not (out / "results.jsonl").exists()
        err = capsys.readouterr().err
        assert "matrix" in err and "commit-of-pod-A" in err and "commit-of-pod-B" in err
        kinds = {c["kind"] for c in report["conflicts"]}
        assert kinds == {"matrix_hash"}

    def test_pre_stamp_rows_conflict_still_reported(self, merge, tmp_path, capsys):
        """Legacy rows without an execution block: conflict must not crash."""
        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=0.4, execution=False)])
        b = make_run_dir(tmp_path, "pod_b", [make_row("clean", ndcg5=0.9, pod="pod-B")])
        code, _, report = run_merge(merge, tmp_path, [a, b])
        assert code == 1
        err = capsys.readouterr().err
        assert "commit-of-pod-B" in err
        # Pre-stamp side surfaces whatever identity it has (ts/versions fallback).
        assert report["conflicts"][0]["kept_execution"] == {"ts": "2026-07-08T00:05:00+00:00"}


# ---------------------------------------------------------------------------
# Canonical store as implicit input
# ---------------------------------------------------------------------------
class TestExistingStore:
    def test_remerge_is_idempotent(self, merge, tmp_path):
        s = scores(3)
        a = make_run_dir(
            tmp_path, "pod_a", [make_row("clean", ndcg5=0.5)],
            [("stub/mean-color", "shiftproject", "clean", s)],
        )
        code1, out, report1 = run_merge(merge, tmp_path, [a])
        code2, _, report2 = run_merge(merge, tmp_path, [a])
        assert code1 == code2 == 0
        assert report1["rows_out"] == report2["rows_out"] == 1
        # Second pass: the store row + the input row collapse as identical dups.
        assert report2["rows_in"] == 2 and report2["rows_collapsed_identical"] == 1
        assert len(read_rows(out)) == 1

    def test_store_conflict_detected(self, merge, tmp_path):
        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=0.5)])
        code, out, _ = run_merge(merge, tmp_path, [a])
        assert code == 0
        b = make_run_dir(tmp_path, "pod_b", [make_row("clean", ndcg5=0.7, pod="pod-B")])
        code, out, report = run_merge(merge, tmp_path, [b])
        assert code == 1  # the store itself is defended
        assert report["conflicts"][0]["kept_from"].startswith("existing:")
        assert read_rows(out) == [make_row("clean", ndcg5=0.5)]  # store untouched

    def test_matrices_without_rows_survive_and_are_reported(self, merge, tmp_path):
        a = make_run_dir(
            tmp_path, "pod_a", [],
            [("stub/mean-color", "shiftproject", "defocus_blur:1", scores(4))],
        )
        code, out, report = run_merge(merge, tmp_path, [a])
        assert code == 0
        assert report["rows_out"] == 0 and report["matrices_out"] == 1
        assert [list(k) for k in report["matrices_without_rows"]] == [
            ["stub/mean-color", "shiftproject", "defocus_blur:1"]
        ]
        assert mat.matrix_exists(
            out / "matrices", "stub/mean-color", "shiftproject", Condition.parse("defocus_blur:1")
        )


# ---------------------------------------------------------------------------
# Coverage expectation (registry-driven plan)
# ---------------------------------------------------------------------------
def _register_fake_registry(monkeypatch, grid: str = "reduced") -> list[str]:
    module = types.ModuleType("merge_fake_specs")
    module.MODEL_SPECS = {
        "stub-row": {
            "model_id": "stub/mean-color",
            "wrapper": object,
            "embedding_type": "single",
            "grid": grid,
        }
    }
    monkeypatch.setitem(sys.modules, "merge_fake_specs", module)
    return ["merge_fake_specs"]


class TestCoverage:
    def _labels(self, merge, grid="reduced"):
        return merge._grid_labels(grid, False)

    def test_grid_label_counts_match_methods(self, merge):
        assert len(self._labels(merge, "full")) == 49  # clean + 12 x 4
        assert len(self._labels(merge, "reduced")) == 25  # clean + 12 x {2,4}
        assert len(merge._grid_labels("full", True)) == 53  # + dim_scan x 4

    def test_coverage_math_and_missing_cells(self, merge, tmp_path, monkeypatch):
        modules = _register_fake_registry(monkeypatch)
        labels = self._labels(merge)
        rows = [make_row(label, ndcg5=0.5) for label in labels[:-1]]  # one missing
        a = make_run_dir(tmp_path, "pod_a", rows)
        code, _, report = run_merge(
            merge, tmp_path, [a],
            "--subsets", "shiftproject", "--wrapper-modules", *modules,
        )
        assert code == 0  # merge itself fine without --check-coverage
        cov = report["coverage"]
        assert cov["expected_cells"] == 1  # 1 row x 1 subset
        assert cov["complete_cells"] == 0 and cov["incomplete_cells"] == 1
        assert cov["missing_conditions_total"] == 1
        cell = cov["cells"][0]
        assert (cell["row_key"], cell["subset"]) == ("stub-row", "shiftproject")
        assert (cell["expected"], cell["present"]) == (25, 24)
        assert cell["missing"] == [labels[-1]]

    def test_check_coverage_exit_codes(self, merge, tmp_path, monkeypatch):
        modules = _register_fake_registry(monkeypatch)
        labels = self._labels(merge)
        partial = make_run_dir(
            tmp_path, "pod_partial", [make_row(label, ndcg5=0.5) for label in labels[:-1]]
        )
        args = ["--subsets", "shiftproject", "--wrapper-modules", *modules, "--check-coverage"]
        code, _, report = run_merge(merge, tmp_path, [partial], *args)
        assert code == 4  # merged BUT the plan is not complete
        assert report["coverage"]["incomplete_cells"] == 1
        # Deliver the last condition from a second pod: now exit 0.
        rest = make_run_dir(
            tmp_path, "pod_rest", [make_row(labels[-1], ndcg5=0.5, pod="pod-B")]
        )
        code, _, report = run_merge(merge, tmp_path, [rest], *args)
        assert code == 0
        assert report["coverage"]["incomplete_cells"] == 0
        assert report["coverage"]["missing_conditions_total"] == 0

    def test_unexpected_model_ids_listed_not_fatal(self, merge, tmp_path, monkeypatch):
        modules = _register_fake_registry(monkeypatch)
        labels = self._labels(merge)
        rows = [make_row(label, ndcg5=0.5) for label in labels]
        rows.append(make_row("clean", model_id="gate/only-model", ndcg5=0.9))
        a = make_run_dir(tmp_path, "pod_a", rows)
        code, out, report = run_merge(
            merge, tmp_path, [a],
            "--subsets", "shiftproject", "--wrapper-modules", *modules, "--check-coverage",
        )
        assert code == 0  # expected plan complete; extra rows kept, flagged
        assert report["coverage"]["unexpected_model_ids"] == ["gate/only-model"]
        assert len(read_rows(out)) == 26

    def test_expected_model_ids_readout_suffixes(self, merge):
        plain = {"model_id": "vidore/colpali-v1.3", "embedding_type": "multi"}
        assert merge.expected_model_ids(plain) == ["vidore/colpali-v1.3"]
        jina_multi = {
            "model_id": "jinaai/jina-embeddings-v4", "embedding_type": "multi",
            "modes": ["multi", "single"], "encode_group": "jina-v4",
        }
        jina_single = dict(jina_multi, embedding_type="single")
        assert merge.expected_model_ids(jina_multi) == ["jinaai/jina-embeddings-v4#multi"]
        assert merge.expected_model_ids(jina_single) == ["jinaai/jina-embeddings-v4#single"]
        dual = {"model_id": "x/y", "embedding_type": "dual", "modes": ["multi", "single"]}
        assert merge.expected_model_ids(dual) == ["x/y#multi", "x/y#single"]

    def test_real_registry_plan_covers_all_15_rows(self, merge):
        """The live registry expectation: 15 result-row units, one id each."""
        plan = merge.expected_plan(subsets=["shiftproject"], include_dim_scan=False)
        assert len(plan) == 15  # matrix v2: 13 result rows + tomoro anchor + tesseract baseline
        ids = {cell["model_id"] for cell in plan}
        assert len(ids) == 15  # every unit persists under a DISTINCT model_id
        assert "jinaai/jina-embeddings-v4#multi" in ids
        assert "jinaai/jina-embeddings-v4#single" in ids
        assert "jinaai/jina-embeddings-v4" not in ids  # bare id never a row identity
        assert "ocr/bm25-tesseract" in ids and "ocr/bm25-surya" in ids
        by_key = {cell["row_key"]: cell for cell in plan}
        assert len(by_key["ocr_bm25_surya"]["expected_conditions"]) == 25  # reduced
        assert len(by_key["ocr_bm25_tesseract"]["expected_conditions"]) == 49  # full (mCE baseline)
        assert len(by_key["tomoro_colqwen3_8b"]["expected_conditions"]) == 25  # appendix anchor


# ---------------------------------------------------------------------------
# Input resolution / usage errors
# ---------------------------------------------------------------------------
class TestInputs:
    def test_jsonl_file_input_with_sibling_matrices(self, merge, tmp_path):
        a = make_run_dir(
            tmp_path, "pod_a", [make_row("clean", ndcg5=0.5)],
            [("stub/mean-color", "shiftproject", "clean", scores(5))],
        )
        code, out, report = run_merge(merge, tmp_path, [a / "results.jsonl"])
        assert code == 0
        assert report["rows_out"] == 1 and report["matrices_out"] == 1

    def test_nested_results_layout(self, merge, tmp_path):
        """HF-channel download shape: <run>/results/results.jsonl + results/matrices."""
        run_dir = tmp_path / "hf_run"
        make_run_dir(
            run_dir, "results", [make_row("clean", ndcg5=0.5)],
            [("stub/mean-color", "shiftproject", "clean", scores(6))],
        )
        code, _, report = run_merge(merge, tmp_path, [run_dir])
        assert code == 0 and report["rows_out"] == 1 and report["matrices_out"] == 1

    def test_empty_input_rejected(self, merge, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(SystemExit) as excinfo:
            merge.main([str(empty), "--out", str(tmp_path / "store")])
        assert excinfo.value.code == 2

    def test_unknown_subset_rejected(self, merge, tmp_path):
        a = make_run_dir(tmp_path, "pod_a", [make_row("clean")])
        with pytest.raises(SystemExit) as excinfo:
            merge.main([str(a), "--out", str(tmp_path / "store"), "--subsets", "nope"])
        assert excinfo.value.code == 2

    def test_output_rows_deterministically_sorted(self, merge, tmp_path):
        rows = [
            make_row("defocus_blur:4", ndcg5=0.1),
            make_row("clean", ndcg5=0.6),
            make_row("defocus_blur:2", ndcg5=0.3),
        ]
        a = make_run_dir(tmp_path, "pod_a", rows)
        code, out, _ = run_merge(merge, tmp_path, [a])
        assert code == 0
        assert [r["condition"] for r in read_rows(out)] == [
            "clean", "defocus_blur:2", "defocus_blur:4",
        ]


# ---------------------------------------------------------------------------
# Sidecar-less matrices: column-order resolution + anchor gate + row synthesis
# ---------------------------------------------------------------------------
# The p4 tarball audit (2026-07-19) established that pod segment tarballs ship
# npz-only matrices (matrix_pod.sh tars only *.npz) whose column order is the
# SORTED docid order, while the recorded sidecars (when present) stay
# authoritative. These tests exercise the three contract points: (1) sidecar
# path unchanged; (2) sidecar-less resolution via sorted ids, validated by the
# anchor gate and consumable via --synthesize-rows; (3) a deliberately
# mis-ordered fixture MUST trip the anchor gate (exit 5, nothing written).

FAKE_QIDS = ["q0", "q1"]
FAKE_DOCIDS_SORTED = ["dA", "dB", "dC"]  # sorted() order == resolution rule
FAKE_QRELS = {"q0": {"dA": 1}, "q1": {"dC": 1}}


@pytest.fixture()
def fake_corpora(tmp_path) -> Path:
    """A minimal exported corpus (dialect B) for subset 'shiftproject'."""
    from PIL import Image

    subset_dir = tmp_path / "corpora" / "shiftproject"
    (subset_dir / "pages").mkdir(parents=True)
    for docid in FAKE_DOCIDS_SORTED:
        Image.new("RGB", (2, 2), "white").save(subset_dir / "pages" / f"{docid}.png")
    (subset_dir / "queries.json").write_text(
        json.dumps([{"qid": q, "text": f"query {q}"} for q in FAKE_QIDS]), encoding="utf-8"
    )
    (subset_dir / "qrels.json").write_text(json.dumps(FAKE_QRELS), encoding="utf-8")
    return tmp_path / "corpora"


def fp16_eval(scores: np.ndarray, qids: list[str], docids: list[str]) -> float:
    """nDCG@5 exactly as the merge recomputes it (fp16 -> float64, repo metrics)."""
    from docrobust.eval import metrics as eval_metrics

    s = scores.astype(np.float16).astype(np.float64)
    run = {qid: dict(zip(docids, s[i].tolist())) for i, qid in enumerate(qids)}
    return eval_metrics.ndcg_at_k(run, FAKE_QRELS, 5)[1]


def save_npz_only(run_dir: Path, condition: str, scores: np.ndarray,
                  qids=None, docids=None, model_id: str = "stub/mean-color") -> None:
    """Persist a matrix then delete its sidecar (segment-tarball shape)."""
    _, json_path = mat.save_score_matrix(
        run_dir / "matrices",
        model_id=model_id,
        subset_key="shiftproject",
        condition=Condition.parse(condition),
        scores=scores,
        qids=qids or FAKE_QIDS,
        docids=docids or FAKE_DOCIDS_SORTED,
        upstream_revision="testrev",
    )
    json_path.unlink()


class TestSidecarlessResolution:
    def test_sidecar_present_path_unchanged(self, merge, tmp_path, fake_corpora):
        """A recorded sidecar (even non-sorted) stays authoritative, no anchor checks."""
        permuted = ["dC", "dA", "dB"]
        s = scores(7)
        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=0.5)])
        mat.save_score_matrix(
            a / "matrices", model_id="stub/mean-color", subset_key="shiftproject",
            condition=Condition.parse("clean"), scores=s,
            qids=FAKE_QIDS, docids=permuted, upstream_revision="testrev",
        )
        code, out, report = run_merge(
            merge, tmp_path, [a], "--corpora-dir", str(fake_corpora)
        )
        assert code == 0
        anchor = report["anchor_validation"]
        assert anchor["resolved_order_matrices"] == 0
        assert anchor["cells_checked"] == 0 and anchor["failures"] == []
        loaded = mat.load_score_matrix(
            out / "matrices", "stub/mean-color", "shiftproject", Condition.parse("clean")
        )
        assert loaded.docids == permuted  # recorded order preserved bit-for-bit
        assert "column_order_provenance" not in loaded.metadata

    def test_sidecarless_resolves_sorted_anchors_and_synthesizes(
        self, merge, tmp_path, fake_corpora
    ):
        """npz-only matrices resolve via sorted ids; the surviving row anchors the
        rule; the row-less matrix gets a provenance-stamped synthesized row."""
        clean_scores = np.array([[0.9, 0.2, 0.1], [0.1, 0.2, 0.8]], dtype=np.float32)
        blur_scores = np.array([[0.9, 0.2, 0.1], [0.1, 0.8, 0.2]], dtype=np.float32)
        expected_clean = fp16_eval(clean_scores, FAKE_QIDS, FAKE_DOCIDS_SORTED)  # golds on top
        expected_blur = fp16_eval(blur_scores, FAKE_QIDS, FAKE_DOCIDS_SORTED)  # q1 gold rank 3
        assert expected_clean == 1.0 and 0.0 < expected_blur < expected_clean

        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=expected_clean)])
        save_npz_only(a, "clean", clean_scores)  # anchored by the surviving row
        save_npz_only(a, "defocus_blur:4", blur_scores)  # row lost pod-side
        code, out, report = run_merge(
            merge, tmp_path, [a],
            "--corpora-dir", str(fake_corpora), "--synthesize-rows",
        )
        assert code == 0
        anchor = report["anchor_validation"]
        assert anchor["resolved_order_matrices"] == 2
        assert anchor["cells_checked"] == 1 and anchor["failures"] == []
        assert anchor["unanchored_resolved_cells"] == [
            ["stub/mean-color", "shiftproject", "defocus_blur:4"]
        ]
        assert report["rows_synthesized_from_matrices"] == [
            ["stub/mean-color", "shiftproject", "defocus_blur:4"]
        ]
        # Synthesized row: correct sorted-order value + provenance class.
        by_cond = {r["condition"]: r for r in read_rows(out)}
        synth = by_cond["defocus_blur:4"]
        assert synth["metrics"]["ndcg@5"] == pytest.approx(expected_blur, abs=1e-12)
        assert synth["origin"]["kind"] == "recomputed_from_matrix"
        assert synth["origin"]["column_order"] == "resolved_sorted_docids"
        assert synth["execution"]["recomputed_from_matrix"] is True
        assert synth["n_queries"] == 2 and synth["n_docs"] == 3
        assert synth["relative_robustness_ndcg5"] == pytest.approx(
            expected_blur / expected_clean, abs=1e-12
        )
        # The store sidecar was synthesized with the RESOLVED orderings.
        loaded = mat.load_score_matrix(
            out / "matrices", "stub/mean-color", "shiftproject",
            Condition.parse("defocus_blur:4"),
        )
        assert loaded.qids == FAKE_QIDS and loaded.docids == FAKE_DOCIDS_SORTED
        assert loaded.metadata["column_order_provenance"] == "resolved_sorted_docids"
        assert loaded.metadata["sidecar_synthesized_by"] == "scripts/merge_results.py"
        # Re-merge is idempotent: store sidecar hashes equal to fresh resolution.
        code2, _, report2 = run_merge(
            merge, tmp_path, [a],
            "--corpora-dir", str(fake_corpora), "--synthesize-rows",
        )
        assert code2 == 0
        assert report2["conflicts"] == []
        assert report2["matrices_collapsed"] == 2
        assert report2["rows_synthesized_from_matrices"] == []  # store row survives

    def test_anchor_gate_fires_on_misordered_fixture(
        self, merge, tmp_path, fake_corpora, capsys
    ):
        """npz columns following a DIFFERENT order than sorted must abort loudly."""
        true_order = ["dC", "dA", "dB"]  # what the columns actually mean
        s = np.array([[0.2, 0.9, 0.1], [0.9, 0.1, 0.2]], dtype=np.float32)
        recorded = fp16_eval(s, FAKE_QIDS, true_order)  # pod-recorded truth
        misread = fp16_eval(s, FAKE_QIDS, FAKE_DOCIDS_SORTED)
        assert abs(recorded - misread) > 1e-6  # the fixture IS order-sensitive

        a = make_run_dir(tmp_path, "pod_a", [make_row("clean", ndcg5=recorded)])
        save_npz_only(a, "clean", s)
        code, out, report = run_merge(
            merge, tmp_path, [a], "--corpora-dir", str(fake_corpora)
        )
        assert code == 5
        assert not (out / "results.jsonl").exists()  # NOTHING written
        assert not (out / "matrices").exists()
        err = capsys.readouterr().err
        assert "ANCHOR" in err
        assert "stub/mean-color x shiftproject x clean" in err
        failures = report["anchor_validation"]["failures"]
        assert len(failures) == 1
        assert failures[0]["key"] == ["stub/mean-color", "shiftproject", "clean"]
        assert failures[0]["recorded_ndcg5"] == pytest.approx(recorded)
        assert failures[0]["recomputed_ndcg5"] == pytest.approx(misread)

    def test_sidecarless_and_sidecar_copy_collapse_when_orderings_agree(
        self, merge, tmp_path, fake_corpora
    ):
        """A phase1 sidecar copy + an npz-only segment copy of the SAME
        computation hash identically (no false conflict)."""
        s = scores(11)
        row = make_row("clean", ndcg5=0.5)
        a = make_run_dir(tmp_path, "pod_a", [row])
        mat.save_score_matrix(
            a / "matrices", model_id="stub/mean-color", subset_key="shiftproject",
            condition=Condition.parse("clean"), scores=s,
            qids=FAKE_QIDS, docids=FAKE_DOCIDS_SORTED, upstream_revision="testrev",
        )
        b = make_run_dir(tmp_path, "pod_b", [])
        save_npz_only(b, "clean", s)
        code, _, report = run_merge(
            merge, tmp_path, [a, b], "--corpora-dir", str(fake_corpora)
        )
        assert code == 0
        assert report["conflicts"] == [] and report["matrices_collapsed"] == 1

    def test_sidecarless_cross_restart_duplicate_still_hard_conflicts(
        self, merge, tmp_path, fake_corpora, capsys
    ):
        """Two npz-only copies with DIFFERENT scores (the colqwen2 tabfquad/clean
        cross-restart shape) must stay a hard conflict — never auto-resolved."""
        row = make_row("clean", ndcg5=0.5)
        a = make_run_dir(tmp_path, "pod_a", [row])
        save_npz_only(a, "clean", scores(0))
        b = make_run_dir(tmp_path, "pod_b", [])
        save_npz_only(b, "clean", scores(99))
        code, out, report = run_merge(
            merge, tmp_path, [a, b], "--corpora-dir", str(fake_corpora)
        )
        assert code == 1
        assert not (out / "results.jsonl").exists()
        err = capsys.readouterr().err
        assert "CONFLICT" in err and "matrix_hash" in err
        assert {c["kind"] for c in report["conflicts"]} == {"matrix_hash"}

    def test_unresolvable_model_slug_is_a_hard_error(self, merge, tmp_path, fake_corpora):
        a = make_run_dir(tmp_path, "pod_a", [])
        save_npz_only(a, "clean", scores(3), model_id="unheard/of-model")
        with pytest.raises(SystemExit) as excinfo:
            merge.main([str(a), "--out", str(tmp_path / "store"),
                        "--corpora-dir", str(fake_corpora)])
        assert "cannot resolve model slug" in str(excinfo.value)

    def test_synthesized_rows_count_toward_coverage(
        self, merge, tmp_path, fake_corpora, monkeypatch
    ):
        modules = _register_fake_registry(monkeypatch)
        labels = merge._grid_labels("reduced", False)
        rows = [make_row(label, ndcg5=0.5) for label in labels[:-1]]
        a = make_run_dir(tmp_path, "pod_a", rows)
        save_npz_only(a, labels[-1], scores(5))  # last condition: matrix only
        args = ["--subsets", "shiftproject", "--wrapper-modules", *modules,
                "--corpora-dir", str(fake_corpora), "--check-coverage"]
        code, _, report = run_merge(merge, tmp_path, [a], *args)
        assert code == 4  # without synthesis the cell stays incomplete
        code, _, report = run_merge(
            merge, tmp_path, [a], *args, "--synthesize-rows"
        )
        assert code == 0
        assert report["coverage"]["incomplete_cells"] == 0
        assert report["rows_synthesized_from_matrices"] == [
            ["stub/mean-color", "shiftproject", labels[-1]]
        ]
