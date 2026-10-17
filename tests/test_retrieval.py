"""Tests for the W5 retrieval harness (docrobust.retrieval).

CI-path tests use no GPU, no network, and no model downloads: score-matrix
persistence round-trips, MaxSim/dot correctness against hand-computed tiny
tensors, and the runner end-to-end with a deterministic stub retriever.
Model-download tests are @slow + importorskip.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime

import numpy as np
import pytest
from PIL import Image

from docrobust.retrieval import matrices as mat
from docrobust.retrieval.colpali_family import resolve_family
from docrobust.retrieval.matrices import CLEAN, Condition


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
class TestCondition:
    def test_parse_clean(self):
        c = Condition.parse("clean")
        assert c.is_clean and c.slug == "clean" and c.label == "clean"
        assert c == CLEAN

    def test_parse_corruption(self):
        c = Condition.parse("jpeg_compression:2")
        assert (c.corruption, c.severity) == ("jpeg_compression", 2)
        assert c.slug == "jpeg_compression_s2"  # filesystem-safe (no ':' on Windows)
        assert c.label == "jpeg_compression:2"
        assert not c.is_clean

    @pytest.mark.parametrize("bad", ["jpeg_compression", ":2", "jpeg:", "jpeg:x", ""])
    def test_parse_rejects_malformed(self, bad):
        with pytest.raises(ValueError):
            Condition.parse(bad)

    def test_parse_rejects_out_of_range_severity(self):
        with pytest.raises(ValueError):
            Condition.parse("jpeg_compression:9")
        with pytest.raises(ValueError):
            Condition.parse("jpeg_compression:0")

    def test_half_specified_condition_rejected(self):
        with pytest.raises(ValueError):
            Condition("jpeg_compression", None)
        with pytest.raises(ValueError):
            Condition(None, 2)


# ---------------------------------------------------------------------------
# Score-matrix persistence (METHODS section 4.8)
# ---------------------------------------------------------------------------
class TestMatrices:
    QIDS = ["q0", "q1", "q2"]
    DOCIDS = ["page_a", "page_b", "page_c", "page_d"]

    def _save(self, tmp_path, condition=CLEAN, scores=None, **kwargs):
        if scores is None:
            rng = np.random.default_rng(0)
            scores = rng.normal(size=(3, 4)).astype(np.float32)
        return scores, mat.save_score_matrix(
            tmp_path,
            model_id="vidore/colSmol-256M",
            subset_key="shiftproject",
            condition=condition,
            scores=scores,
            qids=self.QIDS,
            docids=self.DOCIDS,
            upstream_revision="6e6223b3839a3f4e62d676e70a1b715ee520cc66",
            **kwargs,
        )

    def test_round_trip_scores_ids_metadata(self, tmp_path):
        condition = Condition.parse("jpeg_compression:2")
        scores, (npz_path, json_path) = self._save(tmp_path, condition)
        assert npz_path.exists() and json_path.exists()
        assert not list(tmp_path.rglob("*.tmp"))  # atomic writes leave no debris

        loaded = mat.load_score_matrix(tmp_path, "vidore/colSmol-256M", "shiftproject", condition)
        assert loaded.scores.dtype == np.float16
        np.testing.assert_array_equal(loaded.scores, scores.astype(np.float16))
        assert loaded.qids == self.QIDS and loaded.docids == self.DOCIDS

        md = loaded.metadata
        assert md["model_id"] == "vidore/colSmol-256M"
        assert md["subset_key"] == "shiftproject"
        assert md["condition"] == "jpeg_compression:2"
        assert md["corruption"] == "jpeg_compression" and md["severity"] == 2
        assert md["corruption_code_version"] == "0.1.0"
        assert md["taxonomy_version"] == "1.0"
        assert md["upstream_revision"] == "6e6223b3839a3f4e62d676e70a1b715ee520cc66"
        assert (md["n_queries"], md["n_docs"]) == (3, 4)

    def test_layout_and_slugs(self, tmp_path):
        _, (npz_path, _) = self._save(tmp_path, Condition.parse("defocus_blur:4"))
        assert npz_path == tmp_path / "vidore__colSmol-256M" / "shiftproject" / "defocus_blur_s4.npz"
        assert mat.model_slug("vidore/colSmol-256M") == "vidore__colSmol-256M"

    def test_run_from_matrix_matches_fp16_values(self, tmp_path):
        scores, _ = self._save(tmp_path)
        run = mat.load_run(tmp_path, "vidore/colSmol-256M", "shiftproject", CLEAN)
        assert set(run) == set(self.QIDS)
        fp16 = scores.astype(np.float16)
        for i, qid in enumerate(self.QIDS):
            for j, docid in enumerate(self.DOCIDS):
                assert run[qid][docid] == float(fp16[i, j])

    def test_matrix_exists_flips(self, tmp_path):
        assert not mat.matrix_exists(tmp_path, "vidore/colSmol-256M", "shiftproject", CLEAN)
        self._save(tmp_path)
        assert mat.matrix_exists(tmp_path, "vidore/colSmol-256M", "shiftproject", CLEAN)

    def test_validation_errors(self, tmp_path):
        good = np.zeros((3, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="shape"):
            self._save(tmp_path, scores=np.zeros((2, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            self._save(tmp_path, scores=good + np.nan)
        with pytest.raises(ValueError, match="overflow"):
            self._save(tmp_path, scores=good + 1e5)  # exceeds fp16 max (65504)
        with pytest.raises(ValueError, match="reserved"):
            self._save(tmp_path, extra_metadata={"model_id": "sneaky"})
        with pytest.raises(ValueError, match="duplicate"):
            mat.save_score_matrix(
                tmp_path, model_id="m", subset_key="shiftproject", condition=CLEAN,
                scores=np.zeros((2, 1), dtype=np.float32), qids=["q0", "q0"],
                docids=["d0"], upstream_revision=None,
            )


# ---------------------------------------------------------------------------
# Scoring primitives (hand-computed tiny tensors)
# ---------------------------------------------------------------------------
class TestScoring:
    def _tensors(self):
        torch = pytest.importorskip("torch")
        # 2 queries x 3 docs with KNOWN per-token argmax sums (see asserts).
        q1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # 2 tokens
        q2 = torch.tensor([[1.0, 1.0]])  # 1 token (variable query lengths)
        d1 = torch.tensor([[1.0, 0.0]])  # 1 token
        d2 = torch.tensor([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])  # 3 tokens
        d3 = torch.tensor([[-1.0, -1.0]])  # all-negative: exposes zero-pad bugs
        return torch, [q1, q2], [d1, d2, d3]

    # Hand computation:
    #   d1: q1 -> max(1)+max(0) = 1;      q2 -> 1
    #   d2: q1 -> max(0,1,-1)+max(1,0,0) = 2;  q2 -> max(1,1,-1) = 1
    #   d3: q1 -> -1 + -1 = -2;           q2 -> -2
    EXPECTED = [[1.0, 2.0, -2.0], [1.0, 1.0, -2.0]]

    def test_maxsim_hand_computed(self):
        torch, qs, ds = self._tensors()
        from docrobust.retrieval.base import score_maxsim

        scores = score_maxsim(qs, ds, device="cpu")
        assert scores.dtype == torch.float32 and scores.shape == (2, 3)
        assert scores.tolist() == self.EXPECTED

    def test_maxsim_chunking_and_fp16_storage(self):
        torch, qs, ds = self._tensors()
        from docrobust.retrieval.base import score_maxsim

        # doc_chunk=2 exercises a chunk boundary with variable token counts,
        # fp16 inputs exercise the storage dtype (upcast + fp32 accumulation).
        scores = score_maxsim(
            [q.to(torch.float16) for q in qs], [d.to(torch.float16) for d in ds],
            device="cpu", doc_chunk=2,
        )
        assert scores.tolist() == self.EXPECTED

    def test_maxsim_doc_padding_masked_not_zero_padded(self):
        """An all-negative doc must keep its negative score: zero-padding the
        shorter doc in a mixed chunk would floor the max at 0."""
        torch, qs, ds = self._tensors()
        from docrobust.retrieval.base import score_maxsim

        # One chunk containing both the 3-token d2 and the 1-token d3.
        scores = score_maxsim(qs, [ds[1], ds[2]], device="cpu", doc_chunk=2)
        assert scores.tolist() == [[2.0, -2.0], [1.0, -2.0]]

    def test_maxsim_dim_mismatch_rejected(self):
        torch, qs, _ = self._tensors()
        from docrobust.retrieval.base import score_maxsim

        with pytest.raises(ValueError, match="dim"):
            score_maxsim(qs, [torch.zeros((2, 3))], device="cpu")

    def test_dot_hand_computed(self):
        torch = pytest.importorskip("torch")
        from docrobust.retrieval.base import score_dot

        qs = [torch.tensor([1.0, 0.0]), torch.tensor([[0.5, 0.5]])]  # (d,) and (1, d)
        ds = [torch.tensor([2.0, 0.0]), torch.tensor([0.0, 4.0])]
        scores = score_dot(qs, ds, device="cpu")
        assert scores.tolist() == [[2.0, 0.0], [1.0, 2.0]]

    def test_dot_rejects_multi_vector_input(self):
        torch = pytest.importorskip("torch")
        from docrobust.retrieval.base import score_dot

        with pytest.raises(ValueError, match="single-vector"):
            score_dot([torch.zeros((2, 3))], [torch.zeros(3)], device="cpu")

    def test_dispatch_unknown_kind(self):
        torch = pytest.importorskip("torch")
        from docrobust.retrieval.base import score_matrix

        with pytest.raises(ValueError, match="scoring"):
            score_matrix([torch.zeros(2)], [torch.zeros(2)], "cosine")


# ---------------------------------------------------------------------------
# Family resolution (no colpali_engine import — it is lazy)
# ---------------------------------------------------------------------------
class TestResolveFamily:
    def test_known_families(self):
        assert resolve_family("vidore/colSmol-256M") == ("ColIdefics3", "ColIdefics3Processor")
        assert resolve_family("vidore/colqwen2-v1.0") == ("ColQwen2", "ColQwen2Processor")
        assert resolve_family("vidore/colqwen2.5-v0.2") == ("ColQwen2_5", "ColQwen2_5_Processor")
        assert resolve_family("vidore/colpali-v1.3") == ("ColPali", "ColPaliProcessor")
        assert resolve_family("ModernVBERT/colmodernvbert") == (
            "ColModernVBert", "ColModernVBertProcessor",
        )

    def test_unknown_model_rejected(self):
        with pytest.raises(ValueError, match="cannot resolve"):
            resolve_family("openai/clip-vit-base-patch32")


# ---------------------------------------------------------------------------
# Runner end-to-end with a deterministic stub retriever
# ---------------------------------------------------------------------------
COLORS = {"page_red": (255, 0, 0), "page_green": (0, 255, 0), "page_blue": (0, 0, 255)}
QUERY_VECS = {"find red": (1, 0, 0), "find green": (0, 1, 0), "find blue": (0, 0, 1)}


class StubRetriever:
    """Deterministic fake: pages embed to mean RGB, queries to unit color vectors.

    Solid-color pages survive mild corruption with their dominant channel
    intact, so the identity ranking (and metrics == 1.0) is stable across the
    clean and low-severity corrupted conditions.
    """

    model_id = "stub/mean-color"
    scoring = "dot"

    def embed_queries(self, texts, batch_size=16):
        import torch

        return [torch.tensor(QUERY_VECS[t], dtype=torch.float16) for t in texts]

    def embed_pages(self, images, batch_size=4):
        import torch

        out = []
        for img in images:
            mean = np.asarray(img, dtype=np.float32).mean(axis=(0, 1)) / 255.0
            out.append(torch.tensor(mean, dtype=torch.float16))
        return out


@pytest.fixture()
def corpus_dir(tmp_path):
    """A 3-page shiftproject-keyed corpus with identity qrels."""
    subset_dir = tmp_path / "corpora" / "shiftproject"
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True)
    for image_id, rgb in COLORS.items():
        Image.new("RGB", (48, 64), rgb).save(pages_dir / f"{image_id}.png")
    queries = [
        {"qid": "q0", "text": "find red"},
        {"qid": "q1", "text": "find green"},
        {"qid": "q2", "text": "find blue"},
    ]
    qrels = {"q0": {"page_red": 1}, "q1": {"page_green": 1}, "q2": {"page_blue": 1}}
    (subset_dir / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (subset_dir / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")
    (subset_dir / "meta.json").write_text(json.dumps({"hf_revision": "testrev"}), encoding="utf-8")
    return tmp_path / "corpora"


def _evaluate(corpus_root, tmp_path, conditions, *, subdir="run", **kwargs):
    pytest.importorskip("torch")
    from docrobust.retrieval.corpus import load_dataset_dir
    from docrobust.retrieval.runner import evaluate

    dataset = load_dataset_dir(corpus_root, "shiftproject")
    out = tmp_path / subdir
    return (
        evaluate(
            dataset,
            StubRetriever(),
            [Condition.parse(c) for c in conditions],
            matrices_dir=out / "matrices",
            results_path=out / "results.jsonl",
            **kwargs,
        ),
        out,
    )


class TestCorpusLoading:
    def test_jsonl_flat_dialect(self, tmp_path):
        """The W5 corpus-export-agent dialect: flat PNGs + queries/qrels .jsonl."""
        from docrobust.retrieval.corpus import load_dataset_dir

        subset_dir = tmp_path / "shiftproject"
        subset_dir.mkdir()
        for image_id, rgb in COLORS.items():
            Image.new("RGB", (32, 32), rgb).save(subset_dir / f"{image_id}.png")
        (subset_dir / "queries.jsonl").write_text(
            "\n".join(json.dumps({"qid": f"q{i}", "text": t}) for i, t in enumerate(QUERY_VECS)),
            encoding="utf-8",
        )
        (subset_dir / "qrels.jsonl").write_text(
            "\n".join(
                json.dumps({"qid": f"q{i}", "image_id": d, "rel": 1})
                for i, d in enumerate(COLORS)
            ),
            encoding="utf-8",
        )
        ds = load_dataset_dir(tmp_path, "shiftproject")
        assert [p.image_id for p in ds.pages] == sorted(COLORS)
        assert ds.queries == {f"q{i}": t for i, t in enumerate(QUERY_VECS)}
        assert ds.qrels == {f"q{i}": {d: 1} for i, d in enumerate(COLORS)}
        # No meta.json -> upstream revision falls back to the registry pin.
        assert ds.upstream_revision == "6e6223b3839a3f4e62d676e70a1b715ee520cc66"

    def test_qrels_referencing_missing_docids_rejected(self, tmp_path):
        from docrobust.retrieval.corpus import load_dataset_dir

        subset_dir = tmp_path / "shiftproject"
        subset_dir.mkdir()
        Image.new("RGB", (32, 32), (255, 0, 0)).save(subset_dir / "page_red.png")
        (subset_dir / "queries.jsonl").write_text(
            json.dumps({"qid": "q0", "text": "find red"}), encoding="utf-8"
        )
        (subset_dir / "qrels.jsonl").write_text(
            json.dumps({"qid": "q0", "image_id": "page_ghost", "rel": 1}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="absent from the corpus"):
            load_dataset_dir(tmp_path, "shiftproject")


class TestRunner:
    def test_stub_satisfies_protocol(self):
        pytest.importorskip("torch")
        from docrobust.retrieval.base import Retriever

        assert isinstance(StubRetriever(), Retriever)

    def test_end_to_end_metrics_and_artifacts(self, corpus_dir, tmp_path):
        report, out = _evaluate(corpus_dir, tmp_path, ["clean", "jpeg_compression:1"])
        assert [r.condition.label for r in report.results] == ["clean", "jpeg_compression:1"]
        assert report.n_queries_dropped == 0 and not report.skipped_conditions

        for result in report.results:
            row = result.row
            assert not result.reused_matrix
            assert (row["n_queries"], row["n_docs"]) == (3, 3)
            # Identity ranking -> perfect metrics under both conditions.
            for name in ("ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr"):
                assert row["metrics"][name] == pytest.approx(1.0), (result.condition.label, name)
            assert row["pages_per_second"] is not None and row["pages_per_second"] > 0
            assert row["versions"]["corruption_code_version"] == "0.1.0"
            assert row["versions"]["taxonomy_version"] == "1.0"
            assert row["versions"]["upstream_revision"] == "testrev"
            assert row["shard"] is None  # no shard source in play

        # Without a shard source the producing path is stamped as the fallback.
        assert report.results[0].row["source"] == "clean_corpus"
        assert report.results[1].row["source"] == "on_the_fly"

        clean_row, corrupted_row = report.results[0].row, report.results[1].row
        assert clean_row["relative_robustness_ndcg5"] is None
        assert corrupted_row["relative_robustness_ndcg5"] == pytest.approx(1.0)

        # Matrices persisted with correct ordering + metadata.
        matrix = mat.load_score_matrix(
            out / "matrices", "stub/mean-color", "shiftproject", Condition.parse("jpeg_compression:1")
        )
        assert matrix.qids == ["q0", "q1", "q2"]
        assert matrix.docids == ["page_blue", "page_green", "page_red"]  # sorted page files
        assert matrix.metadata["upstream_revision"] == "testrev"
        assert matrix.metadata["scoring"] == "dot"
        assert matrix.metadata["source"] == "on_the_fly"

        lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert {json.loads(line)["condition"] for line in lines} == {"clean", "jpeg_compression:1"}

    def test_matrices_are_checkpoints_no_duplicate_rows(self, corpus_dir, tmp_path):
        _evaluate(corpus_dir, tmp_path, ["clean", "jpeg_compression:1"])
        report2, out = _evaluate(corpus_dir, tmp_path, ["clean", "jpeg_compression:1"])
        assert all(r.reused_matrix for r in report2.results)
        # Reused conditions still report metrics + R but append no new rows.
        assert report2.results[1].row["relative_robustness_ndcg5"] == pytest.approx(1.0)
        assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    def test_relative_robustness_seeded_from_persisted_clean(self, corpus_dir, tmp_path):
        _evaluate(corpus_dir, tmp_path, ["clean"])
        report, _ = _evaluate(corpus_dir, tmp_path, ["defocus_blur:1"])
        assert report.results[0].row["relative_robustness_ndcg5"] == pytest.approx(1.0)

    def test_max_conditions_budget(self, corpus_dir, tmp_path):
        report, out = _evaluate(
            corpus_dir, tmp_path,
            ["clean", "jpeg_compression:1", "defocus_blur:1"],
            max_conditions=2,
        )
        assert report.skipped_conditions == ["defocus_blur:1"]
        assert len(list((out / "matrices").rglob("*.npz"))) == 2
        # The budget counts EMBEDDED conditions: a re-run resumes from the
        # checkpoints and finishes the remainder within the same budget.
        report2, _ = _evaluate(
            corpus_dir, tmp_path,
            ["clean", "jpeg_compression:1", "defocus_blur:1"],
            max_conditions=2,
        )
        assert not report2.skipped_conditions
        assert sum(1 for r in report2.results if not r.reused_matrix) == 1

    def test_max_pages_drops_goldless_queries(self, corpus_dir, tmp_path):
        report, _ = _evaluate(corpus_dir, tmp_path, ["clean"], max_pages=2)
        row = report.results[0].row
        # Sorted pages: blue, green kept; red dropped -> q0 (gold page_red) dropped.
        assert (row["n_docs"], row["n_queries"], row["n_queries_dropped"]) == (2, 2, 1)
        assert row["metrics"]["ndcg@5"] == pytest.approx(1.0)

    def test_ordering_mismatch_detected(self, corpus_dir, tmp_path):
        _evaluate(corpus_dir, tmp_path, ["clean"])
        with pytest.raises(ValueError, match="ordering"):
            _evaluate(corpus_dir, tmp_path, ["clean"], max_pages=2)

    def test_deterministic_matrices(self, corpus_dir, tmp_path):
        _, out_a = _evaluate(corpus_dir, tmp_path, ["jpeg_compression:1"], subdir="a")
        _, out_b = _evaluate(corpus_dir, tmp_path, ["jpeg_compression:1"], subdir="b")
        condition = Condition.parse("jpeg_compression:1")
        a = mat.load_score_matrix(out_a / "matrices", "stub/mean-color", "shiftproject", condition)
        b = mat.load_score_matrix(out_b / "matrices", "stub/mean-color", "shiftproject", condition)
        np.testing.assert_array_equal(a.scores, b.scores)  # canonical seeding, bit-identical


# ---------------------------------------------------------------------------
# Execution stamp (WHO / WITH WHAT / ON WHAT / WHEN — docs/RESULTS_PROVENANCE.md)
# ---------------------------------------------------------------------------
EXECUTION_KEYS = {
    "git_commit", "gpu_name", "pod_id", "run_name",
    "hostname", "python", "started_utc", "finished_utc",
}


class TestExecutionStamp:
    def _assert_populated_or_none(self, exe):
        """Field glossary: every key present; each populated or explicitly None."""
        assert set(exe) == EXECUTION_KEYS
        assert isinstance(exe["git_commit"], str) and exe["git_commit"]  # never None
        assert exe["gpu_name"] is None or (isinstance(exe["gpu_name"], str) and exe["gpu_name"])
        assert isinstance(exe["hostname"], str) and exe["hostname"]
        assert exe["python"] == platform.python_version()

    def test_rows_and_matrices_stamped(self, corpus_dir, tmp_path, monkeypatch):
        monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
        monkeypatch.delenv("DOCROBUST_HF_RUN", raising=False)
        report, out = _evaluate(corpus_dir, tmp_path, ["clean", "jpeg_compression:1"])
        for result in report.results:
            exe = result.row["execution"]
            self._assert_populated_or_none(exe)
            assert exe["pod_id"] is None and exe["run_name"] is None  # local run
            started = datetime.fromisoformat(exe["started_utc"])
            finished = datetime.fromisoformat(exe["finished_utc"])
            assert started.tzinfo is not None and started <= finished
            assert exe["finished_utc"] == result.row["ts"]  # row finalization time

        # Matrix sidecars carry the SAME glossary, bounded by the condition.
        for label in ("clean", "jpeg_compression:1"):
            matrix = mat.load_score_matrix(
                out / "matrices", "stub/mean-color", "shiftproject", Condition.parse(label)
            )
            mexe = matrix.metadata["execution"]
            self._assert_populated_or_none(mexe)
            assert mexe["started_utc"] is not None and mexe["finished_utc"] is not None
            assert datetime.fromisoformat(mexe["started_utc"]) <= datetime.fromisoformat(
                mexe["finished_utc"]
            )

        # The stamp survives the JSONL round trip (what the merge tool reads).
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert all(set(r["execution"]) == EXECUTION_KEYS for r in rows)

    def test_env_driven_values_honored(self, corpus_dir, tmp_path, monkeypatch):
        """The pod bootstrap's env contract: tarball commit, pod id, HF run name."""
        monkeypatch.setenv("DOCROBUST_CODE_COMMIT", "cafe" * 10)
        monkeypatch.setenv("RUNPOD_POD_ID", "pod-abc123")
        monkeypatch.setenv("DOCROBUST_HF_RUN", "fleet-w6-a")
        report, out = _evaluate(corpus_dir, tmp_path, ["clean"])
        exe = report.results[0].row["execution"]
        assert exe["git_commit"] == "cafe" * 10  # env wins over git rev-parse
        assert exe["pod_id"] == "pod-abc123"
        assert exe["run_name"] == "fleet-w6-a"
        matrix = mat.load_score_matrix(out / "matrices", "stub/mean-color", "shiftproject", CLEAN)
        assert matrix.metadata["execution"]["git_commit"] == "cafe" * 10
        assert matrix.metadata["execution"]["pod_id"] == "pod-abc123"
        assert matrix.metadata["execution"]["run_name"] == "fleet-w6-a"

    def test_bare_save_gets_default_stamp(self, tmp_path):
        """Any save_score_matrix caller gets an ambient stamp (no unattributed artifacts)."""
        rng = np.random.default_rng(0)
        mat.save_score_matrix(
            tmp_path, model_id="m", subset_key="shiftproject", condition=CLEAN,
            scores=rng.normal(size=(2, 2)).astype(np.float32), qids=["q0", "q1"],
            docids=["d0", "d1"], upstream_revision=None,
        )
        md = mat.load_score_matrix(tmp_path, "m", "shiftproject", CLEAN).metadata
        exe = md["execution"]
        assert set(exe) == EXECUTION_KEYS
        assert exe["started_utc"] is None  # no condition bounds outside the runner
        assert exe["finished_utc"] == md["created_at"]

    def test_caller_provided_stamp_passes_through(self, tmp_path):
        stamp = mat.execution_stamp(started_utc="S", finished_utc="F")
        mat.save_score_matrix(
            tmp_path, model_id="m", subset_key="shiftproject", condition=CLEAN,
            scores=np.zeros((1, 1), dtype=np.float32), qids=["q0"], docids=["d0"],
            upstream_revision=None, extra_metadata={"execution": stamp},
        )
        md = mat.load_score_matrix(tmp_path, "m", "shiftproject", CLEAN).metadata
        assert md["execution"] == stamp  # not overwritten by the ambient default

    def test_group_rows_stamped(self, corpus_dir, tmp_path):
        """Dual-write rows: every member row + matrix of the shared pass is stamped."""
        owner = _DualStubOwner()
        reports, out = _evaluate_group(
            corpus_dir, tmp_path, [owner.multi, owner.single], ["clean"], batch_size=2
        )
        for report in reports:
            exe = report.results[0].row["execution"]
            assert set(exe) == EXECUTION_KEYS and exe["git_commit"]
        for mid in ("stub/dual#multi", "stub/dual#single"):
            matrix = mat.load_score_matrix(out / "matrices", mid, "shiftproject", CLEAN)
            assert set(matrix.metadata["execution"]) == EXECUTION_KEYS


# ---------------------------------------------------------------------------
# Shard-consumption path (pre-built released JPEGs, data_cache/shards_v1 layout)
# ---------------------------------------------------------------------------
SHARD_IDS = ("page_blue", "page_green")  # first two of the sorted 3-page corpus
SHARD_CORRUPTIONS = ("jpeg_compression", "defocus_blur")
SHARD_SEVERITIES = (1, 2)


@pytest.fixture()
def shard_dir(corpus_dir, tmp_path):
    """Tiny real shard built with build_shard: 2 pages x 2 corruptions x 2 severities."""
    from docrobust.data.build import BuildConfig, build_shard

    out = tmp_path / "shards"
    images = []
    for image_id in SHARD_IDS:
        with Image.open(corpus_dir / "shiftproject" / "pages" / f"{image_id}.png") as img:
            images.append((image_id, img.convert("RGB").copy()))
    build_shard(
        "shiftproject", images, list(SHARD_CORRUPTIONS), list(SHARD_SEVERITIES), out,
        jpeg_quality=85, config=BuildConfig(min_free_gb=0.0),
    )
    return out


class TestShardConsumption:
    def _shard_evaluate(self, corpus_dir, shard_dir, tmp_path, conditions, **kwargs):
        from docrobust.retrieval.corpus import ShardSource

        return _evaluate(
            corpus_dir, tmp_path, conditions,
            shard_source=ShardSource(shard_dir, "shiftproject"), **kwargs,
        )

    def test_end_to_end_metrics_and_shard_stamps(self, corpus_dir, shard_dir, tmp_path):
        report, out = self._shard_evaluate(
            corpus_dir, shard_dir, tmp_path,
            ["clean", "jpeg_compression:1", "defocus_blur:2"], max_pages=2,
        )
        assert [r.condition.label for r in report.results] == [
            "clean", "jpeg_compression:1", "defocus_blur:2",
        ]

        clean_row = report.results[0].row
        assert clean_row["source"] == "clean_corpus" and clean_row["shard"] is None
        for result in report.results[1:]:
            row = result.row
            assert row["source"] == "shard"
            assert row["shard"]["manifest"] == "shiftproject/manifest.jsonl"
            assert row["shard"]["n_pages"] == 2
            assert len(row["shard"]["seed_checksum_sha256"]) == 64
            # Solid colors survive q85 JPEG + mild corruption: identity ranking.
            for name in ("ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr"):
                assert row["metrics"][name] == pytest.approx(1.0), (result.condition.label, name)
            assert row["relative_robustness_ndcg5"] == pytest.approx(1.0)

        # Matrix metadata carries the same source + lineage stamps.
        corrupted = mat.load_score_matrix(
            out / "matrices", "stub/mean-color", "shiftproject", Condition.parse("jpeg_compression:1")
        )
        assert corrupted.metadata["source"] == "shard"
        assert corrupted.metadata["shard"] == report.results[1].row["shard"]
        clean = mat.load_score_matrix(out / "matrices", "stub/mean-color", "shiftproject", CLEAN)
        assert clean.metadata["source"] == "clean_corpus"
        assert "shard" not in clean.metadata

        # results.jsonl rows are stamped too.
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {r["condition"]: r["source"] for r in rows} == {
            "clean": "clean_corpus",
            "jpeg_compression:1": "shard",
            "defocus_blur:2": "shard",
        }

    def test_lineage_digest_recomputable_from_manifest(self, corpus_dir, shard_dir, tmp_path):
        import hashlib

        report, _ = self._shard_evaluate(
            corpus_dir, shard_dir, tmp_path, ["jpeg_compression:2"], max_pages=2
        )
        manifest_rows = [
            json.loads(line)
            for line in (shard_dir / "shiftproject" / "manifest.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        by_id = {
            r["image_id"]: r
            for r in manifest_rows
            if r["corruption"] == "jpeg_compression" and r["severity"] == 2
        }
        lines = [
            f'{i}\t{by_id[i]["seed"]}\t{by_id[i]["checksum"]}\t{by_id[i]["file_sha256"]}'
            for i in SHARD_IDS  # docid order == sorted page order
        ]
        expected = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        assert report.results[0].row["shard"]["seed_checksum_sha256"] == expected

    def test_missing_manifest_ids_fail_loudly(self, corpus_dir, shard_dir, tmp_path):
        # Full 3-page corpus, but the shard only holds blue+green: page_red is
        # named in the error and nothing is computed.
        with pytest.raises(ValueError, match="page_red"):
            self._shard_evaluate(corpus_dir, shard_dir, tmp_path, ["jpeg_compression:1"])

    def test_unbuilt_severity_fails_loudly(self, corpus_dir, shard_dir, tmp_path):
        with pytest.raises(ValueError, match="jpeg_compression:4"):
            self._shard_evaluate(
                corpus_dir, shard_dir, tmp_path, ["jpeg_compression:4"], max_pages=2
            )

    def test_missing_file_fails_loudly(self, corpus_dir, shard_dir, tmp_path):
        (shard_dir / "shiftproject" / "defocus_blur" / "s1" / "page_green.jpg").unlink()
        with pytest.raises(FileNotFoundError, match="page_green"):
            self._shard_evaluate(corpus_dir, shard_dir, tmp_path, ["defocus_blur:1"], max_pages=2)

    def test_corrupted_file_sha256_mismatch(self, corpus_dir, shard_dir, tmp_path):
        (shard_dir / "shiftproject" / "defocus_blur" / "s1" / "page_green.jpg").write_bytes(
            b"not the released bytes"
        )
        with pytest.raises(ValueError, match="sha256 mismatch"):
            self._shard_evaluate(corpus_dir, shard_dir, tmp_path, ["defocus_blur:1"], max_pages=2)

    def test_source_mismatch_on_reuse_rejected(self, corpus_dir, shard_dir, tmp_path):
        # An on-the-fly matrix must not be silently reused as a canonical
        # shard result (different pixels: pre-encode vs released q85 JPEG).
        _evaluate(corpus_dir, tmp_path, ["jpeg_compression:1"], max_pages=2)
        with pytest.raises(ValueError, match="source"):
            self._shard_evaluate(
                corpus_dir, shard_dir, tmp_path, ["jpeg_compression:1"], max_pages=2
            )

    def test_shard_source_missing_manifest_rejected(self, tmp_path):
        from docrobust.retrieval.corpus import ShardSource

        (tmp_path / "empty_shards").mkdir()
        with pytest.raises(FileNotFoundError, match="manifest"):
            ShardSource(tmp_path / "empty_shards", "shiftproject")

    def test_duplicate_manifest_rows_rejected(self, shard_dir):
        from docrobust.retrieval.corpus import ShardSource

        manifest = shard_dir / "shiftproject" / "manifest.jsonl"
        lines = manifest.read_text(encoding="utf-8").splitlines()
        manifest.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate"):
            ShardSource(shard_dir, "shiftproject")


# ---------------------------------------------------------------------------
# Grouped dual-write evaluation (evaluate_group: one encode pass -> N rows)
# ---------------------------------------------------------------------------
class _DualStubOwner:
    """Shared encoder mimicking JinaEmbeddingsV4Wrapper's one-pass dual cache:
    one underlying encode per input batch (counted), a most-recent-batch
    fingerprint cache per kind, and two Retriever views over the same vectors
    (maxsim over a single token vs plain dot — both rank identically)."""

    def __init__(self):
        self.page_encodes = 0
        self.query_encodes = 0
        self._cache = {}  # kind -> (fingerprint, vectors)
        self.multi = _DualStubView(self, "multi")
        self.single = _DualStubView(self, "single")

    def vectors(self, kind, items):
        import torch

        if kind == "queries":
            fingerprint = tuple(items)
        else:
            fingerprint = tuple(np.asarray(img, dtype=np.uint8).tobytes() for img in items)
        cached = self._cache.get(kind)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        if kind == "queries":
            self.query_encodes += 1
            vectors = [torch.tensor(QUERY_VECS[t], dtype=torch.float16) for t in items]
        else:
            self.page_encodes += 1
            vectors = [
                torch.tensor(
                    np.asarray(img, dtype=np.float32).mean(axis=(0, 1)) / 255.0,
                    dtype=torch.float16,
                )
                for img in items
            ]
        self._cache[kind] = (fingerprint, vectors)
        return vectors


class _DualStubView:
    """Retriever-protocol view over one readout of _DualStubOwner."""

    def __init__(self, owner, mode):
        self._owner = owner
        self.mode = mode
        self.scoring = "maxsim" if mode == "multi" else "dot"
        self.model_id = f"stub/dual#{mode}"

    def _shape(self, vectors):
        # multi: (1, 3) token matrices for MaxSim; single: (3,) for dot.
        return [v.unsqueeze(0) for v in vectors] if self.mode == "multi" else list(vectors)

    def embed_queries(self, texts, batch_size=16):
        return self._shape(self._owner.vectors("queries", texts))

    def embed_pages(self, images, batch_size=4):
        return self._shape(self._owner.vectors("pages", images))


def _evaluate_group(corpus_root, tmp_path, retrievers, conditions, *, subdir="run", **kwargs):
    pytest.importorskip("torch")
    from docrobust.retrieval.corpus import load_dataset_dir
    from docrobust.retrieval.runner import evaluate_group

    dataset = load_dataset_dir(corpus_root, "shiftproject")
    out = tmp_path / subdir
    return (
        evaluate_group(
            dataset,
            retrievers,
            [Condition.parse(c) for c in conditions],
            matrices_dir=out / "matrices",
            results_path=out / "results.jsonl",
            **kwargs,
        ),
        out,
    )


class TestEvaluateGroup:
    MULTI, SINGLE = "stub/dual#multi", "stub/dual#single"
    METRICS = ("ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr")

    def test_one_encode_pass_writes_both_matrices(self, corpus_dir, tmp_path):
        owner = _DualStubOwner()
        reports, out = _evaluate_group(
            corpus_dir, tmp_path, [owner.multi, owner.single],
            ["clean", "jpeg_compression:1"], batch_size=2,
        )
        # 3 pages at batch_size=2 -> 2 image batches x 2 conditions; the
        # companion view is a cache hit: 4 underlying encodes, NOT 8.
        assert owner.page_encodes == 4
        assert owner.query_encodes == 1  # queries embedded once for BOTH rows

        assert [r.model_id for r in reports] == [self.MULTI, self.SINGLE]
        for report in reports:
            assert [res.condition.label for res in report.results] == [
                "clean", "jpeg_compression:1",
            ]
            assert not report.skipped_conditions
            for res in report.results:
                assert not res.reused_matrix
                for name in self.METRICS:  # identity ranking under both views
                    assert res.row["metrics"][name] == pytest.approx(1.0)
            assert report.results[1].row["relative_robustness_ndcg5"] == pytest.approx(1.0)

        # Two full matrices trees with per-row metadata from the SAME pass.
        for condition in (CLEAN, Condition.parse("jpeg_compression:1")):
            multi = mat.load_score_matrix(out / "matrices", self.MULTI, "shiftproject", condition)
            single = mat.load_score_matrix(out / "matrices", self.SINGLE, "shiftproject", condition)
            assert multi.metadata["model_id"] == self.MULTI
            assert single.metadata["model_id"] == self.SINGLE
            assert multi.metadata["scoring"] == "maxsim"
            assert single.metadata["scoring"] == "dot"
            assert multi.metadata["shared_encode_with"] == [self.SINGLE]
            assert single.metadata["shared_encode_with"] == [self.MULTI]
            # Single-token MaxSim == dot on the same vectors: bit-identical.
            np.testing.assert_array_equal(multi.scores, single.scores)

        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {(r["model_id"], r["condition"]) for r in rows} == {
            (self.MULTI, "clean"), (self.MULTI, "jpeg_compression:1"),
            (self.SINGLE, "clean"), (self.SINGLE, "jpeg_compression:1"),
        }
        for r in rows:
            partner = self.SINGLE if r["model_id"] == self.MULTI else self.MULTI
            assert r["shared_encode_with"] == [partner]
            assert r["embed_seconds"] is not None  # SHARED pass wall-clock

    def test_resume_after_partial_condition(self, corpus_dir, tmp_path):
        owner = _DualStubOwner()
        _evaluate_group(
            corpus_dir, tmp_path, [owner.multi, owner.single], ["clean"], batch_size=2
        )
        # Simulate a kill between the two matrix writes: drop the single row's.
        npz, sidecar = mat.matrix_paths(
            tmp_path / "run" / "matrices", self.SINGLE, "shiftproject", CLEAN
        )
        npz.unlink()
        sidecar.unlink()

        fresh = _DualStubOwner()  # restart: new process, cold cache
        reports, out = _evaluate_group(
            corpus_dir, tmp_path, [fresh.multi, fresh.single], ["clean"], batch_size=2
        )
        # The condition was re-encoded ONCE (2 batches), not once per row, and
        # only the missing row embedded queries.
        assert fresh.page_encodes == 2
        assert fresh.query_encodes == 1
        multi_report, single_report = reports
        assert multi_report.results[0].reused_matrix  # persisted matrix = checkpoint
        assert not single_report.results[0].reused_matrix
        assert mat.matrix_exists(out / "matrices", self.SINGLE, "shiftproject", CLEAN)

        # No duplicate results row for the reused (multi) side.
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert [r["model_id"] for r in rows] == [self.MULTI, self.SINGLE, self.SINGLE]
        # Recomputed alone -> no shared-pass stamp on the fresh matrix.
        redone = mat.load_score_matrix(out / "matrices", self.SINGLE, "shiftproject", CLEAN)
        assert "shared_encode_with" not in redone.metadata
        assert single_report.results[0].row["shared_encode_with"] is None

    def test_budget_counts_shared_passes_not_matrices(self, corpus_dir, tmp_path):
        owner = _DualStubOwner()
        reports, out = _evaluate_group(
            corpus_dir, tmp_path, [owner.multi, owner.single],
            ["clean", "jpeg_compression:1"], batch_size=2, max_conditions=1,
        )
        for report in reports:  # both rows skip the SAME condition together
            assert report.skipped_conditions == ["jpeg_compression:1"]
        assert owner.page_encodes == 2  # one condition's batches only
        assert len(list((out / "matrices").rglob("*.npz"))) == 2  # 2 rows x 1 condition

    def test_shard_source_stamped_on_every_row(self, corpus_dir, shard_dir, tmp_path):
        from docrobust.retrieval.corpus import ShardSource

        owner = _DualStubOwner()
        reports, out = _evaluate_group(
            corpus_dir, tmp_path, [owner.multi, owner.single], ["jpeg_compression:1"],
            batch_size=2, max_pages=2, shard_source=ShardSource(shard_dir, "shiftproject"),
        )
        assert owner.page_encodes == 1  # 2 shard pages, one batch, one pass
        blocks = []
        for mid in (self.MULTI, self.SINGLE):
            matrix = mat.load_score_matrix(
                out / "matrices", mid, "shiftproject", Condition.parse("jpeg_compression:1")
            )
            assert matrix.metadata["source"] == "shard"
            blocks.append(matrix.metadata["shard"])
        assert blocks[0] == blocks[1]  # identical lineage: same consumed JPEGs
        for report in reports:
            assert report.results[0].row["source"] == "shard"
            assert report.results[0].row["shard"] == blocks[0]

    def test_group_validation(self, corpus_dir, tmp_path):
        owner = _DualStubOwner()
        with pytest.raises(ValueError, match="at least one"):
            _evaluate_group(corpus_dir, tmp_path, [], ["clean"])
        with pytest.raises(ValueError, match="duplicate model_ids"):
            _evaluate_group(corpus_dir, tmp_path, [owner.multi, owner.multi], ["clean"])

    def test_single_row_group_matches_evaluate(self, corpus_dir, tmp_path):
        """evaluate() is a group of one: identical matrices either way."""
        _evaluate_group(
            corpus_dir, tmp_path, [StubRetriever()], ["jpeg_compression:1"], subdir="g"
        )
        _evaluate(corpus_dir, tmp_path, ["jpeg_compression:1"], subdir="e")
        condition = Condition.parse("jpeg_compression:1")
        a = mat.load_score_matrix(tmp_path / "g" / "matrices", "stub/mean-color", "shiftproject", condition)
        b = mat.load_score_matrix(tmp_path / "e" / "matrices", "stub/mean-color", "shiftproject", condition)
        np.testing.assert_array_equal(a.scores, b.scores)
        assert "shared_encode_with" not in a.metadata  # standalone: no stamp


# ---------------------------------------------------------------------------
# Model-download tests (not CI-path)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_colsmol_loads_and_scores():
    """Download ColSmol (~1 GB incl. base) and run a real forward + MaxSim."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("colpali_engine")
    from docrobust.retrieval.base import score_matrix
    from docrobust.retrieval.colpali_family import ColPaliFamilyRetriever

    retriever = ColPaliFamilyRetriever("vidore/colSmol-256M")
    queries = retriever.embed_queries(["oil supply of the EU", "solar power forecast"])
    assert len(queries) == 2
    assert all(q.ndim == 2 and q.dtype == torch.float16 and q.device.type == "cpu" for q in queries)

    rng = np.random.default_rng(0)
    images = [
        np.full((256, 192, 3), 255, dtype=np.uint8),
        rng.integers(0, 255, size=(320, 240, 3), dtype=np.uint8),
    ]
    docs = retriever.embed_pages(images, batch_size=2)
    assert all(d.ndim == 2 and d.dtype == torch.float16 for d in docs)

    scores = score_matrix(queries, docs, retriever.scoring)
    assert scores.shape == (2, 2) and bool(torch.isfinite(scores).all())
