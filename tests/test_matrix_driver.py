"""Tests for the matrix registry (retrieval/models.py) + segmented driver
(scripts/run_matrix.py).

CI-path: no GPU, no network, no model downloads. Wrapper modules are mocked
(the real ones are landed by concurrent agents), and the driver runs against
the deterministic mean-color stub retriever from the W5 harness tests.

NOTE (2026-07-08): the nemo-legacy env + python-override routing was retired
with the llama-nemoretriever-colembed-1b-v1 row (models.py rejects the env, so
the old TestNemoRouting specs cannot even be constructed any more); the
driver-side machinery (--python-override / --no-reexec / _forward_args / the
child-spawn loop) is now DELETED from scripts/run_matrix.py as well - see
test_python_override_machinery_deleted below. The nemo_colembed module tests
moved to tests/test_nemotron_v2.py with the Nemotron V2 rewrite.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docrobust.retrieval import matrices as mat
from docrobust.retrieval import models as model_registry
from docrobust.retrieval.models import ModelRegistryError

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER_PATH = REPO_ROOT / "scripts" / "run_matrix.py"


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("run_matrix_under_test", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _register_module(monkeypatch, name: str, specs) -> str:
    module = types.ModuleType(name)
    module.MODEL_SPECS = specs
    monkeypatch.setitem(sys.modules, name, module)
    return name


def _spec(**overrides):
    base = {
        "model_id": "stub/mean-color",
        "wrapper": StubRetriever,
        "embedding_type": "single",
        "revision": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        "batch_default": 4,
        "vram_note": "tiny",
        "license_note": "MIT",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Deterministic stub (mean-color pages / unit-color queries; dot scoring)
# ---------------------------------------------------------------------------
COLORS = {"page_red": (255, 0, 0), "page_green": (0, 255, 0), "page_blue": (0, 0, 255)}
QUERY_VECS = {"find red": (1, 0, 0), "find green": (0, 1, 0), "find blue": (0, 0, 1)}


class StubRetriever:
    scoring = "dot"

    def __init__(self, model_id: str = "stub/mean-color", **kwargs):
        self.model_id = model_id
        self.init_kwargs = kwargs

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


class ExplodingWrapper:
    """A wrapper that must never be constructed (plan mode / routed-away rows)."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("wrapper was constructed but must not be")


class BombWrapper:
    """Raises at construction — a stand-in for a row whose remote code cannot
    even import (the matrix-w8 tomoro incident, 2026-07-09)."""

    scoring = "dot"

    def __init__(self, *args, **kwargs):
        raise RuntimeError("boom: remote-code import failure stand-in")


class MidEvalBombWrapper(StubRetriever):
    """Builds fine, dies on the first embed call INSIDE evaluate — the
    matrix-w9 p1 shape (dse's lazy _load crashed on the image torchaudio ABI
    mid-evaluate). The crash must charge only FRESHLY-PERSISTED conditions to
    the segment budget, never zero it: zeroing starved every later unit and
    tripped the 3-stall guard fleet-wide."""

    def embed_queries(self, texts, batch_size=16):
        raise RuntimeError("boom: lazy _load failure inside evaluate stand-in")

    def embed_pages(self, images, batch_size=4):
        raise RuntimeError("boom: lazy _load failure inside evaluate stand-in")


@pytest.fixture()
def corpus_root(tmp_path):
    subset_dir = tmp_path / "corpora" / "shiftproject"
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True)
    for image_id, rgb in COLORS.items():
        Image.new("RGB", (48, 64), rgb).save(pages_dir / f"{image_id}.png")
    queries = [{"qid": f"q{i}", "text": t} for i, t in enumerate(QUERY_VECS)]
    qrels = {
        "q0": {"page_red": 1},
        "q1": {"page_green": 1},
        "q2": {"page_blue": 1},
    }
    (subset_dir / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (subset_dir / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")
    (subset_dir / "meta.json").write_text(json.dumps({"hf_revision": "testrev"}), encoding="utf-8")
    return tmp_path / "corpora"


# ---------------------------------------------------------------------------
# Registry aggregation (models.py) with mocked wrapper modules
# ---------------------------------------------------------------------------
class TestRegistryAggregation:
    def test_wrapper_module_list_is_the_convention(self):
        assert model_registry.WRAPPER_MODULES == (
            "docrobust.retrieval.colpali_family",
            "docrobust.retrieval.multi_vector_v2",
            "docrobust.retrieval.single_vector",
            "docrobust.retrieval.ocr_baselines",
            "docrobust.retrieval.nemo_colembed",
        )

    def test_real_registry_aggregates_the_full_matrix(self):
        """All five landed wrapper modules import cleanly and cover matrix v2:
        11 visual result rows + the tomoro appendix anchor + 2 OCR systems +
        the tesseract mCE baseline b (Nemotron V2 swap 2026-07-08)."""
        specs = model_registry.load_specs()
        assert len(specs) == 15
        model_ids = {s["model_id"] for s in specs.values()}
        for expected in (
            "vidore/colpali-v1.3",
            "vidore/colqwen2-v1.0",
            "vidore/colqwen2.5-v0.2",
            "ModernVBERT/colmodernvbert",
            "MrLight/dse-qwen2-2b-mrl-v1",
            "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
            "nvidia/llama-nemotron-colembed-vl-3b-v2",
            "TomoroAI/tomoro-colqwen3-embed-8b",
            "jinaai/jina-embeddings-v4",
            "OpenSearch-AI/Ops-Colqwen3-4B",
            "Qwen/Qwen3-VL-Embedding-2B",
        ):
            assert expected in model_ids, expected
        # Retired 2026-07-08 with the nemo-legacy machinery:
        assert "nvidia/llama-nemoretriever-colembed-1b-v1" not in model_ids
        assert model_registry.env_of("nemotron_colembed_3b_v2") == "default"
        # legacy4x rows (2026-07-09): 4.57-era remote code, broken under the
        # pinned transformers 5.12.1 - routed to the isolated 4.57.3 venv.
        assert {s["env"] for s in specs.values()} == {"default", "legacy4x"}
        assert {k for k, s in specs.items() if s["env"] == "legacy4x"} == {
            "jina-v4-multi", "jina-v4-single", "tomoro_colqwen3_8b",
        }
        assert model_registry.env_of("jina-v4-multi") == "legacy4x"

    def test_aggregates_in_module_order_with_defaults(self, monkeypatch):
        a = _register_module(
            monkeypatch, "fake_wrap_alpha", {"row_a": _spec(model_id="org/a")}
        )
        b = _register_module(
            monkeypatch,
            "fake_wrap_beta",
            {"row_b": _spec(model_id="org/b", grid="reduced", batch_default=8)},
        )
        specs = model_registry.load_specs([a, b])
        assert list(specs) == ["row_a", "row_b"]
        assert specs["row_a"]["env"] == "default"  # default filled
        assert specs["row_a"]["grid"] == "full"
        assert specs["row_a"]["module"] == a
        assert specs["row_b"]["grid"] == "reduced"
        assert specs["row_b"]["batch_default"] == 8

    def test_missing_modules_all_listed_in_one_error(self):
        with pytest.raises(ModelRegistryError) as excinfo:
            model_registry.load_specs(
                ["docrobust.retrieval._not_landed_a", "docrobust.retrieval._not_landed_b"]
            )
        message = str(excinfo.value)
        assert "_not_landed_a" in message and "_not_landed_b" in message
        assert "2 of 2" in message

    def test_broken_module_reported_not_masked_as_missing(self, monkeypatch, tmp_path):
        (tmp_path / "docrobust_test_broken_wrapper.py").write_text(
            "raise RuntimeError('boom at import time')", encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ModelRegistryError, match="import failed.*boom"):
            model_registry.load_specs(["docrobust_test_broken_wrapper"])

    def test_module_without_model_specs_reported(self, monkeypatch):
        name = "fake_wrap_empty"
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        with pytest.raises(ModelRegistryError, match="no module-level MODEL_SPECS"):
            model_registry.load_specs([name])

    def test_duplicate_row_keys_rejected(self, monkeypatch):
        a = _register_module(monkeypatch, "fake_wrap_dup_a", {"row": _spec()})
        b = _register_module(monkeypatch, "fake_wrap_dup_b", {"row": _spec()})
        with pytest.raises(ModelRegistryError, match="duplicate result-row key"):
            model_registry.load_specs([a, b])

    @pytest.mark.parametrize(
        "bad, match",
        [
            ({"model_id": "x"}, "required keys"),
            (_spec(embedding_type="triple"), "embedding_type"),
            (_spec(env="pod-magic"), "env"),
            # Retired 2026-07-08: the legacy env must fail loudly, not route.
            (_spec(env="nemo-legacy"), "env"),
            (_spec(embedding_type="dual"), "requires a modes list"),
            (_spec(modes=[]), "empty modes"),
            (_spec(grid="tiny"), "grid"),
        ],
    )
    def test_invalid_specs_rejected(self, monkeypatch, bad, match):
        name = _register_module(monkeypatch, "fake_wrap_bad", {"bad_row": bad})
        with pytest.raises(ModelRegistryError, match=match):
            model_registry.load_specs([name])

    def test_helpers_rows_get_spec_env_of(self, monkeypatch):
        name = _register_module(
            monkeypatch,
            "fake_wrap_helpers",
            {
                "row_default": _spec(),
                "row_other": _spec(model_id="org/other", env="default"),
            },
        )
        assert model_registry.rows([name]) == ["row_default", "row_other"]
        assert model_registry.get_spec("row_other", [name])["env"] == "default"
        # env_of is 'default' for every row since the nemo-legacy retirement.
        assert model_registry.env_of("row_default", [name]) == "default"
        assert model_registry.env_of("row_other", [name]) == "default"
        with pytest.raises(KeyError, match="unknown result-row key"):
            model_registry.get_spec("row_ghost", [name])

    def test_probe_modules_statuses(self, monkeypatch):
        ok = _register_module(monkeypatch, "fake_wrap_probe_ok", {"r": _spec()})
        empty = "fake_wrap_probe_empty"
        monkeypatch.setitem(sys.modules, empty, types.ModuleType(empty))
        status = model_registry.probe_modules([ok, empty, "fake_wrap_probe_missing"])
        assert status[ok] == "ok (1 rows)"
        assert status[empty].startswith("broken")
        assert status["fake_wrap_probe_missing"] == "missing"

    def test_ocr_grid_policy_matrix_v2(self):
        """METHODS 4.3 grid policy: the two Surya OCR rows run the reduced
        grid (clean + 12 x {2,4} = 25); ocr_bm25_tesseract STAYS full — it is
        the retr-mCE normalizing denominator b, needed for every grid cell of
        every other system (METHODS 2.2)."""
        specs = model_registry.load_specs(["docrobust.retrieval.ocr_baselines"])
        assert specs["ocr_bm25_surya"]["grid"] == "reduced"
        assert specs["ocr_dense_surya"]["grid"] == "reduced"
        assert specs["ocr_bm25_tesseract"]["grid"] == "full"

    def test_expected_scoring(self):
        assert model_registry.expected_scoring({"embedding_type": "multi"}) == "maxsim"
        assert model_registry.expected_scoring({"embedding_type": "single"}) == "dot"
        dual = {"embedding_type": "dual"}
        assert model_registry.expected_scoring(dual, "multi_vector") == "maxsim"
        assert model_registry.expected_scoring(dual, "single_vector") == "dot"
        assert model_registry.expected_scoring(dual) is None


class TestBuildRetriever:
    def test_kwargs_filtered_to_signature(self):
        seen = {}

        def factory(model_id, revision=None, device=None):
            seen.update(model_id=model_id, revision=revision, device=device)
            return StubRetriever(model_id)

        spec = model_registry._normalize_spec("k", _spec(wrapper=factory), "m")
        model_registry.build_retriever(spec, mode="multi", device="cpu")
        # mode/dtype silently dropped (factory cannot take them); the rest passed.
        assert seen == {
            "model_id": "stub/mean-color",
            "revision": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
            "device": "cpu",
        }

    def test_var_keyword_factory_gets_everything(self):
        seen = {}

        def factory(model_id, **kwargs):
            seen.update(kwargs)
            return StubRetriever(model_id)

        spec = model_registry._normalize_spec("k", _spec(wrapper=factory), "m")
        model_registry.build_retriever(spec, mode="single", device="cpu")
        assert seen["mode"] == "single" and seen["device"] == "cpu"
        assert seen["revision"].startswith("deadbeef")

    def test_model_id_only_factory(self):
        def factory(model_id):
            return StubRetriever(model_id)

        spec = model_registry._normalize_spec("k", _spec(wrapper=factory), "m")
        retriever = model_registry.build_retriever(spec, device="cpu")
        assert retriever.model_id == "stub/mean-color"

    def test_keyword_only_factory_called_without_model_id(self):
        def factory(*, device=None):
            return StubRetriever("keyword-only", device=device)

        spec = model_registry._normalize_spec("k", _spec(wrapper=factory), "m")
        retriever = model_registry.build_retriever(spec, device="cpu")
        assert retriever.model_id == "keyword-only"
        assert retriever.init_kwargs == {"device": "cpu"}

    def test_non_callable_wrapper_rejected(self):
        spec = dict(_spec(wrapper="not-a-callable"), env="default")
        with pytest.raises(TypeError, match="non-callable wrapper"):
            model_registry.build_retriever(spec)


# ---------------------------------------------------------------------------
# Nemo ColEmbed module tests: moved to tests/test_nemotron_v2.py with the
# 2026-07-08 Nemotron V2 rewrite (nemo_colembed.py now wraps the 3B V2
# checkpoint on the default stack; the pod-only 1b-v1 guard is gone).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Driver: grids + --plan mode (no GPU, no model construction)
# ---------------------------------------------------------------------------
class TestDriverPlan:
    def test_grid_arithmetic(self, driver):
        assert len(driver.full_grid(False)) == 49  # clean + 12 x 4 (METHODS 4.3)
        assert len(driver.full_grid(True)) == 53  # + dim_scan x 4
        assert len(driver.reduced_grid(False)) == 25  # clean + 12 x {2,4}
        labels = [c.label for c in driver.full_grid(False)]
        assert labels[0] == "clean" and "dim_scan:1" not in labels
        assert "dim_scan:4" in [c.label for c in driver.full_grid(True)]

    def test_conditions_for_honors_per_row_grid(self, driver):
        args = driver.build_parser().parse_args([])
        reduced = driver.conditions_for({"grid": "reduced"}, args)
        assert len(reduced) == 25
        assert len(driver.conditions_for({}, args)) == 49  # grid absent == full
        labels = [c.label for c in reduced]
        assert "clean" in labels and "jpeg_compression:2" in labels
        assert "jpeg_compression:1" not in labels and "jpeg_compression:3" not in labels
        # An explicit --conditions list overrides every row's grid.
        args = driver.build_parser().parse_args(["--conditions", "clean", "defocus_blur:3"])
        assert [c.label for c in driver.conditions_for({"grid": "reduced"}, args)] == [
            "clean", "defocus_blur:3",
        ]

    def test_plan_prints_counts_eta_and_never_loads_models(
        self, driver, monkeypatch, tmp_path, capsys
    ):
        name = _register_module(
            monkeypatch,
            "fake_wrap_plan",
            {
                "stub_row": _spec(wrapper=ExplodingWrapper),
                "ocr_row": _spec(
                    model_id="ocr/tesseract-bm25", wrapper=ExplodingWrapper,
                    grid="reduced", revision=None,
                ),
                "dual_row": _spec(
                    model_id="jinaai/jina-embeddings-v4", wrapper=ExplodingWrapper,
                    embedding_type="dual", modes=["single_vector", "multi_vector"],
                ),
            },
        )
        gate = tmp_path / "gate.json"
        gate.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "model": "stub/mean-color",
                            "status": "ok",
                            "clean": [
                                {"status": "ok", "batch": 8, "pages_per_s": 5.0},
                                {"status": "ok", "batch": 16, "pages_per_s": 6.0},
                                {"status": "oom", "batch": 32},
                            ],
                        },
                        {"model": "broken/model", "status": "failed"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        rc = driver.main(
            [
                "--plan",
                "--wrapper-modules", name,
                "--gate-results", str(gate),
                "--matrices-dir", str(tmp_path / "matrices"),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        # Registry-derived arithmetic (10 HF-backed subsets, export-verified counts).
        assert "6,729" in out  # total unique pages
        assert "329,721" in out  # 6,729 x 49 per full-grid pass
        # Rows, envs, grids, modes.
        assert "stub_row" in out and "ocr_row" in out and "dual_row" in out
        assert "reduced" in out
        assert "multi_vector" in out and "single_vector" in out  # dual expands to 2 units
        # Per-row condition counts (conds column): full grid 49, reduced 25.
        assert "conds" in out
        row_lines = {
            key: next(l for l in out.splitlines() if l.strip().startswith(key))
            for key in ("stub_row", "ocr_row")
        }
        assert " 49 " in row_lines["stub_row"]
        assert " 25 " in row_lines["ocr_row"]
        # ETA sources: measured (best clean batch = 6.0) vs banded vs assumed.
        assert "6.00 (gate-measured)" in out
        assert "3.0-5.5 (band)" in out  # jina band from METHODS 4.3
        assert "band (assumed)" in out  # unknown OCR model_id
        assert "GPU-h" in out

    def test_plan_dim_scan_flag(self, driver, monkeypatch, tmp_path, capsys):
        name = _register_module(
            monkeypatch, "fake_wrap_plan_ds", {"stub_row": _spec(wrapper=ExplodingWrapper)}
        )
        rc = driver.main(
            [
                "--plan", "--dim-scan",
                "--wrapper-modules", name,
                "--gate-results", str(tmp_path / "none.json"),
                "--matrices-dir", str(tmp_path / "matrices"),
            ]
        )
        assert rc == 0
        assert "incl. dim_scan x 4" in capsys.readouterr().out

    def test_plan_missing_wrapper_modules_fail_with_full_list(self, driver, tmp_path):
        with pytest.raises(ModelRegistryError) as excinfo:
            driver.main(
                [
                    "--plan",
                    "--wrapper-modules",
                    "docrobust.retrieval._pending_x",
                    "docrobust.retrieval._pending_y",
                    "--matrices-dir", str(tmp_path / "matrices"),
                ]
            )
        message = str(excinfo.value)
        assert "_pending_x" in message and "_pending_y" in message

    def test_unknown_model_filter_is_usage_error(self, driver, monkeypatch):
        name = _register_module(
            monkeypatch, "fake_wrap_filter", {"stub_row": _spec(wrapper=ExplodingWrapper)}
        )
        with pytest.raises(SystemExit) as excinfo:
            driver.main(["--plan", "--wrapper-modules", name, "--models", "ghost_row"])
        assert excinfo.value.code == driver.EXIT_USAGE

    def test_eval_only_subset_rejected(self, driver, monkeypatch):
        name = _register_module(
            monkeypatch, "fake_wrap_evalonly", {"stub_row": _spec(wrapper=ExplodingWrapper)}
        )
        with pytest.raises(SystemExit) as excinfo:
            driver.main(
                ["--plan", "--wrapper-modules", name, "--subsets", "rvl_cdip"]
            )
        assert excinfo.value.code == driver.EXIT_USAGE


# ---------------------------------------------------------------------------
# Driver: run mode — segment budget, resume, shard consumption
# ---------------------------------------------------------------------------
def _base_args(fake_module: str, corpus_root: Path, out: Path) -> list[str]:
    return [
        "--wrapper-modules", fake_module,
        "--subsets", "shiftproject",
        "--corpus-root", str(corpus_root),
        "--matrices-dir", str(out / "matrices"),
        "--results", str(out / "results.jsonl"),
    ]


class TestUnitFailureContainment:
    """Per-unit crash containment (matrix-w8 incident 2026-07-09): one row
    whose wrapper cannot even be built must not cost the pod every unit that
    comes after it — the run finishes the healthy units and exits 6."""

    def test_crashing_unit_contained_healthy_unit_completes(
        self, driver, monkeypatch, corpus_root, tmp_path, capsys
    ):
        pytest.importorskip("torch")
        name = _register_module(
            monkeypatch, "fake_wrap_contain",
            {
                # dict order = unit order: the bomb runs FIRST, proving the
                # healthy row after it still completes.
                "bomb_row": _spec(wrapper=BombWrapper, model_id="stub/bomb"),
                "good_row": _spec(),
            },
        )
        out = tmp_path / "run"
        args = _base_args(name, corpus_root, out) + ["--conditions", "clean"]
        assert driver.main(args) == driver.EXIT_UNIT_FAILED
        text = capsys.readouterr().out
        assert "UNIT FAILED bomb_row" in text
        assert "1 unit(s) FAILED" in text
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {r["model_id"] for r in rows} == {"stub/mean-color"}
        assert len(list((out / "matrices").rglob("*.npz"))) == 1

    def test_mid_evaluate_crash_does_not_starve_later_units(
        self, driver, monkeypatch, corpus_root, tmp_path, capsys
    ):
        # matrix-w9 p1 regression (2026-07-09): a unit crashing INSIDE
        # evaluate (lazy _load) used to ZERO the segment budget, starving
        # every later unit into repeated zero-row segments and the 3-stall
        # abort. Now the crash charges only freshly-persisted conditions
        # (here: none) and the healthy unit completes in the SAME segment.
        pytest.importorskip("torch")
        name = _register_module(
            monkeypatch, "fake_wrap_mideval",
            {
                "bomb_row": _spec(wrapper=MidEvalBombWrapper, model_id="stub/mid-bomb"),
                "good_row": _spec(),
            },
        )
        out = tmp_path / "run"
        args = _base_args(name, corpus_root, out) + [
            "--conditions", "clean", "--max-conditions", "8",
        ]
        assert driver.main(args) == driver.EXIT_UNIT_FAILED
        text = capsys.readouterr().out
        assert "UNIT FAILED bomb_row" in text
        assert "segment budget exhausted" not in text
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {r["model_id"] for r in rows} == {"stub/mean-color"}

    def test_budget_exhaustion_takes_precedence_over_unit_failure(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        # exit 3 (segment restart) must win: the failed unit re-fails fast on
        # the next segment and the LAST segment reports exit 6.
        pytest.importorskip("torch")
        name = _register_module(
            monkeypatch, "fake_wrap_contain_budget",
            {
                "bomb_row": _spec(wrapper=BombWrapper, model_id="stub/bomb"),
                "good_row": _spec(),
            },
        )
        out = tmp_path / "run"
        args = _base_args(name, corpus_root, out) + [
            "--conditions", "clean", "jpeg_compression:1", "--max-conditions", "1",
        ]
        assert driver.main(args) == driver.EXIT_BUDGET   # budget first
        assert driver.main(args) == driver.EXIT_UNIT_FAILED  # then the bomb
        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert {r["condition"] for r in rows} == {"clean", "jpeg_compression:1"}


class TestDriverRun:
    @pytest.fixture()
    def stub_module(self, monkeypatch):
        return _register_module(
            monkeypatch, "fake_wrap_run", {"stub_row": _spec()}
        )

    def test_segment_budget_exit3_then_resume_to_completion(
        self, driver, stub_module, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        out = tmp_path / "run"
        args = _base_args(stub_module, corpus_root, out) + [
            "--conditions", "clean", "jpeg_compression:1", "defocus_blur:1",
            "--max-conditions", "2",
        ]
        assert driver.main(args) == driver.EXIT_BUDGET
        assert len(list((out / "matrices").rglob("*.npz"))) == 2
        assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 2

        # Restart (same budget): persisted matrices are checkpoints — only the
        # remaining condition is embedded, then the driver reports completion.
        assert driver.main(args) == driver.EXIT_OK
        assert len(list((out / "matrices").rglob("*.npz"))) == 3
        lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3  # no duplicate rows on resume
        assert {json.loads(l)["condition"] for l in lines} == {
            "clean", "jpeg_compression:1", "defocus_blur:1",
        }

    def test_complete_matrix_fast_skips_without_reembedding(
        self, driver, stub_module, corpus_root, tmp_path, capsys
    ):
        pytest.importorskip("torch")
        out = tmp_path / "run"
        args = _base_args(stub_module, corpus_root, out) + [
            "--conditions", "clean", "jpeg_compression:1",
        ]
        assert driver.main(args) == driver.EXIT_OK
        capsys.readouterr()
        assert driver.main(args) == driver.EXIT_OK
        assert "complete (all matrices persisted)" in capsys.readouterr().out
        lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2  # fast-skip appended nothing

    def test_run_mode_honors_per_row_reduced_grid(
        self, driver, monkeypatch, corpus_root, tmp_path, capsys
    ):
        """No --conditions: a grid='reduced' row plans 25 conditions, not 49
        (clean embeds first, then the segment budget stops the run)."""
        pytest.importorskip("torch")
        name = _register_module(
            monkeypatch, "fake_wrap_reduced", {"reduced_row": _spec(grid="reduced")}
        )
        out = tmp_path / "run"
        args = _base_args(name, corpus_root, out) + ["--max-conditions", "1"]
        assert driver.main(args) == driver.EXIT_BUDGET
        assert "25/25 conditions pending" in capsys.readouterr().out
        assert len(list((out / "matrices").rglob("*.npz"))) == 1
        rows = [
            json.loads(l)
            for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert [r["condition"] for r in rows] == ["clean"]

    def test_shard_source_consumed_and_stamped(
        self, driver, stub_module, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        from docrobust.data.build import BuildConfig, build_shard

        shards = tmp_path / "shards"
        images = []
        for image_id in sorted(COLORS):
            with Image.open(corpus_root / "shiftproject" / "pages" / f"{image_id}.png") as img:
                images.append((image_id, img.convert("RGB").copy()))
        build_shard(
            "shiftproject", images, ["jpeg_compression"], [1], shards,
            jpeg_quality=85, config=BuildConfig(min_free_gb=0.0),
        )

        out = tmp_path / "run"
        args = _base_args(stub_module, corpus_root, out) + [
            "--conditions", "clean", "jpeg_compression:1",
            "--shards-dir", str(shards),
        ]
        assert driver.main(args) == driver.EXIT_OK
        rows = [
            json.loads(l)
            for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        by_condition = {r["condition"]: r for r in rows}
        assert by_condition["clean"]["source"] == "clean_corpus"
        assert by_condition["jpeg_compression:1"]["source"] == "shard"
        assert by_condition["jpeg_compression:1"]["shard"]["n_pages"] == 3

    def test_missing_shard_manifest_fails_loudly(
        self, driver, stub_module, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        out = tmp_path / "run"
        args = _base_args(stub_module, corpus_root, out) + [
            "--conditions", "clean", "jpeg_compression:1",
            "--shards-dir", str(tmp_path / "empty_shards"),
        ]
        with pytest.raises(FileNotFoundError, match="manifest"):
            driver.main(args)


# ---------------------------------------------------------------------------
# Driver: OCR pipeline rows (module build hook + per-condition driving)
# ---------------------------------------------------------------------------
class StubOCRRetriever(StubRetriever):
    """OCR-shaped stub: begin_condition registration + call-shape recording."""

    def __init__(self, cache_root, engine):
        super().__init__("stub/ocr-bm25")
        self.cache_root = cache_root
        self.engine = engine
        self.begin_calls: list[tuple] = []
        self.page_call_sizes: list[int] = []

    def begin_condition(self, subset_key, condition, image_ids):
        self.begin_calls.append((subset_key, condition.label, list(image_ids)))

    def embed_pages(self, images, batch_size=4):
        self.page_call_sizes.append(len(images))
        return super().embed_pages(images, batch_size)


def _register_ocr_module(monkeypatch, name: str, created: list):
    module = types.ModuleType(name)
    module.MODEL_SPECS = {
        "ocr_stub": {
            "model_id": "stub/ocr-bm25",
            "wrapper": StubOCRRetriever,  # unused: module build hook takes over
            "embedding_type": "single",
            "revision": None,
            "batch_default": None,  # BM25 contract: whole corpus in ONE call
            "engine": "stubengine",
        }
    }

    def get_engine(engine_name):
        return f"ENGINE:{engine_name}"

    def build_retriever(key, cache_root, engine=None):
        assert key == "ocr_stub"
        retriever = StubOCRRetriever(cache_root, engine)
        created.append(retriever)
        return retriever

    module.get_engine = get_engine
    module.build_retriever = build_retriever
    monkeypatch.setitem(sys.modules, name, module)
    return name


class TestOCRRowDriving:
    def test_unit_list_does_not_expand_premoded_rows(self, driver, monkeypatch):
        """Landed jina convention: mode-specific row keys carry an informational
        modes list — they must NOT expand into one unit per mode."""
        name = _register_module(
            monkeypatch,
            "fake_wrap_premoded",
            {
                "jina_like_multi": _spec(
                    embedding_type="multi", modes=["multi", "single"],
                    encode_group="jina-v4",
                ),
                "true_dual": _spec(embedding_type="dual", modes=["m", "s"]),
            },
        )
        units = driver.unit_list(model_registry.load_specs([name]))
        assert [(k, m) for k, _, m in units] == [
            ("jina_like_multi", None),
            ("true_dual", "m"),
            ("true_dual", "s"),
        ]

    def test_per_condition_driving_ids_and_whole_corpus_batch(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        created: list[StubOCRRetriever] = []
        name = _register_ocr_module(monkeypatch, "fake_wrap_ocr", created)
        out = tmp_path / "run"
        rc = driver.main(
            _base_args(name, corpus_root, out)
            + ["--conditions", "clean", "jpeg_compression:1",
               "--ocr-cache-root", str(tmp_path / "ocr_cache")]
        )
        assert rc == driver.EXIT_OK
        assert len(created) == 1
        retriever = created[0]
        ids = ["page_blue", "page_green", "page_red"]  # sorted page files
        # One begin_condition per evaluate() call, clean first, ids in docid order.
        assert retriever.begin_calls == [
            ("shiftproject", "clean", ids),
            ("shiftproject", "jpeg_compression:1", ids),
        ]
        # batch_default None -> the WHOLE corpus arrives in one embed_pages call.
        assert retriever.page_call_sizes == [3, 3]
        # Default engine policy: non-tesseract engines are cache-only strict.
        assert retriever.engine is None
        assert str(retriever.cache_root).endswith("ocr_cache")
        assert len(list((out / "matrices").rglob("*.npz"))) == 2

    def test_inline_engine_flag_wires_get_engine(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        created: list[StubOCRRetriever] = []
        name = _register_ocr_module(monkeypatch, "fake_wrap_ocr_engine", created)
        rc = driver.main(
            _base_args(name, corpus_root, tmp_path / "run")
            + ["--conditions", "clean", "--ocr-run-engines", "stubengine"]
        )
        assert rc == driver.EXIT_OK
        assert created[0].engine == "ENGINE:stubengine"

    def test_ocr_rows_respect_segment_budget(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        created: list[StubOCRRetriever] = []
        name = _register_ocr_module(monkeypatch, "fake_wrap_ocr_budget", created)
        out = tmp_path / "run"
        args = _base_args(name, corpus_root, out) + [
            "--conditions", "clean", "jpeg_compression:1", "defocus_blur:1",
            "--max-conditions", "1",
        ]
        assert driver.main(args) == driver.EXIT_BUDGET
        assert len(created[0].begin_calls) == 1  # clean only
        assert len(list((out / "matrices").rglob("*.npz"))) == 1
        # Restart resumes past the persisted clean matrix.
        assert driver.main(args) == driver.EXIT_BUDGET
        assert driver.main(args) == driver.EXIT_OK
        assert len(list((out / "matrices").rglob("*.npz"))) == 3


# ---------------------------------------------------------------------------
# Driver: encode-group dual-write (runner.evaluate_group; probe-based)
# ---------------------------------------------------------------------------
def _register_group_module(monkeypatch, name: str, loader_calls: list):
    """Two rows sharing an encode group + the shared-views loader contract
    (spec 'group_loader' naming a module attribute; runner docstring)."""
    module = types.ModuleType(name)

    def load_stub_group_dual(**kwargs):
        loader_calls.append(dict(kwargs))
        return {
            "grp_a": StubRetriever("stub/group#a"),
            "grp_b": StubRetriever("stub/group#b"),
        }

    common = dict(
        wrapper=ExplodingWrapper,  # loader builds the views; row factory must not run
        embedding_type="single",
        revision="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        batch_default=4,
        encode_group="stub-group",
    )
    module.MODEL_SPECS = {
        "grp_a": {"model_id": "stub/group#a", "group_loader": "load_stub_group_dual", **common},
        "grp_b": {"model_id": "stub/group#b", **common},
    }
    module.load_stub_group_dual = load_stub_group_dual
    monkeypatch.setitem(sys.modules, name, module)
    return name


class TestEncodeGroups:
    """The dual-write group capability landed in runner.evaluate_group; the
    driver PROBES for it instead of assuming it. Both probe branches are
    pinned by monkeypatching the runner module, so these stay green
    independent of the runner file's state."""

    @pytest.fixture()
    def grouped_module(self, monkeypatch):
        return _register_module(
            monkeypatch,
            "fake_wrap_grouped",
            {
                "jina_multi": _spec(
                    model_id="jinaai/jina-embeddings-v4#multi", wrapper=ExplodingWrapper,
                    embedding_type="multi", encode_group="jina-v4", grid="reduced",
                ),
                "jina_single": _spec(
                    model_id="jinaai/jina-embeddings-v4#single", wrapper=ExplodingWrapper,
                    encode_group="jina-v4", grid="reduced",
                ),
            },
        )

    @pytest.fixture()
    def runner_mod(self):
        pytest.importorskip("torch")
        import docrobust.retrieval.runner as runner_mod

        return runner_mod

    def test_plan_notes_api_not_landed_with_saving(
        self, driver, grouped_module, runner_mod, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.delattr(runner_mod, driver.GROUP_EVALUATE_API, raising=False)
        rc = driver.main(
            [
                "--plan",
                "--wrapper-modules", grouped_module,
                "--gate-results", str(tmp_path / "none.json"),
                "--matrices-dir", str(tmp_path / "matrices"),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "encode groups ['jina-v4']" in out
        assert "NOT landed" in out
        # Shared-pass saving respects the per-row grid: 6,729 pages x the 25
        # reduced-grid conditions the second grouped unit would re-embed.
        assert "168,225" in out

    def test_plan_notes_api_landed_with_saving_and_adjusted_totals(
        self, driver, grouped_module, runner_mod, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.setattr(
            runner_mod, driver.GROUP_EVALUATE_API, lambda *a, **k: None, raising=False
        )
        rc = driver.main(
            [
                "--plan",
                "--wrapper-modules", grouped_module,
                "--gate-results", str(tmp_path / "none.json"),
                "--matrices-dir", str(tmp_path / "matrices"),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "dual-write LANDED" in out and "--encode-groups" in out
        assert "168,225" in out and "adjusted totals" in out and "GPU-h)" in out

    def test_run_flag_fails_cleanly_when_api_absent(
        self, driver, grouped_module, runner_mod, monkeypatch, corpus_root, tmp_path, capsys
    ):
        monkeypatch.delattr(runner_mod, driver.GROUP_EVALUATE_API, raising=False)
        rc = driver.main(
            _base_args(grouped_module, corpus_root, tmp_path / "run")
            + ["--conditions", "clean", "--encode-groups"]
        )
        # Clean refusal BEFORE any model build (ExplodingWrapper untouched).
        assert rc == driver.EXIT_USAGE
        err = capsys.readouterr().err
        assert "has not landed yet" in err and "--encode-groups" in err

    def test_group_run_shared_pass_dual_write(
        self, driver, monkeypatch, corpus_root, tmp_path, capsys
    ):
        pytest.importorskip("torch")
        loader_calls: list = []
        name = _register_group_module(monkeypatch, "fake_wrap_group_run", loader_calls)
        out_dir = tmp_path / "run"
        rc = driver.main(
            _base_args(name, corpus_root, out_dir)
            + ["--conditions", "clean", "jpeg_compression:1", "--encode-groups"]
        )
        assert rc == driver.EXIT_OK
        assert len(loader_calls) == 1  # ONE shared build for the whole group
        assert "group stub-group (grp_a, grp_b)" in capsys.readouterr().out
        # 2 rows x 2 conditions, each row under its own matrices tree.
        assert len(list((out_dir / "matrices").rglob("*.npz"))) == 4
        rows = [
            json.loads(l)
            for l in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 4
        assert {r["model_id"] for r in rows} == {"stub/group#a", "stub/group#b"}
        # Dual-write provenance: every fresh row records its encode partner.
        partners = {r["model_id"]: r.get("shared_encode_with") for r in rows}
        assert partners["stub/group#a"] == ["stub/group#b"]
        assert partners["stub/group#b"] == ["stub/group#a"]

    def test_group_budget_counts_shared_passes_not_matrices(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        loader_calls: list = []
        name = _register_group_module(monkeypatch, "fake_wrap_group_budget", loader_calls)
        out_dir = tmp_path / "run"
        args = _base_args(name, corpus_root, out_dir) + [
            "--conditions", "clean", "jpeg_compression:1", "defocus_blur:1",
            "--encode-groups", "--max-conditions", "2",
        ]
        # Budget 2 buys TWO shared passes (clean + jpeg = 4 matrices); counting
        # per matrix would have stopped after clean (2 matrices).
        assert driver.main(args) == driver.EXIT_BUDGET
        assert len(list((out_dir / "matrices").rglob("*.npz"))) == 4
        # Restart resumes past the persisted passes and completes.
        assert driver.main(args) == driver.EXIT_OK
        assert len(list((out_dir / "matrices").rglob("*.npz"))) == 6
        lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 6  # no duplicate rows on resume

    def test_group_grid_mismatch_is_usage_error(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        pytest.importorskip("torch")
        loader_calls: list = []
        name = _register_group_module(monkeypatch, "fake_wrap_group_grids", loader_calls)
        sys.modules[name].MODEL_SPECS["grp_b"]["grid"] = "reduced"  # grp_a stays full
        with pytest.raises(SystemExit) as excinfo:
            driver.main(
                _base_args(name, corpus_root, tmp_path / "run") + ["--encode-groups"]
            )
        assert excinfo.value.code == driver.EXIT_USAGE
        assert loader_calls == []  # refused before building any view

    def test_real_jina_rows_resolve_conventional_loader(self, driver):
        pytest.importorskip("torch")
        specs = model_registry.load_specs(["docrobust.retrieval.multi_vector_v2"])
        members = [
            (k, s, None) for k, s in specs.items() if s.get("encode_group") == "jina-v4"
        ]
        assert len(members) == 2
        from docrobust.retrieval.multi_vector_v2 import load_jina_v4_dual

        assert driver._resolve_group_loader("jina-v4", members) is load_jina_v4_dual

    def test_flag_is_noop_without_grouped_rows(
        self, driver, monkeypatch, corpus_root, tmp_path, capsys
    ):
        pytest.importorskip("torch")
        name = _register_module(monkeypatch, "fake_wrap_ungrouped", {"stub_row": _spec()})
        out_dir = tmp_path / "run"
        rc = driver.main(
            _base_args(name, corpus_root, out_dir)
            + ["--conditions", "clean", "--encode-groups"]
        )
        assert rc == driver.EXIT_OK
        assert "nothing to group" in capsys.readouterr().out
        assert len(list((out_dir / "matrices").rglob("*.npz"))) == 1


# ---------------------------------------------------------------------------
# Driver: nemo-legacy python-override routing tests DELETED 2026-07-08. The
# registry now rejects env="nemo-legacy" outright (see
# test_invalid_specs_rejected above), so the routed-spec fixtures cannot be
# built at all; the dead machinery in scripts/run_matrix.py was deleted with
# them. Git history preserves TestNemoRouting and the routing itself.
# ---------------------------------------------------------------------------
class TestEnvRoutingDeleted:
    def test_python_override_machinery_deleted(self, driver):
        """The CLI hooks are gone (unknown args now fail parsing) and every
        selected row runs in-process."""
        parser = driver.build_parser()
        for dead_flag in (["--python-override", "py"], ["--no-reexec"]):
            with pytest.raises(SystemExit):
                parser.parse_args(["--plan", *dead_flag])
        assert not hasattr(driver, "_forward_args")

    def test_all_rows_run_in_process(self, driver, monkeypatch, corpus_root, tmp_path):
        """A default-env row embeds in THIS process - no subprocess spawns
        (the driver no longer even imports subprocess)."""
        pytest.importorskip("torch")
        name = _register_module(monkeypatch, "fake_wrap_inproc", {"stub_row": _spec()})
        out = tmp_path / "run"
        rc = driver.main(_base_args(name, corpus_root, out) + ["--conditions", "clean"])
        assert rc == driver.EXIT_OK
        assert len(list((out / "matrices").rglob("*.npz"))) == 1
        assert not hasattr(driver, "subprocess")
