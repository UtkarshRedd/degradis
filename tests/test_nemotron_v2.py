"""Tests for the Nemotron ColEmbed V2 wrapper (nemo_colembed.py, 2026-07-08
rewrite) and the nemo-legacy retirement.

CI-path tests use no GPU, no network, no model downloads: the MODEL_SPECS
contract for the two rows the swap added (nemotron_colembed_3b_v2 here,
tomoro_colqwen3_8b's registry view cross-checked here too), retired-row
absence across the FULL registry, the env='nemo-legacy' rejection, the
card-output normalization (padded 3-D -> trimmed per-item fp16), the pure
equivalence-check logic with stub tensors, and the pod entry-point CLI wiring.

@slow: CPU bf16 forward smoke on 2 tiny pages (bf16 weights ~8.8 GB > the
local 8 GB card; full GPU validation deferred to matrix ramp-up on the pod),
including a micro run of the BLOCKING get_scores-vs-score_maxsim equivalence
check (the real ~8-page gate runs pod-side:
python -m docrobust.retrieval.nemo_colembed --pages-dir <corpus>/pages).
"""

from __future__ import annotations

# IMPORT ORDER MATTERS (Windows, found empirically 2026-07-02): importing cv2
# AFTER torch hard-crashes the interpreter during pytest collection; matrices
# pulls cv2 in first (same convention as test_multi_vector_v2.py).
from docrobust.retrieval import matrices as _mat  # noqa: F401, I001  (cv2 before torch)

import numpy as np
import pytest
import torch

from docrobust.retrieval import models as model_registry
from docrobust.retrieval import nemo_colembed as nc
from docrobust.retrieval.base import Retriever, score_matrix
from docrobust.retrieval.models import ModelRegistryError

HEX40 = set("0123456789abcdef")


# ---------------------------------------------------------------------------
# MODEL_SPECS contract (driver convention) + registry view
# ---------------------------------------------------------------------------
class TestNemotronSpec:
    def test_module_exports_exactly_the_swap_row(self):
        assert set(nc.MODEL_SPECS) == {"nemotron_colembed_3b_v2"}

    def test_spec_shape(self):
        spec = nc.MODEL_SPECS["nemotron_colembed_3b_v2"]
        assert spec["model_id"] == "nvidia/llama-nemotron-colembed-vl-3b-v2"
        assert spec["wrapper"] is nc.NemotronColEmbedRetriever
        assert spec["embedding_type"] == "multi"
        assert spec["env"] == "default"  # modern stack: NO isolated venv
        assert spec["grid"] == "reduced"  # approved cost trim: 250-cell store row
        assert spec["batch_default"] == 4
        assert spec["revision"] == nc.REVISION
        assert len(spec["revision"]) == 40 and set(spec["revision"]) <= HEX40
        # NC license: evaluation-only usage must be spelled out on the row.
        note = spec["license_note"]
        assert "Non-Commercial" in note and "NO fine-tuning" in note

    def test_blocking_equivalence_note_survives_the_swap(self):
        """The pre-matrix gate travels WITH the spec so the driver/plan output
        keeps showing it: get_scores vs score_maxsim on ~8 pages, exit 5."""
        note = nc.MODEL_SPECS["nemotron_colembed_3b_v2"]["blocking_note"]
        assert "BLOCKING" in note
        assert "get_scores" in note and "score_maxsim" in note
        assert "8" in note  # ~8 pages contract
        assert "python -m docrobust.retrieval.nemo_colembed" in note

    def test_registry_normalizes_the_row(self):
        specs = model_registry.load_specs(["docrobust.retrieval.nemo_colembed"])
        spec = specs["nemotron_colembed_3b_v2"]
        assert spec["env"] == "default"
        assert spec["grid"] == "reduced"
        assert model_registry.env_of(
            "nemotron_colembed_3b_v2", ["docrobust.retrieval.nemo_colembed"]
        ) == "default"
        assert model_registry.expected_scoring(spec) == "maxsim"


class TestRetirement:
    """nemo_colembed_1b (transformers==4.49-pinned, load-failed on the pod —
    results/pod_validation.json) is GONE, and with it the nemo-legacy env."""

    def test_retired_row_absent_from_the_full_registry(self):
        specs = model_registry.load_specs()
        assert "nemo_colembed_1b" not in specs
        model_ids = {s["model_id"] for s in specs.values()}
        assert "nvidia/llama-nemoretriever-colembed-1b-v1" not in model_ids
        # ... and the replacement + appendix anchor both landed.
        assert "nemotron_colembed_3b_v2" in specs
        assert "tomoro_colqwen3_8b" in specs

    def test_environment_roster(self):
        # Single-env from the 2026-07-08 nemo-legacy retirement until
        # 2026-07-09, when legacy4x was added for the 4.57-era remote-code
        # rows (jina pair + tomoro; transformers-5 breakage). NEMOTRON stays
        # default-env — its retirement contract is unchanged.
        assert model_registry.ENVS == ("default", "legacy4x")
        specs = model_registry.load_specs()
        assert {s["env"] for s in specs.values()} == {"default", "legacy4x"}
        assert specs["nemotron_colembed_3b_v2"]["env"] == "default"

    def test_nemo_legacy_env_now_rejected(self):
        with pytest.raises(ModelRegistryError, match="env"):
            model_registry._normalize_spec(
                "ghost_row",
                {
                    "model_id": "org/ghost",
                    "wrapper": lambda: None,
                    "embedding_type": "multi",
                    "env": "nemo-legacy",
                },
                "test_module",
            )

    def test_both_new_rows_registry_contract(self):
        """Task contract for BOTH swap rows: pins, envs, grids, roles.

        tomoro moved to env=legacy4x 2026-07-09 (its 4.57-era remote code
        cannot import under the pinned transformers 5.12.1); nemotron stays
        default-env.
        """
        specs = model_registry.load_specs()
        nemotron, tomoro = specs["nemotron_colembed_3b_v2"], specs["tomoro_colqwen3_8b"]
        for spec in (nemotron, tomoro):
            assert len(spec["revision"]) == 40 and set(spec["revision"]) <= HEX40
        assert nemotron["env"] == "default"
        assert tomoro["env"] == "legacy4x"
        # Both swap rows run the reduced grid (nemotron: approved cost trim,
        # 250 cells in the frozen store; tomoro: appendix scope).
        assert nemotron["grid"] == "reduced" and "role" not in nemotron
        assert tomoro["grid"] == "reduced" and tomoro["role"] == "appendix_anchor"
        assert nemotron["batch_default"] == 4 and tomoro["batch_default"] == 2


# ---------------------------------------------------------------------------
# Retriever protocol (no model load)
# ---------------------------------------------------------------------------
class TestProtocol:
    def test_protocol_and_defaults(self):
        r = nc.NemotronColEmbedRetriever()
        assert isinstance(r, Retriever)
        assert r.scoring == "maxsim"
        assert r.model_id == nc.MODEL_ID
        assert r.revision == nc.REVISION
        assert r.loaded_revision == nc.REVISION  # pre-load provenance
        assert r._model is None  # lazy: nothing loaded at construction


# ---------------------------------------------------------------------------
# _load() failure diagnostics (no model load; from_pretrained is stubbed)
# ---------------------------------------------------------------------------
class TestLoadBackendErrors:
    def test_backend_errors_attached_when_all_backends_fail(self, monkeypatch):
        """When every attention backend fails, the RuntimeError must carry a
        ``backend_errors`` {backend: exception} dict — pod_validate.sh's
        failure_details reads it (off the error or its __cause__) to persist
        every backend's traceback; the W5' run lost all but the last one."""
        transformers = pytest.importorskip("transformers")
        from docrobust.retrieval import multi_vector_v2 as mv2

        monkeypatch.setattr(
            mv2, "_resolve_snapshot", lambda model_id, revision: "/stub/snapshot"
        )
        raised: dict[str, Exception] = {}

        def boom(src, **kwargs):
            exc = ValueError(f"{kwargs['attn_implementation']} unavailable")
            raised[kwargs["attn_implementation"]] = exc
            raise exc

        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", boom)
        r = nc.NemotronColEmbedRetriever(device="cpu")
        with pytest.raises(RuntimeError, match="any attention backend") as excinfo:
            r._load()
        err = excinfo.value
        assert err.backend_errors == raised
        assert list(err.backend_errors) == ["flash_attention_2", "sdpa", "eager"]
        # chained __cause__ stays the LAST backend's exception, as before
        assert err.__cause__ is raised["eager"]
        assert r._model is None  # still unloaded; a later _load() retries


# ---------------------------------------------------------------------------
# Card-output normalization (padded 3-D -> per-item trimmed fp16 CPU)
# ---------------------------------------------------------------------------
class TestNormalize:
    def test_trailing_zero_pad_rows_trimmed(self):
        padded = torch.zeros((2, 5, 3))
        padded[0, :2] = 1.0  # item 0: 2 real rows (right-padded)
        padded[1, :4] = 2.0  # item 1: 4 real rows
        items = nc.NemotronColEmbedRetriever._normalize(padded)
        assert [tuple(t.shape) for t in items] == [(2, 3), (4, 3)]
        assert all(t.dtype == torch.float16 and t.device.type == "cpu" for t in items)

    def test_leading_zero_pad_rows_trimmed(self):
        # Left-padded batches must trim too (padding side is a tokenizer detail).
        padded = torch.zeros((1, 5, 3))
        padded[0, 3:] = 1.0
        items = nc.NemotronColEmbedRetriever._normalize(padded)
        assert [tuple(t.shape) for t in items] == [(2, 3)]

    def test_interior_zero_rows_kept(self):
        padded = torch.zeros((1, 5, 3))
        padded[0, 0] = 1.0
        padded[0, 4] = 1.0  # zeros at rows 1-3 are interior: keep them
        items = nc.NemotronColEmbedRetriever._normalize(padded)
        assert [tuple(t.shape) for t in items] == [(5, 3)]

    def test_all_zero_item_kept_whole(self):
        items = nc.NemotronColEmbedRetriever._normalize(torch.zeros((1, 4, 3)))
        assert [tuple(t.shape) for t in items] == [(4, 3)]

    def test_list_and_degenerate_2d_inputs(self):
        listed = nc.NemotronColEmbedRetriever._normalize(
            [torch.ones(3, 4), torch.ones(1, 4)]
        )
        assert [tuple(t.shape) for t in listed] == [(3, 4), (1, 4)]
        single = nc.NemotronColEmbedRetriever._normalize(torch.ones(2, 4))
        assert [tuple(t.shape) for t in single] == [(1, 4), (1, 4)]

    def test_bad_inputs_rejected(self):
        with pytest.raises(ValueError, match="ndim"):
            nc.NemotronColEmbedRetriever._normalize(torch.ones(2, 2, 2, 2))
        with pytest.raises(TypeError, match="output type"):
            nc.NemotronColEmbedRetriever._normalize("not a tensor")


# ---------------------------------------------------------------------------
# BLOCKING equivalence check: pure comparison logic with stub tensors
# ---------------------------------------------------------------------------
class TestScoresEquivalent:
    REF = torch.tensor([[10.0, 2.0], [0.5, 7.0]])

    def test_identical_passes_with_zero_diff(self):
        out = nc.scores_equivalent(self.REF, self.REF.clone())
        assert out["passed"] is True
        assert out["max_rel_diff"] == 0.0
        assert out["tolerance"] == nc.EQUIVALENCE_TOLERANCE

    def test_within_tolerance_passes(self):
        ours = self.REF + 1e-4 * self.REF  # 1e-4 relative everywhere
        assert nc.scores_equivalent(self.REF, ours)["passed"] is True

    def test_beyond_tolerance_fails(self):
        ours = self.REF.clone()
        ours[0, 0] += 0.5  # 5e-2 relative on a score of 10
        out = nc.scores_equivalent(self.REF, ours)
        assert out["passed"] is False
        assert out["max_rel_diff"] == pytest.approx(0.05, rel=1e-3)

    def test_relative_floor_protects_near_zero_scores(self):
        # |ref|=1e-4 with an 1e-4 absolute diff is NOT a 100% relative error:
        # the max(|ref|, 1) floor keeps tiny scores from dominating the gate.
        ref = torch.tensor([[1e-4]])
        ours = torch.tensor([[2e-4]])
        out = nc.scores_equivalent(ref, ours)
        assert out["passed"] is True
        assert out["max_rel_diff"] == pytest.approx(1e-4, rel=1e-2)

    def test_shape_mismatch_is_a_hard_fail(self):
        out = nc.scores_equivalent(self.REF, torch.ones(2, 3))
        assert out["passed"] is False and "shape mismatch" in out["error"]
        assert out["reference_shape"] == [2, 2] and out["ours_shape"] == [2, 3]

    def test_non_finite_is_a_hard_fail(self):
        bad = self.REF.clone()
        bad[1, 1] = float("nan")
        assert nc.scores_equivalent(self.REF, bad)["passed"] is False
        assert nc.scores_equivalent(bad, self.REF)["passed"] is False

    def test_empty_is_a_hard_fail(self):
        out = nc.scores_equivalent(torch.zeros(0, 2), torch.zeros(0, 2))
        assert out["passed"] is False and "empty" in out["error"]

    def test_accepts_lists_and_numpy(self):
        out = nc.scores_equivalent([[1.0, 2.0]], np.array([[1.0, 2.0]]))
        assert out["passed"] is True

    def test_custom_tolerance_respected(self):
        ours = self.REF * 1.02  # 2% off
        assert nc.scores_equivalent(self.REF, ours, tolerance=1e-3)["passed"] is False
        assert nc.scores_equivalent(self.REF, ours, tolerance=5e-2)["passed"] is True

    def test_result_is_json_serializable(self):
        import json

        json.dumps(nc.scores_equivalent(self.REF, self.REF))


# ---------------------------------------------------------------------------
# Pod entry point (CLI wiring; no model load)
# ---------------------------------------------------------------------------
class TestCli:
    def test_defaults_match_the_pod_contract(self):
        args = nc.build_arg_parser().parse_args([])
        assert args.n_pages == 8  # ~8 pages per the blocking contract
        assert args.tolerance == nc.EQUIVALENCE_TOLERANCE == 1e-3
        assert args.pages_dir is None
        assert len(args.queries) == 4
        assert args.batch_size == 4

    def test_exit_code_contract(self, monkeypatch, capsys):
        # 0 on pass, 5 on failure = validate_pod.py REMOTE_RC_EQUIVALENCE_FAILED.
        assert nc.EXIT_EQUIVALENCE_FAILED == 5
        results = iter([{"passed": True, "max_rel_diff": 0.0}, {"passed": False}])
        monkeypatch.setattr(
            nc, "run_equivalence_check", lambda *a, **k: next(results)
        )
        monkeypatch.setattr(nc, "_synthetic_pages", lambda n: [None] * n)
        assert nc.main(["--n-pages", "2"]) == 0
        assert nc.main(["--n-pages", "2"]) == 5
        capsys.readouterr()

    def test_json_out_written(self, monkeypatch, tmp_path, capsys):
        import json

        monkeypatch.setattr(
            nc, "run_equivalence_check",
            lambda *a, **k: {"passed": True, "max_rel_diff": 0.0},
        )
        monkeypatch.setattr(nc, "_synthetic_pages", lambda n: [None] * n)
        out = tmp_path / "eq" / "result.json"
        assert nc.main(["--json-out", str(out)]) == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["passed"] is True
        assert payload["pages_source"] == "synthetic"
        capsys.readouterr()

    def test_pages_dir_loading(self, tmp_path):
        from PIL import Image

        pages_dir = tmp_path / "pages"
        pages_dir.mkdir()
        for name in ("b", "a", "c"):
            Image.new("RGB", (8, 8), (255, 0, 0)).save(pages_dir / f"{name}.png")
        pages = nc._load_pages(str(pages_dir), 2)
        assert len(pages) == 2
        with pytest.raises(SystemExit, match="only 3 page images"):
            nc._load_pages(str(pages_dir), 5)

    def test_synthetic_pages_deterministic(self):
        a, b = nc._synthetic_pages(2), nc._synthetic_pages(2)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        assert a[0].shape == (448, 448, 3) and a[0].dtype == np.uint8


# ---------------------------------------------------------------------------
# @slow: real checkpoint CPU smoke (GPU validation is pod-side by design)
# ---------------------------------------------------------------------------
def _tiny_pages(n=2, size=(64, 64)):
    rng = np.random.default_rng(0)
    pages = [np.full((*size, 3), 255, dtype=np.uint8)]
    while len(pages) < n:
        pages.append(rng.integers(0, 255, size=(*size, 3), dtype=np.uint8))
    return pages[:n]


@pytest.mark.slow
def test_nemotron_cpu_smoke_and_micro_equivalence():
    """Local validation per the swap task: CPU bf16 forward on 2 tiny pages
    (bf16 weights ~8.8 GB > the local 8 GB card), asserting shapes/finite
    scores, plus a micro (2-page) run of the blocking equivalence check. The
    REAL gate is pod-side on ~8 registry pages at tolerance 1e-3; the micro
    run here bounds the divergence loosely (fp16 storage round-trip on CPU
    bf16 forwards) and proves the plumbing end to end.
    """
    pytest.importorskip("transformers")
    retriever = nc.NemotronColEmbedRetriever(device="cpu", dtype=torch.bfloat16)

    queries = retriever.embed_queries(["total revenue 2023", "solar diagram"], batch_size=1)
    docs = retriever.embed_pages(_tiny_pages(2), batch_size=1)
    # 3072-dim per-token embeddings (Llama-3.2-3B hidden size), trimmed + fp16.
    assert all(t.ndim == 2 and t.shape[1] == 3072 for t in queries + docs)
    assert all(t.dtype == torch.float16 and t.device.type == "cpu" for t in queries + docs)
    assert all(t.shape[0] >= 1 for t in queries + docs)

    scores = score_matrix(queries, docs, retriever.scoring, device="cpu")
    assert scores.shape == (2, 2) and bool(torch.isfinite(scores).all())

    result = nc.run_equivalence_check(
        ["total revenue 2023", "solar diagram"], _tiny_pages(2),
        retriever=retriever, tolerance=1e-2, batch_size=1,
    )
    assert "error" not in result, result
    assert result["passed"] is True, result
    assert result["n_pages"] == 2 and result["n_queries"] == 2
    assert result["revision"] == nc.REVISION
