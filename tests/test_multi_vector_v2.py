"""Tests for the matrix-v2 wrappers (multi_vector_v2) + colpali-family specs.

CI-path tests use no GPU, no network, and no model downloads: MODEL_SPECS
schema/coverage checks, Retriever-protocol conformance of the lazy wrappers,
the jina one-pass dual cache (with a stubbed encoder), content fingerprints,
pad-trimming, and the adapter-key remapping that guards against the silent
LoRA-drop found on transformers 5.12.1.

@slow tests load the real checkpoints (locally validated 2026-07-02):
- ColModernVBERT: FULL local GPU smoke (250 M) on 4 pages + 2 queries via the
  colpali-engine 0.3.17 in-tree path (empirical answer to the in-tree vs
  unmerged-branch question: in-tree WORKS on transformers 5.12.1).
- ColPali v1.3: GPU attempt at batch 1 with CPU fallback on OOM.
- jina-embeddings-v4: dual-mode one-pass smoke (GPU with driver paging on the
  local 8 GB card; full-speed on the pod).
- Ops-Colqwen3-4B: CPU bf16 forward locally (bf16 weights ~8.9 GB > 8 GB VRAM);
  GPU on the pod. Cross-checks score_maxsim against the checkpoint's own
  reference scorer.
- tomoro-colqwen3-embed-8b (appendix anchor, added 2026-07-08): CPU bf16
  forward smoke on 2 tiny pages (bf16 weights ~18 GB >> 8 GB VRAM); full GPU
  validation deferred to matrix ramp-up on the pod. Cross-checks score_maxsim
  against the checkpoint's processor.score_multi_vector.
"""

from __future__ import annotations

import json
from pathlib import Path

# IMPORT ORDER MATTERS (Windows, found empirically 2026-07-02): matrices pulls
# docrobust.corruptions.base -> cv2, and importing cv2 AFTER torch hard-crashes
# the interpreter (segfault, native OpenMP clash) during pytest collection.
# cv2 first is safe — test_retrieval.py relies on the same order.
from docrobust.retrieval import matrices as mat  # noqa: I001  (must precede torch)
from docrobust.retrieval.matrices import CLEAN, Condition, model_slug

import numpy as np
import pytest
import torch
from PIL import Image

from docrobust.retrieval import colpali_family, multi_vector_v2 as mv2
from docrobust.retrieval.base import Retriever, score_matrix
from docrobust.retrieval.colpali_family import remap_adapter_key, resolve_family

SPEC_MODULES = {
    "colpali_family": colpali_family.MODEL_SPECS,
    "multi_vector_v2": mv2.MODEL_SPECS,
}
HEX40 = set("0123456789abcdef")


# ---------------------------------------------------------------------------
# MODEL_SPECS convention (driver contract)
# ---------------------------------------------------------------------------
class TestModelSpecs:
    REQUIRED = {
        "model_id", "wrapper", "embedding_type", "revision",
        "batch_default", "vram_note", "license_note", "env",
    }

    @pytest.mark.parametrize("module_name", sorted(SPEC_MODULES))
    def test_schema(self, module_name):
        specs = SPEC_MODULES[module_name]
        assert specs, f"{module_name}.MODEL_SPECS is empty"
        for key, spec in specs.items():
            missing = self.REQUIRED - set(spec)
            assert not missing, f"{module_name}[{key}] missing fields {missing}"
            assert callable(spec["wrapper"]), (module_name, key)
            assert spec["embedding_type"] in ("multi", "single"), (module_name, key)
            # Two environments since 2026-07-09: "default" (pinned 5.12.1) and
            # "legacy4x" (isolated 4.57.3 for the 4.57-era remote-code rows).
            assert spec["env"] in ("default", "legacy4x"), (module_name, key)
            assert isinstance(spec["batch_default"], int) and spec["batch_default"] > 0
            rev = spec["revision"]
            assert len(rev) == 40 and set(rev) <= HEX40, f"{key}: revision not a full sha"
            assert spec["model_id"].count("/") == 1, (module_name, key)

    def test_result_row_keys_unique_across_modules(self):
        seen: dict[str, str] = {}
        for module_name, specs in SPEC_MODULES.items():
            for key in specs:
                assert key not in seen, f"{key} in both {seen[key]} and {module_name}"
                seen[key] = module_name

    def test_colpali_family_covers_matrix_v2_rows_1_to_4(self):
        specs = colpali_family.MODEL_SPECS
        expected = {
            "colpali-v1.3": "vidore/colpali-v1.3",
            "colqwen2": "vidore/colqwen2-v1.0",
            "colqwen2.5": "vidore/colqwen2.5-v0.2",
            "colmodernvbert": "ModernVBERT/colmodernvbert",
        }
        assert {k: v["model_id"] for k, v in specs.items()} == expected
        for key, spec in specs.items():
            # All four are PEFT adapter repos: the base pin is part of provenance.
            assert len(spec["base_revision"]) == 40, key
            assert spec["base_model_id"].count("/") == 1, key
            resolve_family(spec["model_id"])  # must map to a colpali-engine class
            retriever = spec["wrapper"]()
            assert retriever.revision == spec["revision"]
            assert retriever.base_revision == spec["base_revision"]
            assert retriever.scoring == "maxsim"

    def test_multi_vector_v2_rows(self):
        specs = mv2.MODEL_SPECS
        assert set(specs) == {
            "jina-v4-multi", "jina-v4-single", "ops-colqwen3", "tomoro_colqwen3_8b",
        }
        assert specs["jina-v4-multi"]["embedding_type"] == "multi"
        assert specs["jina-v4-single"]["embedding_type"] == "single"
        # The dual rows must be recognizable as one encode pass for the driver.
        assert (
            specs["jina-v4-multi"]["encode_group"]
            == specs["jina-v4-single"]["encode_group"]
            == "jina-v4"
        )
        assert specs["jina-v4-multi"]["model_id"] == specs["jina-v4-single"]["model_id"]
        # ... and buildable as ONE shared wrapper: group_loader is the driver's
        # entry point for runner.evaluate_group (dual-write, one pass per condition).
        assert specs["jina-v4-multi"]["group_loader"] is mv2.load_jina_v4_dual
        assert specs["jina-v4-single"]["group_loader"] is mv2.load_jina_v4_dual
        assert "group_loader" not in specs["ops-colqwen3"]  # standalone row
        assert specs["ops-colqwen3"]["embedding_type"] == "multi"

    def test_tomoro_appendix_anchor_row(self):
        """The 2026-07-08 appendix anchor: reduced grid + role flag + Apache pin."""
        spec = mv2.MODEL_SPECS["tomoro_colqwen3_8b"]
        assert spec["model_id"] == "TomoroAI/tomoro-colqwen3-embed-8b"
        assert spec["wrapper"] is mv2.TomoroColQwen3Retriever
        assert spec["embedding_type"] == "multi"
        # 4.57-era remote code: cannot import under the pinned transformers
        # 5.12.1 -> isolated legacy venv (2026-07-09).
        assert spec["env"] == "legacy4x"
        assert spec["grid"] == "reduced"  # clean + 12 x {2,4} = 25 conditions
        assert spec["role"] == "appendix_anchor"
        assert spec["batch_default"] == 2
        assert spec["revision"] == mv2.TOMORO_COLQWEN3_REVISION
        assert "Apache-2.0" in spec["license_note"]
        assert "group_loader" not in spec and "encode_group" not in spec  # standalone

    def test_load_jina_v4_dual_returns_both_rows_lazily(self):
        views = mv2.load_jina_v4_dual()
        assert set(views) == {"jina-v4-multi", "jina-v4-single"}
        assert views["jina-v4-multi"]._owner is views["jina-v4-single"]._owner
        assert views["jina-v4-multi"]._owner._model is None  # nothing loaded


# ---------------------------------------------------------------------------
# Retriever protocol + view identities (no model load)
# ---------------------------------------------------------------------------
class TestJinaViews:
    def test_views_satisfy_protocol(self):
        wrapper = mv2.JinaEmbeddingsV4Wrapper(device="cpu")
        assert isinstance(wrapper.multi, Retriever)
        assert isinstance(wrapper.single, Retriever)
        assert wrapper.multi.scoring == "maxsim"
        assert wrapper.single.scoring == "dot"

    def test_view_model_ids_slug_to_distinct_matrix_dirs(self):
        wrapper = mv2.JinaEmbeddingsV4Wrapper(device="cpu")
        slugs = {model_slug(wrapper.multi.model_id), model_slug(wrapper.single.model_id)}
        assert len(slugs) == 2  # two result rows -> two matrices trees
        for slug in slugs:
            assert "/" not in slug and ":" not in slug

    def test_invalid_mode_rejected(self):
        wrapper = mv2.JinaEmbeddingsV4Wrapper(device="cpu")
        with pytest.raises(ValueError, match="mode"):
            mv2.JinaV4View(wrapper, "both")

    def test_loaded_revision_is_pin(self):
        wrapper = mv2.JinaEmbeddingsV4Wrapper(device="cpu")
        assert wrapper.multi.loaded_revision == mv2.JINA_V4_REVISION


class TestOpsProtocol:
    def test_protocol_and_defaults(self):
        r = mv2.OpsColQwen3Retriever(device="cpu")
        assert isinstance(r, Retriever)
        assert r.scoring == "maxsim"
        assert r.revision == mv2.OPS_COLQWEN3_REVISION
        assert r.dims is None  # remote code then uses config.dims (2560)
        assert r.loaded_revision == mv2.OPS_COLQWEN3_REVISION


class TestTomoroProtocol:
    def test_protocol_and_defaults(self):
        r = mv2.TomoroColQwen3Retriever(device="cpu")
        assert isinstance(r, Retriever)
        assert r.scoring == "maxsim"
        assert r.revision == mv2.TOMORO_COLQWEN3_REVISION
        assert r.loaded_revision == mv2.TOMORO_COLQWEN3_REVISION
        assert r.max_num_visual_tokens == 1280  # card-recipe parity
        assert r._model is None  # nothing loaded at construction
        assert r.dtype == torch.bfloat16  # CPU default: bf16 halves resident RAM

    def test_mm_token_type_ids_matches_processor_convention(self):
        # Exactly the processor's own math: 1 where the image token sits, else 0.
        input_ids = torch.tensor([[7, 151655, 151655, 3], [151655, 5, 6, 151655]])
        ids = mv2._mm_token_type_ids(input_ids, 151655)
        assert ids.tolist() == [[0, 1, 1, 0], [1, 0, 0, 1]]
        assert ids.dtype == torch.int64


_TOMORO_CONFIG_ORIGINAL = '''"""Configuration for ColQwen3."""

from copy import deepcopy
from typing import Any

from transformers.configuration_utils import PretrainedConfig


class ColQwen3Config(PretrainedConfig):
    """Configuration for ColQwen3 retrieval model."""

    model_type = "colqwen3"
    sub_configs: dict[str, Any] = {"vision_config": object, "text_config": object}
'''


class TestTomoroConfigDataclassPatch:
    """The transformers-5 config-as-dataclass fix (matrix-w8 incident,
    2026-07-09): the checkpoint's annotated mutable ``sub_configs`` class
    default fails dataclass conversion at IMPORT; the shim rewrites our
    materialized copy's annotation to ClassVar (the native 5.x spelling)."""

    def _snapshot(self, tmp_path, text=_TOMORO_CONFIG_ORIGINAL):
        (tmp_path / "configuration_colqwen3.py").write_text(text, encoding="utf-8")
        return tmp_path

    def test_patch_rewrites_annotation_and_import(self, tmp_path):
        src = self._snapshot(tmp_path)
        mv2._patch_tomoro_config_dataclass(src)
        out = (src / "configuration_colqwen3.py").read_text(encoding="utf-8")
        assert "sub_configs: ClassVar[dict[str, Any]] = {" in out
        assert "from typing import Any, ClassVar" in out
        assert "sub_configs: dict[str, Any] = {" not in out

    @staticmethod
    def _exec_as_module(text: str, name: str):
        # dataclasses resolves ClassVar annotations through the DEFINING
        # module (sys.modules[cls.__module__]), so the fixture must exec into
        # a real registered module - exactly like transformers' dynamic
        # module loader does - or ClassVar would be misread as a plain field.
        import sys
        import types

        module = types.ModuleType(name)
        sys.modules[name] = module
        try:
            exec(compile(text, f"{name}.py", "exec"), module.__dict__)  # noqa: S102
            return module
        finally:
            sys.modules.pop(name, None)

    def test_patched_file_survives_dataclass_conversion(self, tmp_path):
        # The actual failure mode fires at CLASS CREATION: transformers 5.x
        # PretrainedConfig.__init_subclass__ applies dataclass() during exec
        # of the module. The unpatched original must crash there; the patched
        # file must exec cleanly and keep sub_configs a readable class attr.
        transformers = pytest.importorskip("transformers")
        if int(transformers.__version__.split(".")[0]) < 5:
            pytest.skip("requires the transformers 5.x config-as-dataclass conversion")
        with pytest.raises(ValueError, match="mutable default"):
            self._exec_as_module(_TOMORO_CONFIG_ORIGINAL, "tomoro_cfg_original")

        src = self._snapshot(tmp_path)
        mv2._patch_tomoro_config_dataclass(src)
        out = (src / "configuration_colqwen3.py").read_text(encoding="utf-8")
        module = self._exec_as_module(out, "tomoro_cfg_patched")
        # ClassVar stays a readable class attribute (transformers' contract):
        assert module.ColQwen3Config.sub_configs["vision_config"] is object

    def test_idempotent(self, tmp_path):
        src = self._snapshot(tmp_path)
        mv2._patch_tomoro_config_dataclass(src)
        first = (src / "configuration_colqwen3.py").read_text(encoding="utf-8")
        mv2._patch_tomoro_config_dataclass(src)  # second run: no-op
        assert (src / "configuration_colqwen3.py").read_text(encoding="utf-8") == first

    def test_unknown_content_fails_loud(self, tmp_path):
        src = self._snapshot(tmp_path, text="class ColQwen3Config:\n    pass\n")
        with pytest.raises(ValueError, match="update _patch_tomoro_config_dataclass"):
            mv2._patch_tomoro_config_dataclass(src)

    def test_duplicate_needle_fails_loud_not_half_patched(self, tmp_path):
        # A docstring occurrence of a needle before the real one would make
        # first-occurrence replacement half-patch silently; the guard demands
        # UNIQUENESS (review 2026-07-09).
        doctored = '"""usage: from typing import Any\n"""\n' + _TOMORO_CONFIG_ORIGINAL
        src = self._snapshot(tmp_path, text=doctored)
        with pytest.raises(ValueError, match="exactly once"):
            mv2._patch_tomoro_config_dataclass(src)
        # nothing written: the file is untouched on the loud path
        assert (src / "configuration_colqwen3.py").read_text(encoding="utf-8") == doctored

    def test_force_materialize_copies_symlink_free_snapshot(self, tmp_path, monkeypatch):
        # The incident-critical semantics, not a signature check: with NO
        # symlinks in the hub snapshot, force_materialize=True must still
        # return a PRIVATE copy (the patch would otherwise mutate the shared
        # cache), re-use it via .complete, and leave the source byte-identical
        # after the patch runs on the result.
        hub_snap = tmp_path / "hub" / "snap"
        hub_snap.mkdir(parents=True)
        (hub_snap / "configuration_colqwen3.py").write_text(
            _TOMORO_CONFIG_ORIGINAL, encoding="utf-8"
        )
        monkeypatch.setattr(
            "huggingface_hub.snapshot_download", lambda mid, revision: str(hub_snap)
        )
        monkeypatch.setattr(
            "huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hubcache")
        )
        src = mv2._resolve_snapshot("org/model", "rev123", force_materialize=True)
        assert Path(src) != hub_snap and (Path(src) / ".complete").exists()
        # plain resolve still returns the symlink-free hub snapshot directly:
        assert mv2._resolve_snapshot("org/model", "rev123") == str(hub_snap)
        mv2._patch_tomoro_config_dataclass(src)
        assert "ClassVar" in (Path(src) / "configuration_colqwen3.py").read_text(
            encoding="utf-8"
        )
        # the shared hub snapshot stayed pristine:
        assert (hub_snap / "configuration_colqwen3.py").read_text(
            encoding="utf-8"
        ) == _TOMORO_CONFIG_ORIGINAL
        # re-entry with the marker present skips the copy but repatches noop:
        assert mv2._resolve_snapshot("org/model", "rev123", force_materialize=True) == src

    def test_force_materialize_requires_pinned_revision(self):
        with pytest.raises(ValueError, match="pinned revision"):
            mv2._resolve_snapshot("org/model", None, force_materialize=True)


class TestTomoroPassthroughPatch:
    """The transformers-5 M-RoPE fix: the patched class must inject
    mm_token_type_ids at the backbone call site (and ONLY there), restoring
    the backbone's forward afterwards — asserted with stub modules."""

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen: list = []

        def forward(self, **kwargs):
            self.seen.append(kwargs)
            return kwargs.get("x")

    def _base_cls(self):
        inner = self._Inner()

        class _Base(torch.nn.Module):
            def __init__(self):
                super().__init__()
                import types

                self.vlm = types.SimpleNamespace(model=inner)

            def forward(self, x=None):
                # Mimics the remote forward: fixed call, DROPS the mm ids.
                return self.vlm.model(x=x)

        return _Base, inner

    def test_ids_injected_then_forward_restored(self):
        base, inner = self._base_cls()
        patched = mv2._make_patched_tomoro_cls(base)()
        ids = torch.tensor([[0, 1]])
        out = patched(x=torch.ones(1), mm_token_type_ids=ids)
        assert torch.equal(out, torch.ones(1))
        assert len(inner.seen) == 1
        assert torch.equal(inner.seen[0]["mm_token_type_ids"], ids)
        # Restored: no lingering instance-level override on the backbone.
        assert "forward" not in inner.__dict__.keys()

    def test_none_ids_bypass_untouched(self):
        base, inner = self._base_cls()
        patched = mv2._make_patched_tomoro_cls(base)()
        patched(x=torch.zeros(2))
        assert len(inner.seen) == 1
        assert "mm_token_type_ids" not in inner.seen[0]

    def test_restores_even_when_backbone_raises(self):
        base, inner = self._base_cls()

        def boom(self, **kwargs):
            raise RuntimeError("backbone boom")

        inner.forward = boom.__get__(inner)  # pre-existing instance override

        class _RaisingBase(base):
            pass

        patched = mv2._make_patched_tomoro_cls(_RaisingBase)()
        patched.vlm.model = inner
        with pytest.raises(RuntimeError, match="backbone boom"):
            patched(x=torch.ones(1), mm_token_type_ids=torch.tensor([[1]]))
        # The pre-existing instance-level forward is back in place.
        assert inner.__dict__["forward"].__func__ is boom


# ---------------------------------------------------------------------------
# jina one-pass dual cache (stubbed encoder; the wrapper's key guarantee)
# ---------------------------------------------------------------------------
def _stub_dual(n_items: int) -> mv2.DualEmbeddings:
    return mv2.DualEmbeddings(
        multi=[torch.ones((3, 128), dtype=torch.float16) * i for i in range(n_items)],
        single=[torch.ones(2048, dtype=torch.float16) * i for i in range(n_items)],
    )


@pytest.fixture()
def counted_wrapper():
    wrapper = mv2.JinaEmbeddingsV4Wrapper(device="cpu")
    calls = []

    def fake_encode(kind, items, batch_size):
        calls.append((kind, len(items)))
        return _stub_dual(len(items))

    wrapper._encode_dual = fake_encode
    return wrapper, calls


class TestDualCache:
    QUERIES = ["find the revenue table", "solar diagram"]

    def _pages(self):
        rng = np.random.default_rng(7)
        return [rng.integers(0, 255, size=(32, 24, 3), dtype=np.uint8) for _ in range(3)]

    def test_second_view_costs_zero_encodes(self, counted_wrapper):
        wrapper, calls = counted_wrapper
        pages = self._pages()
        multi = wrapper.multi.embed_pages(pages)
        single = wrapper.single.embed_pages(pages)
        assert calls == [("pages", 3)]  # ONE forward for both result rows
        assert all(t.shape == (3, 128) for t in multi)
        assert all(t.shape == (2048,) for t in single)

        wrapper.multi.embed_queries(self.QUERIES)
        wrapper.single.embed_queries(self.QUERIES)
        assert calls == [("pages", 3), ("queries", 2)]  # separate cache per kind

    def test_changed_content_reencodes(self, counted_wrapper):
        wrapper, calls = counted_wrapper
        pages = self._pages()
        wrapper.multi.embed_pages(pages)
        corrupted = [p.copy() for p in pages]
        corrupted[1][5, 5, 0] ^= 0xFF  # one pixel of one page
        wrapper.single.embed_pages(corrupted)
        assert calls == [("pages", 3), ("pages", 3)]  # cache must NOT hit

    def test_pil_and_numpy_same_content_share_the_pass(self, counted_wrapper):
        wrapper, calls = counted_wrapper
        pages = self._pages()
        wrapper.multi.embed_pages(pages)
        as_pil = [Image.fromarray(p) for p in pages]
        wrapper.single.embed_pages(as_pil)
        assert calls == [("pages", 3)]

    def test_query_texts_fingerprint_order_and_content(self):
        fp = mv2.fingerprint_texts
        assert fp(["a", "b"]) == fp(["a", "b"])
        assert fp(["a", "b"]) != fp(["b", "a"])
        assert fp(["ab"]) != fp(["a", "b"])  # length-prefixed, no concat ambiguity


# ---------------------------------------------------------------------------
# Dual-write through runner.evaluate_group (real views, stubbed encoder)
# ---------------------------------------------------------------------------
@pytest.fixture()
def tiny_corpus(tmp_path):
    """3-page exported-corpus layout for load_dataset_dir (no network)."""
    subset_dir = tmp_path / "corpora" / "shiftproject"
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for name in ("page_a", "page_b", "page_c"):
        arr = rng.integers(0, 255, size=(24, 16, 3), dtype=np.uint8)
        Image.fromarray(arr).save(pages_dir / f"{name}.png")
    queries = [{"qid": "q0", "text": "alpha"}, {"qid": "q1", "text": "beta"}]
    qrels = {"q0": {"page_a": 1}, "q1": {"page_b": 1}}
    (subset_dir / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (subset_dir / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")
    (subset_dir / "meta.json").write_text(json.dumps({"hf_revision": "testrev"}), encoding="utf-8")
    return tmp_path / "corpora"


class TestJinaGroupEvaluate:
    """The whole ~17-31 GPU-h saving is the wrapper's dual cache + the group
    runner interleaving views per corpus batch: assert (through the REAL
    JinaV4View pair, encoder stubbed) that one condition costs one underlying
    encode per batch while BOTH matrices trees land with per-row metadata."""

    def test_one_underlying_encode_per_batch_two_matrices(
        self, tiny_corpus, tmp_path, counted_wrapper
    ):
        from docrobust.retrieval.corpus import load_dataset_dir
        from docrobust.retrieval.runner import evaluate_group

        wrapper, calls = counted_wrapper
        dataset = load_dataset_dir(tiny_corpus, "shiftproject")
        out = tmp_path / "run"
        conditions = [CLEAN, Condition.parse("jpeg_compression:1")]
        reports = evaluate_group(
            dataset, [wrapper.multi, wrapper.single], conditions,
            matrices_dir=out / "matrices", results_path=out / "results.jsonl",
            batch_size=2,
        )
        # 3 pages at batch_size=2 -> batches of 2+1 per condition, 2 conditions,
        # queries once: 5 underlying encodes serve all FOUR result matrices.
        assert calls == [
            ("queries", 2), ("pages", 2), ("pages", 1), ("pages", 2), ("pages", 1),
        ]

        multi_id, single_id = wrapper.multi.model_id, wrapper.single.model_id
        assert [r.model_id for r in reports] == [multi_id, single_id]
        # Distinct matrices.py trees ('#' suffix survives model_slug).
        assert (out / "matrices" / model_slug(multi_id)).is_dir()
        assert (out / "matrices" / model_slug(single_id)).is_dir()
        for condition in conditions:
            for mid, scoring, partner in (
                (multi_id, "maxsim", single_id), (single_id, "dot", multi_id),
            ):
                matrix = mat.load_score_matrix(out / "matrices", mid, "shiftproject", condition)
                assert matrix.metadata["model_id"] == mid
                assert matrix.metadata["scoring"] == scoring
                assert matrix.metadata["shared_encode_with"] == [partner]
                assert matrix.metadata["upstream_revision"] == "testrev"
                assert np.isfinite(matrix.scores).all()

        rows = [
            json.loads(line)
            for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 4  # 2 result rows x 2 conditions
        assert {r["model_id"] for r in rows} == {multi_id, single_id}
        assert {r["scoring"] for r in rows} == {"maxsim", "dot"}

    def test_resume_finishes_partial_condition_in_one_pass(
        self, tiny_corpus, tmp_path, counted_wrapper
    ):
        from docrobust.retrieval.corpus import load_dataset_dir
        from docrobust.retrieval.runner import evaluate_group

        wrapper, calls = counted_wrapper
        dataset = load_dataset_dir(tiny_corpus, "shiftproject")
        out = tmp_path / "run"
        common = dict(
            matrices_dir=out / "matrices", results_path=out / "results.jsonl", batch_size=2
        )
        evaluate_group(dataset, [wrapper.multi, wrapper.single], [CLEAN], **common)
        # Kill between the two matrix writes: the single row's matrix is lost.
        npz, sidecar = mat.matrix_paths(
            out / "matrices", wrapper.single.model_id, "shiftproject", CLEAN
        )
        npz.unlink()
        sidecar.unlink()

        restarted = mv2.JinaEmbeddingsV4Wrapper(device="cpu")  # cold cache
        restarted_calls = []

        def fake_encode(kind, items, batch_size):
            restarted_calls.append((kind, len(items)))
            multi = [torch.ones((3, 128), dtype=torch.float16) * i for i in range(len(items))]
            single = [torch.ones(2048, dtype=torch.float16) * i for i in range(len(items))]
            return mv2.DualEmbeddings(multi=multi, single=single)

        restarted._encode_dual = fake_encode
        reports = evaluate_group(dataset, [restarted.multi, restarted.single], [CLEAN], **common)
        # One fresh pass (queries + 2 page batches) completes the condition.
        assert restarted_calls == [("queries", 2), ("pages", 2), ("pages", 1)]
        assert reports[0].results[0].reused_matrix  # multi: persisted checkpoint kept
        assert not reports[1].results[0].reused_matrix  # single: written from the fresh pass
        assert mat.matrix_exists(out / "matrices", restarted.single.model_id, "shiftproject", CLEAN)


# ---------------------------------------------------------------------------
# Pad trimming (right-pad = jina, left-pad = Ops-Colqwen3)
# ---------------------------------------------------------------------------
class TestTrimMulti:
    def test_right_and_left_padding(self):
        emb = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        out = mv2._trim_multi(emb, right)
        assert [t.shape for t in out] == [(3, 3), (2, 3)]
        assert torch.equal(out[0], emb[0, :3].to(torch.float16))

        left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
        out = mv2._trim_multi(emb, left)
        assert [t.shape for t in out] == [(3, 3), (2, 3)]
        assert torch.equal(out[0], emb[0, 1:].to(torch.float16))  # keeps the TAIL

    def test_output_is_fp16_cpu(self):
        out = mv2._trim_multi(torch.zeros(1, 2, 4), torch.ones(1, 2))
        assert out[0].dtype == torch.float16 and out[0].device.type == "cpu"


# ---------------------------------------------------------------------------
# Adapter-key remapping (the silent-LoRA-drop guard, colpali_family)
# ---------------------------------------------------------------------------
class TestRemapAdapterKey:
    COLPALI_MAPPING = {
        "^model.language_model.model": "model.model.language_model",
        r"^base_model\.model\.custom_text_proj": "custom_text_proj",
    }

    def test_colpali_v13_language_model_key(self):
        raw = "base_model.model.model.language_model.model.layers.7.self_attn.q_proj.lora_A.weight"
        target = "model.model.language_model.layers.7.self_attn.q_proj.lora_A.default.weight"
        assert remap_adapter_key(raw, self.COLPALI_MAPPING, {target}) == target

    def test_colpali_v13_custom_text_proj_key(self):
        raw = "base_model.model.custom_text_proj.lora_B.weight"
        target = "custom_text_proj.lora_B.default.weight"
        assert remap_adapter_key(raw, self.COLPALI_MAPPING, {target}) == target

    def test_colmodernvbert_bare_model_prefix_dialect(self):
        # colmodernvbert saves WITHOUT the peft `base_model.model.` prefix.
        params = {
            "model.text_model.layers.0.attn.Wo.lora_A.default.weight",
            "custom_text_proj.lora_A.default.weight",
        }
        assert (
            remap_adapter_key("model.text_model.layers.0.attn.Wo.lora_A.weight", {}, params)
            in params
        )
        assert (
            remap_adapter_key("model.custom_text_proj.lora_A.weight", {}, params)
            == "custom_text_proj.lora_A.default.weight"
        )

    def test_unmappable_returns_none(self):
        assert remap_adapter_key("base_model.model.nope.lora_A.weight", {}, {"other"}) is None


# ---------------------------------------------------------------------------
# Base-checkpoint key-mapping fix + silent-reinit sentinel (matrix-w11
# incident 2026-07-09: colpali-engine 0.3.17's ColQwen2/ColQwen2_5 mapping
# misses model.embed_tokens/model.norm; transformers 5.12.1 silently
# re-initializes the token embeddings + final RMSNorm -> near-random rows)
# ---------------------------------------------------------------------------
class TestBaseKeyMappingFix:
    def _cls(self, mapping):
        return type("FakeModelCls", (), {"_checkpoint_conversion_mapping": mapping})

    def test_colqwen_dialect_gets_the_two_missing_rules(self):
        fixed = colpali_family.base_key_mapping_fix(
            self._cls({
                r"^base_model\.model\.custom_text_proj": "custom_text_proj",
                r"^model\.layers": "language_model.layers",
            })
        )
        assert fixed is not None
        assert fixed[r"^model\.embed_tokens"] == "language_model.embed_tokens"
        assert fixed[r"^model\.norm"] == "language_model.norm"
        assert fixed[r"^model\.layers"] == "language_model.layers"  # preserved

    def test_other_dialects_are_untouched_no_op(self):
        # ColPali (PaliGemma) and ColModernVBert mappings lack the gated rule:
        # the fix must return None so their from_pretrained call stays
        # byte-identical (zero blast radius on certified rows).
        for mapping in (
            {"^model.language_model.model": "model.model.language_model"},
            {r"^base_model\.model\.model\.text_model": "text_model"},
            {},
            None,
        ):
            assert colpali_family.base_key_mapping_fix(self._cls(mapping)) is None

    def test_mro_merge_collects_parent_mappings(self):
        parent = self._cls({r"^model\.layers": "language_model.layers"})
        child = type("Child", (parent,), {"_checkpoint_conversion_mapping": None})
        assert colpali_family.base_key_mapping_fix(child) is not None

    def test_real_colqwen_classes_gate_true_others_false(self):
        cp = pytest.importorskip("colpali_engine.models")
        for name, applies in (
            ("ColQwen2", True), ("ColQwen2_5", True),
            ("ColPali", False), ("ColModernVBert", False),
        ):
            cls = getattr(cp, name, None)
            if cls is None:
                pytest.skip(f"{name} not in this colpali_engine")
            assert (colpali_family.base_key_mapping_fix(cls) is not None) == applies, name

    def test_norm_sentinel_raises_on_all_ones(self):
        class FakeModel:
            def named_parameters(self):
                return [("language_model.norm.weight", torch.ones(8))]

        with pytest.raises(RuntimeError, match="silently re-initialized"):
            colpali_family.assert_base_norm_loaded(FakeModel(), "org/x")

    def test_norm_sentinel_passes_trained_norm_and_noops_other_archs(self):
        class Trained:
            def named_parameters(self):
                return [("language_model.norm.weight", torch.full((8,), 4.62))]

        class OtherArch:
            def named_parameters(self):
                return [("text_model.final_norm.weight", torch.ones(8))]

        colpali_family.assert_base_norm_loaded(Trained(), "org/x")
        colpali_family.assert_base_norm_loaded(OtherArch(), "org/y")


# ---------------------------------------------------------------------------
# @slow: real checkpoint loads (see module docstring for the local/pod split)
# ---------------------------------------------------------------------------
def _tiny_pages(n=2, size=(64, 64)):
    rng = np.random.default_rng(0)
    pages = [np.full((*size, 3), 255, dtype=np.uint8)]
    while len(pages) < n:
        pages.append(rng.integers(0, 255, size=(*size, 3), dtype=np.uint8))
    return pages[:n]


@pytest.mark.slow
def test_colmodernvbert_full_gpu_smoke():
    """4 pages + 2 queries through the colpali-engine 0.3.17 IN-TREE path.

    This is the empirical resolution of the audit question: 0.3.17 loads
    ModernVBERT/colmodernvbert directly on transformers 5.12.1 (which ships
    ModernVBertModel natively) — the model card's 'unmerged branch' note is
    stale and no trust_remote_code fallback is needed.
    """
    pytest.importorskip("colpali_engine")
    spec = colpali_family.MODEL_SPECS["colmodernvbert"]
    retriever = spec["wrapper"]()  # cuda when available (local GPU smoke)

    queries = retriever.embed_queries(["total revenue 2023", "solar diagram"])
    assert all(q.ndim == 2 and q.shape[1] == 128 and q.dtype == torch.float16 for q in queries)

    pages = _tiny_pages(4, size=(640, 480))
    docs = retriever.embed_pages(pages, batch_size=2)
    assert len(docs) == 4
    assert all(d.ndim == 2 and d.shape[1] == 128 and d.dtype == torch.float16 for d in docs)

    scores = score_matrix(queries, docs, retriever.scoring)
    assert scores.shape == (2, 4) and bool(torch.isfinite(scores).all())
    assert retriever.loaded_revision == spec["revision"]


@pytest.mark.slow
def test_colpali_v13_loads_and_scores():
    """GPU attempt at batch 1 (bf16 ~5.9 GB; pages via driver paging on 8 GB
    cards); CPU fallback on hard OOM. Exercises the adapter-drop repair."""
    pytest.importorskip("colpali_engine")
    spec = colpali_family.MODEL_SPECS["colpali-v1.3"]

    def run(device):
        retriever = spec["wrapper"](device=device)
        queries = retriever.embed_queries(["total revenue 2023"])
        docs = retriever.embed_pages(_tiny_pages(2, size=(448, 448)), batch_size=1)
        scores = score_matrix(queries, docs, retriever.scoring, device=device)
        assert scores.shape == (1, 2) and bool(torch.isfinite(scores).all())
        assert all(d.shape == (1031, 128) for d in docs)  # fixed 1,024-patch grid + prompt

    try:
        run("cuda" if torch.cuda.is_available() else "cpu")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        run("cpu")


@pytest.mark.slow
def test_jina_v4_dual_one_pass_real():
    pytest.importorskip("peft")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = mv2.JinaEmbeddingsV4Wrapper(device=device, max_pixels=256 * 28 * 28)

    calls = []
    original = wrapper._encode_dual
    wrapper._encode_dual = lambda kind, items, batch_size: (
        calls.append(kind) or original(kind, items, batch_size)
    )

    pages = _tiny_pages(2)
    multi_docs = wrapper.multi.embed_pages(pages, batch_size=1)
    single_docs = wrapper.single.embed_pages(pages, batch_size=1)
    queries_multi = wrapper.multi.embed_queries(["total revenue 2023", "solar"], batch_size=1)
    queries_single = wrapper.single.embed_queries(["total revenue 2023", "solar"], batch_size=1)
    assert calls == ["pages", "queries"]  # ONE forward per kind for BOTH rows

    assert all(t.ndim == 2 and t.shape[1] == 128 for t in multi_docs + queries_multi)
    assert all(t.shape == (2048,) for t in single_docs + queries_single)
    for t in single_docs + queries_single:
        assert float(t.float().norm()) == pytest.approx(1.0, abs=1e-2)

    maxsim = score_matrix(queries_multi, multi_docs, "maxsim", device="cpu")
    dot = score_matrix(queries_single, single_docs, "dot", device="cpu")
    assert bool(torch.isfinite(maxsim).all()) and bool(torch.isfinite(dot).all())


@pytest.mark.slow
def test_jina_v4_dual_write_evaluate_real(tmp_path):
    """Micro dual-write end-to-end with the REAL checkpoint: evaluate_group at
    batch 1 over 2 tiny pages writes BOTH matrices from one encode pass per
    batch. Skips gracefully if the local 8 GB card OOMs (pod validates at scale).
    """
    pytest.importorskip("peft")
    from docrobust.retrieval.corpus import load_dataset_dir
    from docrobust.retrieval.runner import evaluate_group

    subset_dir = tmp_path / "corpora" / "shiftproject"
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True)
    for name, arr in zip(("page_a", "page_b"), _tiny_pages(2)):
        Image.fromarray(arr).save(pages_dir / f"{name}.png")
    (subset_dir / "queries.json").write_text(
        json.dumps([{"qid": "q0", "text": "total revenue 2023"}]), encoding="utf-8"
    )
    (subset_dir / "qrels.json").write_text(json.dumps({"q0": {"page_a": 1}}), encoding="utf-8")
    (subset_dir / "meta.json").write_text(json.dumps({"hf_revision": "testrev"}), encoding="utf-8")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = mv2.JinaEmbeddingsV4Wrapper(device=device, max_pixels=256 * 28 * 28)
    calls = []
    original = wrapper._encode_dual
    wrapper._encode_dual = lambda kind, items, batch_size: (
        calls.append(kind) or original(kind, items, batch_size)
    )

    dataset = load_dataset_dir(tmp_path / "corpora", "shiftproject")
    out = tmp_path / "run"
    try:
        reports = evaluate_group(
            dataset, [wrapper.multi, wrapper.single], [CLEAN],
            matrices_dir=out / "matrices", results_path=out / "results.jsonl",
            batch_size=1, query_batch_size=1,
        )
    except torch.cuda.OutOfMemoryError:
        pytest.skip("jina-v4 dual-write does not fit the local card; validated on the pod")
    # One underlying forward per batch serves BOTH result rows: queries once,
    # then one pages encode per batch-of-1 (companion view = cache hit).
    assert calls == ["queries", "pages", "pages"]
    assert [r.model_id for r in reports] == [wrapper.multi.model_id, wrapper.single.model_id]
    for view, scoring in ((wrapper.multi, "maxsim"), (wrapper.single, "dot")):
        matrix = mat.load_score_matrix(out / "matrices", view.model_id, "shiftproject", CLEAN)
        assert matrix.metadata["scoring"] == scoring
        assert matrix.scores.shape == (1, 2)
        assert np.isfinite(matrix.scores).all()


@pytest.mark.slow
def test_ops_colqwen3_forward_matches_reference_scorer():
    """CPU bf16 locally (8.9 GB bf16 > local 8 GB VRAM); GPU on >=12 GB cards."""
    pytest.importorskip("transformers")
    big_gpu = (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory > 12 * 1024**3
    )
    retriever = mv2.OpsColQwen3Retriever(
        device="cuda" if big_gpu else "cpu",
        dtype=None if big_gpu else torch.bfloat16,
    )
    queries = retriever.embed_queries(["Is attention all you need?", "banana farming"])
    docs = retriever.embed_pages(_tiny_pages(2), batch_size=1)
    assert all(t.ndim == 2 and t.shape[1] == 2560 for t in queries + docs)

    scores = score_matrix(queries, docs, retriever.scoring, device="cpu")
    assert scores.shape == (2, 2) and bool(torch.isfinite(scores).all())
    reference = retriever._processor.score_multi_vector(queries, docs, device="cpu")
    assert torch.allclose(scores, reference.to(scores.dtype), atol=1e-2)


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="tomoro remote code is 4.57-era and breaks under the pinned "
    "transformers 5.12.1 beyond the config-dataclass shim (config machinery "
    "expects 5.x sub-config semantics: 'no attribute text_config', found "
    "2026-07-09 after the shim fixed the IMPORT crash). The row is excluded "
    "from the transformers-5 matrix fleet and runs in the legacy-4.x pod "
    "venv with jina (PROJECT_LOG s11). strict xfail: if a transformers bump "
    "ever makes this pass, we want to know.",
)
def test_tomoro_colqwen3_cpu_smoke_matches_reference_scorer():
    """APPENDIX ANCHOR local validation: CPU bf16 forward on 2 tiny pages
    (bf16 weights ~18 GB >> any local card; full GPU validation deferred to
    matrix ramp-up on the pod). Asserts shapes/finite scores per the task
    contract and cross-checks score_maxsim against the checkpoint's own
    processor.score_multi_vector."""
    pytest.importorskip("transformers")
    retriever = mv2.TomoroColQwen3Retriever(device="cpu", dtype=torch.bfloat16)
    queries = retriever.embed_queries(["Is attention all you need?", "banana farming"])
    docs = retriever.embed_pages(_tiny_pages(2), batch_size=1)
    assert all(t.ndim == 2 and t.shape[1] == 320 for t in queries + docs)  # config embed_dim
    assert all(t.dtype == torch.float16 and t.device.type == "cpu" for t in queries + docs)
    # Per-token L2 normalization survives the trim/fp16 conversion.
    for t in queries + docs:
        norms = t.float().norm(dim=1)
        real = norms[norms > 0.5]
        assert len(real) > 0 and bool(torch.allclose(real, torch.ones_like(real), atol=5e-2))

    scores = score_matrix(queries, docs, retriever.scoring, device="cpu")
    assert scores.shape == (2, 2) and bool(torch.isfinite(scores).all())
    reference = retriever._processor.score_multi_vector(queries, docs, device="cpu")
    assert torch.allclose(scores, reference.to(scores.dtype), atol=1e-2)
