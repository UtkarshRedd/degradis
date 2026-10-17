"""Tests for the single-vector VLM wrappers (docrobust.retrieval.single_vector).

CI-path tests use no GPU, no network, no model downloads: recipe helpers
(smart_resize, prompt strings, pooling math) are checked against
hand-computed values and the exact strings of the upstream cards/remote
code; MODEL_SPECS is validated as the driver contract. Real-model tests are
@slow + importorskip (they download 4-9 GB checkpoints).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from docrobust.retrieval import single_vector as sv
from docrobust.retrieval.base import Retriever, score_dot, score_matrix
from docrobust.retrieval.single_vector import (
    MODEL_SPECS,
    DseQwen2Retriever,
    GmeQwen2VLRetriever,
    Qwen3VLEmbeddingRetriever,
    build_retriever,
    dse_page_message,
    dse_pool,
    dse_query_message,
    gme_prompt,
    pool_last_token_right_padded,
    smart_resize,
)

WRAPPERS = [DseQwen2Retriever, GmeQwen2VLRetriever, Qwen3VLEmbeddingRetriever]


# ---------------------------------------------------------------------------
# smart_resize (verbatim qwen_vl_utils math both Qwen2-VL cards depend on)
# ---------------------------------------------------------------------------
class TestSmartResize:
    def test_dse_dummy_query_image_floors_at_min_pixels(self):
        # The card's resized_height/width=1 goes through smart_resize, which
        # floors at the 4*28*28 min-pixel budget -> 56x56 (4 merged tokens).
        assert smart_resize(1, 1) == (56, 56)
        assert sv._prefit_image(Image.new("RGB", (28, 28))).size == (56, 56)

    def test_factor_rounding(self):
        h, w = smart_resize(100, 200)
        assert h % 28 == 0 and w % 28 == 0
        assert (h, w) == (112, 196)  # nearest multiples of 28

    def test_max_pixels_bound(self):
        h, w = smart_resize(8000, 8000, max_pixels=1280 * 28 * 28)
        assert h * w <= 1280 * 28 * 28
        assert h % 28 == 0 and w % 28 == 0

    def test_min_pixels_bound(self):
        h, w = smart_resize(30, 30, min_pixels=256 * 28 * 28)
        assert h * w >= 256 * 28 * 28

    def test_aspect_ratio_roughly_preserved(self):
        h, w = smart_resize(2200, 1700, max_pixels=2560 * 28 * 28)
        assert h * w <= 2560 * 28 * 28
        assert abs((h / w) - (2200 / 1700)) < 0.1

    def test_prefit_image_returns_rgb_multiple_of_28(self):
        img = Image.new("L", (317, 411), 128)  # grayscale, odd dims
        out = sv._prefit_image(img)
        assert out.mode == "RGB"
        assert out.size[0] % 28 == 0 and out.size[1] % 28 == 0


# ---------------------------------------------------------------------------
# DSE recipe helpers
# ---------------------------------------------------------------------------
class TestDseRecipe:
    def test_query_message_structure(self):
        msg = dse_query_message("oil supply of the EU")
        assert len(msg) == 1 and msg[0]["role"] == "user"
        image_part, text_part = msg[0]["content"]
        assert image_part["type"] == "image"
        assert image_part["image"].size == (28, 28)  # card's dummy after smart_resize
        assert text_part == {"type": "text", "text": "Query: oil supply of the EU"}

    def test_page_message_uses_card_prompt(self):
        msg = dse_page_message()
        parts = msg[0]["content"]
        assert parts[0]["type"] == "image"
        assert parts[1] == {"type": "text", "text": "What is shown in this image?"}

    def test_dse_pool_last_position_slice_and_norm(self):
        # 2 sequences x 3 positions x 4 dims; left padding -> pool position -1.
        hidden = torch.zeros((2, 3, 4))
        hidden[0, -1] = torch.tensor([3.0, 4.0, 100.0, 100.0])
        hidden[1, -1] = torch.tensor([0.0, 2.0, 100.0, 100.0])
        reps = dse_pool(hidden, dimension=2)  # MRL: slice BEFORE normalize
        assert reps.shape == (2, 2)
        torch.testing.assert_close(reps[0], torch.tensor([0.6, 0.8]))
        torch.testing.assert_close(reps[1], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(reps.norm(dim=-1), torch.ones(2))

    def test_dimension_validation(self):
        with pytest.raises(ValueError, match="dimension"):
            DseQwen2Retriever(dimension=0)
        with pytest.raises(ValueError, match="dimension"):
            DseQwen2Retriever(dimension=2048)
        assert DseQwen2Retriever(dimension=512).dimension == 512


# ---------------------------------------------------------------------------
# GME recipe helpers
# ---------------------------------------------------------------------------
class TestGmeRecipe:
    def test_query_prompt_exact_string(self):
        # Byte-exact template of modeling_gme_qwen2vl.GmeQwen2VL.embed.
        assert gme_prompt("Find an image that matches the given text.", "solar power", False) == (
            "<|im_start|>system\nFind an image that matches the given text.<|im_end|>\n"
            "<|im_start|>user\nsolar power<|im_end|>\n"
            "<|im_start|>assistant\n<|endoftext|>"
        )

    def test_page_prompt_exact_string(self):
        # is_query=False -> default instruction; image-only content.
        assert gme_prompt("You are a helpful assistant.", None, True) == (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
            "<|im_start|>assistant\n<|endoftext|>"
        )

    def test_pool_last_token_right_padded(self):
        hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])  # lengths 3 and 4
        pooled = pool_last_token_right_padded(hidden, mask)
        torch.testing.assert_close(pooled[0], hidden[0, 2])
        torch.testing.assert_close(pooled[1], hidden[1, 3])

    def test_query_instruction_override(self):
        r = GmeQwen2VLRetriever(query_instruction="Custom instruction.")
        assert r.query_instruction == "Custom instruction."
        assert GmeQwen2VLRetriever().query_instruction == sv.GME_QUERY_INSTRUCTION


# ---------------------------------------------------------------------------
# Protocol conformance + packaging (no model load: constructors are lazy)
# ---------------------------------------------------------------------------
class TestProtocol:
    @pytest.mark.parametrize("wrapper", WRAPPERS)
    def test_satisfies_retriever_protocol_without_loading(self, wrapper):
        retriever = wrapper()
        assert isinstance(retriever, Retriever)
        assert retriever.scoring == "dot"
        assert retriever._model is None  # nothing downloaded at construction

    @pytest.mark.parametrize("wrapper", WRAPPERS)
    def test_loaded_revision_falls_back_to_pin(self, wrapper):
        retriever = wrapper(revision="deadbeef")
        assert retriever.loaded_revision == "deadbeef"

    def test_rows_to_fp16_list_feeds_score_dot(self):
        reps = torch.nn.functional.normalize(torch.randn(3, 8, dtype=torch.float32), dim=-1)
        items = sv._rows_to_fp16_list(reps)
        assert len(items) == 3
        assert all(t.ndim == 1 and t.dtype == torch.float16 and t.device.type == "cpu" for t in items)
        scores = score_dot(items[:2], items, device="cpu")
        assert scores.shape == (2, 3)
        # self-similarity of normalized vectors ~ 1 (fp16 storage tolerance)
        assert scores[0, 0] == pytest.approx(1.0, abs=1e-2)
        assert scores[1, 1] == pytest.approx(1.0, abs=1e-2)

    def test_default_dtypes_follow_cards(self):
        assert DseQwen2Retriever(device="cuda")._cuda_dtype == torch.bfloat16
        assert GmeQwen2VLRetriever(device="cuda").dtype == torch.float16  # card fp16
        assert Qwen3VLEmbeddingRetriever(device="cuda").dtype == torch.bfloat16
        assert DseQwen2Retriever(device="cpu").dtype == torch.float32


# ---------------------------------------------------------------------------
# MODEL_SPECS driver contract
# ---------------------------------------------------------------------------
class TestModelSpecs:
    def test_rows_and_required_fields(self):
        assert set(MODEL_SPECS) == {"dse", "gme", "qwen3_vl_embedding"}
        for key, spec in MODEL_SPECS.items():
            assert spec["embedding_type"] == "single", key
            assert spec["env"] == "default", key
            assert isinstance(spec["batch_default"], int) and spec["batch_default"] >= 1
            assert spec["vram_note"] and spec["license_note"]
            # PINNED revision: full 40-hex commit sha, not a branch name.
            rev = spec["revision"]
            assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), key

    def test_model_ids_match_methods_4_2(self):
        assert MODEL_SPECS["dse"]["model_id"] == "MrLight/dse-qwen2-2b-mrl-v1"
        assert MODEL_SPECS["gme"]["model_id"] == "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
        assert MODEL_SPECS["qwen3_vl_embedding"]["model_id"] == "Qwen/Qwen3-VL-Embedding-2B"

    @pytest.mark.parametrize("key", sorted(MODEL_SPECS))
    def test_build_retriever_pins_revision(self, key):
        retriever = build_retriever(key, device="cpu")
        spec = MODEL_SPECS[key]
        assert isinstance(retriever, spec["wrapper"])
        assert retriever.model_id == spec["model_id"]
        assert retriever.revision == spec["revision"]
        assert retriever.device == "cpu" and retriever.dtype == torch.float32

    def test_build_retriever_unknown_key(self):
        with pytest.raises(KeyError, match="unknown single-vector"):
            build_retriever("colqwen2")

    def test_build_retriever_revision_override(self):
        r = build_retriever("dse", device="cpu", revision="cafebabe")
        assert r.revision == "cafebabe"


# ---------------------------------------------------------------------------
# Real-model tests (@slow: multi-GB downloads; GPU if available)
# ---------------------------------------------------------------------------
def _tiny_pages() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [
        np.full((280, 224, 3), 255, dtype=np.uint8),
        rng.integers(0, 255, size=(336, 252, 3), dtype=np.uint8),
    ]


def _smoke_real_model(key: str, expected_dim: int, page_batch: int = 2) -> None:
    retriever = build_retriever(key)
    queries = retriever.embed_queries(["oil supply of the EU", "solar power forecast"])
    docs = retriever.embed_pages(_tiny_pages(), batch_size=page_batch)
    for emb in [*queries, *docs]:
        assert emb.shape == (expected_dim,)
        assert emb.dtype == torch.float16 and emb.device.type == "cpu"
        # every recipe L2-normalizes (fp16 storage tolerance)
        assert float(emb.to(torch.float32).norm()) == pytest.approx(1.0, abs=2e-2)
    assert retriever.loaded_revision == MODEL_SPECS[key]["revision"]
    scores = score_matrix(queries, docs, retriever.scoring)
    assert scores.shape == (2, 2) and bool(torch.isfinite(scores).all())


@pytest.mark.slow
def test_dse_loads_and_scores():
    pytest.importorskip("transformers")
    _smoke_real_model("dse", expected_dim=1536)


@pytest.mark.slow
def test_gme_loads_and_scores():
    pytest.importorskip("transformers")
    _smoke_real_model("gme", expected_dim=1536)


@pytest.mark.slow
def test_qwen3_vl_embedding_loads_and_scores():
    pytest.importorskip("sentence_transformers")
    _smoke_real_model("qwen3_vl_embedding", expected_dim=2048)
