"""Single-vector (dense, dot-scored) VLM retriever wrappers.

Covers the three single-vector visual retrievers of the system matrix
(METHODS section 4.2, matrix v2): DSE (row 5), GME (row 6) and
Qwen3-VL-Embedding-2B (row 10). Each wrapper satisfies the
docrobust.retrieval.base.Retriever protocol with scoring="dot": every item
embeds to ONE L2-normalized vector, returned per item as a 1-D fp16 CPU
tensor (the persistence dtype), so score_dot == cosine similarity.

Recipe provenance — each wrapper follows its checkpoint card exactly, at the
revision pinned in MODEL_SPECS (all card/code citations below were read at
those revisions on 2026-07-02):

DSE  (MrLight/dse-qwen2-2b-mrl-v1, card README "How to Use the Model"):
  Qwen2-VL-2B bi-encoder, bf16. Queries: chat message with a dummy black
  image (the card's ``Image.new('RGB', (28, 28))`` with
  ``resized_height/width = 1``, which qwen_vl_utils' smart_resize floors at
  its 4*28*28 min-pixel budget -> a 56x56 image, 4 merged vision tokens)
  followed by ``f"Query: {query}"``.
  Pages: the page image plus the fixed text "What is shown in this image?".
  Both are rendered with the processor chat template (add_generation_prompt)
  + "<|endoftext|>", processed with min_pixels=1*28*28,
  max_pixels=2560*28*28 and LEFT padding, and pooled at the LAST position of
  the final hidden state, then MRL-truncated to `dimension` (card default
  1536) and L2-normalized. The card's ``prepare_inputs_for_generation(...,
  cache_position, use_cache=False)`` dance existed only to make its older
  transformers compute mrope position ids on a plain forward; on the pinned
  transformers 5.12.1 a direct forward with position_ids=None runs the same
  get_rope_index path, so the wrapper forwards directly. The card loads with
  flash_attention_2; this wrapper uses the default (sdpa) attention —
  a numerically equivalent kernel choice, not a recipe change.

GME  (Alibaba-NLP/gme-Qwen2-VL-2B-Instruct, repo file modeling_gme_qwen2vl.py):
  The checkpoint's own remote code hard-pins ``transformers<4.52.0`` (a
  ``require_version`` call), so the card's ``trust_remote_code=True`` path
  CANNOT run on the project's pinned transformers 5.12.1. The wrapper
  therefore re-implements that file's ``embed``/``forward`` verbatim:
  fp16 (the card's dtype); processor with min_pixels=256*28*28,
  max_pixels=1280*28*28 and RIGHT padding; images pre-resized by the file's
  copied qwen_vl_utils ``fetch_image``/``smart_resize`` (factor 28,
  4*28*28..16384*28*28); the exact prompt string
  ``<|im_start|>system\\n{instruction}<|im_end|>\\n<|im_start|>user\\n
  {input}<|im_end|>\\n<|im_start|>assistant\\n<|endoftext|>`` where image
  input is ``<|vision_start|><|image_pad|><|vision_end|>``; tokenized with
  truncation to max_length=1800; pooled at the last non-pad token and
  L2-normalized (1536-dim). Instructions replicate the remote code's
  semantics: page batches always use the default instruction "You are a
  helpful assistant."; query batches use ``query_instruction`` (default:
  the card's text->image retrieval instruction "Find an image that matches
  the given text."). CRITICAL fidelity detail: the remote code never calls
  get_rope_index — its pre-4.52 text-model forward used plain sequential
  positions broadcast over the 3 mrope sections — so this wrapper passes
  explicit sequential position_ids of shape (3, batch, seq) to reproduce
  those numerics on the modern composite model. (transformers 5.12.1
  auto-remaps the checkpoint's legacy key layout via its built-in
  "Qwen2VLForConditionalGeneration" WeightRenaming rules.)

Qwen3-VL-Embedding-2B (Qwen/Qwen3-VL-Embedding-2B, card "Sentence
  Transformers" usage — the checkpoint's library_name):
  Loaded via sentence-transformers (5.6.0 recorded at install, 2026-07-02;
  the checkpoint's modules.json requires the ST >= 5.4 module layout:
  Transformer -> lasttoken Pooling -> Normalize). Every input is wrapped
  with the checkpoint's default instruction "Represent the user's input."
  as a system prompt via the chat template (config_sentence_transformers
  default_prompt_name="default"), images are resized by the checkpoint's
  own preprocessor config (4096..1310720 pixels, patch 16, merge 2), pooled
  at the last token and L2-normalized to the card's default 2048 dims
  (full MRL width). bf16 (the checkpoint config dtype).

Heavy libraries (transformers / sentence_transformers) are imported lazily
so this module can be imported without the model stack present.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image

from docrobust.retrieval.base import best_device

# ---------------------------------------------------------------------------
# qwen_vl_utils-equivalent image prefit (verbatim math; both Qwen2-VL cards
# route images through this before the HF processor's own smart resize).
# ---------------------------------------------------------------------------
_IMAGE_FACTOR = 28
_PREFIT_MIN_PIXELS = 4 * 28 * 28
_PREFIT_MAX_PIXELS = 16384 * 28 * 28


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = _IMAGE_FACTOR,
    min_pixels: int = _PREFIT_MIN_PIXELS,
    max_pixels: int = _PREFIT_MAX_PIXELS,
) -> tuple[int, int]:
    """qwen_vl_utils.smart_resize: dims divisible by `factor`, pixel count in
    [min_pixels, max_pixels], aspect ratio approximately preserved."""
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor_by_factor(height / beta, factor)
        w_bar = _floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def _prefit_image(image: Image.Image) -> Image.Image:
    """RGB-convert + smart-resize a PIL image (qwen_vl_utils fetch_image path)."""
    image = image.convert("RGB")
    width, height = image.size
    resized_height, resized_width = smart_resize(height, width)
    if (resized_width, resized_height) != (width, height):
        image = image.resize((resized_width, resized_height))
    return image


def _as_pil(img: np.ndarray | Image.Image) -> Image.Image:
    return img if isinstance(img, Image.Image) else Image.fromarray(img)


# ---------------------------------------------------------------------------
# Pooling / packaging helpers (unit-tested without model downloads)
# ---------------------------------------------------------------------------
def pool_last_token_right_padded(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """(batch, dim) rows at each sequence's LAST NON-PAD position (right padding).

    Mirrors modeling_gme_qwen2vl.GmeQwen2VL.forward's non-left-padding branch
    (``sequence_lengths = pooling_mask.sum(dim=1) - 1``) and the Qwen3-VL
    embedding script's ``_pooling_last``.
    """
    lengths = attention_mask.long().sum(dim=1) - 1
    rows = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[rows, lengths]


def dse_pool(last_hidden_state: torch.Tensor, dimension: int) -> torch.Tensor:
    """DSE card's get_embedding: last position (left padding), MRL slice, L2 norm."""
    reps = last_hidden_state[:, -1]
    return torch.nn.functional.normalize(reps[:, :dimension], p=2, dim=-1)


def _rows_to_fp16_list(reps: torch.Tensor) -> list[torch.Tensor]:
    """(batch, dim) -> per-item 1-D fp16 CPU tensors (the persistence dtype)."""
    reps = reps.detach().to(torch.float16).cpu()
    return [reps[i].clone() for i in range(reps.shape[0])]


def _default_dtype(device: str, cuda_dtype: torch.dtype) -> torch.dtype:
    return cuda_dtype if device.startswith("cuda") else torch.float32


# ---------------------------------------------------------------------------
# Shared skeleton
# ---------------------------------------------------------------------------
class _SingleVectorRetriever:
    """Common batching / packaging for the single-vector wrappers."""

    scoring = "dot"
    _cuda_dtype: torch.dtype = torch.bfloat16

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or best_device()
        self.dtype = dtype or _default_dtype(self.device, self._cuda_dtype)
        self.revision = revision
        self._model: Any = None
        self._processor: Any = None

    # subclasses implement: _load(), _embed_query_batch(texts) -> (B, dim),
    # _embed_page_batch(pils) -> (B, dim)
    def _load(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _embed_query_batch(self, texts: list[str]) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def _embed_page_batch(self, pils: list[Image.Image]) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    @property
    def loaded_revision(self) -> str | None:
        """Commit SHA of the loaded checkpoint when resolvable (provenance row)."""
        if self._model is None:
            return self.revision
        config = getattr(self._model, "config", None)
        return getattr(config, "_commit_hash", None) or self.revision

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]:
        self._load()
        out: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                reps = self._embed_query_batch(list(texts[start : start + batch_size]))
                out.extend(_rows_to_fp16_list(reps))
        return out

    def embed_pages(
        self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 4
    ) -> list[torch.Tensor]:
        self._load()
        out: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                pils = [_as_pil(img) for img in images[start : start + batch_size]]
                reps = self._embed_page_batch(pils)
                out.extend(_rows_to_fp16_list(reps))
        return out


# ---------------------------------------------------------------------------
# DSE — MrLight/dse-qwen2-2b-mrl-v1
# ---------------------------------------------------------------------------
DSE_QUERY_PREFIX = "Query: "
DSE_PAGE_TEXT = "What is shown in this image?"
_DSE_MIN_PIXELS = 1 * 28 * 28
_DSE_MAX_PIXELS = 2560 * 28 * 28


def dse_query_message(query: str) -> list[dict]:
    """One chat message per the DSE card: dummy 28x28 image + 'Query: {q}'."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.new("RGB", (28, 28))},
                {"type": "text", "text": f"{DSE_QUERY_PREFIX}{query}"},
            ],
        }
    ]


def dse_page_message() -> list[dict]:
    """One chat message per the DSE card: page image + fixed question."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": DSE_PAGE_TEXT},
            ],
        }
    ]


class DseQwen2Retriever(_SingleVectorRetriever):
    """DSE (Document Screenshot Embedding) on Qwen2-VL-2B; see module docstring.

    Card: https://huggingface.co/MrLight/dse-qwen2-2b-mrl-v1 (README,
    "How to Use the Model" — followed exactly; deviations documented in the
    module docstring). `dimension` is the card's MRL truncation width
    (default and maximum 1536).
    """

    _cuda_dtype = torch.bfloat16  # card: torch_dtype=torch.bfloat16

    def __init__(
        self,
        model_id: str = "MrLight/dse-qwen2-2b-mrl-v1",
        *,
        dimension: int = 1536,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, **kwargs)
        if not (0 < dimension <= 1536):
            raise ValueError(f"DSE MRL dimension must be in (0, 1536], got {dimension}")
        self.dimension = dimension

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            revision=self.revision,
            min_pixels=_DSE_MIN_PIXELS,
            max_pixels=_DSE_MAX_PIXELS,
        )
        ip = self._processor.image_processor  # belt-and-braces: enforce card budgets
        ip.min_pixels, ip.max_pixels = _DSE_MIN_PIXELS, _DSE_MAX_PIXELS
        ip.size = {"shortest_edge": _DSE_MIN_PIXELS, "longest_edge": _DSE_MAX_PIXELS}
        self._processor.tokenizer.padding_side = "left"  # card: last-token pooling
        self._model = (
            Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id, revision=self.revision, dtype=self.dtype
            )
            .to(self.device)
            .eval()
        )

    def _forward_pooled(self, messages: list[list[dict]], images: list[Image.Image]) -> torch.Tensor:
        texts = [
            self._processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            + "<|endoftext|>"
            for msg in messages
        ]
        inputs = self._processor(
            text=texts, images=images, padding="longest", return_tensors="pt"
        ).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        # Direct forward through the composite base model (no lm_head): its
        # last_hidden_state IS the card's output.hidden_states[-1], and
        # position_ids=None runs the same get_rope_index path the card's
        # prepare_inputs_for_generation(cache_position=0) produced.
        out = self._model.model(**inputs, use_cache=False)
        return dse_pool(out.last_hidden_state, self.dimension)

    def _embed_query_batch(self, texts: list[str]) -> torch.Tensor:
        messages = [dse_query_message(q) for q in texts]
        # Prefit floors the card's dummy at 56x56 (4 merged vision tokens) —
        # identical to the card's process_vision_info(resized_height/width=1).
        dummies = [_prefit_image(Image.new("RGB", (28, 28))) for _ in texts]
        return self._forward_pooled(messages, dummies)

    def _embed_page_batch(self, pils: list[Image.Image]) -> torch.Tensor:
        messages = [dse_page_message() for _ in pils]
        return self._forward_pooled(messages, [_prefit_image(p) for p in pils])


# ---------------------------------------------------------------------------
# GME — Alibaba-NLP/gme-Qwen2-VL-2B-Instruct
# ---------------------------------------------------------------------------
GME_DEFAULT_INSTRUCTION = "You are a helpful assistant."
# The card's text->image retrieval example ("Use with custom code" section).
GME_QUERY_INSTRUCTION = "Find an image that matches the given text."
GME_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
_GME_MIN_PIXELS = 256 * 28 * 28
_GME_MAX_PIXELS = 1280 * 28 * 28
_GME_MAX_LENGTH = 1800


def gme_prompt(instruction: str, text: str | None, has_image: bool) -> str:
    """Exact prompt string of modeling_gme_qwen2vl.GmeQwen2VL.embed."""
    input_str = ""
    if has_image:
        input_str += GME_IMAGE_PLACEHOLDER
    if text is not None:
        input_str += text
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{input_str}<|im_end|>\n"
        f"<|im_start|>assistant\n<|endoftext|>"
    )


class GmeQwen2VLRetriever(_SingleVectorRetriever):
    """GME (General Multimodal Embedder) on Qwen2-VL-2B; see module docstring.

    Card: https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct. The
    checkpoint's own modeling_gme_qwen2vl.py (revision-pinned) is
    re-implemented here because it require_version-pins transformers<4.52.0;
    every constant, prompt and pooling step matches that file.
    """

    _cuda_dtype = torch.float16  # card: torch_dtype="float16"

    def __init__(
        self,
        model_id: str = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
        *,
        query_instruction: str = GME_QUERY_INSTRUCTION,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, **kwargs)
        self.query_instruction = query_instruction

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            revision=self.revision,
            min_pixels=_GME_MIN_PIXELS,
            max_pixels=_GME_MAX_PIXELS,
        )
        ip = self._processor.image_processor
        ip.min_pixels, ip.max_pixels = _GME_MIN_PIXELS, _GME_MAX_PIXELS
        ip.size = {"shortest_edge": _GME_MIN_PIXELS, "longest_edge": _GME_MAX_PIXELS}
        self._processor.tokenizer.padding_side = "right"  # gme_inference convention
        self._model = (
            Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_id, revision=self.revision, dtype=self.dtype
            )
            .to(self.device)
            .eval()
        )

    def _forward_pooled(self, prompts: list[str], images: list[Image.Image] | None) -> torch.Tensor:
        inputs = self._processor(
            text=prompts,
            images=images,
            padding=True,
            truncation=True,
            max_length=_GME_MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        batch, seq_len = inputs["input_ids"].shape
        # Fidelity: the remote code's pre-4.52 text model used PLAIN SEQUENTIAL
        # positions broadcast over the 3 mrope sections (get_rope_index is
        # never called), so sequential (3, B, L) position ids are passed
        # explicitly instead of letting the modern model infer 3-D ones.
        position_ids = (
            torch.arange(seq_len, device=self.device).view(1, 1, -1).expand(3, batch, -1)
        )
        out = self._model.model(**inputs, position_ids=position_ids, use_cache=False)
        pooled = pool_last_token_right_padded(out.last_hidden_state, inputs["attention_mask"])
        return torch.nn.functional.normalize(pooled, p=2, dim=-1)

    def _embed_query_batch(self, texts: list[str]) -> torch.Tensor:
        prompts = [gme_prompt(self.query_instruction, t, has_image=False) for t in texts]
        return self._forward_pooled(prompts, images=None)

    def _embed_page_batch(self, pils: list[Image.Image]) -> torch.Tensor:
        # Page batches are is_query=False in the card's usage -> default instruction.
        prompts = [gme_prompt(GME_DEFAULT_INSTRUCTION, None, has_image=True) for _ in pils]
        return self._forward_pooled(prompts, images=[_prefit_image(p) for p in pils])


# ---------------------------------------------------------------------------
# Qwen3-VL-Embedding-2B — sentence-transformers backend
# ---------------------------------------------------------------------------
class Qwen3VLEmbeddingRetriever(_SingleVectorRetriever):
    """Qwen3-VL-Embedding-2B via sentence-transformers; see module docstring.

    Card: https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B ("Sentence
    Transformers" usage). The checkpoint's ST pipeline applies the default
    instruction prompt, lasttoken pooling and L2 normalization; queries are
    encoded as text inputs, pages as PIL image inputs.
    """

    _cuda_dtype = torch.bfloat16  # checkpoint config dtype

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-Embedding-2B", **kwargs: Any) -> None:
        super().__init__(model_id, **kwargs)

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            self.model_id,
            revision=self.revision,
            device=self.device,
            model_kwargs={"dtype": self.dtype},
        )
        self._model.eval()

    @property
    def loaded_revision(self) -> str | None:
        if self._model is None:
            return self.revision
        try:  # underlying HF model sits inside the first (Transformer) module
            config = self._model[0].model.config
            return getattr(config, "_commit_hash", None) or self.revision
        except Exception:
            return self.revision

    def _encode(self, inputs: list) -> torch.Tensor:
        # Default prompt_name="default" -> "Represent the user's input."
        # (config_sentence_transformers.json); Normalize module L2-normalizes.
        reps = self._model.encode(
            inputs,
            batch_size=len(inputs),
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return reps

    def _embed_query_batch(self, texts: list[str]) -> torch.Tensor:
        return self._encode(list(texts))

    def _embed_page_batch(self, pils: list[Image.Image]) -> torch.Tensor:
        return self._encode([p.convert("RGB") for p in pils])


# ---------------------------------------------------------------------------
# Driver registry (result-row keys per METHODS section 4.2, matrix v2)
# ---------------------------------------------------------------------------
MODEL_SPECS: dict[str, dict] = {
    "dse": {
        "model_id": "MrLight/dse-qwen2-2b-mrl-v1",
        "wrapper": DseQwen2Retriever,
        "embedding_type": "single",
        "revision": "3fde4464ea72da2a863ed8fa51f0f1b8045f0426",  # main @ 2026-07-02
        "batch_default": 4,
        "vram_note": (
            "~4.4 GB bf16 weights; pages cost up to 2560 vision patches each "
            "(card max_pixels) — b2 GPU-smoked on the local 8 GB RTX 4070 "
            "(peak 5.7 GB allocated, 0.32 pages/s), b4+ fine on a 24 GB pod"
        ),
        "license_note": (
            "Apache-2.0 base; checkpoint card tag apache-2.0 "
            "(verified 2026-07-02; METHODS section 4.2 row 5)"
        ),
        "env": "default",
    },
    "gme": {
        "model_id": "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
        "wrapper": GmeQwen2VLRetriever,
        "embedding_type": "single",
        "revision": "9cfa6413f704a7c1cf5064d240748e10c876b286",  # main @ 2026-07-02
        "batch_default": 4,
        "vram_note": (
            "fp16 per card (~4.4 GB weights; fp32 shards on disk, 8.8 GB "
            "download); pages capped at 1280 vision tokens — b4 GPU-smoked "
            "on the local 8 GB RTX 4070 (peak 5.0 GB allocated, 0.60 pages/s)"
        ),
        "license_note": (
            'custom "Built with GME" terms per METHODS section 4.2 row 6; '
            "HF card metadata tag apache-2.0 (checked 2026-07-02)"
        ),
        "env": "default",
    },
    "qwen3_vl_embedding": {
        "model_id": "Qwen/Qwen3-VL-Embedding-2B",
        "wrapper": Qwen3VLEmbeddingRetriever,
        "embedding_type": "single",
        "revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",  # main @ 2026-07-02
        "batch_default": 4,
        "vram_note": (
            "~4.3 GB bf16 weights; pages capped at 1310720 px (~1280 vision "
            "tokens) by the checkpoint preprocessor — b4 GPU-smoked on the "
            "local 8 GB RTX 4070; needs sentence-transformers>=5.4 "
            "(5.6.0 installed 2026-07-02)"
        ),
        "license_note": "Apache-2.0 (METHODS section 4.2 row 10)",
        "env": "default",
    },
}


def build_retriever(key: str, **overrides: Any) -> _SingleVectorRetriever:
    """Construct a wrapper for a MODEL_SPECS row with its PINNED revision.

    `overrides` are forwarded to the wrapper constructor (device, dtype, ...);
    an explicit revision override replaces the pin.
    """
    if key not in MODEL_SPECS:
        raise KeyError(f"unknown single-vector system {key!r}; known: {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[key]
    kwargs: dict[str, Any] = {"revision": spec["revision"], **overrides}
    wrapper: Callable[..., _SingleVectorRetriever] = spec["wrapper"]
    return wrapper(spec["model_id"], **kwargs)
