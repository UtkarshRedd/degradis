"""Matrix-v2 wrappers loaded via transformers trust_remote_code (no colpali-engine).

Covers the two v2 additions that ship their own modeling code on the Hub
(METHODS section 4.2, rows 8-9):

- **jina-embeddings-v4** (``jinaai/jina-embeddings-v4``, ~3.8 B, Qwen2.5-VL-3B):
  the checkpoint's forward returns BOTH a 128-dim/token late-interaction
  embedding and a 2048-dim mean-pooled dense embedding from ONE pass.
  :class:`JinaEmbeddingsV4Wrapper` runs that single forward and exposes two
  Retriever views — result rows ``jina-v4-multi`` (score_maxsim) and
  ``jina-v4-single`` (score_dot) — with a content-fingerprint cache so the
  second view served from the same inputs costs zero extra forwards.
- **Ops-Colqwen3-4B** (``OpenSearch-AI/Ops-Colqwen3-4B``, 4 B, Qwen3-VL):
  ColPali-style late interaction with a 2560-dim projection head (the card's
  headline configuration; Matryoshka prefixes 128/320/640/1280 also work).
  Result row ``ops-colqwen3``.
- **tomoro-colqwen3-embed-8b** (``TomoroAI/tomoro-colqwen3-embed-8b``, ~9 B,
  Qwen3-VL-8B-Instruct + Qwen3-Embedding-8B MERGED model, Apache-2.0,
  rank-2 ViDoRe V3): the APPENDIX ANCHOR row ``tomoro_colqwen3_8b``
  (role="appendix_anchor", reduced grid — added 2026-07-08). ColQwen3-family
  late interaction with a 320-dim projection; ships its OWN remote code
  (``modeling_colqwen3.ColQwen3``), so it does not reuse the Ops classes but
  shares this module's snapshot/trim plumbing and needs the same
  transformers-5 ``mm_token_type_ids`` pass-through (see
  :func:`_make_patched_tomoro_cls`).

Both models require ``trust_remote_code=True``. To keep the executed remote
code AND the weights pinned, ``_load`` resolves the pinned revision to a local
snapshot directory first (``huggingface_hub.snapshot_download``) and loads
from that path — the checkpoint's own ``from_pretrained`` hooks (jina's PEFT
adapter attach, Ops' ``dims`` plumbing) then read every file from the pinned
snapshot instead of refetching ``main``.

Compatibility notes (verified empirically on the pinned local stack,
torch 2.12.1+cu126 / transformers 5.12.1 / peft 0.19.1, 2026-07-02; tomoro
additions verified against the pinned remote code + installed transformers
source 2026-07-08). The cards target transformers 4.x (jina >=4.52.0, Ops
>=4.57.0, tomoro 4.57-era); running them on the pinned 5.12.1 needs six
surgical shims, each guarded and documented at its definition:

- ``_resolve_snapshot``: materializes a symlink-free snapshot copy —
  transformers 5's dynamic-module loader resolves remote-code symlinks into
  ``blobs/`` and loses their relative imports.
- ``_ensure_rope_default_compat``: re-registers the 4.x
  ``ROPE_INIT_FUNCTIONS["default"]`` entry jina's vendored ``qwen2_5_vl.py``
  still looks up (v5 removed it from the dict).
- ``_patch_legacy_tied_weights`` / ``_patch_legacy_processor_attrs``: convert
  jina's 4.x-style ``_tied_weights_keys`` list and restore the processor
  sub-component hints v5 no longer finds through a ``(*args, **kwargs)``
  ``__init__``.
- ``_make_patched_ops_cls``: passes ``mm_token_type_ids`` through to the
  Qwen3-VL backbone (required by v5 M-RoPE; the remote forward drops it).
- ``_make_patched_tomoro_cls``: the same v5 M-RoPE gap for the tomoro
  checkpoint, fixed by injecting the ids at the backbone call site instead of
  copying the remote forward.
- ``_patch_tomoro_config_dataclass``: rewrites the tomoro config's
  ``sub_configs`` annotation to ``ClassVar`` in our materialized snapshot
  copy — v5's config-as-dataclass conversion rejects the checkpoint's
  annotated mutable class default at IMPORT time (matrix-w8 incident,
  2026-07-09).

Model behaviour itself is unmodified: jina's ``from_pretrained`` returns a
``PeftModel`` whose per-task LoRA (``MultiAdapterLinear``) routes on the
``task_label`` kwarg — we always pass ``task_label="retrieval"`` and prefix
queries with ``"Query: "`` per the card's retrieval convention; image prompts
use each processor's fixed "Describe the image." template. Ops-Colqwen3's
processor left-pads queries and appends 10 ``<|endoftext|>`` augmentation
tokens (kept: they attend and score); its MaxSim output was cross-checked
against the checkpoint's own ``score_multi_vector`` reference scorer.

transformers / huggingface_hub are imported lazily so the module stays
importable without the model stack (CLI --help convention, like
colpali_family).
"""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
from PIL import Image

from docrobust.retrieval.base import best_device

JINA_V4_MODEL_ID = "jinaai/jina-embeddings-v4"
JINA_V4_REVISION = "853c867b65b749f3c3c72a06868140d842e04f06"  # resolved 2026-07-02
OPS_COLQWEN3_MODEL_ID = "OpenSearch-AI/Ops-Colqwen3-4B"
OPS_COLQWEN3_REVISION = "e9046ac9487626e3963f20e522dab882ac6d9ba6"  # resolved 2026-07-02
TOMORO_COLQWEN3_MODEL_ID = "TomoroAI/tomoro-colqwen3-embed-8b"
TOMORO_COLQWEN3_REVISION = "49658433ec26b7d6ee8225972e2e33577db9f35f"  # resolved 2026-07-08

JinaMode = Literal["multi", "single"]


def _default_dtype(device: str) -> torch.dtype:
    """bf16 on capable CUDA, fp32 on CPU (matches colpali_family convention)."""
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _resolve_snapshot(
    model_id: str, revision: str | None, *, force_materialize: bool = False
) -> str:
    """Local, symlink-free snapshot path at the pinned revision (hub id if unpinned).

    Loading trust_remote_code checkpoints from a LOCAL PATH is what actually
    pins them: jina's remote ``from_pretrained`` re-downloads its ``adapters/``
    folder from ``main`` when given a hub id, and its processor is constructed
    from ``name_or_path`` without a revision argument.

    Symlink-free because transformers 5.12.1's dynamic-module loader breaks on
    the hub cache's symlinked snapshots: ``get_cached_module_file`` resolves
    the entry-point ``.py`` symlink into ``blobs/`` and then looks for its
    relative imports THERE (``FileNotFoundError: ...blobs/custom_lora_module.py``,
    found empirically 2026-07-02). We copy the snapshot once (symlinks
    dereferenced) into ``<hub cache>/docrobust-materialized/<repo>/<revision>``
    with a ``.complete`` marker for crash-safe reuse.

    ``force_materialize`` returns the private copy even when the hub snapshot
    has no symlinks — required by callers that PATCH files in the returned
    directory (the tomoro config shim): the shared hub cache must never be
    mutated.
    """
    if revision is None:
        if force_materialize:
            raise ValueError(
                f"{model_id}: force_materialize requires a pinned revision - "
                "patching callers must never receive a bare hub id (the shared "
                "cache would be mutated)"
            )
        return model_id
    from huggingface_hub import snapshot_download  # lazy: heavy import chain
    from huggingface_hub.constants import HF_HUB_CACHE

    snap = Path(snapshot_download(model_id, revision=revision))
    if not force_materialize and not any(p.is_symlink() for p in snap.rglob("*")):
        return str(snap)
    target = Path(HF_HUB_CACHE) / "docrobust-materialized" / model_id.replace("/", "--") / revision
    marker = target / ".complete"
    if not marker.exists():
        if target.exists():
            shutil.rmtree(target)  # debris from an interrupted copy
        shutil.copytree(snap, target)  # symlinks dereferenced by default
        marker.touch()
    return str(target)


def _patch_tomoro_config_dataclass(src: str | Path) -> None:
    """Rewrite the tomoro config's ``sub_configs`` annotation to ``ClassVar``.

    transformers 5.x converts every ``PretrainedConfig`` subclass into a
    dataclass (``configuration_utils.__init_subclass__`` calls
    ``dataclass(cls, ...)``), and the checkpoint's ``ColQwen3Config`` (written
    for 4.57-era transformers) declares ``sub_configs: dict[str, Any] = {...}``
    — an annotated mutable class default the dataclass machinery rejects at
    IMPORT time (``ValueError: mutable default ... for field sub_configs``;
    found empirically 2026-07-09 — the row could never even import under the
    pinned 5.12.1). Native 5.x configs declare ``sub_configs`` as a
    ``ClassVar``, which dataclass conversion ignores while transformers still
    reads it as a plain class attribute; this shim applies the same spelling
    to OUR MATERIALIZED COPY of the snapshot (never the shared hub cache —
    callers must resolve with ``force_materialize=True``). Idempotent; loud
    failure when the file matches neither the original nor the patched
    spelling, so upstream drift cannot be silently half-patched.
    """
    path = Path(src) / "configuration_colqwen3.py"
    text = path.read_text(encoding="utf-8")
    patched_ann = "sub_configs: ClassVar[dict[str, Any]] = {"
    if patched_ann in text:
        return  # already patched (idempotent across restarts)
    original_ann = "sub_configs: dict[str, Any] = {"
    original_imp = "from typing import Any\n"
    # Uniqueness, not mere presence: a docstring/comment occurrence would make
    # replace(..., 1) half-patch the file silently (review 2026-07-09).
    if text.count(original_ann) != 1 or text.count(original_imp) != 1:
        raise ValueError(
            f"{path}: expected the known 4.57-era sub_configs declaration "
            "exactly once; the pinned remote code changed - update "
            "_patch_tomoro_config_dataclass"
        )
    text = text.replace(original_imp, "from typing import Any, ClassVar\n", 1)
    text = text.replace(original_ann, patched_ann, 1)
    # Atomic + byte-stable: a mid-write kill must never leave a truncated file
    # behind the materialized dir's .complete marker, and the patched bytes
    # must match across Windows/Linux (newline pinned to \n).
    tmp = path.with_suffix(".py.docrobust-tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _to_pils(images: Sequence[np.ndarray | Image.Image]) -> list[Image.Image]:
    return [img if isinstance(img, Image.Image) else Image.fromarray(img) for img in images]


def _trim_multi(embeddings: torch.Tensor, attention_mask: torch.Tensor) -> list[torch.Tensor]:
    """Per-item (n_real_tokens, dim) fp16 CPU tensors; pad rows dropped.

    Boolean-mask indexing keeps only positions with mask==1, so it is correct
    for right-padded (jina) AND left-padded (Ops-Colqwen3) batches.
    """
    out: list[torch.Tensor] = []
    emb = embeddings.to(torch.float16).cpu()
    mask = attention_mask.bool().cpu()
    for i in range(emb.shape[0]):
        out.append(emb[i][mask[i]].clone())
    return out


# ---------------------------------------------------------------------------
# Content fingerprints (jina one-pass sharing)
# ---------------------------------------------------------------------------
def fingerprint_texts(texts: Sequence[str]) -> str:
    """Order-sensitive sha256 over the exact query strings."""
    h = hashlib.sha256(b"texts:v1")
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def fingerprint_images(images: Sequence[np.ndarray | Image.Image]) -> str:
    """Order-sensitive sha256 over FULL pixel content (shape + dtype + bytes).

    Full-content hashing is deliberate: sampling a subset of pages could
    collide two corruption conditions that happen to agree on the sampled
    pages, silently reusing the wrong embeddings. Hash cost is trivial next
    to a 3.8 B-parameter forward.
    """
    h = hashlib.sha256(b"images:v1")
    for img in images:
        arr = np.asarray(img)
        meta = f"{arr.shape}:{arr.dtype.str}".encode("ascii")
        h.update(len(meta).to_bytes(8, "little"))
        h.update(meta)
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


@dataclass
class DualEmbeddings:
    """One encode pass, both readouts (already trimmed / pooled, fp16 CPU)."""

    multi: list[torch.Tensor]  # per item: (n_tokens, 128)
    single: list[torch.Tensor]  # per item: (2048,), L2-normalized


def _ensure_rope_default_compat() -> None:
    """Re-register the 4.x ``"default"`` RoPE entry for jina's vendored code.

    transformers 5 dropped ``ROPE_INIT_FUNCTIONS["default"]`` (native models
    special-case rope_type == "default" via a method BEFORE the dict lookup),
    but jina-v4's vendored ``qwen2_5_vl.py`` still resolves it through the
    dict (KeyError: 'default', found empirically 2026-07-02). The dict is
    documented as user-extensible; the shim reproduces the 4.x
    ``_compute_default_rope_parameters`` math (inv_freq from rope_theta,
    attention scaling 1.0) and is a no-op for every native v5 model.
    """
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    if "default" in ROPE_INIT_FUNCTIONS:
        return

    def _compute_default_rope_parameters(
        config=None, device=None, seq_len=None, **rope_kwargs
    ) -> tuple[torch.Tensor, float]:
        base = getattr(config, "rope_theta", None)
        if base is None:
            base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS["default"] = _compute_default_rope_parameters


def _patch_legacy_tied_weights(model_cls: type) -> None:
    """Convert 4.x list-form ``_tied_weights_keys`` to the 5.x dict form.

    jina-v4's vendored ``Qwen2_5_VLForConditionalGeneration`` declares
    ``_tied_weights_keys = ["lm_head.weight"]``; transformers 5's
    ``get_expanded_tied_weights_keys`` requires a {target: source} dict and
    crashes on the list (AttributeError: 'list' object has no attribute
    'keys', found empirically 2026-07-02). The lm_head source in this
    architecture is ``model.language_model.embed_tokens.weight`` (matches
    the native v5 qwen2_5_vl mapping). Loud failure on any OTHER legacy
    list so an upstream code change cannot be mis-tied silently.
    """
    for klass in model_cls.__mro__:
        tied = klass.__dict__.get("_tied_weights_keys")
        if isinstance(tied, (list, tuple)):
            if list(tied) == ["lm_head.weight"]:
                klass._tied_weights_keys = {
                    "lm_head.weight": "model.language_model.embed_tokens.weight"
                }
            else:
                raise ValueError(
                    f"{klass.__name__} has legacy list-form _tied_weights_keys {tied!r}; "
                    "update _patch_legacy_tied_weights with its {target: source} mapping"
                )


def _patch_legacy_processor_attrs(proc_cls: type) -> None:
    """Give jina's processor the legacy ``*_class`` hints transformers 5 needs.

    ``JinaEmbeddingsV4Processor.__init__`` is ``(*args, **kwargs)``, so v5's
    ``get_attributes()`` finds no modality parameters in the signature and
    falls back to scanning ``cls.__dict__`` for ``<attr>_class`` hints — which
    live on the PARENT class and are invisible there. Result: zero
    sub-components loaded and ``tokenizer=None`` crashes in the vendored
    ``Qwen2_5_VLProcessor.__init__`` (found empirically 2026-07-02).

    We add exactly TWO hints, in the parent's positional order, and
    deliberately OMIT video_processor: the repo (built for 4.x) ships no
    video-processor config, jina never processes videos, and the trailing
    ``video_processor=None`` positional arg is dropped by the zip in
    ``ProcessorMixin.__init__`` when only two attributes are declared —
    whereas a declared-but-None attribute would fail the class check.
    """
    if any(k.endswith("_class") for k in proc_cls.__dict__):
        return
    proc_cls.image_processor_class = "AutoImageProcessor"
    proc_cls.tokenizer_class = "AutoTokenizer"


# ---------------------------------------------------------------------------
# jina-embeddings-v4: one checkpoint, two result rows
# ---------------------------------------------------------------------------
class JinaEmbeddingsV4Wrapper:
    """Owns the (lazily loaded) checkpoint and the one-pass dual cache.

    Not itself a Retriever — use the :attr:`multi` / :attr:`single` views,
    or call :meth:`embed_queries_dual` / :meth:`embed_pages_dual` directly
    from a driver that writes both score matrices per condition. The stock
    driver path is ``runner.evaluate_group([wrapper.multi, wrapper.single],
    ...)``, which interleaves the views per corpus batch so both matrices are
    written from one encode pass per condition (runner module docstring,
    GROUPED DUAL-WRITE).

    One-pass contract: each embed call caches its (fingerprint -> dual
    result) for the MOST RECENT input batch per kind. A driver that
    interleaves — ``multi.embed_pages(imgs)`` then ``single.embed_pages(imgs)``
    on the same inputs — pays exactly one forward. Memory stays bounded at one
    input batch's embeddings per kind.
    """

    def __init__(
        self,
        model_id: str = JINA_V4_MODEL_ID,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        revision: str | None = JINA_V4_REVISION,
        max_pixels: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or best_device()
        # CPU: bf16 halves resident memory vs fp32 and oneDNN supports it —
        # matters for a 3.8 B validation forward on a laptop.
        self.dtype = dtype or (
            _default_dtype(self.device) if self.device.startswith("cuda") else torch.bfloat16
        )
        self.revision = revision
        self.max_pixels = max_pixels
        self._model = None
        self._processor = None
        self._cache: dict[str, tuple[str, DualEmbeddings]] = {}  # kind -> (fp, result)

        self.multi = JinaV4View(self, "multi")
        self.single = JinaV4View(self, "single")

    # -- loading -----------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        _ensure_rope_default_compat()
        src = _resolve_snapshot(self.model_id, self.revision)
        # Resolve the remote class directly (config.json auto_map:
        # AutoModel -> modeling_jina_embeddings_v4.JinaEmbeddingsV4Model) so
        # the legacy tied-weights declaration can be patched BEFORE
        # instantiation — AutoModel would crash inside cls(config).
        model_cls = get_class_from_dynamic_module(
            "modeling_jina_embeddings_v4.JinaEmbeddingsV4Model", src
        )
        _patch_legacy_tied_weights(model_cls)
        import sys as _sys

        _patch_legacy_processor_attrs(
            _sys.modules[model_cls.__module__].JinaEmbeddingsV4Processor
        )
        # torch_dtype (not dtype): the checkpoint's own from_pretrained fills
        # in torch_dtype="auto" unless the caller sets it.
        model = model_cls.from_pretrained(
            src,
            torch_dtype=self.dtype,
            device_map=self.device,
        )
        model.eval()
        self._model = model
        self._processor = model.processor  # constructed by the remote code from `src`
        if self.max_pixels is not None:
            self._processor.image_processor.max_pixels = self.max_pixels

    @property
    def loaded_revision(self) -> str | None:
        """Pinned revision (provenance row; local-path load keeps it exact)."""
        return self.revision

    # -- one forward, both readouts -----------------------------------------
    def _forward_dual(self, batch: dict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        batch = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        if self.device.startswith("cuda"):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = self._model(task_label="retrieval", **batch)
        else:
            out = self._model(task_label="retrieval", **batch)
        multi = _trim_multi(out.multi_vec_emb, batch["attention_mask"])
        single = [v.clone() for v in out.single_vec_emb.to(torch.float16).cpu()]
        return multi, single

    def _encode_dual(
        self, kind: str, items: Sequence, batch_size: int
    ) -> DualEmbeddings:
        """Uncached encode; tests substitute this to count forwards."""
        self._load()
        multi: list[torch.Tensor] = []
        single: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(items), batch_size):
                chunk = list(items[start : start + batch_size])
                if kind == "queries":
                    batch = self._processor.process_texts(chunk, prefix="Query")
                else:
                    batch = self._processor.process_images(_to_pils(chunk))
                m, s = self._forward_dual(dict(batch))
                multi.extend(m)
                single.extend(s)
        return DualEmbeddings(multi=multi, single=single)

    def _embed_dual_cached(
        self, kind: str, items: Sequence, batch_size: int, fingerprint: str
    ) -> DualEmbeddings:
        cached = self._cache.get(kind)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        result = self._encode_dual(kind, items, batch_size)
        self._cache[kind] = (fingerprint, result)
        return result

    def embed_queries_dual(self, texts: Sequence[str], batch_size: int = 8) -> DualEmbeddings:
        return self._embed_dual_cached("queries", texts, batch_size, fingerprint_texts(texts))

    def embed_pages_dual(
        self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 4
    ) -> DualEmbeddings:
        return self._embed_dual_cached("pages", images, batch_size, fingerprint_images(images))


class JinaV4View:
    """Retriever-protocol view over one readout of the shared dual encoder.

    ``model_id`` is suffixed ``#multi`` / ``#single`` so the two result rows
    persist to distinct ``matrices/<model_slug>/...`` trees ('#' is legal in
    Windows and POSIX file names and survives ``matrices.model_slug``).
    """

    def __init__(self, owner: JinaEmbeddingsV4Wrapper, mode: JinaMode) -> None:
        if mode not in ("multi", "single"):
            raise ValueError(f"mode must be 'multi' or 'single', got {mode!r}")
        self._owner = owner
        self.mode: JinaMode = mode
        self.scoring = "maxsim" if mode == "multi" else "dot"
        self.model_id = f"{owner.model_id}#{mode}"

    @property
    def loaded_revision(self) -> str | None:
        return self._owner.loaded_revision

    def embed_queries(self, texts: Sequence[str], batch_size: int = 8) -> list[torch.Tensor]:
        dual = self._owner.embed_queries_dual(texts, batch_size=batch_size)
        return dual.multi if self.mode == "multi" else dual.single

    def embed_pages(
        self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 4
    ) -> list[torch.Tensor]:
        dual = self._owner.embed_pages_dual(images, batch_size=batch_size)
        return dual.multi if self.mode == "multi" else dual.single


def load_jina_v4_dual(**kwargs) -> dict[str, JinaV4View]:
    """Both jina-v4 result rows over ONE shared checkpoint / encode pass.

    Driver entry point (MODEL_SPECS ``group_loader``): returns
    ``{"jina-v4-multi": <view>, "jina-v4-single": <view>}``; feed both views to
    ``runner.evaluate_group`` so each condition is encoded once and BOTH score
    matrices are written from that pass. kwargs go to
    :class:`JinaEmbeddingsV4Wrapper`.
    """
    wrapper = JinaEmbeddingsV4Wrapper(**kwargs)
    return {"jina-v4-multi": wrapper.multi, "jina-v4-single": wrapper.single}


def jina_v4_multi(**kwargs) -> JinaV4View:
    """Standalone multi-vector row (loads its own checkpoint; prefer
    :func:`load_jina_v4_dual` when running both rows)."""
    return JinaEmbeddingsV4Wrapper(**kwargs).multi


def jina_v4_single(**kwargs) -> JinaV4View:
    """Standalone single-vector row (loads its own checkpoint; prefer
    :func:`load_jina_v4_dual` when running both rows)."""
    return JinaEmbeddingsV4Wrapper(**kwargs).single


# ---------------------------------------------------------------------------
# Ops-Colqwen3-4B (Qwen3-VL generation, late interaction)
# ---------------------------------------------------------------------------
def _make_patched_ops_cls(base_cls: type) -> type:
    """Subclass the remote OpsColQwen3Model with a fixed ``forward``.

    transformers 5.12.1's Qwen3VLModel REQUIRES ``mm_token_type_ids`` whenever
    ``image_grid_thw`` is passed (M-RoPE 3-D position ids). The checkpoint's
    remote forward (written for transformers 4.57) calls the backbone with a
    fixed argument list and silently DROPS the ``mm_token_type_ids`` its own
    processor returns -> ValueError on any image batch (found empirically
    2026-07-02). This override reproduces the pinned remote forward
    line-for-line and adds the single pass-through. Safe to pin: the remote
    code is loaded at revision OPS_COLQWEN3_REVISION, so the copied logic
    cannot drift under us.
    """

    class OpsColQwen3ModelPatched(base_cls):
        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            mm_token_type_ids=None,
            **kwargs,
        ) -> torch.Tensor:
            has_pixel_values = pixel_values is not None
            if has_pixel_values:
                if image_grid_thw is None:
                    raise ValueError(
                        "`image_grid_thw` must be provided when `pixel_values` is passed."
                    )
                if not torch.is_tensor(image_grid_thw):
                    image_grid_thw = torch.as_tensor(image_grid_thw, device=pixel_values.device)
                offsets = image_grid_thw.prod(dim=1)
                unpadded = [
                    seq[: int(offset.item())] for seq, offset in zip(pixel_values, offsets)
                ]
                pixel_values = torch.cat(unpadded, dim=0) if unpadded else None

            extra = {}
            if mm_token_type_ids is not None:
                extra["mm_token_type_ids"] = mm_token_type_ids  # the pass-through fix
            outputs = self.qwen3vl(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
                **extra,
            )

            proj = self.custom_text_proj(outputs.last_hidden_state)
            if self.dims < self.config.text_config.hidden_size:
                proj = proj[..., : self.dims]
            proj = proj / proj.norm(dim=-1, keepdim=True)
            if attention_mask is not None:
                proj = proj * attention_mask.unsqueeze(-1)
            if has_pixel_values and self.mask_non_image_embeddings and input_ids is not None:
                proj = proj * (input_ids == self.config.image_token_id).unsqueeze(-1)
            return proj

    OpsColQwen3ModelPatched.__name__ = f"{base_cls.__name__}Patched"
    return OpsColQwen3ModelPatched


class OpsColQwen3Retriever:
    """Late-interaction retriever over OpenSearch-AI's Qwen3-VL checkpoint.

    Satisfies the Retriever protocol with scoring="maxsim". The checkpoint's
    forward already L2-normalizes per token and zeroes pad positions; we
    additionally TRIM pad rows per the docrobust embedding contract (the
    processor left-pads, so trimming must be mask-based, not slice-based).

    ``dims``: projection width kept per token (card headline 2560 = full
    hidden size; Matryoshka prefixes 128/320/640/1280 are card-sanctioned).
    At 2560/fp16 a full 6.7 K-page subset's token embeddings occupy ~20×
    the 128-dim models' footprint — score per subset and free, or truncate.
    """

    scoring = "maxsim"

    def __init__(
        self,
        model_id: str = OPS_COLQWEN3_MODEL_ID,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        revision: str | None = OPS_COLQWEN3_REVISION,
        dims: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or best_device()
        self.dtype = dtype or _default_dtype(self.device)
        self.revision = revision
        self.dims = dims
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor  # lazy: heavy import
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        src = _resolve_snapshot(self.model_id, self.revision)
        base_cls = get_class_from_dynamic_module(
            "modeling_ops_colqwen3.OpsColQwen3Model", src
        )
        model_cls = _make_patched_ops_cls(base_cls)
        kwargs: dict = {}
        if self.dims is not None:
            kwargs["dims"] = self.dims  # else remote code reads config.dims (2560)
        self._model = model_cls.from_pretrained(
            src,
            dtype=self.dtype,
            device_map=self.device,
            **kwargs,
        ).eval()
        self._processor = AutoProcessor.from_pretrained(src, trust_remote_code=True)

    @property
    def loaded_revision(self) -> str | None:
        return self.revision

    def _embed(self, batch: dict) -> list[torch.Tensor]:
        batch = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        embeddings = self._model(**batch)  # (B, T, dims), normalized, pads zeroed
        return _trim_multi(embeddings, batch["attention_mask"])

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]:
        self._load()
        results: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self._processor.process_queries(list(texts[start : start + batch_size]))
                results.extend(self._embed(dict(batch)))
        return results

    def embed_pages(
        self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 4
    ) -> list[torch.Tensor]:
        self._load()
        results: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = self._processor.process_images(_to_pils(images[start : start + batch_size]))
                results.extend(self._embed(dict(batch)))
        return results


# ---------------------------------------------------------------------------
# TomoroAI/tomoro-colqwen3-embed-8b (APPENDIX ANCHOR; Qwen3-VL-8B merged model)
# ---------------------------------------------------------------------------
def _mm_token_type_ids(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """Text (0) / image (1) token-type ids, computed exactly like the Tomoro
    processor does when asked (``mm_token_type_ids[ids == image_token_id] = 1``).

    The wrapper computes them itself because the checkpoint's
    ``process_images`` does not forward ``return_mm_token_type_ids`` (verified
    at the pinned revision, 2026-07-08); videos never occur in our use, so the
    video type (2) is never needed.
    """
    return (input_ids == image_token_id).long()


def _make_patched_tomoro_cls(base_cls: type) -> type:
    """Subclass the remote ColQwen3 with an ``mm_token_type_ids`` pass-through.

    Same transformers-5 gap as Ops-Colqwen3 (see :func:`_make_patched_ops_cls`):
    Qwen3VLModel on the pinned 5.12.1 REQUIRES ``mm_token_type_ids`` whenever
    ``image_grid_thw`` is passed (M-RoPE; hard ValueError otherwise, verified
    against the installed transformers source 2026-07-08), and the checkpoint's
    remote ``forward`` (written for 4.57-era transformers) calls
    ``self.vlm.model(...)`` with a fixed argument list that has no
    ``mm_token_type_ids`` anywhere in the file.

    Unlike the Ops patch (which reproduces the remote forward line-for-line),
    this one leaves the pinned remote forward UNTOUCHED and injects the ids at
    its single backbone call site: ``self.vlm.model`` gets a per-call instance-
    level ``forward`` override that adds the kwarg, restored in a ``finally``.
    Works because ``nn.Module.__call__`` resolves ``self.forward`` through the
    instance first; single-threaded inference use only (the whole harness is).
    """

    class TomoroColQwen3Patched(base_cls):
        def forward(self, *args, mm_token_type_ids=None, **kwargs):
            if mm_token_type_ids is None:
                return super().forward(*args, **kwargs)
            inner = self.vlm.model  # the Qwen3VLModel the remote forward calls
            original = inner.forward  # bound class-level forward

            def forward_with_ids(*a, **k):
                k.setdefault("mm_token_type_ids", mm_token_type_ids)
                return original(*a, **k)

            had_instance_forward = "forward" in inner.__dict__
            previous = inner.__dict__.get("forward")
            inner.forward = forward_with_ids
            try:
                return super().forward(*args, **kwargs)
            finally:
                if had_instance_forward:
                    inner.forward = previous
                else:
                    del inner.forward

    TomoroColQwen3Patched.__name__ = f"{base_cls.__name__}Patched"
    return TomoroColQwen3Patched


class TomoroColQwen3Retriever:
    """Late-interaction retriever over Tomoro's merged ColQwen3 checkpoint.

    APPENDIX ANCHOR (added 2026-07-08): Apache-2.0, ~9 B, rank-2 on ViDoRe V3
    (0.6113 avg nDCG@5 EN at card publication) — anchors the appendix's
    "near-SOTA scale" comparison on the reduced grid without joining the
    headline matrix. Satisfies the Retriever protocol with scoring="maxsim".

    Card recipe parity (verified 2026-07-08): the processor is loaded with
    ``max_num_visual_tokens=1280`` exactly as the card's usage snippet does;
    the remote forward L2-normalizes per token, zeroes pad positions via the
    attention mask, and returns ``ColQwen3ForRetrievalOutput.embeddings`` of
    shape (B, T, 320). The processor LEFT-pads and appends 10 pad-token query-
    augmentation tokens (kept: they attend and score, the Ops convention), so
    trimming is mask-based (:func:`_trim_multi`). The processor's own
    ``score_multi_vector`` is the reference scorer for the @slow smoke test.
    """

    scoring = "maxsim"

    def __init__(
        self,
        model_id: str = TOMORO_COLQWEN3_MODEL_ID,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        revision: str | None = TOMORO_COLQWEN3_REVISION,
        max_num_visual_tokens: int = 1280,
    ) -> None:
        self.model_id = model_id
        self.device = device or best_device()
        # bf16 on CPU too: ~18 GB resident instead of ~36 GB fp32 — the
        # difference between the local CPU smoke fitting 31 GB RAM or not.
        self.dtype = dtype or (
            _default_dtype(self.device) if self.device.startswith("cuda") else torch.bfloat16
        )
        self.revision = revision
        self.max_num_visual_tokens = max_num_visual_tokens
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor  # lazy: heavy import
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        # force_materialize: the config shim below EDITS a file, which must
        # never touch the shared hub cache (only our private copy).
        src = _resolve_snapshot(self.model_id, self.revision, force_materialize=True)
        try:
            _patch_tomoro_config_dataclass(src)
        except ValueError:
            # Self-heal a corrupt materialized copy (e.g. an interrupted write
            # from a pre-atomic version): re-copy from the pristine hub
            # snapshot once, then let a genuine drift error propagate.
            shutil.rmtree(src, ignore_errors=True)
            src = _resolve_snapshot(self.model_id, self.revision, force_materialize=True)
            _patch_tomoro_config_dataclass(src)
        # config.json auto_map: AutoModel -> modeling_colqwen3.ColQwen3
        base_cls = get_class_from_dynamic_module("modeling_colqwen3.ColQwen3", src)
        model_cls = _make_patched_tomoro_cls(base_cls)
        self._model = model_cls.from_pretrained(
            src,
            dtype=self.dtype,
            device_map=self.device,
        ).eval()
        self._processor = AutoProcessor.from_pretrained(
            src,
            trust_remote_code=True,
            max_num_visual_tokens=self.max_num_visual_tokens,  # card recipe
        )

    @property
    def loaded_revision(self) -> str | None:
        return self.revision

    def _embed(self, batch: dict) -> list[torch.Tensor]:
        batch = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        # transformers-5 M-RoPE needs the ids on every image batch; text-only
        # batches (no image_grid_thw) must NOT trigger the pass-through.
        mm_ids = batch.pop("mm_token_type_ids", None)
        if batch.get("image_grid_thw") is not None and mm_ids is None:
            mm_ids = _mm_token_type_ids(batch["input_ids"], self._model.config.image_token_id)
        if mm_ids is not None:
            out = self._model(**batch, mm_token_type_ids=mm_ids)
        else:
            out = self._model(**batch)
        # (B, T, 320), per-token normalized, pads zeroed by the remote forward
        return _trim_multi(out.embeddings, batch["attention_mask"])

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]:
        self._load()
        results: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self._processor.process_texts(list(texts[start : start + batch_size]))
                results.extend(self._embed(dict(batch)))
        return results

    def embed_pages(
        self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 2
    ) -> list[torch.Tensor]:
        self._load()
        results: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = self._processor.process_images(_to_pils(images[start : start + batch_size]))
                results.extend(self._embed(dict(batch)))
        return results


# ---------------------------------------------------------------------------
# Driver specs (result-row key -> spec; convention shared by wrapper modules)
# ---------------------------------------------------------------------------
MODEL_SPECS: dict[str, dict] = {
    "jina-v4-multi": {
        "model_id": JINA_V4_MODEL_ID,
        "wrapper": jina_v4_multi,
        "embedding_type": "multi",
        "revision": JINA_V4_REVISION,
        "batch_default": 8,
        "vram_note": (
            "bf16 weights ~7.9 GB; 8.6 GB allocated in the local batch-1 smoke, i.e. "
            "runs on the 8 GB laptop card only via WDDM paging -> pod GPU for real "
            "runs. NOTE: the vendored 4.x forward also materializes full lm_head "
            "logits it never uses; keep sequence*batch modest."
        ),
        "license_note": (
            "Qwen-Research-derived (base Qwen2.5-VL-3B); eval + score publication OK; "
            "no fine-tune (METHODS 4.2 row 8 / 3.5)"
        ),
        # legacy4x (2026-07-09): the checkpoint's vendored 4.x Qwen2.5-VL code
        # silently degrades under transformers 5.12.1 (vision-side embedding
        # collapse; even the model's OWN encode API scores random) and is
        # quality-proven under 4.57.3 (local CPU gold ranks [1,1,1,2]/[1,1,1,1]).
        "env": "legacy4x",
        "modes": ["multi", "single"],
        # Both rows share ONE encode pass. Driver contract: rows carrying the
        # same encode_group are built together via group_loader() (returns
        # {row_key: view}) and run through runner.evaluate_group, which writes
        # every row's matrix from a single forward pass per condition.
        "encode_group": "jina-v4",
        "group_loader": load_jina_v4_dual,
    },
    "jina-v4-single": {
        "model_id": JINA_V4_MODEL_ID,
        "wrapper": jina_v4_single,
        "embedding_type": "single",
        "revision": JINA_V4_REVISION,
        "batch_default": 8,
        "vram_note": "shares the jina-v4-multi encode pass (zero extra GPU cost via dual cache)",
        "license_note": (
            "Qwen-Research-derived (base Qwen2.5-VL-3B); eval + score publication OK; "
            "no fine-tune (METHODS 4.2 row 8 / 3.5)"
        ),
        "env": "legacy4x",  # see jina-v4-multi: 4.57-era remote code
        "modes": ["multi", "single"],
        "encode_group": "jina-v4",  # see jina-v4-multi: run via group_loader + evaluate_group
        "group_loader": load_jina_v4_dual,
    },
    "ops-colqwen3": {
        "model_id": OPS_COLQWEN3_MODEL_ID,
        "wrapper": OpsColQwen3Retriever,
        "embedding_type": "multi",
        "revision": OPS_COLQWEN3_REVISION,
        "batch_default": 4,
        "vram_note": (
            "bf16 weights ~8.9 GB -> pod GPU only (local validation = CPU forward). "
            "dims=2560 token embeddings are ~20x a 128-dim model's RAM at scoring "
            "time; score per subset or truncate to a Matryoshka prefix."
        ),
        "license_note": "Apache-2.0 (METHODS 4.2 row 9)",
        "env": "default",
    },
    "tomoro_colqwen3_8b": {
        "model_id": TOMORO_COLQWEN3_MODEL_ID,
        "wrapper": TomoroColQwen3Retriever,
        "embedding_type": "multi",
        "revision": TOMORO_COLQWEN3_REVISION,
        "batch_default": 2,
        "vram_note": (
            "~9 B merged model (Qwen3-VL-8B-Instruct + Qwen3-Embedding-8B); bf16 "
            "weights ~18 GB -> fits the 24 GB pod card only at small batch "
            "(batch_default 2); local validation = CPU bf16 forward smoke. 320-dim "
            "tokens keep scoring RAM modest (~2.5x a 128-dim model)."
        ),
        "license_note": (
            "Apache-2.0 (verified 2026-07-08); rank-2 ViDoRe V3 EN at card "
            "publication (0.6113 avg nDCG@5) - the appendix's near-SOTA anchor."
        ),
        # legacy4x (2026-07-09): 4.57-era remote code cannot even import under
        # transformers 5.12.1 (dataclass conversion rejects its config; the
        # shim fixes import but 5.x config machinery then breaks deeper).
        # Quality-proven under 4.57.3 (local CPU gold ranks [1,2,1,2], no shim).
        "env": "legacy4x",
        "grid": "reduced",  # clean + 12 x {2,4} = 25 conditions (appendix scope)
        "role": "appendix_anchor",
    },
}
