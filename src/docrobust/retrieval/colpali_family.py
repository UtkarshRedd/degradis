"""colpali-engine wrapper: one Retriever class parameterized by model id.

Covers matrix-v2 rows 1-4 (METHODS section 4.2): ColPali v1.3, ColQwen2,
ColQwen2.5, and ColModernVBERT — the model/processor classes are resolved from
the model id, so switching systems is a CLI flag, not a code change. Pinned
revisions and driver metadata live in MODEL_SPECS at the bottom.

ColModernVBERT note (verified EMPIRICALLY 2026-07-02, local GPU): despite the
model card pointing at an unmerged colpali branch, colpali-engine 0.3.17's
in-tree ``ColModernVBert``/``ColModernVBertProcessor`` load
``ModernVBERT/colmodernvbert`` directly on transformers 5.12.1 (which ships
``ModernVBertModel`` natively) — no trust_remote_code fallback needed, so
none was added to multi_vector_v2.

Environment note (recorded at W5 install, 2026-07-02): colpali-engine 0.3.17
pins torch<2.12.0 but was installed with --no-deps on top of the project's
pinned torch 2.12.1+cu126 stack; resolved deps: transformers 5.12.1,
peft 0.19.1, accelerate 1.14.0, tokenizers 0.22.2, safetensors 0.8.0,
torchvision 0.27.1+cu126 (pre-existing). A dummy CUDA forward was verified on
the RTX 4070 Laptop GPU. If colpali-engine is ever reinstalled WITHOUT
--no-deps, pip will replace torch — do not let it.

colpali_engine is imported lazily so this module can be imported (e.g. by the
CLI's --help) without the model stack present.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from docrobust.retrieval.base import best_device

# Ordered: more specific substrings first ("colqwen2.5" before "colqwen2").
# Values are (model_class_name, processor_class_name) in colpali_engine.models.
_FAMILY_BY_SUBSTRING: tuple[tuple[str, str, str], ...] = (
    ("colsmol", "ColIdefics3", "ColIdefics3Processor"),
    ("colidefics3", "ColIdefics3", "ColIdefics3Processor"),
    ("colqwen2.5", "ColQwen2_5", "ColQwen2_5_Processor"),
    ("colqwen2", "ColQwen2", "ColQwen2Processor"),
    ("colmodernvbert", "ColModernVBert", "ColModernVBertProcessor"),
    ("colpali", "ColPali", "ColPaliProcessor"),
)


def resolve_family(model_id: str) -> tuple[str, str]:
    """(model_class_name, processor_class_name) for a HF model id."""
    lowered = model_id.lower()
    for substring, model_cls, proc_cls in _FAMILY_BY_SUBSTRING:
        if substring in lowered:
            return model_cls, proc_cls
    raise ValueError(
        f"cannot resolve a colpali-engine class for {model_id!r}; known substrings: "
        f"{[s for s, _, _ in _FAMILY_BY_SUBSTRING]}"
    )


def _default_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


_PEFT_PREFIXES = ("base_model.model.", "model.")


def base_key_mapping_fix(model_cls: type) -> dict[str, str] | None:
    """Corrected checkpoint key mapping for the ColQwen2/ColQwen2_5 classes.

    matrix-w11 incident 2026-07-09: colpali-engine 0.3.17's
    ``_checkpoint_conversion_mapping`` for these classes covers only
    ``^model\\.layers``, but the vidore BASE repos also store
    ``model.embed_tokens.weight`` and ``model.norm.weight`` in the
    pre-transformers-5 dialect. Without the two extra rules, transformers
    5.12.1 silently RE-INITIALIZES the token-embedding matrix and final
    RMSNorm (near-random retrieval: clean nDCG@5 0.036/0.055 on-pod;
    transformers' own conversion registry covers
    Qwen2VLForConditionalGeneration - why dse is healthy - but not the bare
    Qwen2VLModel these subclass). The drop is INVISIBLE in
    ``output_loading_info`` (it reflects only the adapter load), so the LoRA
    guard cannot catch it; :func:`assert_base_norm_loaded` can, after the
    fact.

    Returns the merged-and-extended mapping when the class carries the
    affected dialect (``^model\\.layers -> language_model.layers``), else
    ``None`` - callers then pass NO explicit mapping, keeping every other
    family's ``from_pretrained`` call byte-identical.
    """
    key_mapping: dict[str, str] = {}
    for klass in reversed(model_cls.__mro__):
        key_mapping.update(getattr(klass, "_checkpoint_conversion_mapping", None) or {})
    if key_mapping.get(r"^model\.layers") != "language_model.layers":
        return None
    key_mapping.setdefault(r"^model\.embed_tokens", "language_model.embed_tokens")
    key_mapping.setdefault(r"^model\.norm", "language_model.norm")
    return key_mapping


def assert_base_norm_loaded(model, model_id: str) -> None:
    """Sentinel for the silent-reinit failure class: a freshly initialized
    RMSNorm is all-ones; the trained vidore norms are not (colqwen2 mean gain
    4.62). Loud beats near-random. No-op for architectures without a
    ``language_model.norm.weight`` parameter."""
    norm_w = dict(model.named_parameters()).get("language_model.norm.weight")
    if norm_w is not None and bool(torch.all(norm_w == 1)):
        raise RuntimeError(
            f"{model_id}: language_model.norm.weight is all-ones - the base "
            "checkpoint's final norm was silently re-initialized (key-mapping "
            "drop, matrix-w11 incident 2026-07-09); refusing to serve "
            "near-random embeddings"
        )


def remap_adapter_key(raw_key: str, key_mapping: dict[str, str], param_names: set[str]) -> str | None:
    """Map a raw adapter-checkpoint key onto an injected-model parameter name.

    Adapter repos in the matrix save keys in two dialects (observed
    2026-07-02): peft-standard ``base_model.model.<path>`` (colpali-v1.3) and
    bare ``model.<path>`` (colmodernvbert). Candidates are generated by
    applying the wrapper class's ``_checkpoint_conversion_mapping`` regexes
    before/after prefix stripping, then inserting peft's ``.default`` adapter
    name into ``lora_A/lora_B`` keys; the first candidate that names an
    existing parameter wins. Returns None when nothing matches (caller raises).
    """
    import re

    def apply_mapping(key: str) -> str:
        for pattern, repl in key_mapping.items():
            key = re.sub(pattern, repl, key)
        return key

    def strip_prefix(key: str) -> str:
        for prefix in _PEFT_PREFIXES:
            if key.startswith(prefix):
                return key[len(prefix) :]
        return key

    candidates = []
    for base in (raw_key, strip_prefix(raw_key)):
        for mapped in (apply_mapping(base), base):
            mapped = strip_prefix(mapped) if mapped.startswith("base_model.model.") else mapped
            with_adapter = re.sub(r"\.(lora_[AB])\.weight$", r".\1.default.weight", mapped)
            for candidate in (with_adapter, mapped):
                if candidate not in candidates:
                    candidates.append(candidate)
    for candidate in candidates:
        if candidate in param_names:
            return candidate
    return None


def _reload_adapter_tensors(model, model_cls, src: str, revision: str | None) -> int:
    """Overwrite injected adapter params from the raw adapter checkpoint.

    Used when transformers' automatic adapter load dropped LoRA keys (its
    registry conversions don't know the colpali-engine wrapper classes'
    nesting). Raises ValueError if any adapter tensor cannot be mapped —
    a partially applied adapter must never score silently.
    """
    import os

    from safetensors.torch import load_file

    if os.path.isdir(src):
        adapter_path = os.path.join(src, "adapter_model.safetensors")
    else:
        from huggingface_hub import hf_hub_download

        adapter_path = hf_hub_download(src, "adapter_model.safetensors", revision=revision)
    raw = load_file(adapter_path)

    key_mapping: dict[str, str] = {}
    for klass in reversed(model_cls.__mro__):
        key_mapping.update(getattr(klass, "_checkpoint_conversion_mapping", None) or {})

    params = dict(model.named_parameters())
    remapped: dict[str, torch.Tensor] = {}
    unmapped: list[str] = []
    for raw_key, tensor in raw.items():
        target = remap_adapter_key(raw_key, key_mapping, set(params))
        if target is None:
            unmapped.append(raw_key)
        else:
            remapped[target] = tensor
    if unmapped:
        raise ValueError(
            f"cannot place {len(unmapped)}/{len(raw)} adapter tensors from {adapter_path} "
            f"onto {model_cls.__name__} parameters; first few: {unmapped[:5]}"
        )
    with torch.no_grad():
        for name, tensor in remapped.items():
            params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
    return len(remapped)


class ColPaliFamilyRetriever:
    """Multi-vector (late-interaction) retriever over colpali-engine models.

    Satisfies the docrobust.retrieval.base.Retriever protocol with
    scoring="maxsim". Embeddings are returned per item on CPU in float16 with
    padding rows trimmed via the processor's attention mask.
    """

    scoring = "maxsim"

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        revision: str | None = None,
        base_revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or best_device()
        self.dtype = dtype or _default_dtype(self.device)
        self.revision = revision
        self.base_revision = base_revision
        self._model = None
        self._processor = None

    # -- lazy loading ------------------------------------------------------
    def _load(self) -> None:
        """Load model + processor, honouring the adapter-repo revision split.

        All four matrix-v2 colpali-family checkpoints are PEFT ADAPTER repos
        (adapter_config.json, no config.json): transformers' built-in adapter
        integration swaps in ``base_model_name_or_path`` and forwards the
        ``revision`` kwarg to THAT download — so passing the adapter repo's
        sha as ``revision`` 404s the base repo (found empirically 2026-07-02;
        the earlier direct ``revision=`` plumbing only ever ran unpinned).
        Fix: resolve the pinned adapter repo to a local snapshot and load
        from the path; ``base_revision`` (if set) pins the base download.

        Adapter-drop guard: transformers 5.12.1's ``load_adapter`` applies
        only its own registry conversions, NOT the wrapper class's
        ``_checkpoint_conversion_mapping`` — for ColPali v1.3 this silently
        re-initialized every language-model LoRA weight (found empirically
        2026-07-02: 252/254 adapter tensors dropped as UNEXPECTED/MISSING,
        i.e. base PaliGemma scores masquerading as ColPali). We therefore
        load with ``output_loading_info=True`` and, if any ``.lora_`` key was
        dropped, re-load the raw adapter tensors with class-mapping-aware key
        remapping — failing LOUDLY if any tensor cannot be placed.
        """
        if self._model is not None:
            return
        from colpali_engine import models as cp_models  # lazy: heavy import

        model_cls_name, proc_cls_name = resolve_family(self.model_id)
        model_cls = getattr(cp_models, model_cls_name)
        proc_cls = getattr(cp_models, proc_cls_name)
        src = self.model_id
        if self.revision is not None:
            from huggingface_hub import snapshot_download

            src = snapshot_download(self.model_id, revision=self.revision)
        extra_kwargs: dict[str, Any] = {}
        fixed_mapping = base_key_mapping_fix(model_cls)
        if fixed_mapping is not None:
            extra_kwargs["key_mapping"] = fixed_mapping
        model, loading_info = model_cls.from_pretrained(
            src,
            dtype=self.dtype,
            device_map=self.device,
            revision=self.base_revision,
            output_loading_info=True,
            **extra_kwargs,
        )
        info = loading_info if isinstance(loading_info, dict) else {}
        dropped = [
            k
            for field in ("unexpected_keys", "missing_keys")
            for k in (info.get(field) or [])
            if ".lora_" in k
        ]
        if dropped:
            n = _reload_adapter_tensors(model, model_cls, src, self.revision)
            print(
                f"[{self.model_id}] adapter auto-load dropped {len(dropped)} LoRA keys "
                f"(transformers registry mapping miss); manually re-loaded {n} adapter "
                "tensors with class-mapping key remap.",
                flush=True,
            )
        assert_base_norm_loaded(model, self.model_id)
        self._model = model.eval()
        self._processor = proc_cls.from_pretrained(src)

    @property
    def loaded_revision(self) -> str | None:
        """Adapter-repo SHA for provenance (matches MODEL_SPECS `revision`).

        When pinned, the pin is authoritative (the local-snapshot load makes
        it exact). Unpinned fallback: config._commit_hash — which for these
        adapter repos is the BASE repo's sha (transformers records the config
        it actually fetched), hence only a fallback.
        """
        if self.revision is not None:
            return self.revision
        if self._model is None:
            return None
        return getattr(getattr(self._model, "config", None), "_commit_hash", None)

    # -- embedding ---------------------------------------------------------
    @staticmethod
    def _trim(embeddings: torch.Tensor, attention_mask: torch.Tensor) -> list[torch.Tensor]:
        """Per-item (n_real_tokens, dim) fp16 CPU tensors, pad rows dropped."""
        out: list[torch.Tensor] = []
        emb = embeddings.to(torch.float16).cpu()
        mask = attention_mask.bool().cpu()
        for i in range(emb.shape[0]):
            out.append(emb[i][mask[i]].clone())
        return out

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]:
        self._load()
        results: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self._processor.process_queries(list(texts[start : start + batch_size]))
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                embeddings = self._model(**batch)
                results.extend(self._trim(embeddings, batch["attention_mask"]))
        return results

    def embed_pages(
        self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 4
    ) -> list[torch.Tensor]:
        self._load()
        results: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                pils = [
                    img if isinstance(img, Image.Image) else Image.fromarray(img)
                    for img in images[start : start + batch_size]
                ]
                batch = self._processor.process_images(pils)
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                embeddings = self._model(**batch)
                results.extend(self._trim(embeddings, batch["attention_mask"]))
        return results


def _spec_factory(model_id: str, revision: str, base_revision: str):
    """Zero-config factory bound to pinned adapter + base revisions."""

    def factory(**kwargs) -> ColPaliFamilyRetriever:
        kwargs.setdefault("revision", revision)
        kwargs.setdefault("base_revision", base_revision)
        return ColPaliFamilyRetriever(model_id, **kwargs)

    factory.__name__ = f"load_{model_id.split('/')[-1].replace('.', '_').replace('-', '_')}"
    return factory


# ---------------------------------------------------------------------------
# Driver specs (result-row key -> spec; convention shared by wrapper modules).
# Matrix-v2 rows 1-4 (METHODS section 4.2). All four checkpoints are PEFT
# adapter repos, so each row pins TWO shas: `revision` (adapter repo, resolved
# 2026-07-02) and `base_revision` (the base repo named in adapter_config.json,
# resolved 2026-07-02 — transformers downloads it during from_pretrained).
# ---------------------------------------------------------------------------
MODEL_SPECS: dict[str, dict] = {
    "colpali-v1.3": {
        "model_id": "vidore/colpali-v1.3",
        "wrapper": _spec_factory(
            "vidore/colpali-v1.3",
            "1b5c8929330df1a66de441a9b5409a878f0de5b0",
            "30ab955d073de4a91dc5a288e8c97226647e3e5a",
        ),
        "embedding_type": "multi",
        "revision": "1b5c8929330df1a66de441a9b5409a878f0de5b0",
        "base_model_id": "vidore/colpaligemma-3b-pt-448-base",
        "base_revision": "30ab955d073de4a91dc5a288e8c97226647e3e5a",
        "batch_default": 4,
        "vram_note": (
            "PaliGemma-3B base bf16 ~5.9 GB + fixed 1,024-patch pages; local batch-1 "
            "smoke allocated 8.7 GB, i.e. the 8 GB laptop card only survives via WDDM "
            "paging -> pod GPU (24 GB, batch 4-8) for real runs."
        ),
        "license_note": "Gemma terms (contractual; ungated as of 2026-07-02) / adapters MIT",
        "env": "default",
    },
    "colqwen2": {
        "model_id": "vidore/colqwen2-v1.0",
        "wrapper": _spec_factory(
            "vidore/colqwen2-v1.0",
            "83a0134c8f274b3688d8dbde26de8a5b109ad8b4",
            "9fe8a713422a7cb4ef79ca77a09b381ee2243101",
        ),
        "embedding_type": "multi",
        "revision": "83a0134c8f274b3688d8dbde26de8a5b109ad8b4",
        "base_model_id": "vidore/colqwen2-base",
        "base_revision": "9fe8a713422a7cb4ef79ca77a09b381ee2243101",
        "batch_default": 8,
        "vram_note": "W5 gate-proven: 7.20 GB allocated at b8, 7.50 p/s (METHODS 4.3)",
        "license_note": "Apache-2.0 base (Qwen2-VL-2B) / adapters MIT",
        "env": "default",
    },
    "colqwen2.5": {
        "model_id": "vidore/colqwen2.5-v0.2",
        "wrapper": _spec_factory(
            "vidore/colqwen2.5-v0.2",
            "6f6fcdfd1a114dfe365f529701b33d66b9349014",
            "92908120384b7a2110c5beda3ab29cbdb2c08e49",
        ),
        "embedding_type": "multi",
        "revision": "6f6fcdfd1a114dfe365f529701b33d66b9349014",
        "base_model_id": "vidore/colqwen2.5-base",
        "base_revision": "92908120384b7a2110c5beda3ab29cbdb2c08e49",
        "batch_default": 8,
        "vram_note": (
            "W5 gate-proven: 10.14 GB allocated at b8, 5.60 p/s at b16 (METHODS 4.3); "
            "b8 is the safe default on true 24 GB cards"
        ),
        "license_note": "base Qwen Research License / adapters MIT (METHODS 4.2 footnote)",
        "env": "default",
    },
    "colmodernvbert": {
        "model_id": "ModernVBERT/colmodernvbert",
        "wrapper": _spec_factory(
            "ModernVBERT/colmodernvbert",
            "810a3ed07222eed11376ec516a5744394c7e0a0b",
            "17604b47f51828a5e904557094552bf23fdd9fca",
        ),
        "embedding_type": "multi",
        "revision": "810a3ed07222eed11376ec516a5744394c7e0a0b",
        "base_model_id": "ModernVBERT/colmodernvbert-base",
        "base_revision": "17604b47f51828a5e904557094552bf23fdd9fca",
        "batch_default": 16,
        "vram_note": (
            "250 M; full GPU smoke passed locally on the 8 GB RTX 4070 Laptop "
            "(colpali-engine 0.3.17 in-tree path, transformers 5.12.1)."
        ),
        "license_note": "MIT",
        "env": "default",
    },
}
