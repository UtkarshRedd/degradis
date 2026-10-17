"""A minimal retriever for the Degradis harness registry (copy-me template).

The harness (``docrobust.retrieval``) evaluates anything that satisfies the
``docrobust.retrieval.base.Retriever`` protocol:

    model_id: str                       # results rows + matrices are keyed by it
    scoring:  "maxsim" | "dot"          # late interaction (multi-vector) or dot product
    embed_queries(texts, batch_size)  -> list[torch.Tensor]
    embed_pages(images, batch_size)   -> list[torch.Tensor]

Embedding contract (base.py module docstring): multi-vector systems return one
``(n_tokens, dim)`` tensor per item with padding rows ALREADY trimmed;
single-vector systems return ``(dim,)``. Tensors are returned on CPU in
float16 (the persistence dtype); scoring accumulates in float32.

Registration (``docrobust.retrieval.models``): a wrapper module exports a
module-level ``MODEL_SPECS`` dict mapping a result-row key to a spec. The
driver aggregates specs lazily from ``models.WRAPPER_MODULES``; to add a
system permanently, drop the module under ``src/docrobust/retrieval/`` and
append its dotted name to ``WRAPPER_MODULES`` (the paper's addition policy:
registry entry + version bump). For a one-off run pass the module explicitly::

    python scripts/run_matrix.py --wrapper-modules docrobust.retrieval.colpali_family \
        quickstart_retriever --models toy-grid --subsets tabfquad --plan

Keep heavy imports (torch, transformers, model engines) LAZY: the registry is
aggregated on GPU-less hosts (planning, merging, coverage checks) and must
never need the model stack just to read the specs.

The ``ToyGridRetriever`` below is a PROTOCOL DEMONSTRATION, not a retriever
anyone should benchmark: pages embed to a 4x4 grid of coarse pixel statistics
(16 "tokens" x 16 dims) and queries to hashed character-trigram vectors (one
token per word), scored with MaxSim. It exists so ``examples/quickstart.py``
can run the real runner end to end on a CPU in seconds.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np

DIM = 16  # embedding width shared by query and page tokens
GRID = 4  # pages -> GRID x GRID block "tokens"


def _l2(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def _hash_trigrams(word: str) -> np.ndarray:
    """Hashed character-trigram bag for one word -> unit vector of DIM."""
    vec = np.zeros(DIM, dtype=np.float32)
    padded = f"#{word.lower()}#"
    for i in range(max(1, len(padded) - 2)):
        tri = padded[i : i + 3]
        bucket = int.from_bytes(hashlib.sha256(tri.encode("utf-8")).digest()[:4], "big")
        vec[bucket % DIM] += 1.0
    return _l2(vec)


def _block_features(block: np.ndarray) -> np.ndarray:
    """16 coarse statistics of one RGB uint8 block (mean/std RGB + 10-bin gray hist)."""
    rgb = block.reshape(-1, 3).astype(np.float32) / 255.0
    gray = rgb.mean(axis=1)
    hist, _ = np.histogram(gray, bins=10, range=(0.0, 1.0))
    hist = hist.astype(np.float32) / max(1, gray.size)
    feats = np.concatenate([rgb.mean(axis=0), rgb.std(axis=0), hist]).astype(np.float32)
    return _l2(feats)


class ToyGridRetriever:
    """Multi-vector toy: MaxSim over 16 page-block tokens vs per-word query tokens."""

    scoring = "maxsim"

    def __init__(
        self,
        model_id: str = "toy/grid-maxsim",
        *,
        device: str | None = None,
        dtype: Any = None,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or "cpu"
        self.dtype = dtype
        self.revision = revision

    @property
    def loaded_revision(self) -> str | None:  # provenance hook read by the runner
        return self.revision

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list:
        import torch  # lazy: registry aggregation never needs torch

        out = []
        for text in texts:
            words = [w for w in text.split() if w.strip()] or ["<empty>"]
            tokens = np.stack([_hash_trigrams(w) for w in words])  # (n_words, DIM)
            out.append(torch.from_numpy(tokens).to(torch.float16))
        return out

    def embed_pages(self, images: Sequence[np.ndarray], batch_size: int = 4) -> list:
        import torch

        out = []
        for img in images:
            arr = np.asarray(img)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            h, w = arr.shape[:2]
            tokens = []
            for i in range(GRID):
                for j in range(GRID):
                    block = arr[i * h // GRID : (i + 1) * h // GRID, j * w // GRID : (j + 1) * w // GRID]
                    tokens.append(_block_features(block))
            out.append(torch.from_numpy(np.stack(tokens)).to(torch.float16))  # (16, DIM)
        return out


# Result-row key -> spec (the convention every wrapper module follows; see
# docrobust.retrieval.models for the field semantics and validation).
MODEL_SPECS: dict[str, dict] = {
    "toy-grid": {
        "model_id": "toy/grid-maxsim",
        "wrapper": ToyGridRetriever,      # class or factory callable
        "embedding_type": "multi",        # "multi" | "single" | "dual" (+ "modes")
        "revision": None,                 # pin a checkpoint sha for real systems
        "batch_default": 8,
        "vram_note": "none - numpy on CPU",
        "license_note": "MIT (this file); state the checkpoint license for real systems",
        "env": "default",                 # "default" | "legacy4x" (transformers 4.57 rows)
        "grid": "reduced",                # "full" = clean + 12 x 4; "reduced" = clean + 12 x {2,4}
    },
}
