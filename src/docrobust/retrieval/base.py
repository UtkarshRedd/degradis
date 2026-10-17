"""Retriever protocol and torch scoring primitives.

Embedding contract:
- multi-vector ("maxsim"): each item embeds to a 2-D tensor (n_tokens, dim) —
  padding tokens ALREADY TRIMMED (scoring must never see pad rows);
- single-vector ("dot"): each item embeds to a 1-D tensor (dim,) (a (1, dim)
  tensor is accepted and squeezed).

Storage convention: embeddings are returned on CPU in float16 (the persistence
dtype, METHODS section 4.8); scoring upcasts as needed and always ACCUMULATES
in float32, returning a float32 (n_queries, n_docs) CPU tensor.

Exactness note: query-side zero-padding is exact for MaxSim (a zero query row
contributes max_j <0, d_j> = 0 to the sum), but doc-side zero-padding is NOT
(a zero doc row floors the max at 0 when all true similarities are negative),
so padded doc positions are masked to -inf before the max. This makes the
implementation exact for variable-length documents, unlike zero-pad-only
scorers.
"""

from __future__ import annotations

from typing import Literal, Protocol, Sequence, runtime_checkable

import numpy as np
import torch

ScoringKind = Literal["maxsim", "dot"]

# Element budget for the (nq, chunk, q_tokens, d_tokens) similarity tensor;
# 2**28 halfs = 512 MB — sized for an 8 GB card sharing space with the model.
DEFAULT_ELEMENT_BUDGET = 2**28


@runtime_checkable
class Retriever(Protocol):
    """Minimal surface the runner needs; see module docstring for the contract."""

    model_id: str
    scoring: ScoringKind

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]: ...

    def embed_pages(
        self, images: Sequence[np.ndarray], batch_size: int = 4
    ) -> list[torch.Tensor]: ...


def best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _as_2d(t: torch.Tensor, what: str) -> torch.Tensor:
    if t.ndim == 1:
        return t.unsqueeze(0)
    if t.ndim != 2:
        raise ValueError(f"{what} must be 1-D or 2-D, got shape {tuple(t.shape)}")
    return t


def _check_dims(embs: Sequence[torch.Tensor], what: str) -> int:
    if not embs:
        raise ValueError(f"no {what} embeddings")
    dims = {int(_as_2d(t, what).shape[-1]) for t in embs}
    if len(dims) != 1:
        raise ValueError(f"inconsistent {what} embedding dims: {sorted(dims)}")
    return dims.pop()


def _pad_stack(embs: Sequence[torch.Tensor], device: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad variable-length (n_tokens, dim) tensors -> (batch, max_t, dim) + bool mask."""
    items = [_as_2d(t, "embedding") for t in embs]
    max_t = max(int(t.shape[0]) for t in items)
    dim = int(items[0].shape[1])
    out = torch.zeros((len(items), max_t, dim), device=device, dtype=dtype)
    mask = torch.zeros((len(items), max_t), device=device, dtype=torch.bool)
    for i, t in enumerate(items):
        n = int(t.shape[0])
        out[i, :n] = t.to(device=device, dtype=dtype)
        mask[i, :n] = True
    return out, mask


def score_maxsim(
    query_embs: Sequence[torch.Tensor],
    doc_embs: Sequence[torch.Tensor],
    *,
    device: str | None = None,
    doc_chunk: int | None = None,
    element_budget: int = DEFAULT_ELEMENT_BUDGET,
) -> torch.Tensor:
    """Late-interaction MaxSim: score(q, d) = sum_t max_j <q_t, d_j>.

    Returns a float32 CPU tensor of shape (n_queries, n_docs). Documents are
    processed in chunks sized to ``element_budget`` similarity elements (or a
    fixed ``doc_chunk``); padded doc tokens are masked to -inf before the max,
    so variable-length docs score exactly.
    """
    q_dim = _check_dims(query_embs, "query")
    d_dim = _check_dims(doc_embs, "doc")
    if q_dim != d_dim:
        raise ValueError(f"query dim {q_dim} != doc dim {d_dim}")

    dev = device or best_device()
    compute_dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    q, _ = _pad_stack(query_embs, dev, compute_dtype)  # (nq, qt, d); zero-pad exact
    nq, qt, _ = q.shape

    max_dt = max(int(_as_2d(t, "doc").shape[0]) for t in doc_embs)
    if doc_chunk is None:
        doc_chunk = max(1, int(element_budget) // max(1, nq * qt * max_dt))

    scores = torch.empty((nq, len(doc_embs)), dtype=torch.float32)
    for start in range(0, len(doc_embs), doc_chunk):
        chunk = doc_embs[start : start + doc_chunk]
        d, d_mask = _pad_stack(chunk, dev, compute_dtype)  # (c, dt, dim)
        sim = torch.einsum("qtd,csd->qcts", q, d)  # (nq, c, qt, dt)
        sim = sim.masked_fill(~d_mask[None, :, None, :], float("-inf"))
        # max over doc tokens; clamp(min=0) NOT applied — padded QUERY rows give
        # exactly 0 against real doc tokens, contributing 0 to the sum.
        per_token = sim.amax(dim=3).to(torch.float32)  # (nq, c, qt)
        scores[:, start : start + len(chunk)] = per_token.sum(dim=2).cpu()
        del d, d_mask, sim, per_token
    return scores


def score_dot(
    query_embs: Sequence[torch.Tensor],
    doc_embs: Sequence[torch.Tensor],
    *,
    device: str | None = None,
) -> torch.Tensor:
    """Single-vector dot-product scores; float32 CPU (n_queries, n_docs)."""
    q_dim = _check_dims(query_embs, "query")
    d_dim = _check_dims(doc_embs, "doc")
    if q_dim != d_dim:
        raise ValueError(f"query dim {q_dim} != doc dim {d_dim}")
    for t, what in [(query_embs, "query"), (doc_embs, "doc")]:
        for e in t:
            if _as_2d(e, what).shape[0] != 1:
                raise ValueError(
                    f"dot scoring expects single-vector {what} embeddings, got {tuple(e.shape)}"
                )
    dev = device or best_device()
    q = torch.stack([_as_2d(t, "query")[0] for t in query_embs]).to(dev, torch.float32)
    d = torch.stack([_as_2d(t, "doc")[0] for t in doc_embs]).to(dev, torch.float32)
    return (q @ d.T).cpu()


def score_matrix(
    query_embs: Sequence[torch.Tensor],
    doc_embs: Sequence[torch.Tensor],
    scoring: ScoringKind,
    *,
    device: str | None = None,
) -> torch.Tensor:
    """Dispatch on the retriever's scoring kind; float32 CPU (n_queries, n_docs)."""
    if scoring == "maxsim":
        return score_maxsim(query_embs, doc_embs, device=device)
    if scoring == "dot":
        return score_dot(query_embs, doc_embs, device=device)
    raise ValueError(f"unknown scoring kind {scoring!r}; expected 'maxsim' or 'dot'")
