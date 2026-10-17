"""Nemotron ColEmbed V2 wrapper — nvidia/llama-nemotron-colembed-vl-3b-v2.

Matrix-v2 row 7 (METHODS section 4.2), REPLACING the retired
``nvidia/llama-nemoretriever-colembed-1b-v1`` row 2026-07-08: the W5' pod
validation proved the 1b-v1 checkpoint cannot load with ANY attention backend
on the modern stack (results/pod_validation.json, row ``nemo_colembed_1b``),
and its transformers==4.49.0 pin required a whole isolated venv + driver
python-override machinery. The 3B V2 checkpoint (verified in the 2026-07-02
audit and re-verified against the live card 2026-07-08) loads via transformers
``trust_remote_code`` on the pinned MODERN stack (card floor: transformers
>=4.45.0), so this row runs in the DEFAULT environment and the nemo-legacy
routing was deleted (git history preserves it).

Model facts (card + repo API, verified 2026-07-08 at the pinned revision):

- ~4.4 B params: google/siglip2-giant-opt-patch16-384 vision encoder +
  meta-llama/Llama-3.2-3B LLM backbone; 3072-dim (= LLM hidden size)
  L2-normalized per-token embeddings.
- License: NVIDIA Non-Commercial (``customized-nscl-v1``), ungated.
  Evaluation + score publication OK; NO fine-tuning/derivatives (the row is
  excluded from the LoRA recovery experiment).
- Card API (family convention, same as the retired 1b-v1):

      model = AutoModel.from_pretrained(..., trust_remote_code=True,
                                        torch_dtype=torch.bfloat16,
                                        attn_implementation="flash_attention_2")
      query_embeddings = model.forward_queries(queries, batch_size=8)
      image_embeddings = model.forward_images(images, batch_size=8)
      scores = model.get_scores(query_embeddings, image_embeddings)

  ``forward_queries`` / ``forward_images`` return one zero-padded 3-D CPU
  tensor ``(n_items, max_seq_len, 3072)`` (masked positions zeroed, tokens
  L2-normalized); ``get_scores`` is ColBERT MaxSim over the padded tensors
  (``einsum("bnd,csd->bcns").max(3).sum(2)``).

BLOCKING equivalence requirement (carried in MODEL_SPECS ``blocking_note``):
before this row's matrix run, the card-native ``get_scores`` must agree with
our ``score_maxsim`` over the normalized ``embed_*`` outputs on ~8 real pages.
The check lives here (:func:`run_equivalence_check`, pure comparison in
:func:`scores_equivalent`) and is pod-runnable as an entry point::

    python -m docrobust.retrieval.nemo_colembed --pages-dir <corpus>/pages

Exit 0 = passed, 5 = FAILED (matches validate_pod.py's
REMOTE_RC_EQUIVALENCE_FAILED contract). The two scorers can legitimately
differ when a query token has all-negative similarities to a document's real
tokens (get_scores floors the max at 0 via zero pad rows; score_maxsim masks
pads to -inf and is exact) — the tolerance-based check on real pages decides
whether that matters for this checkpoint.

LOCAL VALIDATION STATUS: bf16 weights ~8.8 GB > the local 8 GB card, so local
validation is a CPU bf16 forward smoke on 2 tiny pages (tests/
test_nemotron_v2.py @slow); full GPU validation is deferred to matrix ramp-up
on the pod.

Heavy imports (torch, transformers) stay lazy: importing this module for
MODEL_SPECS aggregation must never need the model stack.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

MODEL_ID = "nvidia/llama-nemotron-colembed-vl-3b-v2"
# Pinned HF revision sha, resolved live 2026-07-08 (repo head; lastModified
# 2026-05-20). Matrix runs must load exactly this commit.
REVISION = "9907f8fdf1eae6802c5b9ee4287ef9009acfdae9"

# Default relative tolerance for the blocking equivalence check (the pod
# contract's VAL_NEMO_TOL default; see scores_equivalent for the exact metric).
EQUIVALENCE_TOLERANCE = 1e-3


class NemotronColEmbedRetriever:
    """Multi-vector (late-interaction) retriever over the Nemotron V2 card API.

    Satisfies the docrobust.retrieval.base.Retriever protocol with
    scoring="maxsim"; embeddings are returned per item on CPU in float16 with
    leading/trailing zero-pad rows trimmed (see :meth:`_normalize`).
    """

    scoring = "maxsim"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        *,
        device: str | None = None,
        dtype: Any = None,
        revision: str | None = REVISION,
    ) -> None:
        self.model_id = model_id
        self._device = device
        self._dtype = dtype
        self.revision = revision
        self._model = None

    # -- lazy loading ------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel

        from docrobust.retrieval.base import best_device

        # Local, symlink-free snapshot at the pinned revision: the remote code
        # ships three interdependent .py files, and transformers 5's dynamic-
        # module loader breaks on symlinked hub-cache snapshots (relative
        # imports resolved into blobs/ — multi_vector_v2._resolve_snapshot
        # docstring). Loading from the materialized path pins code AND weights.
        from docrobust.retrieval.multi_vector_v2 import _resolve_snapshot

        src = _resolve_snapshot(self.model_id, self.revision)
        device = self._device or best_device()
        # bf16 everywhere by default: ~8.8 GB resident instead of ~17.6 GB in
        # fp32 — the difference between the CPU smoke fitting the 31 GB laptop
        # or not (jina-v4 precedent in multi_vector_v2).
        dtype = self._dtype or torch.bfloat16
        last_error: Exception | None = None
        backend_errors: dict[str, Exception] = {}
        # flash_attention_2 per the card (flash-attn==2.6.3); sdpa/eager
        # fallbacks keep CPU smokes and flash-attn-less pods usable (the chosen
        # backend is recorded via attn_implementation).
        for attn in ("flash_attention_2", "sdpa", "eager"):
            try:
                self._model = AutoModel.from_pretrained(
                    src,
                    device_map=device,
                    trust_remote_code=True,
                    dtype=dtype,
                    attn_implementation=attn,
                ).eval()
                self.attn_implementation = attn
                break
            except Exception as exc:  # noqa: BLE001 — try the next attn backend
                last_error = exc
                backend_errors[attn] = exc
                self._model = None
        if self._model is None:
            err = RuntimeError(
                f"could not load {self.model_id} with any attention backend"
            )
            # pod_validate.sh's failure_details reads this dict (off the error
            # or its __cause__) to persist EVERY backend's traceback in the
            # results JSON — the W5' run lost all but the last one.
            err.backend_errors = backend_errors
            raise err from last_error
        self.device = device
        self.dtype = dtype

    @property
    def loaded_revision(self) -> str | None:
        """Pinned checkpoint sha (provenance row; local-path load keeps it exact)."""
        return self.revision

    # -- embedding ---------------------------------------------------------
    @staticmethod
    def _normalize(outputs: Any) -> list:
        """Card output -> per-item CPU fp16 2-D tensors, zero-pad rows trimmed.

        The card returns one zero-padded 3-D tensor with masked positions
        zeroed. Padding side is a tokenizer detail we do not depend on: the
        LEADING and TRAILING all-zero row spans are both trimmed (covers left-
        and right-padded batches); interior all-zero rows are kept. Also
        accepts a list of per-item tensors and a degenerate 2-D (batch, dim)
        tensor, defensively.
        """
        import torch

        if isinstance(outputs, (list, tuple)):
            items = list(outputs)
        elif torch.is_tensor(outputs):
            if outputs.ndim == 3:  # (batch, tokens, dim) padded
                items = list(outputs)
            elif outputs.ndim == 2:  # (batch, dim) — degenerate single-vector rows
                items = [row.unsqueeze(0) for row in outputs]
            else:
                raise ValueError(f"unexpected embedding tensor ndim {outputs.ndim}")
        else:
            raise TypeError(f"unexpected embedding output type {type(outputs)!r}")

        normalized = []
        for item in items:
            t = item.detach()
            if t.ndim == 1:
                t = t.unsqueeze(0)
            nonzero = torch.any(t != 0, dim=1)
            if bool(nonzero.any().item()):
                idx = nonzero.nonzero()
                t = t[int(idx.min().item()) : int(idx.max().item()) + 1]
            normalized.append(t.to("cpu", torch.float16).contiguous())
        return normalized

    @staticmethod
    def _to_pils(images: Sequence) -> list:
        import numpy as np
        from PIL import Image

        return [
            img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
            for img in images
        ]

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list:
        self._load()
        import torch

        with torch.inference_mode():
            outputs = self._model.forward_queries(list(texts), batch_size=batch_size)
        return self._normalize(outputs)

    def embed_pages(self, images: Sequence, batch_size: int = 4) -> list:
        self._load()
        import torch

        with torch.inference_mode():
            outputs = self._model.forward_images(self._to_pils(images), batch_size=batch_size)
        return self._normalize(outputs)

    # -- card-native reference scoring (equivalence-check plumbing) ---------
    def reference_scores(self, texts: Sequence[str], images: Sequence, batch_size: int = 8):
        """Card-native get_scores for cross-checking score_maxsim on the pod."""
        self._load()
        import torch

        with torch.inference_mode():
            q = self._model.forward_queries(list(texts), batch_size=batch_size)
            d = self._model.forward_images(self._to_pils(images), batch_size=batch_size)
            return self._model.get_scores(q, d)


# ---------------------------------------------------------------------------
# BLOCKING equivalence check: card get_scores vs docrobust score_maxsim
# ---------------------------------------------------------------------------
def scores_equivalent(reference: Any, ours: Any, *, tolerance: float = EQUIVALENCE_TOLERANCE) -> dict:
    """Pure comparison of two score matrices (unit-testable with stub tensors).

    ``max_rel_diff = max |reference - ours| / max(|reference|, 1)`` — relative
    with an absolute floor of 1.0 so near-zero scores cannot blow up the ratio
    (MaxSim scores here are sums over ~10-20 query tokens of cosine maxima, so
    meaningful scores are O(1)-O(10)). Returns a JSON-serializable dict:
    ``passed``, ``max_rel_diff``, ``tolerance``, shapes, and ``error`` when the
    comparison itself is impossible (shape mismatch / non-finite / empty).
    """
    import torch

    ref = torch.as_tensor(reference).detach().to("cpu", torch.float32)
    got = torch.as_tensor(ours).detach().to("cpu", torch.float32)
    out: dict[str, Any] = {
        "tolerance": float(tolerance),
        "reference_shape": list(ref.shape),
        "ours_shape": list(got.shape),
    }
    if ref.shape != got.shape:
        out.update(passed=False, error="shape mismatch between get_scores and score_maxsim")
        return out
    if ref.numel() == 0:
        out.update(passed=False, error="empty score matrices")
        return out
    if not bool(torch.isfinite(ref).all()) or not bool(torch.isfinite(got).all()):
        out.update(passed=False, error="non-finite scores")
        return out
    max_rel = float(((ref - got).abs() / ref.abs().clamp_min(1.0)).max())
    out.update(passed=max_rel <= float(tolerance), max_rel_diff=max_rel)
    return out


def run_equivalence_check(
    texts: Sequence[str],
    images: Sequence,
    *,
    retriever: NemotronColEmbedRetriever | None = None,
    tolerance: float = EQUIVALENCE_TOLERANCE,
    batch_size: int = 4,
    device: str | None = None,
) -> dict:
    """One forward pass, two scorers: the blocking pre-matrix gate for this row.

    Runs forward_queries/forward_images ONCE, scores the raw padded outputs
    with the card's own ``get_scores``, and the :meth:`_normalize`-trimmed
    fp16 embeddings with our ``score_maxsim`` — i.e. it tests exactly the
    normalize-and-score pipeline the matrix will use, against the card's
    reference, on identical embeddings. Returns the scores_equivalent dict
    plus provenance (model_id, revision, n_queries, n_pages).
    """
    import torch

    from docrobust.retrieval.base import score_maxsim

    r = retriever or NemotronColEmbedRetriever(device=device)
    r._load()
    with torch.inference_mode():
        q_raw = r._model.forward_queries(list(texts), batch_size=batch_size)
        d_raw = r._model.forward_images(r._to_pils(images), batch_size=batch_size)
        reference = r._model.get_scores(q_raw, d_raw)
    ours = score_maxsim(r._normalize(q_raw), r._normalize(d_raw), device="cpu")
    result = scores_equivalent(reference, ours, tolerance=tolerance)
    result.update(
        model_id=r.model_id,
        revision=r.loaded_revision,
        n_queries=len(texts),
        n_pages=len(images),
        attn_implementation=getattr(r, "attn_implementation", None),
    )
    return result


# ---------------------------------------------------------------------------
# Pod-runnable entry point (python -m docrobust.retrieval.nemo_colembed)
# ---------------------------------------------------------------------------
DEFAULT_QUERIES = (
    "total revenue for fiscal year 2023",
    "diagram of the proposed system architecture",
    "table comparing energy consumption by sector",
    "conclusion and future work",
)

EXIT_EQUIVALENCE_FAILED = 5  # validate_pod.py REMOTE_RC_EQUIVALENCE_FAILED


def _load_pages(pages_dir: str, n_pages: int) -> list:
    """First ``n_pages`` page images (sorted) from an exported-corpus pages dir."""
    from pathlib import Path

    from PIL import Image

    root = Path(pages_dir)
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if len(paths) < n_pages:
        raise SystemExit(f"{pages_dir} has only {len(paths)} page images; need {n_pages}")
    pages = []
    for p in paths[:n_pages]:
        with Image.open(p) as img:
            pages.append(img.convert("RGB").copy())
    return pages


def _synthetic_pages(n_pages: int, size: tuple[int, int] = (448, 448)) -> list:
    """Deterministic noise pages — exercises the numeric path only; the pod
    contract runs on REAL registry pages (pass --pages-dir)."""
    import numpy as np

    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, size=(*size, 3), dtype=np.uint8) for _ in range(n_pages)]


def build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m docrobust.retrieval.nemo_colembed",
        description=(
            "BLOCKING pre-matrix equivalence check for the nemotron_colembed_3b_v2 "
            "row: card-native get_scores vs docrobust score_maxsim. Exit 0 = passed, "
            f"{EXIT_EQUIVALENCE_FAILED} = failed."
        ),
    )
    parser.add_argument(
        "--pages-dir", default=None,
        help="exported-corpus pages directory (e.g. <corpus-root>/shiftproject/pages); "
        "omitted = deterministic synthetic noise pages (numeric smoke only)",
    )
    parser.add_argument("--n-pages", type=int, default=8, help="pages to score (pod contract: ~8)")
    parser.add_argument(
        "--queries", nargs="+", default=list(DEFAULT_QUERIES), help="query texts"
    )
    parser.add_argument("--tolerance", type=float, default=EQUIVALENCE_TOLERANCE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: best available)")
    parser.add_argument("--json-out", default=None, help="also write the result JSON here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    images = (
        _load_pages(args.pages_dir, args.n_pages)
        if args.pages_dir
        else _synthetic_pages(args.n_pages)
    )
    result = run_equivalence_check(
        list(args.queries),
        images,
        tolerance=args.tolerance,
        batch_size=args.batch_size,
        device=args.device,
    )
    result["pages_source"] = args.pages_dir or "synthetic"
    print(json.dumps(result, indent=1))
    if args.json_out:
        from pathlib import Path

        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0 if result.get("passed") else EXIT_EQUIVALENCE_FAILED


MODEL_SPECS: dict[str, dict] = {
    "nemotron_colembed_3b_v2": {
        "model_id": MODEL_ID,
        "wrapper": NemotronColEmbedRetriever,
        "embedding_type": "multi",
        "revision": REVISION,
        "batch_default": 4,
        "vram_note": (
            "~4.4 B params (SigLIP2-giant-opt-p16-384 + Llama-3.2-3B); bf16 weights "
            "~8.8 GB -> pod GPU only (local validation = CPU bf16 forward smoke). "
            "3072-dim per-token embeddings are ~24x a 128-dim model's RAM at scoring "
            "time - score per subset or chunk. GPU validation deferred to matrix "
            "ramp-up (2026-07-08 swap; the retired 1b-v1 row's pod slot)."
        ),
        "license_note": (
            "NVIDIA Non-Commercial License (customized-nscl-v1; ungated; verified "
            "2026-07-08): evaluation + score publication OK; NO fine-tuning/"
            "derivatives (excluded from the LoRA recovery experiment)."
        ),
        "env": "default",
        # Reduced grid = clean + 12 x {2,4} = 25 conditions x 10 subsets = 250
        # cells (METHODS section 4.3). Approved cost trim, 2026-07-08 fleet plan
        # (scripts/fleet.py NEMOTRON_TRIM_NOTE): the frozen matrix-v2 store,
        # README roster, DATASHEET and papers all report this row on the
        # 250-cell reduced grid, so the registry declares it too and
        # scripts/merge_results.py --check-coverage expects 250, not 490.
        "grid": "reduced",
        "blocking_note": (
            "BLOCKING before this row's matrix run: card-native get_scores must agree "
            "with score_maxsim over the normalized embeddings on ~8 REAL pages "
            "(rel tol 1e-3). Pod entry point: python -m "
            "docrobust.retrieval.nemo_colembed --pages-dir <corpus>/pages "
            "(exit 5 on failure = validate_pod.py's REMOTE_RC_EQUIVALENCE_FAILED)."
        ),
    },
}


if __name__ == "__main__":
    raise SystemExit(main())
