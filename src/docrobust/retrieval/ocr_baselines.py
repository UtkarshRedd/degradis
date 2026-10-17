"""OCR baseline pipelines: systems #11/#12 of the matrix (METHODS section 4.2)
plus the retr-mCE normalizing denominator (METHODS section 2.2).

Three run configurations are exported via ``MODEL_SPECS``:

- ``ocr_bm25_surya``      OCR(Surya) -> bm25s sparse lexical   (system #11, primary)
- ``ocr_bm25_tesseract``  OCR(Tesseract) -> bm25s              (weak engine reference AND
                          the retr-mCE normalizing baseline b: eval/robustness.py
                          divides every system's error sums by THIS row's, with the
                          0.25 denominator floor — METHODS section 2.2)
- ``ocr_dense_surya``     OCR(Surya) -> BAAI/bge-m3 dense      (system #12)

LICENSE DECISION (live-verified 2026-07-02; step 0 of the build order)
----------------------------------------------------------------------
**Surya is USABLE as the primary strong engine — pinned ``surya-ocr==0.17.1``.**

- License history: the Surya CODE was GPL-3.0 through the v1 line (verified in
  the ``v0.17.1`` tag's LICENSE file); the v2 line (0.20.0+, "surya-ocr-2")
  relicensed the code to Apache-2.0 (verified in the master LICENSE file,
  github.com/datalab-to/surya). The WEIGHTS in both lines use a "modified AI
  Pubs Open Rail-M license (free for research, personal use, and startups
  under $2M funding/revenue)" (v0.17.1 README verbatim; the master README
  raises the threshold to $5M).
- Research benchmarking + score publication is PERMITTED TODAY: the weights
  license expressly frees research use (OpenRAIL-M restricts harm-based fields
  of use, not benchmarking or publication of evaluation numbers, and Datalab
  itself publishes olmOCR-bench results for these weights); GPL-3.0 on the
  v0.17.1 code restricts redistribution of derivative CODE, not use — program
  OUTPUT (OCR text of benchmark pages, metric rows) is not a covered work
  (GPL-3.0 section 0), and DocRobust (MIT) never vendors or links Surya code:
  extraction runs as a separate process in its own venv and communicates only
  through this module's JSONL cache files.
- Weights are NOT gated: the HF API (2026-07-02) reports ``gated: None`` for
  every ``datalab-to/*`` repo; surya 0.17.1 actually resolves its weights from
  Datalab's CDN without authentication (``surya/settings.py`` pins the dated
  snapshots ``s3://text_recognition/2025_09_23`` and
  ``s3://text_detection/2025_05_07`` — recorded here as the engine weight pin).
- Why 0.17.1 and not 0.20.0: v2 inference "requires either vllm ... or
  llama.cpp" (master README) — an external serving backend in the isolated
  env; the v1 line is plain in-process torch inference. Engine identity and
  pinnability matter more than engine recency for a robustness benchmark.
- Isolated env is REQUIRED either way: surya-ocr (0.17.1 and 0.20.0 alike)
  pins ``pillow<11`` and ``opencv-python-headless==4.11.0.86``, conflicting
  with the project's ``pillow==12.3.0`` / ``opencv-python==4.13.0.92``. On the
  pod, Surya extraction runs in its own venv (``surya-ocr==0.17.1`` + its own
  resolved deps) that pre-populates the text cache; the retrieval scoring in
  THIS module then runs in the pinned project env with ``engine=None``
  (cache-only strict mode). Local GPU smoke of Surya is therefore POD-PENDING.
- Fallback NOT taken: PaddleOCR is unnecessary since Surya is usable.
  **docTR stays HELD OUT for calibration only** (METHODS section 4.5) — it is
  the CER-covariate engine and must never become a baseline; ``get_engine``
  and the cache refuse it loudly (``HELD_OUT_ENGINES``).
- Tesseract (Apache-2.0 binary) remains the weak baseline: ``apt install
  tesseract-ocr`` on the pod; on local Windows the real-engine tests skip when
  the binary is absent.

Text-retrieval stack (recorded at build, 2026-07-02)
----------------------------------------------------
- ``bm25s==0.3.9`` (sole hard dep: numpy) — sparse lexical scoring, method
  "lucene", k1=1.5, b=0.75 (bm25s defaults, recorded in BM25Retriever).
- ``sentence-transformers==5.6.0`` for BAAI/bge-m3 — CHOSEN over FlagEmbedding
  1.4.0 because it installs with ZERO new pinned-stack changes (requires
  ``transformers<6.0.0,>=4.41.0``, satisfied by the pinned 5.12.1; verified:
  torch/transformers/pillow/numpy/opencv untouched after install), while
  FlagEmbedding drags ir-datasets/sentencepiece/protobuf. bge-m3 revision
  PINNED: ``5617a9f61b028005a4858fdac845db406aefb181`` (MIT, ungated).
- Tokenization for BM25 is this module's own ``tokenize_text`` (unicode
  ``[^\\W_]+`` on lowercased text): no stemmer (no PyStemmer native build; one
  fewer cross-platform determinism risk) and no stopword list (the corpus is
  multilingual — tabfquad is French — and BM25's IDF already downweights
  ubiquitous terms). Deterministic and pinned by this file.

Architecture
------------
OCR text extraction is per (subset, condition, image) and expensive, so it is
decoupled from scoring by ``TextExtractionCache``: resume-safe append-only
JSONL under ``<root>/<engine>/<subset>/<condition_slug>.jsonl`` (row schema
``{"image_id", "text", "engine", "ts"}``; a torn tail line from a killed run
is dropped and recomputed — the calibration checkpoint pattern of
scripts/run_calibration.py). The matrix consumes corrupted pixels from the
released shard JPEGs; this cache stores the OCR text OF those pixels, keyed by
the condition slug.

Both retrievers implement the ``docrobust.retrieval.base.Retriever`` protocol
with ``scoring="dot"`` so ``runner.evaluate()`` works UNCHANGED:

- ``DenseTextRetriever``: ``embed_pages(images)`` maps images to their ids
  (positional, via ``begin_condition``), pulls text through the cache (running
  the engine only on cache misses), embeds with bge-m3, and returns
  L2-normalized single vectors — a straightforward protocol citizen.
- ``BM25Retriever`` — **BM25-as-dot exactness trick** (no scoring override
  hook needed): BM25 scores are not inner products of per-item embeddings
  (they depend on corpus-level IDF/avgdl), so the wrapper computes the full
  (n_queries, n_docs) bm25s score matrix S internally and exposes it THROUGH
  the dot protocol: ``embed_queries`` returns one-hot query vectors e_i (dim =
  n_queries) and ``embed_pages`` returns doc j's score column S[:, j], so
  ``score_dot(e_i, S[:, j]) = S[i, j]`` exactly. fp16 storage of S is the SAME
  rounding the persisted matrices apply anyway (METHODS section 4.8), so the
  published numbers are bit-identical to scoring bm25s directly and casting to
  fp16. This requires the WHOLE condition corpus in ONE ``embed_pages`` call
  (see driver notes).

BM25-under-shards note (METHODS section 4.4 validity note): the bm25s index is
REBUILT PER CONDITION from that condition's own OCR text, so corpus statistics
(IDF, avgdl) are the corrupted corpus's own — the exact, disclosed choice
(scores are NOT computed with clean-corpus statistics frozen).

DRIVER NOTES (for the matrix driver; this module owns no runner/CLI code)
-------------------------------------------------------------------------
1. One condition per ``evaluate()`` call: before each call, invoke
   ``retriever.begin_condition(subset_key, condition, image_ids)`` with
   ``image_ids`` equal to the docid order evaluate() will embed (i.e.
   ``[p.image_id for p in pages]`` AFTER any --max-pages restriction).
   ``embed_pages`` maps images to ids positionally from this list.
2. BM25Retriever REQUIRES ``evaluate(batch_size=len(pages))`` so the full
   corpus arrives in one ``embed_pages`` call (loud error otherwise). RAM
   note: the runner materializes that one batch of decoded pages (~3-12 GB for
   the largest ~1K-page subsets) — fine on the pod, not on tiny machines.
3. Queries are (re-)embedded per evaluate() call — trivial for both systems.
4. Surya runs on the pod: pre-populate the cache from the isolated venv
   (schema above, or ``TextExtractionCache.write_texts``), then build the
   retrievers with ``engine=None`` + ``engine_name="surya"`` — cache misses
   then fail loudly instead of silently OCRing with the wrong engine.
5. No scoring override hook is needed (BM25-as-dot above); ``retriever.
   scoring`` is ``"dot"`` for all three rows.
6. The ``ocr_bm25_tesseract`` matrices/rows are the retr-mCE baseline b —
   run it over the same grid as every other system.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

# IMPORT-ORDER GUARD (Windows DLL clash, reproduced 2026-07-02): importing
# torch BEFORE the augraphy/cv2 stack that docrobust.corruptions.base pulls in
# segfaults the process on the local Windows box (native access violation
# under pytest collection). Every repo module therefore loads the corruptions
# stack first — covariates (-> corruptions.base -> augraphy) MUST stay above
# the torch import below, and consumers should import THIS module before
# importing torch themselves.
from docrobust.calibration.covariates import OCRUnavailable  # noqa: I001

import torch

from docrobust.retrieval.base import best_device
from docrobust.retrieval.matrices import Condition

#: Engines pinned OUT of the baseline set (METHODS section 4.5): docTR is the
#: held-out CER-covariate engine and must never produce baseline text.
HELD_OUT_ENGINES = frozenset({"doctr"})

#: bge-m3 checkpoint pin (resolved 2026-07-02 from the HF API; MIT, ungated).
BGE_M3_MODEL_ID = "BAAI/bge-m3"
BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

#: Engine weight pin for Surya (weights resolve from Datalab's CDN, no auth;
#: surya-ocr 0.17.1 surya/settings.py).
SURYA_PIN = (
    "surya-ocr==0.17.1; weights s3://text_recognition/2025_09_23 + "
    "s3://text_detection/2025_05_07 (Datalab CDN snapshots, unauthenticated)"
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Deterministic BM25 tokenizer: unicode word chars sans underscore, lowercased.

    No stemming, no stopwords (module docstring records the rationale); this
    function is the pinned tokenization for every published BM25 number.
    """
    return _TOKEN_RE.findall(text.lower())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_engine_name(name: str) -> str:
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"bad engine name {name!r}")
    if name.lower() in HELD_OUT_ENGINES:
        raise ValueError(
            f"engine {name!r} is HELD OUT for severity calibration (METHODS "
            "section 4.5): the CER-covariate engine must never become a baseline. "
            "Baselines: surya (primary) + tesseract (weak)."
        )
    return name


# ---------------------------------------------------------------------------
# OCR engines
# ---------------------------------------------------------------------------
@runtime_checkable
class OCREngine(Protocol):
    """Batch OCR surface the cache needs. ``read_texts`` preserves input order."""

    name: str

    def read_texts(self, images: Sequence[np.ndarray]) -> list[str]: ...


class TesseractEngine:
    """Weak-baseline engine over the Tesseract CLI (Apache-2.0 binary).

    Thin batch adapter around calibration.covariates.TesseractBackend (which
    already raises OCRUnavailable when the binary is missing — on local
    Windows the real-engine tests skip on that). Pod install: apt
    ``tesseract-ocr``.
    """

    name = "tesseract"

    #: env knob for ``workers`` (v1.1 campaign pods set 6; unset = 1 = the
    #: v1.0 serial behaviour).
    WORKERS_ENV = "DOCROBUST_TESSERACT_WORKERS"

    def __init__(
        self, lang: str = "eng", psm: int = 3, timeout: float = 120.0, workers: int | None = None
    ) -> None:
        from docrobust.calibration.covariates import TesseractBackend

        self._backend = TesseractBackend(lang=lang, psm=psm, timeout=timeout)
        self.workers = _resolve_workers(workers, self.WORKERS_ENV)
        # The extraction cache hands the engine chunks of ``ocr_batch_size``
        # pages; a chunk must hold at least 2 pages per worker to keep the
        # pool busy (retrievers take max(their batch, preferred_batch)).
        self.preferred_batch = 2 * self.workers if self.workers > 1 else 0

    def read_texts(self, images: Sequence[np.ndarray]) -> list[str]:
        """One tesseract CLI process per page. With ``workers`` > 1 the pages
        run concurrently in a thread pool (each call is an independent
        subprocess with its own temp dir; ``map`` keeps input order), so the
        texts are exactly those of the serial loop."""
        if self.workers <= 1 or len(images) <= 1:
            return [self._backend.read_text(np.asarray(img)) for img in images]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(self.workers, len(images))) as pool:
            return list(pool.map(lambda img: self._backend.read_text(np.asarray(img)), images))


def _resolve_workers(workers: int | None, env_name: str) -> int:
    if workers is None:
        raw = os.environ.get(env_name, "").strip()
        workers = int(raw) if raw else 1
    workers = int(workers)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    return workers


class SuryaEngine:
    """Primary strong engine: Surya v1 line (pinned surya-ocr==0.17.1).

    POD-ONLY in practice: surya cannot install into the pinned project env
    (module docstring), so this class is exercised in the isolated venv (which
    also has torch + numpy + PIL) or replaced by cache-only mode. GPU
    validation is POD-PENDING; the wrapper targets the 0.17.1 API
    (FoundationPredictor / RecognitionPredictor / DetectionPredictor,
    predictions carrying ``.text_lines[].text``).
    """

    name = "surya"

    def __init__(self) -> None:
        self._rec = None
        self._det = None

    def _load(self) -> None:
        if self._rec is not None:
            return
        try:
            from surya.detection import DetectionPredictor
            from surya.foundation import FoundationPredictor
            from surya.recognition import RecognitionPredictor
        except Exception as exc:  # ImportError or binary/DLL failures
            raise OCRUnavailable(
                f"surya import failed: {exc} — expected: surya runs only in the "
                "isolated pod venv (surya-ocr==0.17.1); use cache-only mode here"
            ) from exc
        try:
            self._rec = RecognitionPredictor(FoundationPredictor())
            self._det = DetectionPredictor()
        except Exception as exc:
            raise OCRUnavailable(f"surya predictor init failed: {exc}") from exc

    def read_texts(self, images: Sequence[np.ndarray]) -> list[str]:
        from PIL import Image

        self._load()
        pils = [
            img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
            for img in images
        ]
        predictions = self._rec(pils, det_predictor=self._det)
        if len(predictions) != len(pils):
            raise OCRUnavailable(
                f"surya returned {len(predictions)} results for {len(pils)} images"
            )
        return ["\n".join(line.text for line in p.text_lines) for p in predictions]


class CallableEngine:
    """Test/utility engine: delegates to ``fn(image) -> str``."""

    def __init__(self, name: str, fn: Callable[[np.ndarray], str]) -> None:
        self.name = _check_engine_name(name)
        self._fn = fn

    def read_texts(self, images: Sequence[np.ndarray]) -> list[str]:
        return [self._fn(np.asarray(img)) for img in images]


def get_engine(name: str, **kwargs: Any) -> OCREngine:
    """Factory for the baseline engines; refuses held-out engines loudly."""
    key = _check_engine_name(name).lower()
    if key == "tesseract":
        return TesseractEngine(**kwargs)
    if key == "surya":
        return SuryaEngine(**kwargs)
    raise ValueError(f"unknown OCR engine {name!r}; baselines: 'surya', 'tesseract'")


def ocr_stack_versions() -> dict[str, str | None]:
    """Installed versions of the OCR/text stack (provenance stamping)."""
    from importlib import metadata as ilmd

    def _v(pkg: str) -> str | None:
        try:
            return ilmd.version(pkg)
        except ilmd.PackageNotFoundError:
            return None

    versions = {
        "bm25s": _v("bm25s"),
        "sentence_transformers": _v("sentence-transformers"),
        "surya_ocr": _v("surya-ocr"),
    }
    try:
        import shutil
        import subprocess

        binary = shutil.which("tesseract")
        if binary:
            out = subprocess.run([binary, "--version"], capture_output=True, timeout=30)
            first = out.stdout.decode("utf-8", "replace").splitlines()
            versions["tesseract"] = first[0].strip() if first else None
        else:
            versions["tesseract"] = None
    except Exception:
        versions["tesseract"] = None
    return versions


# ---------------------------------------------------------------------------
# Text extraction cache (resume-safe JSONL, calibration-checkpoint pattern)
# ---------------------------------------------------------------------------
#: Values in images_by_id may be arrays/PIL images, or zero-arg callables
#: returning them (lazy decode: callables are invoked ONLY on cache misses).
ImageLike = Any

#: Documented layout + row schema (the pod-side extraction contract).
OCR_CACHE_LAYOUT = "<root>/<engine>/<subset>/<condition_slug>.jsonl"
OCR_CACHE_ROW_FIELDS = ("image_id", "text", "engine", "ts")


def _iter_jsonl(path: Path) -> Iterable[dict]:
    """Parsed rows; a torn (killed-mid-write) tail line is dropped silently."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue  # torn tail from a killed run: recomputed on resume


def _as_condition(condition: Condition | str) -> Condition:
    if isinstance(condition, Condition):
        return condition
    return Condition.parse(condition)


class TextExtractionCache:
    """Per (engine, subset, condition) OCR text store; resume-safe JSONL.

    ``extract_texts`` is the one entry point: it returns text for every
    requested image id, running the engine ONLY on cache misses and appending
    (+ flushing) one JSON row per page as it goes, so a killed run resumes
    where it stopped (exactly the scripts/run_calibration.py checkpoint
    pattern; a torn final line is ignored and recomputed).

    With ``engine=None`` (cache-only strict mode: pod-decoupled Surya) any
    miss raises OCRUnavailable listing the missing ids instead of silently
    substituting an engine.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        # In-memory overlay so batched extraction is not O(n^2) file re-reads.
        self._mem: dict[Path, dict[str, str]] = {}

    def path(self, engine_name: str, subset_key: str, condition: Condition | str) -> Path:
        engine_name = _check_engine_name(engine_name)
        return self.root / engine_name / subset_key / f"{_as_condition(condition).slug}.jsonl"

    def load(self, engine_name: str, subset_key: str, condition: Condition | str) -> dict[str, str]:
        """Cached texts for one (engine, subset, condition); {} when absent."""
        path = self.path(engine_name, subset_key, condition)
        if path not in self._mem:
            self._mem[path] = {row["image_id"]: row["text"] for row in _iter_jsonl(path)}
        return dict(self._mem[path])

    def write_texts(
        self,
        subset_key: str,
        condition: Condition | str,
        texts_by_id: Mapping[str, str],
        engine_name: str,
    ) -> Path:
        """Append rows for externally produced texts (pod-side ingestion path)."""
        path = self.path(engine_name, subset_key, condition)
        known = self.load(engine_name, subset_key, condition)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for image_id, text in texts_by_id.items():
                if image_id in known:
                    continue
                fh.write(
                    json.dumps(
                        {"image_id": image_id, "text": text, "engine": engine_name, "ts": _now_iso()},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                self._mem[path][image_id] = text
            fh.flush()
        return path

    @staticmethod
    def _resolve_image(value: ImageLike) -> np.ndarray:
        if callable(value):
            value = value()
        return np.asarray(value)

    def extract_texts(
        self,
        subset_key: str,
        condition: Condition | str,
        images_by_id: Mapping[str, ImageLike],
        engine: OCREngine | None,
        *,
        engine_name: str | None = None,
        batch_size: int = 4,
        progress: bool = False,
    ) -> dict[str, str]:
        """Texts for every id in ``images_by_id`` (cache hits + fresh OCR).

        ``engine_name`` labels the cache when it differs from ``engine.name``
        (or when ``engine is None``); rows always record the label used.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        label = engine_name or (engine.name if engine is not None else None)
        if label is None:
            raise ValueError("engine_name is required when engine is None (cache-only mode)")
        label = _check_engine_name(label)

        condition = _as_condition(condition)
        cached = self.load(label, subset_key, condition)
        ids = list(images_by_id)
        missing = [i for i in ids if i not in cached]
        if missing and engine is None:
            shown = ", ".join(missing[:10]) + ("" if len(missing) <= 10 else " ...")
            raise OCRUnavailable(
                f"cache-only mode: {len(missing)} of {len(ids)} pages missing from "
                f"{self.path(label, subset_key, condition)} ({shown}) — pre-populate the "
                f"cache (isolated {label!r} extraction) or pass an engine"
            )

        if missing:
            path = self.path(label, subset_key, condition)
            path.parent.mkdir(parents=True, exist_ok=True)
            done = 0
            with path.open("a", encoding="utf-8") as fh:
                for start in range(0, len(missing), batch_size):
                    chunk = missing[start : start + batch_size]
                    texts = engine.read_texts([self._resolve_image(images_by_id[i]) for i in chunk])
                    if len(texts) != len(chunk):
                        raise OCRUnavailable(
                            f"engine {label!r} returned {len(texts)} texts for {len(chunk)} images"
                        )
                    for image_id, text in zip(chunk, texts):
                        fh.write(
                            json.dumps(
                                {"image_id": image_id, "text": text, "engine": label, "ts": _now_iso()},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        cached[image_id] = text
                        self._mem[path][image_id] = text
                    fh.flush()  # checkpoint: killed runs resume after this batch
                    done += len(chunk)
                    if progress:
                        print(
                            f"[ocr-cache] {label}/{subset_key}/{condition.slug}: "
                            f"{done}/{len(missing)} pages",
                            flush=True,
                        )
        return {i: cached[i] for i in ids}


# ---------------------------------------------------------------------------
# Retriever-protocol wrappers
# ---------------------------------------------------------------------------
@dataclass
class _ConditionContext:
    subset_key: str
    condition: Condition
    image_ids: list[str]
    cursor: int = 0


class _OCRRetrieverBase:
    """Shared context/cursor machinery: maps embed_pages() images to image ids.

    The Retriever protocol hands ``embed_pages`` raw pixel batches with no
    ids, but the OCR cache is keyed by (subset, condition, image_id) — so the
    driver registers the docid order per condition via ``begin_condition`` and
    batches consume ids positionally (a cursor). One condition per
    ``evaluate()`` call (driver note 1 in the module docstring).
    """

    scoring = "dot"
    #: The runner may hand embed_pages zero-arg page loaders instead of decoded
    #: arrays (runner._embed_condition LAZY PAGES): the text cache resolves a
    #: loader only on a miss, so cache-only rows never decode a page and inline
    #: engines decode ocr_batch_size pages at a time.
    accepts_lazy_images = True

    def __init__(
        self,
        cache: TextExtractionCache,
        engine: OCREngine | None = None,
        *,
        engine_name: str | None = None,
        ocr_batch_size: int = 4,
    ) -> None:
        label = engine_name or (engine.name if engine is not None else None)
        if label is None:
            raise ValueError("provide engine or engine_name (cache label)")
        self.engine_name = _check_engine_name(label)
        self.cache = cache
        self.engine = engine
        # A parallel engine (TesseractEngine workers > 1) asks for chunks big
        # enough to keep its pool busy; chunk size never changes the texts.
        self.ocr_batch_size = max(int(ocr_batch_size), int(getattr(engine, "preferred_batch", 0) or 0))
        self._context: _ConditionContext | None = None

    def begin_condition(
        self, subset_key: str, condition: Condition | str, image_ids: Sequence[str]
    ) -> None:
        """Register the docid order evaluate() will embed for ONE condition."""
        ids = list(image_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate image ids in begin_condition")
        if not ids:
            raise ValueError("empty image_ids in begin_condition")
        self._context = _ConditionContext(subset_key, _as_condition(condition), ids)

    def _texts_for(self, images: Sequence[ImageLike]) -> list[str]:
        ctx = self._context
        if ctx is None:
            raise RuntimeError(
                "embed_pages called without begin_condition(subset, condition, image_ids) "
                "— the OCR cache needs image ids (driver note 1, ocr_baselines docstring)"
            )
        ids = ctx.image_ids[ctx.cursor : ctx.cursor + len(images)]
        if len(ids) < len(images):
            raise ValueError(
                f"embed_pages overran the registered corpus: got {len(images)} images at "
                f"cursor {ctx.cursor} but only {len(ctx.image_ids)} ids were registered — "
                "did the driver forget begin_condition for a new condition?"
            )
        ctx.cursor += len(images)
        texts = self.cache.extract_texts(
            ctx.subset_key,
            ctx.condition,
            {i: img for i, img in zip(ids, images)},
            self.engine,
            engine_name=self.engine_name,
            batch_size=self.ocr_batch_size,
        )
        return [texts[i] for i in ids]


class BM25Retriever(_OCRRetrieverBase):
    """OCR -> bm25s, exposed EXACTLY through the dot-scoring protocol.

    BM25-as-dot (module docstring): queries embed to one-hot vectors e_i (dim
    n_queries) and docs to their bm25s score column S[:, j], so score_dot
    reproduces S bit-for-bit at fp16 (the persistence dtype). Requires the
    whole condition corpus in ONE embed_pages call — the index needs
    corpus-level statistics before any doc "embedding" exists — hence
    ``evaluate(batch_size=len(pages))`` (driver note 2). The index is rebuilt
    per condition from that condition's own OCR text (exact; METHODS 4.4).
    """

    def __init__(
        self,
        cache: TextExtractionCache,
        engine: OCREngine | None = None,
        *,
        engine_name: str | None = None,
        ocr_batch_size: int = 4,
        k1: float = 1.5,
        b: float = 0.75,
        method: str = "lucene",
    ) -> None:
        super().__init__(cache, engine, engine_name=engine_name, ocr_batch_size=ocr_batch_size)
        self.model_id = f"ocr/bm25-{self.engine_name}"
        self.k1, self.b, self.method = float(k1), float(b), str(method)
        self._query_texts: list[str] | None = None

    @property
    def loaded_revision(self) -> str | None:
        return None  # no HF checkpoint; bm25s + tokenizer are pinned in-module

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]:
        self._query_texts = [str(t) for t in texts]
        eye = torch.eye(len(self._query_texts), dtype=torch.float16)
        return [eye[i].clone() for i in range(len(self._query_texts))]

    def embed_pages(
        self, images: Sequence[ImageLike], batch_size: int = 4
    ) -> list[torch.Tensor]:
        ctx = self._context
        if ctx is None:
            self._texts_for(images)  # raises the standard begin_condition error
        if self._query_texts is None:
            raise RuntimeError("BM25Retriever: embed_queries must run before embed_pages")
        if ctx.cursor != 0 or len(images) != len(ctx.image_ids):
            raise ValueError(
                f"BM25 needs the WHOLE condition corpus in one embed_pages call "
                f"(got {len(images)} images at cursor {ctx.cursor}; registered "
                f"{len(ctx.image_ids)}) — run evaluate(batch_size=len(pages)) "
                "(driver note 2, ocr_baselines docstring)"
            )
        doc_texts = self._texts_for(images)
        scores = self.score_texts(self._query_texts, doc_texts)
        return [torch.from_numpy(scores[:, j].copy()).to(torch.float16) for j in range(scores.shape[1])]

    def score_texts(self, query_texts: Sequence[str], doc_texts: Sequence[str]) -> np.ndarray:
        """Exact bm25s (n_queries, n_docs) float32 score matrix.

        Empty-token queries score 0 against everything (bm25s's own API
        rejects empty token lists); query tokens absent from the corpus
        vocabulary are dropped by bm25s (contributing 0), and empty documents
        are indexable (create_empty_token) with 0 scores — all verified
        against bm25s 0.3.9 behavior.
        """
        import bm25s  # lazy: keep module import light

        corpus_tokens = [tokenize_text(t) for t in doc_texts]
        index = bm25s.BM25(k1=self.k1, b=self.b, method=self.method)
        index.index(corpus_tokens, show_progress=False)
        rows: list[np.ndarray] = []
        for text in query_texts:
            tokens = tokenize_text(text)
            if not tokens:
                rows.append(np.zeros(len(doc_texts), dtype=np.float32))
            else:
                rows.append(np.asarray(index.get_scores(tokens), dtype=np.float32))
        return np.stack(rows)


class DenseTextRetriever(_OCRRetrieverBase):
    """OCR -> BAAI/bge-m3 dense single-vector retrieval (system #12).

    L2-normalized dense (CLS) embeddings via sentence-transformers, so
    scoring="dot" is cosine similarity — bge-m3's own convention. Streaming-
    friendly: batches map to ids via the begin_condition cursor. ``encoder``
    injects a deterministic stand-in for tests (Callable[[list[str]],
    (n, dim) array]); when None, SentenceTransformer(BGE_M3_MODEL_ID) is
    lazily constructed at the PINNED revision.
    """

    def __init__(
        self,
        cache: TextExtractionCache,
        engine: OCREngine | None = None,
        *,
        engine_name: str | None = None,
        ocr_batch_size: int = 4,
        hf_model_id: str = BGE_M3_MODEL_ID,
        revision: str | None = BGE_M3_REVISION,
        device: str | None = None,
        text_batch_size: int = 32,
        encoder: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        super().__init__(cache, engine, engine_name=engine_name, ocr_batch_size=ocr_batch_size)
        self.model_id = f"ocr/bge-m3-{self.engine_name}"
        self.hf_model_id = hf_model_id
        self.revision = revision
        self.device = device or best_device()
        self.text_batch_size = int(text_batch_size)
        self._encoder = encoder
        self._model = None

    @property
    def loaded_revision(self) -> str | None:
        return self.revision

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        if self._encoder is not None:
            out = np.asarray(self._encoder(texts), dtype=np.float32)
        else:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # lazy: heavy

                self._model = SentenceTransformer(
                    self.hf_model_id, revision=self.revision, device=self.device
                )
            out = np.asarray(
                self._model.encode(
                    texts,
                    batch_size=self.text_batch_size,
                    normalize_embeddings=True,  # dot == cosine, bge-m3 convention
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
        if out.ndim != 2 or out.shape[0] != len(texts):
            raise ValueError(f"encoder returned shape {out.shape} for {len(texts)} texts")
        return out

    def embed_queries(self, texts: Sequence[str], batch_size: int = 16) -> list[torch.Tensor]:
        embs = self._encode(texts)
        return [torch.from_numpy(v.copy()).to(torch.float16) for v in embs]

    def embed_pages(
        self, images: Sequence[ImageLike], batch_size: int = 4
    ) -> list[torch.Tensor]:
        embs = self._encode(self._texts_for(images))
        return [torch.from_numpy(v.copy()).to(torch.float16) for v in embs]


# ---------------------------------------------------------------------------
# MODEL_SPECS (driver convention: result-row key -> spec)
# ---------------------------------------------------------------------------
_SURYA_LICENSE = (
    "engine code GPL-3.0 at pinned surya-ocr==0.17.1 (v2/0.20.0 is Apache-2.0); "
    "weights modified AI Pubs OpenRAIL-M, free for research — benchmarking + score "
    "publication permitted, weights ungated (verified 2026-07-02; module docstring)"
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "ocr_bm25_surya": {
        "model_id": "ocr/bm25-surya",
        "wrapper": BM25Retriever,
        "embedding_type": "single",  # dot protocol (one-hot/score-column exactness trick)
        "revision": None,  # no HF checkpoint; bm25s==0.3.9 + in-module tokenizer pin
        "batch_default": None,  # MUST be n_pages: whole corpus in one embed_pages call
        "vram_note": (
            "scoring is CPU-only; Surya extraction runs GPU-side in the isolated pod "
            "venv (GPU validation POD-PENDING — surya not installable locally)"
        ),
        "license_note": f"bm25s MIT; {_SURYA_LICENSE}",
        "env": "default",  # retrieval env; EXTRACTION uses the isolated surya venv (cache-decoupled)
        "engine": "surya",
        "engine_pin": SURYA_PIN,
        "grid": "reduced",  # clean + 12 x {2,4} = 25 conditions (METHODS section 4.3)
        "role": "system #11 (primary strong-engine OCR->BM25)",
    },
    "ocr_bm25_tesseract": {
        "model_id": "ocr/bm25-tesseract",
        "wrapper": BM25Retriever,
        "embedding_type": "single",
        "revision": None,
        "batch_default": None,  # MUST be n_pages (same BM25 constraint)
        "vram_note": "CPU-only end to end (tesseract binary + bm25s); runs free on local CPU",
        "license_note": "bm25s MIT; tesseract Apache-2.0 (binary via apt on pod)",
        "env": "default",
        "engine": "tesseract",
        "engine_pin": "tesseract binary (record `tesseract --version` at run time; apt on pod)",
        # NEVER reduce this grid: this row is the retr-mCE normalizing
        # denominator b, needed for EVERY (corruption, severity) cell of every
        # other system's full grid (METHODS section 2.2; driver note 6).
        "grid": "full",
        "role": (
            "weak-engine reference AND the retr-mCE normalizing baseline b "
            "(METHODS section 2.2; eval/robustness.py MCE_DENOMINATOR_FLOOR=0.25)"
        ),
    },
    "ocr_dense_surya": {
        "model_id": "ocr/bge-m3-surya",
        "wrapper": DenseTextRetriever,
        "embedding_type": "single",
        "revision": BGE_M3_REVISION,  # BAAI/bge-m3 pin, resolved 2026-07-02
        "batch_default": 32,  # text batch; page batches may stream at any size
        "vram_note": (
            "bge-m3 ~2.3 GB fp32 (0.6 B params) — fits the 8 GB local card; GPU-smoked "
            "locally on 4 texts (see tests). Surya extraction as above (pod isolated venv)"
        ),
        "license_note": f"bge-m3 MIT (ungated); sentence-transformers==5.6.0 Apache-2.0; {_SURYA_LICENSE}",
        "env": "default",
        "engine": "surya",
        "engine_pin": SURYA_PIN,
        "grid": "reduced",  # clean + 12 x {2,4} = 25 conditions (METHODS section 4.3)
        "role": "system #12 (OCR->dense text retrieval)",
    },
}


def build_retriever(
    key: str,
    cache_root: Path | str,
    engine: OCREngine | None = None,
    **overrides: Any,
) -> BM25Retriever | DenseTextRetriever:
    """Construct the retriever for one MODEL_SPECS row.

    ``engine=None`` is the strict cache-only mode (pod-decoupled Surya:
    driver note 4). An explicit ``engine`` may carry a different ``.name``
    (test stubs); the spec's engine label still keys the cache unless
    overridden via ``engine_name`` in ``overrides``.
    """
    spec = MODEL_SPECS[key]
    cache = TextExtractionCache(cache_root)
    kwargs: dict[str, Any] = {"engine_name": spec["engine"], **overrides}
    wrapper = spec["wrapper"]
    if wrapper is DenseTextRetriever:
        kwargs.setdefault("revision", spec["revision"])
    return wrapper(cache, engine, **kwargs)
