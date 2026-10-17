"""Descriptive calibration covariates: (MS-)SSIM-vs-clean and held-out-engine delta-CER.

Severities are fixed PARAMETRICALLY (amendments v1.1 section 4.1); these covariates
are DESCRIPTIVE only and never feed back into severity selection. The OCR engine
used here must be pinned OUT of the baseline set. **docTR is the pinned HELD-OUT
engine** (DocTRBackend below; baselines are Surya + Tesseract, METHODS section 4.5).
Tesseract remains acceptable locally only if Surya ends up the sole primary
baseline. Baseline-engine CER is in-system degradation, never a calibration input.

CER covariate = corpus-mean delta-CER over the clean baseline, not absolute CER.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import jiwer
import numpy as np
from skimage.metrics import structural_similarity

from docrobust.corruptions.base import validate_image


class OCRUnavailable(RuntimeError):
    """The requested OCR backend cannot run (binary missing, subprocess failure)."""


def ssim_to_clean(clean: np.ndarray, corrupted: np.ndarray) -> float:
    """Grayscale SSIM between a clean page and its corrupted counterpart.

    Single-scale SSIM (data_range=255) stands in for the MS-SSIM covariate in the
    published table. Both images must be RGB uint8 with identical shape (the
    geometry policy guarantees this for registry corruptions).
    """
    validate_image(clean)
    validate_image(corrupted)
    if clean.shape != corrupted.shape:
        raise ValueError(f"shape mismatch: {clean.shape} vs {corrupted.shape}")
    g_clean = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
    g_corr = cv2.cvtColor(corrupted, cv2.COLOR_RGB2GRAY)
    return float(structural_similarity(g_clean, g_corr, data_range=255))


#: Standard 5-scale MS-SSIM exponents (Wang, Simoncelli & Bovik 2003, as published;
#: they sum to 1.0001 due to rounding in the paper, so usable prefixes are always
#: renormalized before use).
MS_SSIM_WEIGHTS: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

# Gaussian SSIM window per the original papers: sigma=1.5, truncate=3.5 -> 11x11.
_MS_SSIM_WIN_SIZE = 11
# Floor for per-scale SSIM before the fractional power: a (rare, pathological)
# negative or zero per-scale SSIM under a fractional exponent is undefined/complex,
# so scales are clipped to this epsilon. Document pages vs their own corruptions
# essentially never hit it.
_MS_SSIM_EPS = 1e-6


def ms_ssim_weights(height: int, width: int) -> tuple[float, ...]:
    """Usable, renormalized MS-SSIM scale weights for an image of the given size.

    Dynamic scale-reduction rule (the documented contract for small pages):
    scale j (1-based) is usable iff the image's min side, floor-halved j-1 times
    (the 2x downsample between scales), is still >= the 11-pixel SSIM window.
    Unusable trailing scales are DROPPED and the surviving prefix of
    MS_SSIM_WEIGHTS is renormalized to sum to 1, so small pages (e.g. tabfquad
    table crops ~153 px tall -> 4 usable scales) get a valid coarse-to-fine
    score instead of a crash, while full-size scans use all 5 standard scales.
    Raises ValueError when even scale 1 is unusable (min side < 11).
    """
    side = min(int(height), int(width))
    usable = 0
    s = side
    for _ in MS_SSIM_WEIGHTS:
        if s < _MS_SSIM_WIN_SIZE:
            break
        usable += 1
        s //= 2
    if usable == 0:
        raise ValueError(
            f"image too small for MS-SSIM: min side {side} < {_MS_SSIM_WIN_SIZE}-pixel SSIM window"
        )
    kept = np.asarray(MS_SSIM_WEIGHTS[:usable], dtype=np.float64)
    kept = kept / kept.sum()
    return tuple(float(w) for w in kept)


def _downsample2(gray: np.ndarray) -> np.ndarray:
    """2x2 mean pooling — the standard MS-SSIM inter-scale downsample.

    A trailing odd row/column is dropped (floor semantics), matching the
    floor-halving used by ms_ssim_weights to decide scale usability.
    """
    h2, w2 = gray.shape[0] // 2, gray.shape[1] // 2
    cropped = gray[: 2 * h2, : 2 * w2]
    return cropped.reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def ms_ssim_to_clean(clean: np.ndarray, corrupted: np.ndarray) -> float:
    """Grayscale multi-scale SSIM between a clean page and its corrupted counterpart.

    Standard 5-scale MS-SSIM pyramid: Gaussian-windowed SSIM (sigma=1.5, 11x11
    window, population covariance, data_range=255) at each scale, 2x2 mean-pool
    downsample between scales, per-scale scores combined as a weighted geometric
    mean with the Wang et al. (2003) exponents (MS_SSIM_WEIGHTS, renormalized
    over the usable scales — see ms_ssim_weights for the small-image
    scale-reduction rule). One documented simplification so the implementation
    stays pure numpy/skimage: each scale contributes its FULL SSIM (luminance
    included) rather than only the contrast-structure term at intermediate
    scales, because skimage's structural_similarity does not expose cs
    separately. Identity images score exactly 1.0.

    Both images must be RGB uint8 with identical shape (the geometry policy
    guarantees this for registry corruptions).
    """
    validate_image(clean)
    validate_image(corrupted)
    if clean.shape != corrupted.shape:
        raise ValueError(f"shape mismatch: {clean.shape} vs {corrupted.shape}")
    g_clean = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g_corr = cv2.cvtColor(corrupted, cv2.COLOR_RGB2GRAY).astype(np.float64)

    weights = ms_ssim_weights(*g_clean.shape)
    score = 1.0
    for level, weight in enumerate(weights):
        s = structural_similarity(
            g_clean,
            g_corr,
            data_range=255,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        score *= max(float(s), _MS_SSIM_EPS) ** weight
        if level + 1 < len(weights):
            g_clean = _downsample2(g_clean)
            g_corr = _downsample2(g_corr)
    return float(score)


@runtime_checkable
class OCRBackend(Protocol):
    """Minimal OCR interface for covariate computation."""

    name: str

    def read_text(self, image: np.ndarray) -> str: ...


class TesseractBackend:
    """Tesseract CLI backend via a temp PNG. Raises OCRUnavailable if the binary
    is missing. Held-out-engine policy: see module docstring."""

    name = "tesseract"

    def __init__(self, binary: str = "tesseract", lang: str = "eng", psm: int = 3, timeout: float = 120.0) -> None:
        resolved = shutil.which(binary)
        if resolved is None:
            raise OCRUnavailable(
                f"tesseract binary {binary!r} not found on PATH; install Tesseract "
                "or use --ocr none / a different held-out backend"
            )
        self._binary = resolved
        self._lang = lang
        self._psm = psm
        self._timeout = timeout

    def read_text(self, image: np.ndarray) -> str:
        validate_image(image)
        with tempfile.TemporaryDirectory(prefix="docrobust_ocr_") as td:
            png = Path(td) / "page.png"
            if not cv2.imwrite(str(png), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise OCRUnavailable(f"failed to write temp PNG at {png}")
            cmd = [self._binary, str(png), "stdout", "-l", self._lang, "--psm", str(self._psm)]
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=self._timeout)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise OCRUnavailable(f"tesseract invocation failed: {exc}") from exc
            if proc.returncode != 0:
                raise OCRUnavailable(
                    f"tesseract exited {proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[:500]}"
                )
            return proc.stdout.decode("utf-8", errors="replace")


class DocTRBackend:
    """docTR OCR backend — the pinned HELD-OUT calibration engine.

    Held-out-engine policy (METHODS section 4.5): the calibration covariate
    engine is pinned OUT of the baseline set (baselines: Surya primary +
    Tesseract weak), so the covariate engine and the evaluated systems never
    coincide. docTR is that engine. docTR-over-EasyOCR rationale: a maintained
    two-stage detector+recognizer trained on document-domain data (EasyOCR
    targets scene text), a native numpy multi-page batch API, deterministic
    reading-order rendering, and a torch backend that shares the pinned CUDA
    environment. The decision is REVERSIBLE via the OCRBackend protocol: any
    engine exposing ``read_text`` slots into delta_cer / the calibration runner
    without touching caller code.

    The predictor is lazily constructed on the first ``read_text`` /
    ``read_texts`` call (``doctr.models.ocr_predictor(pretrained=True)``, moved
    to CUDA when ``torch.cuda.is_available()``); constructing the backend
    itself never imports torch/doctr. Import or model-init failure raises
    OCRUnavailable. Default batch size 4 is sized for an 8 GB-VRAM GPU on
    ~4 MP scan pages.
    """

    name = "doctr"

    #: Pages with any side below this are padded bottom/right with white before
    #: OCR so degenerate inputs (thin tabfquad table crops) never crash the
    #: detector; white padding on a document page adds no text.
    _MIN_SIDE = 32

    def __init__(self, batch_size: int = 4) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.batch_size = int(batch_size)
        self.device: str | None = None  # "cuda" or "cpu" once the model is loaded
        self._predictor = None
        self._torch = None

    def _load(self):
        if self._predictor is None:
            try:
                import torch
                from doctr.models import ocr_predictor
            except Exception as exc:  # ImportError, binary/DLL load failures
                raise OCRUnavailable(f"docTR backend unavailable (torch/doctr import failed): {exc}") from exc
            try:
                predictor = ocr_predictor(pretrained=True)
                if torch.cuda.is_available():
                    predictor = predictor.cuda()
                    self.device = "cuda"
                else:
                    self.device = "cpu"
            except Exception as exc:
                raise OCRUnavailable(f"docTR model init failed: {exc}") from exc
            self._torch = torch
            self._predictor = predictor
        return self._predictor

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        validate_image(image)
        h, w = image.shape[:2]
        pad_h, pad_w = max(0, self._MIN_SIDE - h), max(0, self._MIN_SIDE - w)
        if pad_h or pad_w:
            image = cv2.copyMakeBorder(
                image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
        return np.ascontiguousarray(image)

    def read_text(self, image: np.ndarray) -> str:
        return self.read_texts([image])[0]

    def read_texts(self, images: Sequence[np.ndarray], batch_size: int | None = None) -> list[str]:
        """OCR pages in reading order, with internal batching.

        Runs the predictor on chunks of ``batch_size`` pages (default: the
        constructor's, 4 for 8 GB VRAM) so callers can hand over long lists.
        Returns one text per page via ``page.render()`` (blocks joined by blank
        lines, lines by newline, words by space — docTR's reading order).
        """
        bs = self.batch_size if batch_size is None else int(batch_size)
        if bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {bs}")
        if not images:
            return []
        predictor = self._load()
        texts: list[str] = []
        for start in range(0, len(images), bs):
            batch = [self._prepare(img) for img in images[start : start + bs]]
            with self._torch.inference_mode():
                result = predictor(batch)
            if len(result.pages) != len(batch):
                raise OCRUnavailable(
                    f"docTR returned {len(result.pages)} pages for a batch of {len(batch)}"
                )
            texts.extend(page.render() for page in result.pages)
        return texts


class StubOCRBackend:
    """Test double: returns a fixed string, or delegates to a callable(image)->str."""

    name = "stub"

    def __init__(self, text: str | Callable[[np.ndarray], str]) -> None:
        self._text = text

    def read_text(self, image: np.ndarray) -> str:
        if callable(self._text):
            return self._text(image)
        return self._text


def _normalize(text: str) -> str:
    """Collapse whitespace runs; OCR output whitespace is not signal for CER."""
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class DeltaCERResult:
    mean: float  # corpus-mean delta-CER over the scored pages
    per_page: list[float | None]  # None = unscorable (empty reference text)
    n_scored: int


def delta_cer(
    backend: OCRBackend,
    clean_images: Sequence[np.ndarray],
    corrupted_images: Sequence[np.ndarray],
    reference_texts: Sequence[str] | None = None,
    *,
    clean_texts: Sequence[str] | None = None,
) -> DeltaCERResult:
    """Corpus-mean delta-CER of ``corrupted_images`` over the clean baseline.

    Without ``reference_texts``, OCR(clean) is the pseudo-reference, so the clean
    baseline CER is 0 by construction and per-page delta = cer(OCR(clean),
    OCR(corrupted)). With ``reference_texts`` (ground truth), per-page delta =
    cer(ref, OCR(corrupted)) - cer(ref, OCR(clean)).

    ``clean_texts`` optionally caches OCR(clean) so callers sweeping many
    conditions OCR each clean page once. OCR call order is deterministic: all
    clean pages in order (when not cached), then all corrupted pages in order.
    Pages whose reference normalizes to empty are recorded as None and excluded
    from the mean. Raises ValueError if no page is scorable.
    """
    if len(clean_images) != len(corrupted_images):
        raise ValueError("clean_images and corrupted_images must be the same length")
    n = len(clean_images)
    if reference_texts is not None and len(reference_texts) != n:
        raise ValueError("reference_texts length must match the number of pages")
    if clean_texts is not None and len(clean_texts) != n:
        raise ValueError("clean_texts length must match the number of pages")

    if clean_texts is None:
        clean_hyps = [backend.read_text(img) for img in clean_images]
    else:
        clean_hyps = list(clean_texts)
    corrupted_hyps = [backend.read_text(img) for img in corrupted_images]

    per_page: list[float | None] = []
    for i in range(n):
        ref = _normalize(reference_texts[i] if reference_texts is not None else clean_hyps[i])
        if not ref:
            per_page.append(None)
            continue
        corr_cer = float(jiwer.cer(reference=ref, hypothesis=_normalize(corrupted_hyps[i])))
        if reference_texts is None:
            per_page.append(corr_cer)  # clean baseline is 0 vs the pseudo-reference
        else:
            clean_cer = float(jiwer.cer(reference=ref, hypothesis=_normalize(clean_hyps[i])))
            per_page.append(corr_cer - clean_cer)

    scored = [v for v in per_page if v is not None]
    if not scored:
        raise ValueError("no scorable pages: every reference text was empty")
    return DeltaCERResult(mean=float(np.mean(scored)), per_page=per_page, n_scored=len(scored))
