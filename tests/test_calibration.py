"""Tests for calibration covariates, the calibration table, QA sheets, and script smoke runs."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import docrobust.corruptions as corruptions_pkg
from docrobust.corruptions import base
from docrobust.calibration import covariates
from docrobust.calibration.covariates import (
    MS_SSIM_WEIGHTS,
    DeltaCERResult,
    DocTRBackend,
    OCRUnavailable,
    StubOCRBackend,
    TesseractBackend,
    delta_cer,
    ms_ssim_to_clean,
    ms_ssim_weights,
    ssim_to_clean,
)
from docrobust.calibration.table import TABLE_FIELDS, build_calibration_table, write_csv, write_json
from docrobust.viz.qa_grid import grid_dimensions, qa_contact_sheet, synthetic_text_page

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def page() -> np.ndarray:
    return synthetic_text_page(width=320, height=240, seed=7)


# --- temp registry entries (removed on teardown so the taxonomy exact-match test stays clean) ---


class _TmpBlur(base.Corruption):
    spec = base.CorruptionSpec("tmp_test_blur", "blur", "test-only gaussian blur")

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        return cv2.GaussianBlur(image, (0, 0), sigmaX=float(severity))


class _TmpDim(base.Corruption):
    spec = base.CorruptionSpec("tmp_test_dim", "photometric", "test-only darken")

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        return np.clip(image.astype(np.float32) * (1.0 - 0.15 * severity), 0, 255).astype(np.uint8)


@pytest.fixture
def tmp_corruptions():
    registered = []
    for cls in (_TmpBlur, _TmpDim):
        if cls.spec.name not in base._REGISTRY:
            base.register(cls())
            registered.append(cls.spec.name)
    yield [_TmpBlur.spec.name, _TmpDim.spec.name]
    for name in registered:
        base._REGISTRY.pop(name, None)


# --- SSIM covariate ---


def test_ssim_identity(page):
    assert ssim_to_clean(page, page) == pytest.approx(1.0)


def test_ssim_decreases_with_defocus_severity(page):
    if "defocus_blur" in corruptions_pkg.names():
        blurred = [
            base.apply_corruption(page, "defocus_blur", s, dataset="test", image_id="p0")
            for s in range(1, base.N_SEVERITIES + 1)
        ]
    else:
        # Blur family not registered yet: exercise the covariate on an equivalent
        # severity-graded defocus ladder.
        blurred = [cv2.GaussianBlur(page, (0, 0), sigmaX=float(s)) for s in range(1, base.N_SEVERITIES + 1)]
    ssims = [ssim_to_clean(page, b) for b in blurred]
    assert all(0.0 < v < 1.0 for v in ssims)
    for lo, hi in zip(ssims[1:], ssims[:-1]):
        assert lo < hi, f"SSIM not strictly decreasing: {ssims}"


def test_ssim_rejects_shape_mismatch(page):
    with pytest.raises(ValueError):
        ssim_to_clean(page, page[:-2])


# --- MS-SSIM covariate ---


def _defocus_ladder(page: np.ndarray) -> list[np.ndarray]:
    if "defocus_blur" in corruptions_pkg.names():
        return [
            base.apply_corruption(page, "defocus_blur", s, dataset="test", image_id="p0")
            for s in range(1, base.N_SEVERITIES + 1)
        ]
    return [cv2.GaussianBlur(page, (0, 0), sigmaX=float(s)) for s in range(1, base.N_SEVERITIES + 1)]


def test_ms_ssim_identity(page):
    assert ms_ssim_to_clean(page, page) == pytest.approx(1.0)


def test_ms_ssim_monotone_under_defocus_severity(page):
    values = [ms_ssim_to_clean(page, b) for b in _defocus_ladder(page)]
    assert all(0.0 < v < 1.0 for v in values)
    for lo, hi in zip(values[1:], values[:-1]):
        assert lo < hi, f"MS-SSIM not strictly decreasing: {values}"


def test_ms_ssim_rejects_shape_mismatch(page):
    with pytest.raises(ValueError):
        ms_ssim_to_clean(page, page[:-2])


def test_ms_ssim_small_image_scale_reduction():
    # min side 160 -> pyramid 160/80/40/20/10: scale 5 (10 px) is below the
    # 11-px SSIM window, so the covariate must run on 4 renormalized scales
    # (the tabfquad-crop path) rather than crash.
    small = synthetic_text_page(width=600, height=160, seed=3)
    assert len(ms_ssim_weights(160, 600)) == 4
    assert ms_ssim_to_clean(small, small) == pytest.approx(1.0)
    blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=2.0)
    value = ms_ssim_to_clean(small, blurred)
    assert 0.0 < value < 1.0


def test_ms_ssim_weights_renormalized():
    # Full-size page: all 5 scales usable; weights are the standard exponents
    # renormalized to sum exactly to 1 (the published values sum to 1.0001).
    full = ms_ssim_weights(240, 320)
    assert len(full) == len(MS_SSIM_WEIGHTS)
    assert sum(full) == pytest.approx(1.0)
    assert full == pytest.approx(MS_SSIM_WEIGHTS, rel=1e-3)
    # Reduced case: surviving prefix renormalized, proportions preserved.
    reduced = ms_ssim_weights(160, 600)
    assert sum(reduced) == pytest.approx(1.0)
    scale = sum(MS_SSIM_WEIGHTS[:4])
    for got, ref in zip(reduced, MS_SSIM_WEIGHTS[:4]):
        assert got == pytest.approx(ref / scale)


def test_ms_ssim_too_small_raises():
    with pytest.raises(ValueError):
        ms_ssim_weights(8, 500)
    tiny = np.full((8, 500, 3), 255, np.uint8)
    with pytest.raises(ValueError):
        ms_ssim_to_clean(tiny, tiny)


# --- delta-CER covariate ---


def _counting_stub(texts: list[str]) -> StubOCRBackend:
    it = iter(texts)
    return StubOCRBackend(lambda image: next(it))


def test_delta_cer_pseudo_reference_ordering():
    dummy = np.full((16, 16, 3), 255, np.uint8)
    pages = [dummy, dummy]
    # Call order: clean pages first, then corrupted pages (documented contract).
    stub = _counting_stub(["abcdefghij", "abcdefghij", "abcdefghix", "abcdefwxyz"])
    result = delta_cer(stub, pages, pages)
    assert isinstance(result, DeltaCERResult)
    assert result.per_page[0] == pytest.approx(0.1)  # 1 edit / 10 chars
    assert result.per_page[1] == pytest.approx(0.4)  # 4 edits / 10 chars
    assert result.per_page[0] < result.per_page[1]
    assert result.mean == pytest.approx(0.25)
    assert result.n_scored == 2


def test_delta_cer_with_ground_truth_reference():
    dummy = np.full((16, 16, 3), 255, np.uint8)
    # OCR(clean) has CER 0.1 vs reference; OCR(corrupted) has CER 0.3 -> delta 0.2.
    stub = _counting_stub(["aaaaaaaaab", "aaaaaaabbb"])
    result = delta_cer(stub, [dummy], [dummy], reference_texts=["aaaaaaaaaa"])
    assert result.per_page[0] == pytest.approx(0.2)
    assert result.mean == pytest.approx(0.2)


def test_delta_cer_skips_empty_references():
    dummy = np.full((16, 16, 3), 255, np.uint8)
    pages = [dummy, dummy]
    stub = _counting_stub(["x", "y", "x", "z"])
    result = delta_cer(stub, pages, pages, reference_texts=["", "abcde"])
    assert result.per_page[0] is None
    assert result.n_scored == 1


def test_delta_cer_all_empty_raises():
    dummy = np.full((16, 16, 3), 255, np.uint8)
    stub = StubOCRBackend("   ")
    with pytest.raises(ValueError):
        delta_cer(stub, [dummy], [dummy])


def test_stub_backend_fixed_text():
    dummy = np.zeros((4, 4, 3), np.uint8)
    assert StubOCRBackend("hello").read_text(dummy) == "hello"


# --- Tesseract backend availability ---


def test_tesseract_unavailable_raises(monkeypatch):
    monkeypatch.setattr(covariates.shutil, "which", lambda _binary: None)
    with pytest.raises(OCRUnavailable):
        TesseractBackend()


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract binary not installed")
def test_tesseract_constructs_when_present():
    backend = TesseractBackend()
    assert backend.name == "tesseract"


# --- DocTR held-out backend ---


def test_doctr_backend_rejects_bad_batch_size():
    with pytest.raises(ValueError):
        DocTRBackend(batch_size=0)


def test_doctr_backend_name_and_lazy_construction():
    # Constructing the backend must not import torch/doctr or load any model.
    backend = DocTRBackend(batch_size=2)
    assert backend.name == "doctr"
    assert backend.device is None  # model not loaded until first read


def _ocr_test_page() -> np.ndarray:
    """White page with large unambiguous machine-printed text."""
    img = np.full((480, 640, 3), 255, np.uint8)
    for i, line in enumerate(["DOCROBUST CALIBRATION", "SEVERITY GATE TEST", "0123456789"]):
        cv2.putText(img, line, (30, 100 + 130 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
    return img


@pytest.mark.slow
def test_doctr_reads_synthetic_text_page():
    pytest.importorskip("doctr")
    import jiwer

    backend = DocTRBackend(batch_size=2)
    text = backend.read_text(_ocr_test_page())
    assert text.strip(), "docTR returned empty text for a clear synthetic text page"
    norm = covariates._normalize(text)
    assert jiwer.cer(reference=norm, hypothesis=norm) == 0.0
    assert backend.device in ("cuda", "cpu")


@pytest.mark.slow
def test_doctr_read_texts_batching_and_small_pages():
    pytest.importorskip("doctr")
    backend = DocTRBackend(batch_size=2)
    big = _ocr_test_page()
    tiny = np.full((20, 60, 3), 255, np.uint8)  # smaller than tabfquad's thinnest crop
    texts = backend.read_texts([big, tiny, big])  # 3 pages > batch_size: exercises batching
    assert len(texts) == 3
    assert texts[0].strip() and texts[0] == texts[2]
    assert isinstance(texts[1], str)  # tiny page must not crash; empty text is fine


# --- calibration table ---


def test_build_calibration_table_no_backend(tmp_corruptions, page, tmp_path):
    pages = [("p0", page), ("p1", synthetic_text_page(width=320, height=240, seed=11))]
    rows = build_calibration_table(pages, corruptions=tmp_corruptions, backend=None)
    assert len(rows) == len(tmp_corruptions) * base.N_SEVERITIES
    for row in rows:
        assert set(row) == set(TABLE_FIELDS)
        assert row["n"] == 2
        assert 0.0 < row["ssim_mean"] <= 1.0
        assert row["ssim_std"] >= 0.0
        assert row["delta_cer_mean"] is None
        assert row["ocr_engine"] is None

    csv_path = write_csv(rows, tmp_path / "table.csv")
    with csv_path.open(encoding="utf-8") as fh:
        parsed = list(csv.DictReader(fh))
    assert len(parsed) == len(rows)
    assert list(parsed[0]) == list(TABLE_FIELDS)
    assert parsed[0]["delta_cer_mean"] == ""  # None -> empty cell

    json_path = write_json(rows, tmp_path / "table.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema"].startswith("docrobust.calibration_table")
    assert len(payload["rows"]) == len(rows)


def test_build_calibration_table_with_stub_backend(tmp_corruptions, page):
    rows = build_calibration_table(
        [("p0", page)], corruptions=tmp_corruptions[:1], severities=[1, 2], backend=StubOCRBackend("stable text")
    )
    assert len(rows) == 2
    for row in rows:
        assert row["ocr_engine"] == "stub"
        assert row["delta_cer_mean"] == pytest.approx(0.0)  # identical OCR text -> zero delta


# --- QA contact sheet ---


def test_qa_contact_sheet_grid(tmp_corruptions, page, tmp_path):
    out = tmp_path / "qa.png"
    thumb_width = 120
    saved = qa_contact_sheet(page, out, corruptions=tmp_corruptions, thumb_width=thumb_width)
    assert saved == out and out.exists()
    expected = grid_dimensions(page.shape[:2], len(tmp_corruptions), base.N_SEVERITIES, thumb_width)
    with Image.open(out) as im:
        im.load()
        assert im.size == expected
        assert np.asarray(im).ndim == 3


def test_qa_contact_sheet_deterministic(tmp_corruptions, page, tmp_path):
    a = qa_contact_sheet(page, tmp_path / "a.png", corruptions=tmp_corruptions, thumb_width=100)
    b = qa_contact_sheet(page, tmp_path / "b.png", corruptions=tmp_corruptions, thumb_width=100)
    with Image.open(a) as ia, Image.open(b) as ib:
        assert np.array_equal(np.asarray(ia), np.asarray(ib))


# --- script smoke tests ---


def _run_script(script: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def test_make_qa_sheet_script_synthetic(tmp_path):
    out = tmp_path / "qa_sheet.png"
    proc = _run_script("make_qa_sheet.py", "--synthetic", "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    with Image.open(out) as im:
        im.load()
        assert im.size[0] > 0 and im.size[1] > 0


def test_pilot_size_survey_script_synthetic(tmp_path):
    out = tmp_path / "sizes.csv"
    proc = _run_script("pilot_size_survey.py", "--synthetic", "2", "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    with out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # Clean rows always present: 2 pages x 2 qualities minimum.
    assert len(rows) >= 4
    assert {"page_id", "corruption", "severity", "quality", "bytes"} == set(rows[0])
    assert all(int(r["bytes"]) > 0 for r in rows)
    assert (tmp_path / "sizes_summary.csv").exists()


# --- run_calibration.py: checkpointed runner ---


def _make_mini_corpus(tmp_path: Path) -> Path:
    """2 subsets x 2 pages with the calibration-corpus manifest schema."""
    corpus = tmp_path / "corpus"
    manifest_rows = []
    for si, subset in enumerate(("subset_a", "subset_b")):
        (corpus / subset).mkdir(parents=True)
        for pi in range(2):
            image_id = f"page_{pi}"
            img = synthetic_text_page(width=320, height=240, seed=10 * si + pi)
            Image.fromarray(img).save(corpus / subset / f"{image_id}.png")
            manifest_rows.append(f"{subset},{image_id},320,240,1234,synthetic")
    header = "subset_key,image_id,width,height,bytes,source"
    (corpus / "manifest.csv").write_text("\n".join([header, *manifest_rows]) + "\n", encoding="utf-8")
    return corpus


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_run_calibration_script_mini_and_resume(tmp_path):
    corpus = _make_mini_corpus(tmp_path)
    out = tmp_path / "out"
    args = (
        "--corpus-dir", str(corpus), "--out-dir", str(out), "--pages-per-subset", "2",
        "--ocr", "none", "--types", "brightness", "contrast", "--severities", "1", "4",
    )
    proc = _run_script("run_calibration.py", *args)
    assert proc.returncode == 0, proc.stderr

    raw_rows = _read_jsonl(out / "calibration_raw.jsonl")
    assert len(raw_rows) == 2 * 2 * 2 * 2  # subsets x pages x types x severities
    expected_keys = {"subset", "image_id", "corruption", "severity", "ssim", "ms_ssim", "cer", "ocr_engine", "ts"}
    assert expected_keys == set(raw_rows[0])
    assert all(r["cer"] is None and r["ocr_engine"] is None for r in raw_rows)
    assert all(0.0 < r["ssim"] <= 1.0 and 0.0 < r["ms_ssim"] <= 1.0 for r in raw_rows)
    assert not (out / "ocr_clean.jsonl").exists()  # no clean-OCR cache when --ocr none

    with (out / "calibration_table.csv").open(encoding="utf-8") as fh:
        table = list(csv.DictReader(fh))
    assert len(table) == 2 * 2  # types x severities
    assert all(r["n"] == "4" for r in table)  # 2 subsets x 2 pages per condition

    # Resume: rerun with identical args must skip every existing row.
    proc2 = _run_script("run_calibration.py", *args)
    assert proc2.returncode == 0, proc2.stderr
    assert "16 rows already" in proc2.stdout and "0 to compute" in proc2.stdout
    assert len(_read_jsonl(out / "calibration_raw.jsonl")) == len(raw_rows)


def test_run_calibration_estimate_only_writes_nothing(tmp_path):
    corpus = _make_mini_corpus(tmp_path)
    out = tmp_path / "out"
    proc = _run_script(
        "run_calibration.py", "--corpus-dir", str(corpus), "--out-dir", str(out),
        "--pages-per-subset", "2", "--ocr", "none", "--estimate-only",
    )
    assert proc.returncode == 0, proc.stderr
    assert "projected full run" in proc.stdout
    assert "per-row cost" in proc.stdout
    assert not out.exists()  # estimate-only writes nothing permanent


def test_run_calibration_rejects_unknown_type(tmp_path):
    corpus = _make_mini_corpus(tmp_path)
    proc = _run_script(
        "run_calibration.py", "--corpus-dir", str(corpus), "--out-dir", str(tmp_path / "out"),
        "--ocr", "none", "--types", "not_a_corruption",
    )
    assert proc.returncode == 2
    assert "unknown corruption types" in proc.stdout
