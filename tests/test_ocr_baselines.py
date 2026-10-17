"""Tests for the OCR baseline pipelines (docrobust.retrieval.ocr_baselines).

CI-path tests use a stub OCR engine end-to-end: extraction-cache round-trip and
resume, BM25 + dense retrieval through runner.evaluate() on a tiny synthetic
corpus with known relevant text, and the BM25-as-dot exactness guarantee.
Real-engine tests are @slow and gated on availability (tesseract binary /
surya import / bge-m3 download) — on local Windows tesseract+surya skip;
the bge-m3 GPU smoke is the locally required validation for system #12.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from PIL import Image

# IMPORT-ORDER GUARD: docrobust imports (which pull the augraphy/cv2 stack)
# must precede torch on the local Windows box — torch-first segfaults pytest
# collection (see the matching note in retrieval/ocr_baselines.py).
from docrobust.calibration.covariates import OCRUnavailable
from docrobust.retrieval import matrices as mat
from docrobust.retrieval.matrices import Condition
from docrobust.retrieval.ocr_baselines import (
    BGE_M3_REVISION,
    HELD_OUT_ENGINES,
    MODEL_SPECS,
    BM25Retriever,
    CallableEngine,
    DenseTextRetriever,
    SuryaEngine,
    TesseractEngine,
    TextExtractionCache,
    build_retriever,
    get_engine,
    ocr_stack_versions,
    tokenize_text,
)

import torch  # noqa: E402  (after docrobust: import-order guard above)

# ---------------------------------------------------------------------------
# Synthetic corpus: solid-color pages whose stub OCR text is known
# ---------------------------------------------------------------------------
COLORS = {"page_red": (255, 0, 0), "page_green": (0, 255, 0), "page_blue": (0, 0, 255)}
TEXTS = {
    "page_red": "strawberry fields yield report annual",
    "page_green": "spinach farming survey results",
    "page_blue": "blueberry ocean study deep",
}
QUERIES = {
    "q0": "find strawberry fields yield",
    "q1": "find spinach farming survey",
    "q2": "find blueberry ocean study",
}
QRELS = {"q0": {"page_red": 1}, "q1": {"page_green": 1}, "q2": {"page_blue": 1}}
METRIC_NAMES = ("ndcg@5", "ndcg@10", "recall@1", "recall@5", "recall@10", "mrr")


class ColorTextEngine:
    """Stub OCR: dominant color channel -> the page's known text. Counts calls."""

    name = "stub"

    def __init__(self):
        self.calls = 0
        self.images_seen = 0

    def read_texts(self, images):
        self.calls += 1
        self.images_seen += len(images)
        by_channel = {0: TEXTS["page_red"], 1: TEXTS["page_green"], 2: TEXTS["page_blue"]}
        out = []
        for img in images:
            arr = np.asarray(img).reshape(-1, 3).mean(axis=0)
            out.append(by_channel[int(arr.argmax())])
        return out


def stub_encoder(texts):
    """Deterministic keyword bag: axis per keyword + epsilon axis, L2-normalized."""
    keys = ("strawberry", "spinach", "blueberry")
    out = []
    for t in texts:
        low = t.lower()
        v = np.array([float(k in low) for k in keys] + [0.1], dtype=np.float32)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


@pytest.fixture()
def corpus_dir(tmp_path):
    subset_dir = tmp_path / "corpora" / "shiftproject"
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True)
    for image_id, rgb in COLORS.items():
        Image.new("RGB", (48, 64), rgb).save(pages_dir / f"{image_id}.png")
    (subset_dir / "queries.json").write_text(
        json.dumps([{"qid": q, "text": t} for q, t in QUERIES.items()]), encoding="utf-8"
    )
    (subset_dir / "qrels.json").write_text(json.dumps(QRELS), encoding="utf-8")
    (subset_dir / "meta.json").write_text(json.dumps({"hf_revision": "testrev"}), encoding="utf-8")
    return tmp_path / "corpora"


def _evaluate_ocr(retriever, corpus_root, tmp_path, conditions, *, batch_size=None, subdir="run"):
    """Drive evaluate() the way the driver must: one condition per call,
    begin_condition registering the docid order first (driver notes 1-2)."""
    from docrobust.retrieval.corpus import load_dataset_dir
    from docrobust.retrieval.runner import evaluate

    dataset = load_dataset_dir(corpus_root, "shiftproject")
    docids = [p.image_id for p in dataset.pages]
    out = tmp_path / subdir
    reports = []
    for spec in conditions:
        condition = Condition.parse(spec)
        retriever.begin_condition("shiftproject", condition, docids)
        reports.append(
            evaluate(
                dataset,
                retriever,
                [condition],
                matrices_dir=out / "matrices",
                results_path=out / "results.jsonl",
                batch_size=len(docids) if batch_size is None else batch_size,
            )
        )
    return reports, out


# ---------------------------------------------------------------------------
# Tokenizer (the pinned BM25 tokenization)
# ---------------------------------------------------------------------------
class TestTokenize:
    def test_basic_lowercase_digits(self):
        assert tokenize_text("The 2024 Report, sec. 3b!") == ["the", "2024", "report", "sec", "3b"]

    def test_unicode_words_kept(self):
        assert tokenize_text("Énergie solaire décembre") == ["énergie", "solaire", "décembre"]

    def test_underscore_is_not_a_word_char(self):
        assert tokenize_text("foo_bar baz") == ["foo", "bar", "baz"]

    def test_empty_and_whitespace(self):
        assert tokenize_text("") == []
        assert tokenize_text("  \n\t ") == []


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------
class TestEngines:
    def test_doctr_is_held_out_everywhere(self, tmp_path):
        assert "doctr" in HELD_OUT_ENGINES
        with pytest.raises(ValueError, match="HELD OUT"):
            get_engine("doctr")
        with pytest.raises(ValueError, match="HELD OUT"):
            CallableEngine("doctr", lambda img: "")
        cache = TextExtractionCache(tmp_path)
        with pytest.raises(ValueError, match="HELD OUT"):
            cache.load("doctr", "shiftproject", "clean")
        with pytest.raises(ValueError, match="HELD OUT"):
            BM25Retriever(cache, engine_name="doctr")

    def test_unknown_engine_rejected(self):
        with pytest.raises(ValueError, match="unknown OCR engine"):
            get_engine("easyocr")

    def test_tesseract_factory(self):
        if shutil.which("tesseract") is None:
            with pytest.raises(OCRUnavailable):
                get_engine("tesseract")
        else:
            assert isinstance(get_engine("tesseract"), TesseractEngine)

    def test_surya_unavailable_raises_cleanly(self):
        try:
            import surya  # noqa: F401
        except ImportError:
            engine = SuryaEngine()  # construction never imports surya
            with pytest.raises(OCRUnavailable, match="isolated pod venv"):
                engine.read_texts([np.zeros((32, 32, 3), dtype=np.uint8)])
        else:
            pytest.skip("surya importable here; covered by the @slow real-engine test")

    def test_ocr_stack_versions_reports_pins(self):
        versions = ocr_stack_versions()
        assert versions["bm25s"] == "0.3.9"
        assert versions["sentence_transformers"] == "5.6.0"
        # surya must NOT be importable in the pinned env (isolation invariant).
        assert versions["surya_ocr"] is None


# ---------------------------------------------------------------------------
# Text extraction cache
# ---------------------------------------------------------------------------
class TestTextExtractionCache:
    IMAGES = {
        image_id: np.full((8, 8, 3), rgb, dtype=np.uint8) for image_id, rgb in COLORS.items()
    }

    def test_layout_path(self, tmp_path):
        cache = TextExtractionCache(tmp_path)
        path = cache.path("stub", "shiftproject", Condition.parse("jpeg_compression:2"))
        assert path == tmp_path / "stub" / "shiftproject" / "jpeg_compression_s2.jsonl"
        assert cache.path("stub", "shiftproject", "clean").name == "clean.jsonl"

    def test_extract_round_trip_and_cache_hit(self, tmp_path):
        cache = TextExtractionCache(tmp_path)
        engine = ColorTextEngine()
        texts = cache.extract_texts("shiftproject", "clean", self.IMAGES, engine, batch_size=8)
        assert texts == TEXTS
        assert engine.calls == 1 and engine.images_seen == 3

        rows = [
            json.loads(line)
            for line in cache.path("stub", "shiftproject", "clean")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert {r["image_id"]: r["text"] for r in rows} == TEXTS
        assert all(r["engine"] == "stub" and "ts" in r for r in rows)

        # Second call is served from cache — no new engine work.
        again = cache.extract_texts("shiftproject", "clean", self.IMAGES, engine)
        assert again == TEXTS and engine.calls == 1

        # A FRESH cache instance re-reads the file (cross-process resume).
        cold = TextExtractionCache(tmp_path)
        assert cold.load("stub", "shiftproject", "clean") == TEXTS

    def test_resume_skips_done_rows_and_drops_torn_tail(self, tmp_path):
        cache = TextExtractionCache(tmp_path)
        path = cache.path("stub", "shiftproject", "clean")
        path.parent.mkdir(parents=True)
        done = json.dumps(
            {"image_id": "page_red", "text": TEXTS["page_red"], "engine": "stub", "ts": "t"}
        )
        path.write_text(done + "\n" + '{"image_id": "page_green", "te', encoding="utf-8")

        engine = ColorTextEngine()
        texts = cache.extract_texts("shiftproject", "clean", self.IMAGES, engine, batch_size=8)
        assert texts == TEXTS
        assert engine.images_seen == 2  # page_red cached; torn page_green recomputed

    def test_lazy_callables_only_invoked_on_miss(self, tmp_path):
        cache = TextExtractionCache(tmp_path)
        cache.write_texts("shiftproject", "clean", {"page_red": TEXTS["page_red"]}, "stub")
        decoded = []

        def loader(image_id):
            def _load():
                decoded.append(image_id)
                return self.IMAGES[image_id]

            return _load

        images = {image_id: loader(image_id) for image_id in self.IMAGES}
        texts = cache.extract_texts("shiftproject", "clean", images, ColorTextEngine())
        assert texts == TEXTS
        assert sorted(decoded) == ["page_blue", "page_green"]  # cached red never decoded

    def test_cache_only_mode(self, tmp_path):
        cache = TextExtractionCache(tmp_path)
        cache.write_texts("shiftproject", "clean", TEXTS, "surya")
        # Fully cached: engine=None works (pod-decoupled path, driver note 4).
        texts = cache.extract_texts(
            "shiftproject", "clean", dict.fromkeys(TEXTS), None, engine_name="surya"
        )
        assert texts == TEXTS
        # A miss fails loudly, naming the missing ids.
        with pytest.raises(OCRUnavailable, match="page_ghost"):
            cache.extract_texts(
                "shiftproject", "clean", {"page_ghost": None, **dict.fromkeys(TEXTS)},
                None, engine_name="surya",
            )
        with pytest.raises(ValueError, match="engine_name"):
            cache.extract_texts("shiftproject", "clean", dict.fromkeys(TEXTS), None)

    def test_write_texts_dedups(self, tmp_path):
        cache = TextExtractionCache(tmp_path)
        cache.write_texts("shiftproject", "clean", TEXTS, "stub")
        cache.write_texts("shiftproject", "clean", TEXTS, "stub")  # no duplicate rows
        lines = cache.path("stub", "shiftproject", "clean").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3


# ---------------------------------------------------------------------------
# BM25 retriever (system #11 shape + the retr-mCE baseline b shape)
# ---------------------------------------------------------------------------
class TestBM25Retriever:
    def _retriever(self, tmp_path, engine=None):
        return BM25Retriever(
            TextExtractionCache(tmp_path / "ocr_cache"),
            engine or ColorTextEngine(),
        )

    def test_satisfies_retriever_protocol(self, tmp_path):
        from docrobust.retrieval.base import Retriever

        assert isinstance(self._retriever(tmp_path), Retriever)
        assert self._retriever(tmp_path).scoring == "dot"
        assert self._retriever(tmp_path).model_id == "ocr/bm25-stub"

    def test_score_texts_matches_bm25s_reference(self, tmp_path):
        bm25s = pytest.importorskip("bm25s")
        retriever = self._retriever(tmp_path)
        docs = list(TEXTS.values())
        queries = list(QUERIES.values())
        scores = retriever.score_texts(queries, docs)
        assert scores.shape == (3, 3) and scores.dtype == np.float32

        reference = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
        reference.index([tokenize_text(d) for d in docs], show_progress=False)
        for i, q in enumerate(queries):
            np.testing.assert_allclose(scores[i], reference.get_scores(tokenize_text(q)))

    def test_score_texts_edge_cases(self, tmp_path):
        retriever = self._retriever(tmp_path)
        scores = retriever.score_texts(
            ["", "zebra xylophone", "strawberry"],
            ["strawberry fields", ""],  # one empty (OCR-failed) document
        )
        np.testing.assert_array_equal(scores[0], 0.0)  # empty query
        np.testing.assert_array_equal(scores[1], 0.0)  # out-of-vocabulary query
        assert scores[2, 0] > 0.0 and scores[2, 1] == 0.0  # empty doc scores 0

    def test_one_hot_queries(self, tmp_path):
        retriever = self._retriever(tmp_path)
        embs = retriever.embed_queries(list(QUERIES.values()))
        assert all(e.dtype == torch.float16 and e.shape == (3,) for e in embs)
        np.testing.assert_array_equal(
            torch.stack(embs).numpy(), np.eye(3, dtype=np.float16)
        )

    def test_evaluate_end_to_end_exact(self, corpus_dir, tmp_path):
        retriever = self._retriever(tmp_path)
        reports, out = _evaluate_ocr(
            retriever, corpus_dir, tmp_path, ["clean", "jpeg_compression:1"]
        )
        rows = [r.results[0].row for r in reports]
        for row in rows:
            assert row["scoring"] == "dot"
            for name in METRIC_NAMES:
                assert row["metrics"][name] == pytest.approx(1.0), (row["condition"], name)
        assert rows[1]["relative_robustness_ndcg5"] == pytest.approx(1.0)

        # BM25-as-dot exactness: the persisted matrix equals fp16(bm25s scores)
        # in the runner's (sorted qid) x (sorted docid) ordering.
        matrix = mat.load_score_matrix(
            out / "matrices", "ocr/bm25-stub", "shiftproject", Condition.parse("clean")
        )
        docids = sorted(COLORS)
        expected = retriever.score_texts(
            [QUERIES[q] for q in sorted(QUERIES)], [TEXTS[d] for d in docids]
        ).astype(np.float16)
        np.testing.assert_array_equal(matrix.scores, expected)
        assert matrix.docids == docids

    def test_partial_batch_rejected(self, corpus_dir, tmp_path):
        with pytest.raises(ValueError, match="WHOLE condition corpus"):
            _evaluate_ocr(
                self._retriever(tmp_path), corpus_dir, tmp_path, ["clean"], batch_size=2
            )

    def test_embed_pages_requires_begin_condition(self, tmp_path):
        retriever = self._retriever(tmp_path)
        retriever.embed_queries(["q"])
        with pytest.raises(RuntimeError, match="begin_condition"):
            retriever.embed_pages([np.zeros((8, 8, 3), dtype=np.uint8)])

    def test_embed_pages_requires_queries_first(self, tmp_path):
        retriever = self._retriever(tmp_path)
        retriever.begin_condition("shiftproject", "clean", ["page_red"])
        with pytest.raises(RuntimeError, match="embed_queries"):
            retriever.embed_pages([self._image()])

    def test_second_condition_needs_new_begin_condition(self, tmp_path):
        retriever = self._retriever(tmp_path)
        retriever.embed_queries(["strawberry"])
        retriever.begin_condition("shiftproject", "clean", ["page_red"])
        retriever.embed_pages([self._image()])
        with pytest.raises(ValueError, match="WHOLE condition corpus"):
            retriever.embed_pages([self._image()])

    @staticmethod
    def _image():
        return np.full((8, 8, 3), (255, 0, 0), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Dense text retriever (system #12) with an injected deterministic encoder
# ---------------------------------------------------------------------------
class TestDenseTextRetriever:
    def _retriever(self, tmp_path, engine=None):
        return DenseTextRetriever(
            TextExtractionCache(tmp_path / "ocr_cache"),
            engine or ColorTextEngine(),
            encoder=stub_encoder,
        )

    def test_satisfies_retriever_protocol(self, tmp_path):
        from docrobust.retrieval.base import Retriever

        retriever = self._retriever(tmp_path)
        assert isinstance(retriever, Retriever)
        assert retriever.model_id == "ocr/bge-m3-stub"
        assert retriever.loaded_revision == BGE_M3_REVISION

    def test_embeddings_single_vector_fp16(self, tmp_path):
        embs = self._retriever(tmp_path).embed_queries(list(QUERIES.values()))
        assert all(e.ndim == 1 and e.dtype == torch.float16 for e in embs)
        for e in embs:
            assert float(e.float().norm()) == pytest.approx(1.0, abs=1e-3)

    def test_evaluate_streaming_batches(self, corpus_dir, tmp_path):
        engine = ColorTextEngine()
        retriever = self._retriever(tmp_path, engine)
        reports, out = _evaluate_ocr(
            retriever, corpus_dir, tmp_path,
            ["clean", "jpeg_compression:1"], batch_size=2,  # 2+1 split per condition
        )
        for report in reports:
            row = report.results[0].row
            for name in METRIC_NAMES:
                assert row["metrics"][name] == pytest.approx(1.0), (row["condition"], name)
        # OCR ran once per page per condition (2 conditions x 3 pages), through
        # the per-condition cache files.
        assert engine.images_seen == 6
        cache_root = tmp_path / "ocr_cache"
        assert (cache_root / "stub" / "shiftproject" / "clean.jsonl").exists()
        assert (cache_root / "stub" / "shiftproject" / "jpeg_compression_s1.jsonl").exists()

    def test_cursor_overrun_rejected(self, tmp_path):
        retriever = self._retriever(tmp_path)
        retriever.begin_condition("shiftproject", "clean", ["page_red"])
        with pytest.raises(ValueError, match="overran"):
            retriever.embed_pages(
                [np.full((8, 8, 3), c, dtype=np.uint8) for c in ((255, 0, 0), (0, 255, 0))]
            )

    def test_encoder_shape_validated(self, tmp_path):
        retriever = DenseTextRetriever(
            TextExtractionCache(tmp_path), engine_name="stub",
            encoder=lambda texts: np.zeros(3, dtype=np.float32),  # wrong: 1-D
        )
        with pytest.raises(ValueError, match="encoder returned shape"):
            retriever.embed_queries(["a", "b"])


# ---------------------------------------------------------------------------
# MODEL_SPECS driver contract
# ---------------------------------------------------------------------------
class TestModelSpecs:
    REQUIRED = ("model_id", "wrapper", "embedding_type", "revision", "batch_default",
                "vram_note", "license_note", "env", "engine", "engine_pin", "role")

    def test_rows_and_required_fields(self):
        assert set(MODEL_SPECS) == {"ocr_bm25_surya", "ocr_bm25_tesseract", "ocr_dense_surya"}
        for key, spec in MODEL_SPECS.items():
            for field in self.REQUIRED:
                assert field in spec, (key, field)
            assert spec["embedding_type"] == "single"
            assert spec["env"] == "default"
            assert spec["engine"] in ("surya", "tesseract")
            assert spec["engine"] not in HELD_OUT_ENGINES

    def test_bm25_rows_pin_full_corpus_batching(self):
        for key in ("ocr_bm25_surya", "ocr_bm25_tesseract"):
            spec = MODEL_SPECS[key]
            assert spec["wrapper"] is BM25Retriever
            assert spec["batch_default"] is None  # driver: batch_size = n_pages
            assert spec["revision"] is None

    def test_dense_row_pins_bge_revision(self):
        spec = MODEL_SPECS["ocr_dense_surya"]
        assert spec["wrapper"] is DenseTextRetriever
        import re

        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"])
        assert spec["revision"] == BGE_M3_REVISION

    def test_tesseract_row_is_the_mce_baseline(self):
        assert "retr-mCE" in MODEL_SPECS["ocr_bm25_tesseract"]["role"]

    def test_build_retriever_cache_only(self, tmp_path):
        from docrobust.retrieval.base import Retriever

        for key, expected_model in [
            ("ocr_bm25_surya", "ocr/bm25-surya"),
            ("ocr_bm25_tesseract", "ocr/bm25-tesseract"),
            ("ocr_dense_surya", "ocr/bge-m3-surya"),
        ]:
            retriever = build_retriever(key, tmp_path / "ocr_cache")
            assert isinstance(retriever, Retriever)
            assert retriever.model_id == expected_model
            assert retriever.engine is None  # strict cache-only mode by default


# ---------------------------------------------------------------------------
# Real engines (@slow, availability-gated)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_bge_m3_gpu_smoke(tmp_path):
    """System #12's embedding model, for real: 4 texts through BAAI/bge-m3 at
    the pinned revision (local GPU smoke required by the build order)."""
    pytest.importorskip("sentence_transformers")
    retriever = DenseTextRetriever(TextExtractionCache(tmp_path), engine_name="surya")
    texts = [
        "What is the annual oil supply of the European Union?",
        "EU yearly petroleum imports and supply figures",
        "Recipe for strawberry shortcake with fresh cream",
        "",  # OCR-failed page must embed without crashing
    ]
    embs = retriever.embed_queries(texts)
    assert len(embs) == 4
    assert all(e.ndim == 1 and e.shape[0] == 1024 and e.dtype == torch.float16 for e in embs)
    for e in embs[:3]:
        assert float(e.float().norm()) == pytest.approx(1.0, abs=5e-3)
    # Semantic sanity: paraphrase pair beats the unrelated pair.
    sim = lambda a, b: float(a.float() @ b.float())  # noqa: E731
    assert sim(embs[0], embs[1]) > sim(embs[0], embs[2]) + 0.1
    print(f"\n[bge-m3 smoke] device={retriever.device} dim=1024 "
          f"sim(paraphrase)={sim(embs[0], embs[1]):.3f} sim(unrelated)={sim(embs[0], embs[2]):.3f}")


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract binary not installed")
def test_tesseract_real_engine(tmp_path):
    """Weak baseline engine on a rendered page (pod: apt tesseract-ocr)."""
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (640, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:  # older Pillow signature
        font = ImageFont.load_default()
    draw.text((40, 60), "HELLO WORLD 42", fill=(0, 0, 0), font=font)

    cache = TextExtractionCache(tmp_path)
    texts = cache.extract_texts(
        "shiftproject", "clean", {"page_hello": np.asarray(img)}, TesseractEngine()
    )
    assert "hello" in texts["page_hello"].lower()


@pytest.mark.slow
def test_surya_real_engine(tmp_path):
    """Primary engine on 2 rendered pages, recording pages/s. Locally this
    SKIPS (surya is not installable against the pinned stack — isolated pod
    venv only; module docstring); it runs on the pod. POD-PENDING."""
    pytest.importorskip("surya")
    import time

    from PIL import ImageDraw, ImageFont

    pages = {}
    for i, line in enumerate(["Quarterly energy report 2024", "Solar capacity grew fast"]):
        img = Image.new("RGB", (800, 260), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.load_default(size=40)
        except TypeError:
            font = ImageFont.load_default()
        draw.text((40, 80), line, fill=(0, 0, 0), font=font)
        pages[f"page_{i}"] = np.asarray(img)

    engine = SuryaEngine()
    t0 = time.perf_counter()
    texts = TextExtractionCache(tmp_path).extract_texts("shiftproject", "clean", pages, engine)
    seconds = time.perf_counter() - t0
    assert "energy" in texts["page_0"].lower()
    assert "solar" in texts["page_1"].lower()
    print(f"\n[surya smoke] {len(pages)} pages in {seconds:.1f}s = {len(pages) / seconds:.2f} pages/s")
