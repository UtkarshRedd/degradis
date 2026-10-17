"""Tests for docrobust.data: registry tiers, deterministic loader, chunked shard builder.

No network access anywhere: pages are synthesized in-process. Until the real
corruption family modules land, contract-conformant stand-ins are registered for
"jpeg_compression" / "rotation" (removed again at session teardown so the
taxonomy test's registry view is untouched); once the real ones register, the
stand-ins are skipped automatically.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import docrobust.corruptions  # noqa: F401 — registers whatever taxonomy exists
from docrobust.corruptions import base
from docrobust.data import build, loader, registry

# --------------------------------------------------------------------------- stand-ins
# Top-level (not fixture-local) so they are picklable by reference for the
# spawn-based worker_initializer path in the parallel build test.


class _StandIn(base.Corruption):
    def __init__(self, name: str, family: str, fn) -> None:
        self.spec = base.CorruptionSpec(name=name, family=family, description="test stand-in")
        self._fn = fn

    def apply(self, image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
        return self._fn(image, severity, rng)


def _jpeg_standin(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    quality = (80, 60, 40, 20)[severity - 1]
    ok, enc = cv2.imencode(
        ".jpg", np.ascontiguousarray(image[:, :, ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    assert ok
    return np.ascontiguousarray(cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1])


def _rotation_standin(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), (1, 2, 4, 8)[severity - 1], 1.0)
    return cv2.warpAffine(image, m, (w, h), borderValue=(255, 255, 255))


def _noise_standin(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 2.0 + 3.0 * severity, image.shape)
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


_STANDINS = {
    "jpeg_compression": ("compression", _jpeg_standin),
    "rotation": ("geometric", _rotation_standin),
    "_test_noise": ("photometric", _noise_standin),  # guaranteed-stochastic, test-only
}


def _register_standins() -> None:
    """Register missing stand-ins. Also the spawn worker_initializer (top-level)."""
    for name, (family, fn) in _STANDINS.items():
        if name not in base._REGISTRY:
            base.register(_StandIn(name, family, fn))


@pytest.fixture(scope="module", autouse=True)
def _standins():
    added = [n for n in _STANDINS if n not in base._REGISTRY]
    _register_standins()
    yield
    for name in added:  # restore the registry for other test modules (taxonomy test)
        base._REGISTRY.pop(name, None)


# --------------------------------------------------------------------------- helpers


def _make_page(image_id: str, h: int = 240, w: int = 200) -> np.ndarray:
    """Deterministic text-ish page: white ground, dark glyph-like blocks."""
    seed = int.from_bytes(hashlib.sha256(image_id.encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    page = np.full((h, w, 3), 255, dtype=np.uint8)
    for y in range(20, h - 20, 14):
        for x in range(15, w - 15, 12):
            if rng.random() < 0.8:
                page[y : y + 8, x : x + 9] = rng.integers(0, 60)
    return page


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- registry

# The ten HF-backed subsets of the frozen v1.0 grid (registry grid="v1.0"). The
# v1.0 pins below (tier split, 6,729 pages / 3,943 queries, ten revisions) are
# v1.0 facts and are asserted over exactly these keys; the v1.1 hard-split
# entries (grid="v1.1", PS-D) are asserted separately.
V1_0_HF_KEYS = {
    "shiftproject",
    "tatdqa",
    "tabfquad",
    "syntheticdocqa_artificial_intelligence",
    "syntheticdocqa_energy",
    "syntheticdocqa_government_reports",
    "syntheticdocqa_healthcare_industry",
    "docvqa",
    "infovqa",
    "arxivqa",
}
V1_1_HF_KEYS = {"vidore_v3_finance_en", "realmmrag_finslides"}
# v1.1 generated subsets (PS-C.a (e)): no hf_repo, a GeneratedSource pin instead.
V1_1_GENERATED_KEYS = {"template_collapse_v1_1"}


def test_registry_integrity():
    # 12 v1.0 entries + 2 v1.1 hard-split entries + 1 v1.1 generated entry
    assert len(registry.SUBSETS) == 15
    # Tier split 2 / 8 / 2 on the v1.0 grid since 2026-09-25 (tabfquad moved to
    # loader-only; 3 / 7 / 2 from 2026-07-02 until then).
    assert len([s for s in registry.redistributable_subsets() if s.grid == "v1.0"]) == 2
    assert len([s for s in registry.loader_only_subsets() if s.grid == "v1.0"]) == 8
    assert len(registry.redistributable_subsets()) == 3  # + the v1.1 generated split
    assert len(registry.loader_only_subsets()) == 10  # 8 v1.0 + 2 v1.1
    assert len(registry.eval_only_subsets()) == 2
    assert {s.key for s in registry.by_grid("v1.0")} == V1_0_HF_KEYS | {"rvl_cdip", "tobacco3482"}
    assert {s.key for s in registry.by_grid("v1.1")} == V1_1_HF_KEYS | V1_1_GENERATED_KEYS
    assert [s.key for s in registry.hf_backed_subsets()] == [
        s.key for s in registry.SUBSETS.values() if s.key in V1_0_HF_KEYS
    ]  # default = the v1.0 ten, registry order
    assert {s.key for s in registry.generated_subsets()} == V1_1_GENERATED_KEYS

    for spec in registry.SUBSETS.values():
        if spec.tier == "eval_only":
            assert spec.hf_repo is None
            assert spec.hf_revision is None  # nothing to pin without an hf_repo
            assert spec.generated is None and not spec.has_corpus
        elif spec.generated is not None:
            # generated subset: pinned by generator + seeds + fonts + pixels, never by an HF revision
            assert spec.key in V1_1_GENERATED_KEYS and spec.grid == "v1.1"
            assert spec.hf_repo is None and spec.hf_revision is None
            assert spec.source_kind == "generated" and spec.has_corpus
        else:
            assert spec.hf_repo is not None and spec.hf_repo.startswith(("vidore/", "ibm-research/"))
            # W4 pinning gate (2026-07-01): every HF-backed subset carries a commit SHA.
            assert spec.hf_revision is not None, spec.key
            assert re.fullmatch(r"[0-9a-f]{40}", spec.hf_revision), spec.key

    pinned = [s.hf_revision for s in registry.SUBSETS.values() if s.hf_revision is not None]
    assert len(pinned) == 12 and len(set(pinned)) == 12  # ten v1.0 + two v1.1 distinct revisions
    v1_0_pinned = [s.hf_revision for s in registry.SUBSETS.values() if s.key in V1_0_HF_KEYS]
    assert len(v1_0_pinned) == 10 and len(set(v1_0_pinned)) == 10  # the ten v1.0 repo revisions
    # Spot-check one value against audit/2026-07-01/audit_summary.json.
    assert registry.get_subset("tatdqa").hf_revision == (
        "b46fea43695e14697510104a3331d9e88683a416"
    )

    synthetic_keys = {
        "syntheticdocqa_artificial_intelligence",
        "syntheticdocqa_energy",
        "syntheticdocqa_government_reports",
        "syntheticdocqa_healthcare_industry",
    }
    # syntheticDocQA: MIT tag covers ILLUIN's queries only; pages are web-crawled
    # PDFs with unknown per-image rights => demoted to loader-only 2026-07-02.
    for key in synthetic_keys:
        spec = registry.get_subset(key)
        assert spec.license_tag == "mit"
        assert spec.tier == "loader_only"
        assert not spec.modification_notice_required

    # tabfquad: the MIT tag covers the TabFQuAD/ViDoRe compilation; the table crops
    # come from unnamed source documents whose per-image rights could not be
    # established => moved redistributable -> loader-only 2026-09-25.
    for key, tier in (("shiftproject", "redistributable"), ("tabfquad", "loader_only")):
        spec = registry.get_subset(key)
        assert spec.license_tag == "mit"
        assert spec.tier == tier
        assert not spec.modification_notice_required
    assert "2026-09-25" in registry.get_subset("tabfquad").upstream_note

    tatdqa = registry.get_subset("tatdqa")
    assert tatdqa.tier == "redistributable"
    assert tatdqa.license_tag == "cc-by-4.0"
    assert tatdqa.modification_notice_required  # CC-BY-4.0 §3(a)(1)(B)
    assert tatdqa.approx_queries == 1663
    # Export-verified 2026-07-02 (W4 corpus export, scripts/export_corpus.py):
    # 1,663 rows deduplicate to exactly 277 unique pages.
    assert tatdqa.approx_corpus_pages == 277

    # arxivqa: tag-vs-upstream-rights conflict => loader-only, NOT a CC-BY-SA shard.
    arxivqa = registry.get_subset("arxivqa")
    assert arxivqa.tier == "loader_only"
    assert arxivqa.license_tag == "cc-by-sa-4.0"

    assert {s.key for s in registry.redistributable_subsets()} == {
        "shiftproject",
        "tatdqa",
    } | V1_1_GENERATED_KEYS
    assert {s.key for s in registry.loader_only_subsets()} == (
        {"tabfquad", "docvqa", "infovqa", "arxivqa"} | synthetic_keys | V1_1_HF_KEYS
    )
    assert {s.key for s in registry.eval_only_subsets()} == {"rvl_cdip", "tobacco3482"}

    # Counts confirmed 2026-07-01 against the pinned revisions via the HF
    # datasets-server /size + /statistics APIs; all 10 HF-backed subsets were
    # then export-verified 2026-07-02 (W4 corpus export for the 3 subsets then
    # in Tier 1, tabfquad included; loader-tier corpus export for the other 7), which
    # resolved every deduplicated unique-page count — approx_queries and
    # approx_corpus_pages are now EXACT for all 10 (registry module docstring).
    for key in ("docvqa", "infovqa", "arxivqa"):
        spec = registry.get_subset(key)
        # Export-verified: 500 rows -> 500 unique pages (no dedup merges).
        assert spec.approx_queries == 500 and spec.approx_corpus_pages == 500
    # Export-verified: the syntheticDocQA splits carry 1,000 rows each, but
    # repeated image_filename values dedupe (bit-identical pixels enforced),
    # so unique pages < rows — the old "one page per row => 1000" was wrong.
    synthetic_pages = {
        "syntheticdocqa_artificial_intelligence": 968,
        "syntheticdocqa_energy": 977,
        "syntheticdocqa_government_reports": 972,
        "syntheticdocqa_healthcare_industry": 965,
    }
    assert set(synthetic_pages) == synthetic_keys
    for key, expected_pages in synthetic_pages.items():
        spec = registry.get_subset(key)
        assert spec.approx_queries == 100 and spec.approx_corpus_pages == expected_pages
    shiftproject = registry.get_subset("shiftproject")
    # Export-verified: 1,000 rows -> 1,000 unique pages (no duplicates merged).
    assert shiftproject.approx_queries == 100 and shiftproject.approx_corpus_pages == 1000
    tabfquad = registry.get_subset("tabfquad")
    assert tabfquad.approx_queries == 280
    # Export-verified 2026-07-02: 280 rows = exactly 4 queries per unique table
    # page => 70 deduplicated corpus pages.
    assert tabfquad.approx_corpus_pages == 70

    # Full-corpus totals over the 10 HF-backed subsets (export-verified
    # 2026-07-02) — the matrix-budget inputs: 6,729 unique pages, 3,943
    # queries; embeddings per model = 6,729 x 49 core+clean conditions =
    # 329,721 (x 53 with the dim_scan compound = 356,637).
    # These are v1.0 facts: asserted over the ten v1.0 HF-backed subsets only
    # (registry grid="v1.0"), untouched by the v1.1 hard-split additions.
    hf_backed = [s for s in registry.SUBSETS.values() if s.hf_repo is not None and s.grid == "v1.0"]
    assert {s.key for s in hf_backed} == V1_0_HF_KEYS
    assert hf_backed == registry.hf_backed_subsets() == registry.hf_backed_subsets("v1.0")
    assert sum(s.approx_corpus_pages for s in hf_backed) == 6729
    assert sum(s.approx_queries for s in hf_backed) == 3943


def test_registry_v1_1_hard_split_entries():
    """PS-D hard split (WS-D, 2026-09-25): two loader-only subsets on grid v1.1."""
    finance = registry.get_subset("vidore_v3_finance_en")
    slides = registry.get_subset("realmmrag_finslides")
    for spec in (finance, slides):
        assert spec.grid == "v1.1"
        assert spec.tier == "loader_only"
        assert not spec.modification_notice_required
        assert spec.hf_revision == registry._PINNED_REVISIONS[spec.key]
        assert spec.key in V1_1_HF_KEYS

    # Pins = the full shas recorded in docs/v1_1/ws_d/candidates.json.
    assert finance.hf_repo == "vidore/vidore_v3_finance_en"
    assert finance.hf_revision == "7f432c176d82e27546501ad8064a713ac3071809"
    assert finance.license_tag == "cc-by-4.0"
    assert "Public Domain" in finance.upstream_note and "SEC" in finance.upstream_note
    # Measured 2026-09-25 from the pinned parquet files (export_corpus.py, v3 adapter):
    # 2,942 corpus rows = unique (doc_id, page_number_in_doc) pages; 309 English
    # queries, all with >= 1 relevant page (1,461 graded qrels).
    assert finance.approx_corpus_pages == 2942 and finance.approx_queries == 309

    assert slides.hf_repo == "ibm-research/REAL-MM-RAG_FinSlides"
    assert slides.hf_revision == "a4fafbf2868cddcc79c4ee522e59b8f8b993cdde"
    assert slides.license_tag == "cdla-permissive-2.0"
    assert "VLM" in slides.upstream_note and "near-duplicate" in slides.upstream_note
    # Measured 2026-09-25 (export_corpus.py, REAL-MM-RAG adapter): 2,593 rows ->
    # 2,280 unique pages; 1,052 non-null queries, one gold page each.
    assert slides.approx_corpus_pages == 2280 and slides.approx_queries == 1052

    assert {s.key for s in registry.hf_backed_subsets("v1.1")} == V1_1_HF_KEYS
    assert len(registry.hf_backed_subsets(None)) == 12
    assert sum(s.approx_corpus_pages for s in registry.hf_backed_subsets("v1.1")) == 5222
    with pytest.raises(ValueError, match="unknown grid"):
        registry.by_grid("v2.0")
    with pytest.raises(ValueError, match="unknown grid"):
        registry.hf_backed_subsets("v2.0")


def test_subset_spec_grid_validation():
    with pytest.raises(ValueError, match="unknown grid"):
        registry.SubsetSpec(
            key="x", hf_repo="vidore/x", tier="loader_only", license_tag="mit", upstream_note="",
            approx_queries=1, approx_corpus_pages=1, hf_revision="0" * 40, grid="v9",
        )
    # default grid is the frozen v1.0 matrix
    assert registry.SubsetSpec(
        key="x", hf_repo="vidore/x", tier="loader_only", license_tag="mit", upstream_note="",
        approx_queries=1, approx_corpus_pages=1, hf_revision="0" * 40,
    ).grid == "v1.0"


def _load_export_corpus():
    """Import scripts/export_corpus.py by path (registered in sys.modules for its dataclasses)."""
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts" / "export_corpus.py"
    spec = importlib.util.spec_from_file_location("docrobust_scripts_export_corpus", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_export_corpus_adapter_dispatch():
    """Adapter = upstream repo family; the ten v1.0 subsets keep the ViDoRe-V1 path."""
    export = _load_export_corpus()
    schemas = {s.key: export.schema_for(s) for s in registry.SUBSETS.values() if s.hf_repo is not None}
    assert all(schemas[k] == "vidore_v1" for k in V1_0_HF_KEYS)
    assert schemas["vidore_v3_finance_en"] == "vidore_v3"
    assert schemas["realmmrag_finslides"] == "real_mm_rag"
    assert set(export._ADAPTERS) == {"vidore_v1", "vidore_v3", "real_mm_rag"}
    # REAL-MM-RAG: document id + page number live only inside image_filename.
    assert export.parse_real_mm_rag_filename("ibm-1q17-earnings-charts_page_15.png") == (
        "ibm-1q17-earnings-charts", "15"
    )
    with pytest.raises(ValueError, match="does not match"):
        export.parse_real_mm_rag_filename("ibm-1q17-earnings-charts_15.png")
    # v1.0 manifest columns are unchanged; v1.1 adapters append upstream_id only.
    assert export.MANIFEST_FIELDS_V1_1 == export.MANIFEST_FIELDS + ("upstream_id",)
    assert export.make_image_id("jpmorgan_chase_2024", "436").startswith("jpmorgan_chase_2024_pg436_")


def test_registry_lookup_errors():
    with pytest.raises(KeyError, match="unknown subset"):
        registry.get_subset("nope")
    with pytest.raises(ValueError, match="unknown tier"):
        registry.by_tier("secret")
    assert registry.subset_keys() == sorted(registry.SUBSETS)


def test_subset_spec_revision_validation():
    common = dict(license_tag="mit", upstream_note="", approx_queries=1, approx_corpus_pages=1)
    with pytest.raises(ValueError, match="hf_revision"):
        registry.SubsetSpec(
            key="x", hf_repo="vidore/x", tier="loader_only", hf_revision="not-a-sha", **common
        )
    with pytest.raises(ValueError, match="hf_revision"):  # uppercase hex rejected too
        registry.SubsetSpec(
            key="x", hf_repo="vidore/x", tier="loader_only", hf_revision="A" * 40, **common
        )
    with pytest.raises(ValueError, match="without an hf_repo"):
        registry.SubsetSpec(
            key="x", hf_repo=None, tier="eval_only", hf_revision="0" * 40, **common
        )


# --------------------------------------------------------------------------- loader


def test_corrupt_page_deterministic():
    page = _make_page("p0")
    out1, e1 = loader.corrupt_page("shiftproject", "p0", page, "_test_noise", 2)
    out2, e2 = loader.corrupt_page("shiftproject", "p0", page, "_test_noise", 2)
    assert np.array_equal(out1, out2)
    assert e1 == e2
    assert e1.checksum == base.pixel_checksum(out1)
    assert e1.seed == base.derive_seed("shiftproject", "p0", "_test_noise", 2)
    # PIL input follows the same path as ndarray input.
    out3, e3 = loader.corrupt_page("shiftproject", "p0", Image.fromarray(page), "_test_noise", 2)
    assert e3 == e1 and np.array_equal(out3, out1)


def test_corrupt_page_seed_and_checksum_vary():
    page = _make_page("p0")
    _, ref = loader.corrupt_page("shiftproject", "p0", page, "_test_noise", 2)
    # Same pixels, different manifest coordinates -> different seed; for a
    # stochastic corruption that must also change the output pixels.
    for kwargs in (
        {"image_id": "p1"},
        {"severity": 3},
        {"corruption": "jpeg_compression"},
        {"subset_key": "tatdqa"},
    ):
        call = {
            "subset_key": "shiftproject",
            "image_id": "p0",
            "image": page,
            "corruption": "_test_noise",
            "severity": 2,
        } | kwargs
        _, entry = loader.corrupt_page(**call)
        assert entry.seed != ref.seed, kwargs
        if call["corruption"] == "_test_noise":
            assert entry.checksum != ref.checksum, kwargs


def test_corrupt_page_rejects_unknown_subset():
    with pytest.raises(KeyError, match="unknown subset"):
        loader.corrupt_page("nope", "p0", _make_page("p0"), "_test_noise", 1)


def test_manifest_entry_roundtrip():
    _, entry = loader.corrupt_page("shiftproject", "p0", _make_page("p0"), "_test_noise", 1)
    assert loader.ManifestEntry.from_dict(json.loads(json.dumps(entry.to_dict()))) == entry


def test_verify_entries_catches_tampering():
    pages = {pid: _make_page(pid) for pid in ("a", "b")}
    entries = [
        loader.corrupt_page("shiftproject", pid, img, "_test_noise", 2)[1]
        for pid, img in pages.items()
    ]

    def provider(dataset: str, image_id: str) -> np.ndarray:
        assert dataset == "shiftproject"
        return pages[image_id]

    assert loader.verify_entries(entries, provider) == []

    tampered = loader.ManifestEntry.from_dict(entries[0].to_dict() | {"checksum": "0" * 64})
    mismatches = loader.verify_entries([tampered, entries[1]], provider)
    assert len(mismatches) == 1
    assert mismatches[0].entry == tampered
    assert mismatches[0].recomputed_checksum == entries[0].checksum


# --------------------------------------------------------------------------- build


_GRID = dict(corruptions=["jpeg_compression", "rotation"], severities=[1, 3])


def _images(n: int = 3) -> list[tuple[str, np.ndarray]]:
    return [(f"pg{i}", _make_page(f"pg{i}")) for i in range(n)]


def test_build_shard_success(tmp_path):
    out = tmp_path / "shards"
    result = build.build_shard("shiftproject", _images(), out_dir=out, **_GRID)
    assert result.n_written == 12 and result.n_failed == 0

    rows = _read_jsonl(Path(result.manifest_path))
    assert len(rows) == 12
    assert not Path(result.failures_path).exists()

    for row in rows:
        path = out / row["path"]
        assert path.suffix == ".jpg" and path.is_file()
        assert row["bytes"] == path.stat().st_size > 0
        assert row["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as im:  # decodable JPEG
            assert im.format == "JPEG"
            im.load()
    # One filesystem path per grid cell, exactly the requested grid.
    assert len({r["path"] for r in rows}) == 12
    assert {(r["corruption"], r["severity"]) for r in rows} == {
        (c, s) for c in _GRID["corruptions"] for s in _GRID["severities"]
    }
    # Manifest rows are reproducible via the loader (decoded-pixel checksums).
    row = rows[0]
    _, entry = loader.corrupt_page(
        row["dataset"], row["image_id"], _make_page(row["image_id"]), row["corruption"], row["severity"]
    )
    assert entry.to_dict() == {k: row[k] for k in entry.to_dict()}


def test_build_shard_rebuild_is_deterministic(tmp_path):
    r1 = build.build_shard("shiftproject", _images(), out_dir=tmp_path / "a", **_GRID)
    r2 = build.build_shard("shiftproject", _images(), out_dir=tmp_path / "b", **_GRID)
    assert Path(r1.manifest_path).read_bytes() == Path(r2.manifest_path).read_bytes()


def test_build_shard_continues_past_failures(tmp_path):
    out = tmp_path / "shards"
    with pytest.raises(build.IncompleteBuildError) as excinfo:
        build.build_shard(
            "shiftproject",
            _images(),
            corruptions=["jpeg_compression", "definitely_not_registered"],
            severities=[1, 3],
            out_dir=out,
        )
    err = excinfo.value
    assert err.result.n_written == 6 and err.result.n_failed == 6

    failures = _read_jsonl(Path(err.result.failures_path))
    assert len(failures) == 6
    for row in failures:
        assert row["corruption"] == "definitely_not_registered"
        assert "unknown corruption" in row["error"]
        assert row["seed"] == base.derive_seed(
            row["dataset"], row["image_id"], row["corruption"], row["severity"]
        )
    # Successful cells were still written (continue-on-error, fail loudly at the end).
    written = list(out.rglob("*.jpg"))
    assert len(written) == 6
    assert len(_read_jsonl(Path(err.result.manifest_path))) == 6
    # MANIFEST-LAST sentinel (w14/w16 incidents): a failed/interrupted build
    # must never leave manifest.jsonl - downstream skip-checks key on it.
    assert Path(err.result.manifest_path).name == "manifest.jsonl.partial"
    assert not (out / "shiftproject" / "manifest.jsonl").exists()


def test_build_shard_giant_pages_run_in_process(tmp_path, monkeypatch):
    # matrix-w16 p4 OOM (2026-07-11): giant-page cells shipped to pool
    # workers concurrently spiked host RAM until the kernel killed a worker.
    # Cells for pages above GIANT_PAGE_MAX_DIM must run in-process (never
    # pickled to the pool) while normal cells keep pool parallelism - and the
    # manifest order must stay identical to the all-serial build.
    submitted_shapes = []

    class FakePool:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, fn, task):
            submitted_shapes.append(task[2].shape[:2])
            class _F:
                def result(_self): return fn(task)
            return _F()

    monkeypatch.setattr(build, "ProcessPoolExecutor", FakePool)
    giant = np.full((build.GIANT_PAGE_MAX_DIM + 200, 60, 3), 255, np.uint8)
    normal = np.full((80, 60, 3), 255, np.uint8)
    images = [("page_normal", normal), ("page_giant", giant)]
    out = tmp_path / "shards"
    res = build.build_shard(
        "shiftproject", iter(images), corruptions=["jpeg_compression"],
        severities=[1], out_dir=out, max_workers=4,
    )
    assert res.n_written == 2 and res.n_failed == 0
    # only the NORMAL page went through the pool; the giant ran inline
    assert submitted_shapes == [(80, 60)]
    rows = _read_jsonl(Path(res.manifest_path))
    assert [r["image_id"] for r in rows] == ["page_normal", "page_giant"]


def test_build_shard_disk_guard_aborts_before_writing(tmp_path):
    out = tmp_path / "never_created"
    with pytest.raises(build.InsufficientDiskSpaceError):
        build.build_shard(
            "shiftproject",
            _images(1),
            out_dir=out,
            config=build.BuildConfig(min_free_gb=1e12),
            **_GRID,
        )
    assert not out.exists()  # guard runs before anything is written


def test_build_shard_warns_when_hf_home_unset(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("HF_HOME", raising=False)
    with caplog.at_level(logging.WARNING, logger="docrobust.data.build"):
        build.build_shard("shiftproject", _images(1), out_dir=tmp_path / "s", **_GRID)
    assert any("HF_HOME" in rec.message for rec in caplog.records)


def test_build_shard_input_validation(tmp_path):
    with pytest.raises(KeyError, match="unknown subset"):
        build.build_shard("nope", _images(1), out_dir=tmp_path, **_GRID)
    with pytest.raises(ValueError, match="severity"):
        build.build_shard(
            "shiftproject", _images(1), corruptions=["rotation"], severities=[0], out_dir=tmp_path
        )
    with pytest.raises(ValueError, match="filesystem-safe"):
        build.build_shard(
            "shiftproject",
            [("../evil", _make_page("x"))],
            corruptions=["rotation"],
            severities=[1],
            out_dir=tmp_path,
        )


def test_build_shard_parallel_matches_serial(tmp_path):
    # Windows-spawn path: top-level worker + worker_initializer re-registers the
    # stand-ins inside each spawned child (no-op once real corruptions exist).
    serial = build.build_shard("shiftproject", _images(), out_dir=tmp_path / "serial", **_GRID)
    parallel = build.build_shard(
        "shiftproject",
        _images(),
        out_dir=tmp_path / "par",
        max_workers=2,
        worker_initializer=_register_standins,
        **_GRID,
    )
    s_rows, p_rows = _read_jsonl(Path(serial.manifest_path)), _read_jsonl(Path(parallel.manifest_path))
    assert s_rows == p_rows  # same order, same checksums, same encoded bytes
    for row in p_rows:
        assert (tmp_path / "par" / row["path"]).is_file()


# --------------------------------------------------------------------------- verify CLI


def _load_verify_cli():
    """Import scripts/verify.py by path (scripts/ is not a package)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "verify.py"
    spec = importlib.util.spec_from_file_location("docrobust_scripts_verify", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def built_shard(tmp_path):
    """Tiny shard (2 images x 2 corruptions x 2 severities) + clean PNGs on disk."""
    images = _images(2)
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    for image_id, arr in images:
        Image.fromarray(arr).save(clean_dir / f"{image_id}.png")  # PNG round-trips exactly
    result = build.build_shard("shiftproject", images, out_dir=tmp_path / "shards", **_GRID)
    assert result.n_written == 8 and result.n_failed == 0
    return Path(result.manifest_path), clean_dir


def test_verify_cli_full_and_sampled(built_shard, capsys):
    manifest, clean_dir = built_shard
    cli = _load_verify_cli()

    assert cli.main(["--manifest", str(manifest), "--images-dir", str(clean_dir)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PASS") and "8 of 8" in out

    argv = ["--manifest", str(manifest), "--images-dir", str(clean_dir), "--sample", "3"]
    assert cli.main(argv + ["--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PASS") and "3 of 8" in out
    # Sampling is seed-deterministic; N >= total clamps to a full pass.
    assert cli.main(argv + ["--seed", "7"]) == 0
    assert "3 of 8" in capsys.readouterr().out
    assert cli.main(argv[:-2] + ["--sample", "999"]) == 0
    assert "8 of 8" in capsys.readouterr().out


def test_verify_cli_detects_tampering(built_shard, capsys):
    manifest, clean_dir = built_shard
    rows = _read_jsonl(manifest)
    rows[0]["checksum"] = "0" * 64  # deliberate manifest tamper
    manifest.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    cli = _load_verify_cli()
    assert cli.main(["--manifest", str(manifest), "--images-dir", str(clean_dir)]) == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out and "FAIL: 1 of 8" in out


def test_verify_cli_missing_clean_image_is_hard_failure(built_shard, capsys):
    manifest, clean_dir = built_shard
    (clean_dir / "pg0.png").unlink()
    cli = _load_verify_cli()
    assert cli.main(["--manifest", str(manifest), "--images-dir", str(clean_dir)]) == 2
    assert "FAIL" in capsys.readouterr().out


# --------------------------------------------------------------------------- release card


def test_release_card_smoke():
    """scripts/upload_release.py: card generation is pure (no token/network) and
    carries the release invariants the licensing docs require."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "upload_release.py"
    spec = importlib.util.spec_from_file_location("docrobust_scripts_upload_release", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    card = module.build_card()
    _, head, body = card.split("---", 2)
    # Multi-license list inherits both upstream tags verbatim.
    assert "- mit" in head and "- cc-by-4.0" in head
    # Every v1.0 Tier-1 pinned upstream revision appears in the provenance table (the v1.1
    # generated split ships with resource v1.1, not on the v1.0 card).
    assert "template_collapse_v1_1" not in card
    for sub in registry.redistributable_subsets():
        if sub.grid != "v1.0":
            continue
        assert sub.hf_revision in body
        # pages x conditions arithmetic is stated per subset
        assert f"{sub.approx_corpus_pages * module.N_CONDITIONS:,}" in body
    assert "61,296" in body  # total image count (shiftproject + tatdqa, since 2026-09-25)
    # tabfquad is loader-only since 2026-09-25: no image config, not in the
    # redistributed provenance table, described in the loader tier instead.
    assert "tabfquad/**/*.jpg" not in head and "| `tabfquad` |" not in body
    assert "loader-only since 2026-09-25" in body
    # Licensing obligations: tatdqa CC-BY-4.0 3(a)(1)(B) notice, Shift Project
    # non-distortion disclaimer, takedown contact.
    assert "modification notice" in body.lower()
    assert "do not represent The Shift Project" in body
    assert "utkarsh.lal.official1@gmail.com" in body
