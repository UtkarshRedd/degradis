"""dim_scan compound shard-extension path (2026-07-20).

The released core shards deliberately exclude the compound family
(upload_release.py), so dim_scan conditions are built into a SEPARATE shard
tree (matrix_pod.sh: /workspace/shards_compound, build_shards.py
--corruptions dim_scan, q85, canonical derive_seed) and consumed through the
ShardSource ``compound_root`` extension + run_matrix ``--shards-dir-compound``.

Covered here:
  (a) dim_scan shard BUILD: layout, manifest rows, canonical seeds,
      manifest-last discipline, byte-determinism;
  (b) ShardSource RESOLUTION: dim_scan pages from the compound tree while
      core conditions keep resolving from the main tree; loud failures for
      missing manifests, cross-tree condition collisions, and conditions
      absent from both trees; per-condition lineage manifest attribution;
  (c) DRIVER: an assignment-mode dim_scan unit produces a scored matrix +
      results row from the compound tree (incl. the mx-dimscan fleet shape:
      compound-only subset with NO core shard tree), and core conditions on
      the same code path still score from the main tree (regression).

No GPU / no network: the driver runs the deterministic mean-color stub from
tests/test_matrix_driver.py's pattern. Real dim_scan pixels are exercised on
tiny pages (fast).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import docrobust.corruptions  # noqa: F401 — registers the real taxonomy
from docrobust.corruptions import base
from docrobust.data.build import BuildConfig, build_shard
from docrobust.retrieval.corpus import ShardSource

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER_PATH = REPO_ROOT / "scripts" / "run_matrix.py"

SUBSET = "shiftproject"  # any registry key works; matches the driver fixtures
COLORS = {"page_red": (255, 0, 0), "page_green": (0, 255, 0), "page_blue": (0, 0, 255)}
QUERY_VECS = {"find red": (1, 0, 0), "find green": (0, 1, 0), "find blue": (0, 0, 1)}
NO_DISK_GUARD = BuildConfig(min_free_gb=0.0)


def _images() -> list[tuple[str, np.ndarray]]:
    out = []
    for image_id, rgb in COLORS.items():
        page = np.zeros((48, 64, 3), dtype=np.uint8)
        page[:, :] = rgb
        out.append((image_id, page))
    return out


def _build_main(tmp_path: Path, corruptions=("jpeg_compression",), severities=(1,)) -> Path:
    out = tmp_path / "shards"
    build_shard(SUBSET, _images(), list(corruptions), list(severities), out,
                jpeg_quality=85, config=NO_DISK_GUARD)
    return out


def _build_compound(tmp_path: Path, severities=(1, 2)) -> Path:
    out = tmp_path / "shards_compound"
    build_shard(SUBSET, _images(), ["dim_scan"], list(severities), out,
                jpeg_quality=85, config=NO_DISK_GUARD)
    return out


def _read_manifest(root: Path) -> list[dict]:
    text = (root / SUBSET / "manifest.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# (a) dim_scan shard build + manifest
# ---------------------------------------------------------------------------
class TestDimScanShardBuild:
    def test_dim_scan_is_compound_not_core(self):
        assert "dim_scan" not in base.core_names()
        assert base.get("dim_scan").spec.family == "compound"

    def test_build_layout_manifest_and_canonical_seeds(self, tmp_path):
        out = tmp_path / "shards_compound"
        result = build_shard(SUBSET, _images(), ["dim_scan"], [1, 2, 3, 4], out,
                             jpeg_quality=85, config=NO_DISK_GUARD)
        assert result.n_failed == 0
        rows = _read_manifest(out)
        assert len(rows) == len(COLORS) * 4  # 3 pages x 4 severities
        # MANIFEST-LAST discipline: the sentinel exists, the .partial does not.
        assert (out / SUBSET / "manifest.jsonl").is_file()
        assert not (out / SUBSET / "manifest.jsonl.partial").exists()
        for row in rows:
            assert row["dataset"] == SUBSET and row["corruption"] == "dim_scan"
            assert row["seed"] == base.derive_seed(
                SUBSET, row["image_id"], "dim_scan", row["severity"]
            )
            assert row["path"] == (
                f"{SUBSET}/dim_scan/s{row['severity']}/{row['image_id']}.jpg"
            )
            assert (out / Path(*row["path"].split("/"))).is_file()
        # Full ladder present for every page.
        severities = {(r["image_id"], r["severity"]) for r in rows}
        assert severities == {(i, s) for i in COLORS for s in (1, 2, 3, 4)}

    def test_rebuild_is_byte_deterministic(self, tmp_path):
        a = _build_compound(tmp_path / "a", severities=(1, 2))
        b = _build_compound(tmp_path / "b", severities=(1, 2))
        assert (a / SUBSET / "manifest.jsonl").read_text(encoding="utf-8") == (
            b / SUBSET / "manifest.jsonl"
        ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# (b) ShardSource compound resolution
# ---------------------------------------------------------------------------
class TestShardSourceCompound:
    def test_core_from_main_tree_dim_scan_from_compound_tree(self, tmp_path):
        main = _build_main(tmp_path)
        compound = _build_compound(tmp_path)
        source = ShardSource(main, SUBSET, compound_root=compound)
        ids = sorted(COLORS)

        core_pages = source.condition_pages("jpeg_compression", 1, ids)
        assert all(str(p.path).startswith(str(main)) for p in core_pages)
        dim_pages = source.condition_pages("dim_scan", 1, ids)
        assert all(str(p.path).startswith(str(compound)) for p in dim_pages)
        assert [p.image_id for p in dim_pages] == ids
        for p in dim_pages:
            assert p.path.is_file()
            assert p.seed == base.derive_seed(SUBSET, p.image_id, "dim_scan", 1)

        # Lineage attribution: compound conditions cite the compound manifest,
        # core conditions keep the pre-compound spelling.
        assert source.manifest_rel_for("jpeg_compression", 1) == f"{SUBSET}/manifest.jsonl"
        assert source.manifest_rel_for("dim_scan", 1) == f"compound/{SUBSET}/manifest.jsonl"
        assert source.manifest_rel == f"{SUBSET}/manifest.jsonl"  # back-compat attr

    def test_compound_only_subset_needs_no_main_tree(self, tmp_path):
        """The mx-dimscan phase-2 shape: dim_scan-only subsets have no core shard."""
        compound = _build_compound(tmp_path)
        source = ShardSource(tmp_path / "shards", SUBSET, compound_root=compound)
        pages = source.condition_pages("dim_scan", 2, sorted(COLORS))
        assert len(pages) == len(COLORS)
        # A core condition on this subset still fails LOUDLY (not silently).
        with pytest.raises(ValueError, match="jpeg_compression:1"):
            source.condition_pages("jpeg_compression", 1, sorted(COLORS))

    def test_compound_root_with_no_compound_manifest_is_tolerated(self, tmp_path):
        """Phase-1 smoke shape: core tree present, compound tree not built yet."""
        main = _build_main(tmp_path)
        source = ShardSource(main, SUBSET, compound_root=tmp_path / "shards_compound")
        assert len(source.condition_pages("jpeg_compression", 1, sorted(COLORS))) == 3
        with pytest.raises(ValueError, match="dim_scan:1"):
            source.condition_pages("dim_scan", 1, sorted(COLORS))

    def test_neither_manifest_fails_loudly(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="neither"):
            ShardSource(tmp_path / "shards", SUBSET, compound_root=tmp_path / "compound")

    def test_without_compound_root_behavior_unchanged(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="manifest"):
            ShardSource(tmp_path / "empty_shards", SUBSET)

    def test_condition_in_both_trees_is_ambiguous(self, tmp_path):
        main = _build_main(tmp_path, corruptions=("jpeg_compression",), severities=(1,))
        collided = tmp_path / "shards_compound"
        build_shard(SUBSET, _images(), ["dim_scan", "jpeg_compression"], [1], collided,
                    jpeg_quality=85, config=NO_DISK_GUARD)
        with pytest.raises(ValueError, match="BOTH"):
            ShardSource(main, SUBSET, compound_root=collided)


# ---------------------------------------------------------------------------
# (c) driver-level: dim_scan-only unit -> scored matrix (assignment mode)
# ---------------------------------------------------------------------------
class StubRetriever:
    """Deterministic mean-color stub (tests/test_matrix_driver.py pattern)."""

    scoring = "dot"

    def __init__(self, model_id: str = "stub/mean-color", **kwargs):
        self.model_id = model_id

    def embed_queries(self, texts, batch_size=16):
        import torch

        return [torch.tensor(QUERY_VECS[t], dtype=torch.float16) for t in texts]

    def embed_pages(self, images, batch_size=4):
        import torch

        out = []
        for img in images:
            mean = np.asarray(img, dtype=np.float32).mean(axis=(0, 1)) / 255.0
            out.append(torch.tensor(mean, dtype=torch.float16))
        return out


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("run_matrix_dimscan_test", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def corpus_root(tmp_path):
    subset_dir = tmp_path / "corpora" / SUBSET
    pages_dir = subset_dir / "pages"
    pages_dir.mkdir(parents=True)
    for image_id, rgb in COLORS.items():
        Image.new("RGB", (64, 48), rgb).save(pages_dir / f"{image_id}.png")
    queries = [{"qid": f"q{i}", "text": t} for i, t in enumerate(QUERY_VECS)]
    qrels = {"q0": {"page_red": 1}, "q1": {"page_green": 1}, "q2": {"page_blue": 1}}
    (subset_dir / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (subset_dir / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")
    (subset_dir / "meta.json").write_text(json.dumps({"hf_revision": "testrev"}), encoding="utf-8")
    return tmp_path / "corpora"


def _register_stub_module(monkeypatch, name: str) -> str:
    module = types.ModuleType(name)
    module.MODEL_SPECS = {
        "stub_row": {
            "model_id": "stub/mean-color",
            "wrapper": StubRetriever,
            "embedding_type": "single",
            "revision": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
            "batch_default": 4,
            "vram_note": "tiny",
            "license_note": "MIT",
        }
    }
    monkeypatch.setitem(sys.modules, name, module)
    return name


def _assignment_file(tmp_path: Path, conditions: list[str]) -> Path:
    payload = {
        "schema": "docrobust.fleet_assignment.v1",
        "fleet": "mx-dimscan-test",
        "pod": "p1",
        "phase2": {
            "units": [
                {"rows": ["stub_row"], "subsets": [SUBSET], "conditions": conditions}
            ]
        },
    }
    path = tmp_path / "assignment.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _rows(out: Path) -> dict[str, dict]:
    lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in lines]
    return {r["condition"]: r for r in rows}


class TestDriverDimScanUnit:
    def _corpus_images(self, corpus_root):
        images = []
        for image_id in sorted(COLORS):
            with Image.open(corpus_root / SUBSET / "pages" / f"{image_id}.png") as img:
                images.append((image_id, img.convert("RGB").copy()))
        return images

    def test_dim_scan_unit_scores_from_compound_tree_core_from_main(
        self, driver, monkeypatch, corpus_root, tmp_path
    ):
        """One unit mixing clean + core + dim_scan: every source resolves
        correctly and dim_scan lineage cites the compound manifest."""
        pytest.importorskip("torch")
        images = self._corpus_images(corpus_root)
        main = tmp_path / "shards"
        build_shard(SUBSET, images, ["jpeg_compression"], [1], main,
                    jpeg_quality=85, config=NO_DISK_GUARD)
        compound = tmp_path / "shards_compound"
        build_shard(SUBSET, images, ["dim_scan"], [1], compound,
                    jpeg_quality=85, config=NO_DISK_GUARD)

        name = _register_stub_module(monkeypatch, "fake_wrap_dimscan_mixed")
        out = tmp_path / "run"
        rc = driver.main([
            "--wrapper-modules", name,
            "--assignment-file", str(_assignment_file(
                tmp_path, ["clean", "jpeg_compression:1", "dim_scan:1"])),
            "--phase", "2",
            "--corpus-root", str(corpus_root),
            "--shards-dir", str(main),
            "--shards-dir-compound", str(compound),
            "--matrices-dir", str(out / "matrices"),
            "--results", str(out / "results.jsonl"),
        ])
        assert rc == driver.EXIT_OK
        rows = _rows(out)
        assert rows["clean"]["source"] == "clean_corpus"
        assert rows["jpeg_compression:1"]["source"] == "shard"
        assert rows["jpeg_compression:1"]["shard"]["manifest"] == f"{SUBSET}/manifest.jsonl"
        dim = rows["dim_scan:1"]
        assert dim["source"] == "shard"
        assert dim["shard"]["manifest"] == f"compound/{SUBSET}/manifest.jsonl"
        assert dim["shard"]["n_pages"] == 3
        assert all(np.isfinite(v) for v in dim["metrics"].values())
        # 3 conditions -> 3 persisted matrices (dim_scan matrix included).
        assert len(list((out / "matrices").rglob("*.npz"))) == 3

    def test_dim_scan_only_unit_without_main_tree(self, driver, monkeypatch, corpus_root, tmp_path):
        """The mx-dimscan phase-2 shape: NO core shard tree for the subset."""
        pytest.importorskip("torch")
        compound = tmp_path / "shards_compound"
        build_shard(SUBSET, self._corpus_images(corpus_root), ["dim_scan"], [1, 2],
                    compound, jpeg_quality=85, config=NO_DISK_GUARD)

        name = _register_stub_module(monkeypatch, "fake_wrap_dimscan_only")
        out = tmp_path / "run"
        rc = driver.main([
            "--wrapper-modules", name,
            "--assignment-file", str(_assignment_file(
                tmp_path, ["dim_scan:1", "dim_scan:2"])),
            "--phase", "2",
            "--corpus-root", str(corpus_root),
            "--shards-dir", str(tmp_path / "shards"),  # tree does not exist
            "--shards-dir-compound", str(compound),
            "--matrices-dir", str(out / "matrices"),
            "--results", str(out / "results.jsonl"),
        ])
        assert rc == driver.EXIT_OK
        rows = _rows(out)
        assert set(rows) == {"dim_scan:1", "dim_scan:2"}
        for row in rows.values():
            assert row["source"] == "shard"
            assert row["shard"]["manifest"] == f"compound/{SUBSET}/manifest.jsonl"
            assert all(np.isfinite(v) for v in row["metrics"].values())
        assert len(list((out / "matrices").rglob("*.npz"))) == 2

    def test_compound_flag_requires_shards_dir(self, driver, monkeypatch, corpus_root, tmp_path):
        name = _register_stub_module(monkeypatch, "fake_wrap_dimscan_usage")
        with pytest.raises(SystemExit) as excinfo:
            driver.main([
                "--wrapper-modules", name,
                "--subsets", SUBSET,
                "--corpus-root", str(corpus_root),
                "--conditions", "dim_scan:1",
                "--shards-dir-compound", str(tmp_path / "compound"),
                "--matrices-dir", str(tmp_path / "matrices"),
                "--results", str(tmp_path / "results.jsonl"),
            ])
        assert excinfo.value.code == driver.EXIT_USAGE
