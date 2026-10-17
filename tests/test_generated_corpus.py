"""Tests for scripts/generated_corpus.py (template-collapse transport to pods).

Network-free: a tiny synthetic generated corpus is packed into a
deterministic USTAR tar, verified against its pixel pin, and fetched through
an injected ``download``; failures (tampered pixels, wrong pin, wrong tar
hash, foreign tar members) must refuse. Plus the pod-script hooks that call
the fetch step.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import docrobust.corruptions  # noqa: F401  (import-order guard: cv2/augraphy before torch)
from docrobust.corruptions.base import pixel_checksum
from docrobust.data.registry import pixel_manifest_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SUBSET = "tiny_generated"


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gc():
    return _load("generated_corpus")


def _make_corpus(root: Path) -> tuple[Path, str]:
    corpus = root / SUBSET
    corpus.mkdir(parents=True)
    rng = np.random.default_rng(7)
    pairs = []
    with open(corpus / "corpus_manifest.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "pixel_checksum"])
        writer.writeheader()
        for i in range(3):
            arr = rng.integers(0, 256, size=(12, 9, 3), dtype=np.uint8)
            image_id = f"page_{i:03d}"
            Image.fromarray(arr).save(corpus / f"{image_id}.png")
            checksum = pixel_checksum(arr)
            writer.writerow({"image_id": image_id, "pixel_checksum": checksum})
            pairs.append((image_id, checksum))
    (corpus / "queries.jsonl").write_text(json.dumps({"query_id": "q1", "text": "x"}) + "\n", encoding="utf-8")
    (corpus / "qrels.jsonl").write_text(json.dumps({"query_id": "q1", "image_id": "page_000"}) + "\n",
                                        encoding="utf-8")
    (corpus / "meta.json").write_text("{}\n", encoding="utf-8")
    return corpus, pixel_manifest_digest(pairs)


def _quiet(_msg: str) -> None:
    pass


class TestPackVerify:
    def test_pack_is_deterministic_ustar(self, gc, tmp_path):
        corpus, pin = _make_corpus(tmp_path / "src")
        d1 = gc.pack(SUBSET, corpus, tmp_path / "out1", pin, 3, log=_quiet)
        d2 = gc.pack(SUBSET, corpus, tmp_path / "out2", pin, 3, log=_quiet)
        assert d1["sha256"] == d2["sha256"] and d1["pages"] == 3 and d1["members"] == 7
        assert d1["pixel_manifest_sha256"] == pin
        assert d1["path_in_repo"] == f"_ops/corpora/{SUBSET}.{d1['sha256'][:12]}.tar"
        with tarfile.open(tmp_path / "out1" / d1["local_tar"]) as tf:
            members = tf.getmembers()
        assert all(m.mtime == 0 and m.uid == 0 and m.mode == 0o644 for m in members)
        assert all(m.name.startswith(f"{SUBSET}/") for m in members)

    def test_verify_refuses_tampered_pixels_and_wrong_pin(self, gc, tmp_path):
        corpus, pin = _make_corpus(tmp_path)
        assert gc.verify_dir(corpus, pin, 3, log=_quiet)["pages"] == 3
        with pytest.raises(ValueError, match="pin"):
            gc.verify_dir(corpus, "0" * 64, log=_quiet)
        with pytest.raises(ValueError, match="manifest rows"):
            gc.verify_dir(corpus, pin, 4, log=_quiet)
        Image.fromarray(np.zeros((12, 9, 3), dtype=np.uint8)).save(corpus / "page_001.png")
        with pytest.raises(ValueError, match="decoded pixels differ"):
            gc.verify_dir(corpus, pin, log=_quiet)


class TestFetch:
    @pytest.fixture()
    def packed(self, gc, tmp_path):
        corpus, pin = _make_corpus(tmp_path / "src")
        desc = gc.pack(SUBSET, corpus, tmp_path / "out", pin, 3, log=_quiet)
        return desc, tmp_path / "out" / desc["local_tar"]

    def test_fetch_then_present(self, gc, tmp_path, packed):
        desc, tar = packed
        corpora = tmp_path / "corpora"
        calls = []

        def download(path_in_repo):
            calls.append(path_in_repo)
            return tar

        assert gc.fetch_one(SUBSET, desc, corpora, download, 3, log=_quiet) == "fetched"
        assert (corpora / SUBSET / "corpus_manifest.csv").is_file()
        assert (corpora / SUBSET / gc.MARKER).is_file()
        assert not (corpora / f".staging_{SUBSET}").exists()
        assert gc.fetch_one(SUBSET, desc, corpora, download, 3, log=_quiet) == "present"
        assert calls == [desc["path_in_repo"]]  # idempotent: no second download

    def test_fetch_refuses_wrong_hash(self, gc, tmp_path, packed):
        desc, tar = packed
        with pytest.raises(ValueError, match="sha256"):
            gc.fetch_one(SUBSET, {**desc, "sha256": "0" * 64}, tmp_path / "c", lambda _p: tar, log=_quiet)
        assert not (tmp_path / "c" / SUBSET).exists()

    def test_fetch_refuses_foreign_members(self, gc, tmp_path, packed):
        desc, _tar = packed
        evil = tmp_path / "evil.tar"
        with tarfile.open(evil, "w", format=tarfile.USTAR_FORMAT) as tf:
            info = tarfile.TarInfo("other_subset/page.png")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
        desc = {**desc, "sha256": gc.sha256_file(evil)}
        with pytest.raises(ValueError, match="unexpected tar members"):
            gc.fetch_one(SUBSET, desc, tmp_path / "c", lambda _p: evil, log=_quiet)


class TestPodHooks:
    def test_scripts_call_fetch_and_refuse_unverified_corpora(self):
        matrix = (SCRIPTS_DIR / "matrix_pod.sh").read_text(encoding="utf-8")
        assert 'python scripts/generated_corpus.py fetch --assignment "$ASSIGNMENT_FILE" --corpora "$CORPORA"' in matrix
        assert "exit 11" in matrix
        prebuild = (SCRIPTS_DIR / "pod_prebuild.sh").read_text(encoding="utf-8")
        assert "fail generated" in prebuild and "generated_corpus.py fetch" in prebuild
        shards = (SCRIPTS_DIR / "pod_build_shards.sh").read_text(encoding="utf-8")
        assert "run scripts/generated_corpus.py fetch first" in shards and "exit 4" in shards

    def test_committed_descriptor_matches_registry_pin(self, gc):
        desc = json.loads((REPO_ROOT / "docs/v1_1/campaign_a/generated/template_collapse_v1_1.json")
                          .read_text(encoding="utf-8"))
        pin, pages = gc.registry_pin("template_collapse_v1_1")
        assert desc["pixel_manifest_sha256"] == pin and desc["pages"] == pages
        assert desc["path_in_repo"] == f"_ops/corpora/template_collapse_v1_1.{desc['sha256'][:12]}.tar"
