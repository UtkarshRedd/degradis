"""Manifest names and paths cannot point outside their folder (docrobust.data.paths)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docrobust.data.loader import ManifestEntry
from docrobust.data.paths import check_safe_name, safe_join

BAD_NAMES = ["..", ".", "", "a/b", r"a\b", r"\\server\share", "C:x", "x:stream", "a b", "ü", None, 3]
BAD_RELS = ["../x.png", r"\\server\share\x.png", r"C:\x.png", "/etc/passwd", "a/../../b", r"a\b", "C:x.png",
            "", "a//b", "a/./b"]


@pytest.mark.parametrize("name", ["arxivqa_123", "ibm-1q08-earnings-charts_pg10_4ff3abf373", "F000_S0_png_be6", "s4",
                                  "x.png"])
def test_safe_names_pass(name):
    assert check_safe_name(name) == name


@pytest.mark.parametrize("name", BAD_NAMES)
def test_unsafe_names_refused(name):
    with pytest.raises(ValueError, match="unsafe"):
        check_safe_name(name)


@pytest.mark.parametrize("rel", BAD_RELS)
def test_unsafe_relative_paths_refused(tmp_path, rel):
    with pytest.raises(ValueError, match="unsafe"):
        safe_join(tmp_path, rel)


def test_safe_join_stays_under_root(tmp_path):
    p = safe_join(tmp_path, "tatdqa/defocus_blur/s4/page_001.jpg")
    assert p == tmp_path / "tatdqa" / "defocus_blur" / "s4" / "page_001.jpg"


def _row(**over):
    row = {"dataset": "tatdqa", "image_id": "page_001", "corruption": "defocus_blur", "severity": 4,
           "seed": 1, "checksum": "0" * 64}
    row.update(over)
    return row


def test_manifest_entry_refuses_unsafe_ids():
    assert ManifestEntry.from_dict(_row()).image_id == "page_001"
    with pytest.raises(ValueError, match="image_id"):
        ManifestEntry.from_dict(_row(image_id=r"\\attacker\share\x"))
    with pytest.raises(ValueError, match="dataset"):
        ManifestEntry.from_dict(_row(dataset="../tatdqa"))


def test_verify_cli_rejects_unsafe_manifest_row(tmp_path, capsys):
    from docrobust.cli import verify_main

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(_row(image_id="../../outside")) + "\n", encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    assert verify_main(["--manifest", str(manifest), "--images-dir", str(images)]) != 0
    out = capsys.readouterr().out
    assert "unsafe image_id" in out


def test_shard_index_rejects_unsafe_path(tmp_path):
    from docrobust.retrieval.corpus import ShardSource

    root = tmp_path / "shards"
    (root / "tatdqa").mkdir(parents=True)
    manifest = root / "tatdqa" / "manifest.jsonl"
    manifest.write_text(json.dumps(_row(path="../../outside.jpg")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe"):
        ShardSource(root, "tatdqa")
    manifest.write_text(json.dumps(_row(image_id=r"\\attacker\share\x")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe image_id"):
        ShardSource(root, "tatdqa")
    manifest.write_text(json.dumps(_row(path="tatdqa/defocus_blur/s4/page_001.jpg")) + "\n", encoding="utf-8")
    page = ShardSource(root, "tatdqa")._index[("defocus_blur", 4)]["page_001"]
    assert page.path == Path(root) / "tatdqa" / "defocus_blur" / "s4" / "page_001.jpg"
