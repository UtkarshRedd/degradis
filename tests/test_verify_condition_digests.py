"""Tests for scripts/verify_condition_digests.py: CPU only, no network, nothing written into the checkout."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verify_condition_digests",
                                               REPO_ROOT / "scripts" / "verify_condition_digests.py")
vcd = importlib.util.module_from_spec(_spec)
sys.modules["verify_condition_digests"] = vcd
_spec.loader.exec_module(vcd)


def _row(image_id, corruption="brightness", severity=1, dataset="demo"):
    return {"dataset": dataset, "image_id": image_id, "corruption": corruption, "severity": severity,
            "seed": sum(map(ord, image_id)), "checksum": f"c-{image_id}", "bytes": 1, "file_sha256": f"f-{image_id}",
            "path": f"{dataset}/{corruption}/s{severity}/{image_id}.jpg"}


def _digest(rows):
    """The recipe written out independently of the script: one tab-joined line per page, POSIX file-name order."""
    ordered = sorted(rows, key=lambda r: f"{r['image_id']}.png")
    lines = [f"{r['image_id']}\t{r['seed']}\t{r['checksum']}\t{r['file_sha256']}" for r in ordered]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _write(tmp_path, rows, store_rows):
    manifest, store = tmp_path / "manifest.jsonl", tmp_path / "results.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    store.write_text("\n".join(json.dumps(r) for r in store_rows) + "\n", encoding="utf-8")
    return ["--manifest", str(manifest), "--store", str(store)]


def _store_row(condition, digest, subset="demo"):
    return {"subset": subset, "condition": condition, "shard": {"n_pages": 3, "seed_checksum_sha256": digest}}


# "a" sorts before "a-b" as a bare id, but "a-b.png" sorts before "a.png", so the file-name order matters here
IDS = ["b_1", "a", "B", "a-b", "b-1"]


def test_match_in_any_row_order(tmp_path, capsys):
    rows = [_row(i) for i in IDS]
    want = _digest(rows)
    random.Random(0).shuffle(rows)
    assert vcd.main(_write(tmp_path, rows, [_store_row("brightness:1", want), _store_row("clean", "other")])) == 0
    assert "PASS: 1 of 1" in capsys.readouterr().out


def test_digest_follows_posix_file_name_order_not_bare_id_order():
    rows = [_row(i) for i in IDS]
    by_bare_id = sorted(rows, key=lambda r: r["image_id"])
    by_file_name = sorted(rows, key=lambda r: f"{r['image_id']}.png")
    assert [r["image_id"] for r in by_bare_id] != [r["image_id"] for r in by_file_name]
    assert vcd.condition_digests(rows)[("brightness", 1)] == (_digest(rows), len(rows))


@pytest.mark.parametrize("field,value", [("checksum", "changed"), ("seed", 12345), ("file_sha256", "changed")])
def test_any_changed_field_is_a_mismatch(tmp_path, capsys, field, value):
    rows = [_row(i) for i in IDS]
    want = _digest(rows)
    rows[2][field] = value
    assert vcd.main(_write(tmp_path, rows, [_store_row("brightness:1", want)])) == 1
    out = capsys.readouterr().out
    assert "differs from the store" in out and "FAIL: 0 of 1" in out and "NOTE" not in out


def test_platform_types_get_the_note_and_a_missing_condition_is_a_failure(tmp_path, capsys):
    rows = [_row(i, corruption="defocus_blur", severity=4) for i in IDS]
    assert vcd.main(_write(tmp_path, rows, [_store_row("defocus_blur:4", "other")])) == 1
    assert "NOTE: every mismatch" in capsys.readouterr().out
    assert vcd.main(_write(tmp_path, rows, [_store_row("clean", "other")])) == 1
    assert "not in the store" in capsys.readouterr().out


def test_rows_of_another_subset_do_not_count(tmp_path):
    rows = [_row(i) for i in IDS]
    assert vcd.main(_write(tmp_path, rows, [_store_row("brightness:1", _digest(rows), subset="other")])) == 1


def test_usage_errors(tmp_path):
    assert vcd.main(["--manifest", str(tmp_path / "absent"), "--store", str(tmp_path / "absent")]) == 2
    args = _write(tmp_path, [_row("a"), _row("b", dataset="other")], [_store_row("clean", "x")])
    assert vcd.main(args) == 2


@pytest.mark.parametrize("subset", ["docvqa", "tatdqa"])
def test_real_manifest_reproduces_the_frozen_store(subset, capsys):
    """On the real manifests, where they are present: every condition must match the frozen store."""
    manifest = next((p for p in (REPO_ROOT / "data_cache" / "manifests_v1" / subset / "manifest.jsonl",
                                 REPO_ROOT / "data_cache" / "shards_v1" / subset / "manifest.jsonl") if p.is_file()), None)
    if manifest is None:
        pytest.skip("manifest not in this tree")
    assert vcd.main(["--manifest", str(manifest), "--store", str(REPO_ROOT / "results/merged_v2/results.jsonl")]) == 0
    assert "PASS: 48 of 48" in capsys.readouterr().out
