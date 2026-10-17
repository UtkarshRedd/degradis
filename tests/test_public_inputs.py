"""docs/paper/public_inputs.py: the input checks that let the numbers file build from the public tree.

Tiny temporary trees only (a fake committed canonical_numbers.json, fake pseudonymization manifests, a few
small files); no real data, no network.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "degradis.pseudonymization_manifest.v1"


def _load():
    name = "degradis_paper_public_inputs"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "docs" / "paper" / "public_inputs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PI = _load()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, rel: str, data) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else json.dumps(data, indent=1).encode("utf-8"))
    return p


PRIVATE = b'{"pod_id": "abc", "ndcg": 0.5}\n'
PUBLIC = b'{"pod_id": "pod-1234abcd", "ndcg": 0.5}\n'
REL = "results/store/results.jsonl"


def _tree(tmp_path: Path, recorded=None, manifests=None) -> Path:
    """A fake repository: the committed canonical file records `recorded` under section.store_sha256."""
    canon = {"section": {"store_sha256": recorded, "block": {"n": 3, "values": [1.5, 2.25]}}}
    if recorded is None:
        del canon["section"]["store_sha256"]
    _write(tmp_path, "docs/paper/canonical_numbers.json", canon)
    for name, files in (manifests or {}).items():
        _write(tmp_path, "docs/release/" + name, {"schema": SCHEMA, "files": files, "verified": True})
    return tmp_path


def _entry(private=PRIVATE, public=PUBLIC, verification="ok"):
    return {"private_sha256": _sha(private), "public_sha256": _sha(public), "verification": verification}


KEYS = ("section", "store_sha256")


# ---------------------------------------------------------------- rule 1: recorded hashes
def test_private_copy_matches_recorded_hash(tmp_path):
    root = _tree(tmp_path, recorded=_sha(PRIVATE))
    _write(root, REL, PRIVATE)
    led = PI.InputLedger(root, force_public=False)
    assert led.input_sha256(REL, KEYS) == _sha(PRIVATE)
    rep = led.report()
    assert [r["path"] for r in rep["verified_directly"]] == [REL]
    assert rep["verified_directly"][0]["expected_from"] == ["section.store_sha256"]
    assert rep["verified_through_manifest"] == [] and rep["recorded_not_recomputed"] == []


def test_public_copy_accepted_through_manifest_and_private_hash_written(tmp_path):
    root = _tree(tmp_path, recorded=_sha(PRIVATE),
                 manifests={"PSEUDONYMIZATION_MANIFEST.json": {REL: _entry()}})
    _write(root, REL, PUBLIC)
    led = PI.InputLedger(root, force_public=False)
    assert led.input_sha256(REL, KEYS) == _sha(PRIVATE)       # the PRIVATE hash, so the output is unchanged
    (row,) = led.report()["verified_through_manifest"]
    assert row["path"] == REL and row["manifest"] == "docs/release/PSEUDONYMIZATION_MANIFEST.json"
    assert row["public_sha256"] == _sha(PUBLIC) and row["private_sha256"] == _sha(PRIVATE)
    assert led.report()["verified_directly"] == []


def test_second_manifest_is_found(tmp_path):
    root = _tree(tmp_path, recorded=_sha(PRIVATE),
                 manifests={"PSEUDONYMIZATION_MANIFEST.json": {"other/file.json": _entry(b"a", b"b")},
                            "PSEUDONYMIZATION_MANIFEST_V1_1.json": {REL: _entry()}})
    _write(root, REL, PUBLIC)
    led = PI.InputLedger(root, force_public=False)
    assert led.input_sha256(REL, KEYS) == _sha(PRIVATE)
    assert led.report()["verified_through_manifest"][0]["manifest"].endswith("PSEUDONYMIZATION_MANIFEST_V1_1.json")


@pytest.mark.parametrize("files", [
    {REL: _entry(verification="failed")},                      # not verified
    {REL: _entry(private=b"something else")},                  # maps another private file
    {REL: _entry(public=b"another public copy")},              # describes another public copy
    {"results/store/other.jsonl": _entry()},                   # entry for another path
    {},                                                        # no entry at all
])
def test_mismatch_without_a_matching_manifest_entry_stops(tmp_path, files):
    root = _tree(tmp_path, recorded=_sha(PRIVATE), manifests={"PSEUDONYMIZATION_MANIFEST.json": files})
    _write(root, REL, PUBLIC)
    with pytest.raises(SystemExit, match="INPUT HASH MISMATCH"):
        PI.InputLedger(root, force_public=False).input_sha256(REL, KEYS)


def test_changed_private_file_stops(tmp_path):
    root = _tree(tmp_path, recorded=_sha(PRIVATE))
    _write(root, REL, PRIVATE + b"extra\n")
    with pytest.raises(SystemExit, match="INPUT HASH MISMATCH"):
        PI.InputLedger(root, force_public=False).input_sha256(REL, KEYS)


def test_recorded_null_is_not_a_wildcard(tmp_path):
    _write(tmp_path, "docs/paper/canonical_numbers.json", {"section": {"store_sha256": None}})
    _write(tmp_path, "docs/release/PSEUDONYMIZATION_MANIFEST.json",
           {"schema": SCHEMA, "files": {REL: _entry()}})
    _write(tmp_path, REL, PUBLIC)
    with pytest.raises(SystemExit, match="INPUT HASH MISMATCH"):
        PI.InputLedger(tmp_path, force_public=False).input_sha256(REL, KEYS)


def test_new_hash_without_committed_value(tmp_path):
    root = _tree(tmp_path, recorded=None, manifests={"PSEUDONYMIZATION_MANIFEST.json": {REL: _entry()}})
    _write(root, "data/new.json", b"{}")
    _write(root, REL, PUBLIC)
    led = PI.InputLedger(root, force_public=False)
    assert led.input_sha256("data/new.json", ("section", "new_sha256")) == _sha(b"{}")   # written as found
    assert led.input_sha256(REL, KEYS) == _sha(PRIVATE)      # a listed public copy still writes its private hash
    rep = led.report()
    assert [r["path"] for r in rep["first_recorded_no_committed_value"]] == ["data/new.json"]
    assert [r["path"] for r in rep["verified_through_manifest"]] == [REL]


def test_no_committed_file_at_all(tmp_path):
    _write(tmp_path, REL, PRIVATE)
    led = PI.InputLedger(tmp_path, force_public=False)
    assert led.reference() is None
    assert led.input_sha256(REL, KEYS) == _sha(PRIVATE)
    with pytest.raises(SystemExit, match="recorded value missing"):
        led.recorded("docs/private.json", ("section", "block"))


def test_manifest_with_another_schema_stops(tmp_path):
    root = _tree(tmp_path, recorded=_sha(PRIVATE))
    _write(root, "docs/release/PSEUDONYMIZATION_MANIFEST_X.json", {"schema": "something.else", "files": {}})
    _write(root, REL, PUBLIC)
    with pytest.raises(SystemExit, match="is not a degradis.pseudonymization_manifest.v1 file"):
        PI.InputLedger(root, force_public=False).input_sha256(REL, KEYS)


def test_hash_is_computed_once_and_locations_collected(tmp_path):
    root = _tree(tmp_path, recorded=_sha(PRIVATE))
    canon = json.loads((root / "docs/paper/canonical_numbers.json").read_text(encoding="utf-8"))
    canon["other"] = {"stores": {"s": _sha(PRIVATE)}}
    _write(root, "docs/paper/canonical_numbers.json", canon)
    _write(root, REL, PRIVATE)
    led = PI.InputLedger(root, force_public=False)
    led.input_sha256(REL, KEYS)
    led.input_sha256(REL, ("other", "stores", "s"))
    (row,) = led.report()["verified_directly"]
    assert row["expected_from"] == ["section.store_sha256", "other.stores.s"]


# ---------------------------------------------------------------- rule 2: listed inputs without a written hash
def test_check_listed(tmp_path):
    root = _tree(tmp_path, recorded=None, manifests={"PSEUDONYMIZATION_MANIFEST.json": {REL: _entry()}})
    _write(root, REL, PRIVATE)
    led = PI.InputLedger(root, force_public=False)
    led.check_listed(REL)
    assert [r["path"] for r in led.report()["verified_directly"]] == [REL]

    _write(root, REL, PUBLIC)
    led = PI.InputLedger(root, force_public=False)
    led.check_listed(REL)
    assert [r["path"] for r in led.report()["verified_through_manifest"]] == [REL]

    _write(root, REL, b"neither\n")
    with pytest.raises(SystemExit, match="neither the private nor the verified public hash"):
        PI.InputLedger(root, force_public=False).check_listed(REL)

    led = PI.InputLedger(root, force_public=False)
    led.check_listed("not/listed.txt")                       # unlisted: no check, nothing noted
    assert led.report()["verified_directly"] == [] and led.report()["verified_through_manifest"] == []


# ---------------------------------------------------------------- rule 3: inputs a tree may lack
def test_private_input_present_absent_and_forced(tmp_path):
    root = _tree(tmp_path, recorded=None)
    _write(root, "docs/private.json", b"{}")
    assert PI.InputLedger(root, force_public=False).private_input("docs/private.json", "why") is True
    assert PI.InputLedger(root, force_public=False).private_input("docs/absent.json", "why") is False
    assert PI.InputLedger(root, force_public=True).private_input("docs/private.json", "why") is False
    # optional inputs follow what exists, also when the build is forced public
    assert PI.InputLedger(root, force_public=True).optional_input("docs/private.json", "why") is True
    assert PI.InputLedger(root, force_public=True).optional_input("docs/absent.json", "why") is False


def test_glob_inputs(tmp_path):
    root = _tree(tmp_path, recorded=None)
    pattern = "logs/*/check*"
    assert PI.InputLedger(root, force_public=False).optional_input(pattern, "why") is False
    _write(root, "logs/a/check_p1.txt", b"x")
    led = PI.InputLedger(root, force_public=False)
    assert led.optional_input(pattern, "why") is True
    assert led.report()["present_and_recomputed"] == [{"path": pattern, "kind": "optional", "reason": "why"}]


def test_env_var_forces_public(tmp_path, monkeypatch):
    root = _tree(tmp_path, recorded=None)
    _write(root, "docs/private.json", b"{}")
    monkeypatch.setenv("DEGRADIS_PUBLIC_TREE", "1")
    led = PI.InputLedger(root)
    assert led.force_public is True and led.private_input("docs/private.json", "why") is False
    monkeypatch.setenv("DEGRADIS_PUBLIC_TREE", "0")
    assert PI.InputLedger(root).private_input("docs/private.json", "why") is True
    monkeypatch.delenv("DEGRADIS_PUBLIC_TREE")
    assert PI.InputLedger(root).force_public is False


def test_recorded_values_are_copies_and_printed_once(tmp_path, capsys):
    root = _tree(tmp_path, recorded=None)
    led = PI.InputLedger(root, force_public=False)
    assert led.private_input("docs/private.json", "holds prices") is False
    block = led.recorded("docs/private.json", ("section", "block"))
    assert block == {"n": 3, "values": [1.5, 2.25]}
    block["values"].append(9.0)                              # a copy: the reference stays as committed
    assert led.recorded("docs/private.json", ("section", "block", "values")) == [1.5, 2.25]
    out = capsys.readouterr().out
    assert out.count("recorded, not recomputed: docs/private.json") == 1
    (row,) = led.report()["recorded_not_recomputed"]
    assert row == {"path": "docs/private.json", "reason": "holds prices",
                   "values": ["section.block", "section.block.values"]}


def test_missing_recorded_value_stops(tmp_path):
    root = _tree(tmp_path, recorded=None)
    led = PI.InputLedger(root, force_public=False)
    with pytest.raises(SystemExit, match="values are never invented"):
        led.recorded("docs/private.json", ("section", "not_there"))
    with pytest.raises(SystemExit, match="recorded value missing"):
        led.recorded("docs/private.json", ("section", "block", "n", "deeper"))


# ---------------------------------------------------------------- report
def test_finish_writes_the_report(tmp_path, monkeypatch, capsys):
    root = _tree(tmp_path, recorded=_sha(PRIVATE))
    _write(root, REL, PRIVATE)
    led = PI.InputLedger(root, force_public=True)
    led.input_sha256(REL, KEYS)
    led.private_input("docs/private.json", "why")
    led.recorded("docs/private.json", ("section", "block"))
    out = tmp_path / "report.json"
    monkeypatch.setenv("DEGRADIS_INPUTS_REPORT", str(out))
    led.finish()
    assert "1 verified directly, 0 through a pseudonymization manifest, 1 recorded" in capsys.readouterr().out
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["schema"] == "degradis.build_inputs_report.v1" and rep["forced_public"] is True
    assert [r["path"] for r in rep["verified_directly"]] == [REL]
    assert [r["path"] for r in rep["recorded_not_recomputed"]] == ["docs/private.json"]
    assert tmp_path.name not in out.read_text(encoding="utf-8")   # repository-relative paths only


def test_default_ledger_is_rooted_at_this_repository():
    assert os.path.samefile(PI.REPO, REPO_ROOT)
    assert os.path.samefile(PI.ledger().repo, REPO_ROOT)
