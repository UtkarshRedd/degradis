"""Tests for scripts/pseudonymize_store.py (release hygiene, HYGIENE_REPORT 2.5 Option B).

CI-path: no GPU, no network, no private data. A tiny synthetic store is built in
tmp_path with fake pod ids / hostnames; the properties under test are the ones the
release relies on:
- only execution.pod_id / execution.hostname (and user-profile path prefixes in the
  .json companion) change; every other byte of every record is preserved, including
  float spellings that a JSON round-trip would rewrite;
- the mapping rule is the documented one and is deterministic;
- the manifest carries both hashes, says verified, and leaks no private identifier;
- a second run on already-pseudonymized input is refused.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pseudonymize_store", REPO_ROOT / "scripts" / "pseudonymize_store.py")
ps = importlib.util.module_from_spec(_spec)
sys.modules["pseudonymize_store"] = ps
_spec.loader.exec_module(ps)

POD_A, POD_B = "abcd1234efgh56", "zz99yy88xx77ww"
HOST_A, HOST_B, LAPTOP = "0a1b2c3d4e5f", "f5e4d3c2b1a0", "DESKTOP-PRIVATE1"


def _row(i, pod, host, started, local=False, ndcg="0.30000000000000004"):
    ex = {"git_commit": "c" * 40, "pod_id": pod, "run_name": "p1", "hostname": host,
          "started_utc": started, "finished_utc": started}
    if local:
        ex["recomputed_from_matrix"] = True
    # hand-built text so that float spellings are under test, not json.dumps' choices
    return ('{"model_id": "m%d", "subset": "s", "condition": "clean", "metrics": {"ndcg@5": %s, "tiny": 1e-05}, '
            '"execution": %s}' % (i, ndcg, json.dumps(ex)))


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "results" / "merged_v2").mkdir(parents=True)
    lines = [
        _row(1, POD_B, HOST_B, "2026-07-03T00:00:00+00:00"),
        _row(2, POD_A, HOST_A, "2026-07-02T00:00:00+00:00"),
        _row(3, POD_A, LAPTOP, "2026-07-20T00:00:00+00:00", local=True),
    ]
    (repo / "results" / "merged_v2" / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {"pod_ids": [POD_A, POD_B], "rows_in": 3,
              "sources": ["C:\\Users\\someone\\scratch\\" + POD_A + ".tar", "C:/Users/someone/other/x.tar"],
              "session": "C:\\Users\\someone\\AppData\\Local\\Temp\\tool\\C--Users-someone-proj\\scratchpad\\merge\\inputs\\p1"}
    (repo / "results" / "merged_v2" / "merge_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return repo


def _run(repo: Path, extra=()):
    return ps.main(["--repo", str(repo), "--companion", "results/merged_v2/merge_report.json", *extra])


def test_only_identifiers_change_and_bytes_are_preserved(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo) == 0
    priv = (repo / "results/merged_v2/results.jsonl").read_text(encoding="utf-8")
    pub = (repo / "release_bundle/public_tree/results/merged_v2/results.jsonl").read_text(encoding="utf-8")
    for ident in (POD_A, POD_B, HOST_A, HOST_B, LAPTOP):
        assert ident in priv and ident not in pub
    # float spellings survive verbatim (a json round-trip would print 1e-05 and the long float differently or not at all)
    assert pub.count("0.30000000000000004") == 3 and pub.count("1e-05") == 3
    # undo the mapping on the public text -> must equal the private text exactly
    mapping = json.loads((repo / ".secrets/store_pseudonym_map.json").read_text(encoding="utf-8"))
    restored = pub
    for ident, pseudo in mapping.items():
        restored = restored.replace(pseudo, ident)
    assert restored == priv


def test_mapping_rule_is_the_documented_one(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo) == 0
    mapping = json.loads((repo / ".secrets/store_pseudonym_map.json").read_text(encoding="utf-8"))
    assert mapping[POD_A] == "pod-" + hashlib.sha256(POD_A.encode()).hexdigest()[:8]
    assert mapping[LAPTOP] == "dev-laptop"
    # container numbering follows first use: HOST_A (2026-07-02) before HOST_B (2026-07-03)
    assert mapping[HOST_A] == "pod-container-01" and mapping[HOST_B] == "pod-container-02"


def test_manifest_has_both_hashes_and_leaks_nothing(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo) == 0
    mtxt = (repo / "release_bundle/public_tree/PSEUDONYMIZATION_MANIFEST.json").read_text(encoding="utf-8")
    man = json.loads(mtxt)
    assert man["verified"] is True
    f = man["files"]["results/merged_v2/results.jsonl"]
    assert f["private_sha256"] != f["public_sha256"] and f["records"] == 3 and f["n_changed_records"] == 3
    assert set(f["changed_fields"]) == {"execution.pod_id", "execution.hostname"}
    for ident in (POD_A, POD_B, HOST_A, HOST_B, LAPTOP, "someone"):
        assert ident not in mtxt


def test_merge_report_paths_are_scrubbed(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo) == 0
    pub = json.loads((repo / "release_bundle/public_tree/results/merged_v2/merge_report.json").read_text(encoding="utf-8"))
    assert all("someone" not in s and s.startswith("<home>") for s in pub["sources"])
    # session-scratch paths repeat the user name deeper in the path: the whole prefix goes
    assert pub["session"] == "<scratch>\\merge\\inputs\\p1"
    assert pub["rows_in"] == 3 and all(p.startswith("pod-") for p in pub["pod_ids"])


def test_only_sidecars_with_identifiers_are_staged(tmp_path):
    repo = _make_repo(tmp_path)
    side = repo / "results" / "merged_v2" / "matrices" / "m1" / "s"
    side.mkdir(parents=True)
    (side / "clean.json").write_text(json.dumps({"scores_dtype": "float16", "execution": {"pod_id": POD_A, "hostname": HOST_A}}), encoding="utf-8")
    (side / "blur_s4.json").write_text(json.dumps({"scores_dtype": "float16", "sidecar_synthesized_by": "scripts/merge_results.py"}), encoding="utf-8")
    assert _run(repo) == 0
    staged = repo / "release_bundle/public_tree/results/merged_v2/matrices/m1/s"
    assert (staged / "clean.json").is_file() and not (staged / "blur_s4.json").exists()
    txt = (staged / "clean.json").read_text(encoding="utf-8")
    assert POD_A not in txt and HOST_A not in txt and json.loads(txt)["scores_dtype"] == "float16"
    man = json.loads((repo / "release_bundle/public_tree/PSEUDONYMIZATION_MANIFEST.json").read_text(encoding="utf-8"))
    assert man["matrix_sidecars"]["scanned"] == 2 and man["matrix_sidecars"]["rewritten"] == 1 and man["verified"] is True


def test_refuses_to_pseudonymize_twice(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo) == 0
    pub_root = repo / "release_bundle" / "public_tree"
    with pytest.raises(SystemExit):
        ps.main(["--repo", str(pub_root), "--companion", "results/merged_v2/merge_report.json"])


# --- safety rules added after the risk check of 2026-10-17 ---------------------------------------------
def test_existing_outputs_are_never_replaced_without_force(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo) == 0
    staged = repo / "release_bundle/public_tree/results/merged_v2/results.jsonl"
    staged.write_text("sentinel", encoding="utf-8")
    assert _run(repo) == 2
    assert staged.read_text(encoding="utf-8") == "sentinel"  # nothing was touched
    assert _run(repo, ["--force"]) == 0
    assert staged.read_text(encoding="utf-8") != "sentinel"


def test_nothing_is_written_when_verification_fails(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(ps, "verify", lambda *a, **k: (False, "forced failure", {}))
    assert _run(repo) == 1
    assert not (repo / "release_bundle").exists()
    assert not (repo / ".secrets").exists()


def test_container_numbering_continues_from_container_start(tmp_path):
    repo = _make_repo(tmp_path)
    assert _run(repo, ["--container-start", "12", "--manifest-name", "PSEUDONYMIZATION_MANIFEST_V1_1.json",
                       "--map-out", ".secrets/map_v1_1.json"]) == 0
    mapping = json.loads((repo / ".secrets/map_v1_1.json").read_text(encoding="utf-8"))
    assert mapping[HOST_A] == "pod-container-12" and mapping[HOST_B] == "pod-container-13"
    man = json.loads((repo / "release_bundle/public_tree/PSEUDONYMIZATION_MANIFEST_V1_1.json").read_text(encoding="utf-8"))
    assert man["verified"] is True and "starting at 12" in man["rule"]["execution.hostname"]


def test_text_companions_and_any_pod_id_key(tmp_path):
    repo = _make_repo(tmp_path)
    other_pod = "q1w2e3r4t5y6u7"  # named only in the text file and under runpod_pod_id
    probe = {"hostname": HOST_A, "runpod_pod_id": other_pod}
    (repo / "probe.json").write_text(json.dumps(probe), encoding="utf-8")
    check = ("== p2 (4090, pod %s)\n  PASS stamps: pod_id(s) ['%s']\n  PASS pod_own_stamp: stamps ['%s'] vs this pod %s\n"
             % (POD_A, other_pod, other_pod, other_pod))
    (repo / "check.txt").write_text(check, encoding="utf-8")
    assert ps.main(["--repo", str(repo), "--companion", "results/merged_v2/merge_report.json",
                    "--companion", "probe.json", "--companion", "check.txt"]) == 0
    pub_txt = (repo / "release_bundle/public_tree/check.txt").read_text(encoding="utf-8")
    pub_probe = (repo / "release_bundle/public_tree/probe.json").read_text(encoding="utf-8")
    for ident in (POD_A, other_pod, HOST_A):
        assert ident not in pub_txt and ident not in pub_probe
    assert pub_txt.count("pod-") == 4 and "4090" in pub_txt
    man = json.loads((repo / "release_bundle/public_tree/PSEUDONYMIZATION_MANIFEST.json").read_text(encoding="utf-8"))
    assert man["files"]["check.txt"]["verification"] == "ok" and man["files"]["check.txt"]["records"] is None
    assert other_pod not in json.dumps(man)


def test_refuses_a_working_copy_that_differs_from_the_committed_file(tmp_path):
    import subprocess

    repo = _make_repo(tmp_path)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
    assert _run(repo) == 0  # working copy == committed blob
    report = repo / "results" / "merged_v2" / "merge_report.json"
    report.write_bytes(report.read_bytes().replace(b"\n", b"\r\n"))  # a Windows checkout's line endings
    with pytest.raises(SystemExit, match="differs from the committed file"):
        _run(repo, ["--force"])
