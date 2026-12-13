"""The leaderboard builder: the paper's entries reproduce the paper, and the submission checks catch bad runs."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leaderboard"))
import build_leaderboard as bl  # noqa: E402

REV = "1" * 40
DSE = "MrLight/dse-qwen2-2b-mrl-v1"


def synthetic_rows(model_id="test/synthetic", source=DSE):
    """Harness-style rows that copy a paper system's nDCG@5 values, with the stamps a real run carries."""
    stores = bl.paper_rows()
    rows = []
    for subset, facts in bl.V1.items():
        for cond in ["clean", *bl.CONDS]:
            rows.append({
                "model_id": model_id, "subset": subset, "condition": cond,
                "n_queries": facts["n_queries"], "n_docs": facts["n_docs"], "n_queries_dropped": None,
                "metrics": {"ndcg@5": stores[(source, subset, cond)]},
                "versions": {"taxonomy_version": "1.0", "corruption_code_version": "0.1.0",
                             "upstream_revision": facts["upstream_revision"], "model_revision": REV},
            })
    return rows


def make_tree(tmp_path, rows=None, meta_overrides=None, slug="test-synthetic"):
    sub = tmp_path / "submissions"
    shutil.copytree(bl.SUBMISSIONS, sub)
    folder = sub / slug
    folder.mkdir()
    meta = (bl.LB / "submission_template.toml").read_text(encoding="utf-8")
    meta = meta.replace('model_id = "org/model-name"', 'model_id = "test/synthetic"')
    meta = meta.replace('revision = "0000000000000000000000000000000000000000"', f'revision = "{REV}"')
    for old, new in (meta_overrides or {}).items():
        meta = meta.replace(old, new)
    (folder / "submission.toml").write_text(meta, encoding="utf-8")
    with open(folder / "results.jsonl", "w", encoding="utf-8") as fh:
        for r in synthetic_rows() if rows is None else rows:
            fh.write(json.dumps(r) + "\n")
    return sub


def run(monkeypatch, sub, tmp_path):
    monkeypatch.setattr(bl, "SUBMISSIONS", sub)
    out = tmp_path / "lb.json"
    summary = tmp_path / "summary.md"
    code = bl.main(["--out", str(out), "--summary", str(summary)])
    return code, json.loads(out.read_text(encoding="utf-8")), summary.read_text(encoding="utf-8")


def test_paper_entries_reproduce_the_paper(monkeypatch, tmp_path):
    code, data, summary = run(monkeypatch, bl.SUBMISSIONS, tmp_path)
    assert code == 0, summary
    assert len(data["entries"]) == 15
    assert "the paper's numbers are reproduced" in summary


def test_valid_submission_is_scored_like_its_source(monkeypatch, tmp_path):
    code, data, summary = run(monkeypatch, make_tree(tmp_path), tmp_path)
    assert code == 0, summary
    by = {e["model_id"]: e for e in data["entries"]}
    mine, dse = by["test/synthetic"]["vidore"], by[DSE]["vidore"]
    for key in ("clean", "mean_r", "mean_r_s24", "r_defocus_s4", "retr_mce", "rel_mce"):
        assert mine[key] == pytest.approx(dse[key], abs=1e-9), key
    assert by["test/synthetic"]["verification"] == "self-reported"


@pytest.mark.parametrize("break_it, message", [
    (lambda rows: rows[:-1], "conditions missing"),
    (lambda rows: [dict(r, n_queries=8) if r["subset"] == "tatdqa" else r for r in rows], "n_queries"),
    (lambda rows: [dict(r, versions=dict(r["versions"], upstream_revision="f" * 40)) for r in rows],
     "upstream_revision"),
    (lambda rows: [dict(r, metrics={"ndcg@5": 1.5}) if r["condition"] == "clean" else r for r in rows],
     "between 0 and 1"),
    (lambda rows: rows + rows[:1], "duplicate row"),
])
def test_bad_runs_are_rejected(monkeypatch, tmp_path, break_it, message):
    code, _, summary = run(monkeypatch, make_tree(tmp_path, rows=break_it(synthetic_rows())), tmp_path)
    assert code == 1
    assert message in summary


def test_paper_status_cannot_be_claimed(monkeypatch, tmp_path):
    sub = make_tree(tmp_path, meta_overrides={'verification = "self-reported"': 'verification = "paper"'})
    code, _, summary = run(monkeypatch, sub, tmp_path)
    assert code == 1
    assert "reserved for the paper's own entries" in summary


def test_duplicate_model_is_rejected(monkeypatch, tmp_path):
    rows = [dict(r, model_id=DSE) for r in synthetic_rows()]
    sub = make_tree(tmp_path, rows=rows, meta_overrides={'model_id = "test/synthetic"': f'model_id = "{DSE}"'})
    code, _, summary = run(monkeypatch, sub, tmp_path)
    assert code == 1
    assert "already on the leaderboard" in summary
