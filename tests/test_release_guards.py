"""Guards on the release tools (risk check 2026-10-17). No token, no network: the hub is a fake.

- scripts/upload_release.py never changes visibility, never writes to a public repo and never
  replaces a card that is not its own staging card;
- docs/release/trackc_hf_steps.py: purge-ops and squash refuse without an evidence record for the
  current head, purge-ops also refuses while the local mirror lacks any _ops/ file, card and public
  refuse placeholders, and public refuses extra refs and unexpected top-level entries;
- docs/release/check_links.py: the shared placeholder finder.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def upload_release():
    return _load("docrobust_scripts_upload_release_guards", REPO_ROOT / "scripts" / "upload_release.py")


@pytest.fixture(scope="module")
def trackc():
    return _load("trackc_hf_steps", REPO_ROOT / "docs" / "release" / "trackc_hf_steps.py")


@pytest.fixture(scope="module")
def check_links():
    return _load("check_links", REPO_ROOT / "docs" / "release" / "check_links.py")


# --------------------------------------------------------------------------- check_links
def test_find_placeholders_covers_release_tokens(check_links):
    text = "\n".join([
        "see <HF_DATASET_ID> and <CODE_REPO_URL>",
        "doi 10.5281/zenodo.NNNN",
        "date-released: 2026-XX-XX",
        "[links inserted at release]  [inserted at release]",
        "%% TODO-RELEASE-LINKS",
        "staging id docrobust-corrupted-core",
        "nothing here: <subset>/<corruption>/s<k>/<image_id>.jpg",
    ])
    hits = check_links.find_placeholders(text)
    tokens = {tok for _, tok in hits}
    assert {"<HF_DATASET_ID>", "<CODE_REPO_URL>", "NNNN", "2026-XX-XX", "inserted at release]",
            "TODO-RELEASE-LINKS", "docrobust-corrupted-core"} <= tokens
    assert not [h for h in hits if h[0] == 7]  # lower-case layout tokens are not placeholders
    assert "docrobust-corrupted-core" not in {t for _, t in check_links.find_placeholders(text, legacy_id_ok=True)}


# --------------------------------------------------------------------------- upload_release
def test_public_flag_refused_before_any_token_use(upload_release, monkeypatch, capsys):
    def no_token(*a, **k):
        raise AssertionError("the token must not be loaded for --public")
    monkeypatch.setattr(upload_release, "load_token", no_token)
    assert upload_release.main(["--public"]) == 2
    assert "trackc_hf_steps.py public" in capsys.readouterr().err


class _StagingApi:
    def __init__(self, exists=True, private=True):
        self.exists, self.private = exists, private

    def repo_exists(self, repo_id, repo_type=None):
        return self.exists

    def dataset_info(self, repo_id):
        return SimpleNamespace(private=self.private)


def test_staging_writes_need_a_private_repo(upload_release):
    assert upload_release.staging_write_refusal(_StagingApi(exists=False)) is None
    assert upload_release.staging_write_refusal(_StagingApi(private=True)) is None
    assert "not private" in upload_release.staging_write_refusal(_StagingApi(private=False))


def test_staging_card_never_replaces_another_card(upload_release, monkeypatch, tmp_path):
    import huggingface_hub

    def fake_download(repo_id, filename, repo_type=None, token=None, local_dir=None):
        p = Path(local_dir) / filename
        p.write_text(card_text, encoding="utf-8")
        return str(p)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    api = _StagingApi()
    assert upload_release.card_overwrite_refusal(api, "t", ["x.jpg"]) is None  # no card yet
    card_text = "# Degradis\n\n> **PRIVATE STAGING - NOT YET PUBLISHED.**\n"
    assert upload_release.card_overwrite_refusal(api, "t", ["README.md"]) is None
    card_text = "# Degradis v1.0.0\n\nThe final dataset card.\n"
    assert "not the staging card" in upload_release.card_overwrite_refusal(api, "t", ["README.md"])


# --------------------------------------------------------------------------- trackc
class _Entry:
    def __init__(self, path, kind="RepoFile", size=0, blob_id=None, sha=None):
        self.path, self.size, self.blob_id = path, size, blob_id
        self.lfs = SimpleNamespace(sha256=sha) if sha else None
        self._kind = kind


def _typed(entry):
    cls = type(entry._kind, (), {})
    obj = cls()
    obj.__dict__.update(entry.__dict__)
    return obj


class _HubApi:
    def __init__(self, top, head="a" * 40, refs=None, commits=2, private=True):
        self.top = top
        self.head = head
        self.private = private
        self.refs = refs or SimpleNamespace(branches=[SimpleNamespace(name="main", ref="refs/heads/main")],
                                            tags=[], converts=[], pull_requests=[])
        self.n_commits = commits
        self.deleted = []
        self.token = None

    def repo_exists(self, repo_id, repo_type=None):
        return repo_id.endswith("degradis")

    def dataset_info(self, repo_id):
        return SimpleNamespace(sha=self.head, private=self.private, id=repo_id, last_modified=None)

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False, expand=False, revision=None,
                       repo_type=None):
        return [_typed(_Entry(name, kind)) for name, kind in self.top.items()]

    def list_repo_commits(self, repo_id, repo_type=None):
        return [SimpleNamespace(commit_id=str(i)) for i in range(self.n_commits)]

    def list_repo_refs(self, repo_id, repo_type=None, include_pull_requests=False):
        return self.refs

    def delete_folder(self, *a, **k):
        self.deleted.append(a)

    def super_squash_history(self, *a, **k):
        raise AssertionError("must not squash")

    def update_repo_settings(self, *a, **k):
        raise AssertionError("must not flip")


def _args(**kw):
    base = {"execute": True, "mirror_root": None}
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture()
def hub(trackc, monkeypatch, tmp_path):
    api = _HubApi({"_ops": "RepoFolder", "tatdqa": "RepoFolder", "README.md": "RepoFile"})
    monkeypatch.setattr(trackc, "_api", lambda: api)
    monkeypatch.setattr(trackc, "MIRROR_ROOT", tmp_path / "mirror")
    monkeypatch.setenv(trackc.GO_VAR, "1")
    return api


def _write_record(trackc, head, files):
    p = trackc.evidence_path(head)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": trackc.EVIDENCE_SCHEMA, "head": head, "files": files}), encoding="utf-8")


def test_purge_refused_without_evidence(trackc, hub, capsys):
    assert trackc.cmd_purge_ops(_args()) == 2
    assert "archive-evidence" in capsys.readouterr().err
    assert hub.deleted == []


def test_purge_refused_while_mirror_has_gaps(trackc, hub, tmp_path, capsys):
    data = b"code tarball bytes"
    files = [{"path": "_ops/code/abc.tar.gz", "size": len(data), "blob_id": None,
              "lfs_sha256": hashlib.sha256(data).hexdigest()},
             {"path": "_ops/runs/r1/status.json", "size": 2, "blob_id": "0" * 40, "lfs_sha256": None}]
    _write_record(trackc, hub.head, files)
    mirror = trackc.MIRROR_ROOT
    (mirror / "_ops" / "code").mkdir(parents=True)
    (mirror / "_ops" / "code" / "abc.tar.gz").write_bytes(data)
    assert trackc.cmd_purge_ops(_args()) == 2  # status.json missing
    assert "1 gaps" in capsys.readouterr().err
    (mirror / "_ops" / "runs" / "r1").mkdir(parents=True)
    (mirror / "_ops" / "runs" / "r1" / "status.json").write_bytes(b"{}")
    assert trackc.cmd_purge_ops(_args()) == 2  # blob id differs
    files[1]["blob_id"] = trackc.git_blob_id(mirror / "_ops" / "runs" / "r1" / "status.json")
    _write_record(trackc, hub.head, files)
    assert trackc.cmd_purge_ops(_args()) == 1  # passes the checks; the fake hub still lists _ops after
    assert len(hub.deleted) == 1


def test_squash_refused_without_evidence_for_this_head(trackc, hub, capsys):
    hub.top = {"tatdqa": "RepoFolder", "README.md": "RepoFile"}
    _write_record(trackc, "b" * 40, [])  # a record of an older head is not enough
    assert trackc.cmd_squash(_args()) == 2
    assert "archive-evidence" in capsys.readouterr().err


def test_public_refuses_extra_refs_entries_and_placeholders(trackc, hub, monkeypatch, tmp_path, capsys):
    import huggingface_hub

    card = tmp_path / "README.md"
    card.write_text("# Degradis\nDOI: <DOI>\n", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(card))
    hub.top = {"tatdqa": "RepoFolder", "README.md": "RepoFile", "notes": "RepoFolder"}
    hub.n_commits = 1
    hub.refs = SimpleNamespace(branches=[SimpleNamespace(name="main", ref="refs/heads/main"),
                                         SimpleNamespace(name="old", ref="refs/heads/old")],
                               tags=[SimpleNamespace(name="v0", ref="refs/tags/v0")], converts=[],
                               pull_requests=[SimpleNamespace(name="refs/pr/1", ref="refs/pr/1")])
    monkeypatch.setattr(trackc, "_has_image_dirs", lambda api, rid, s: False)
    assert trackc.cmd_public(_args()) == 2
    err = capsys.readouterr().err
    for needle in ("unexpected top-level", "branches other than main", "tags", "pull_requests", "<DOI>"):
        assert needle in err, needle


def test_card_refuses_placeholders(trackc, hub, tmp_path, capsys):
    card = tmp_path / "card.md"
    card.write_text("# Degradis\nCode: <CODE_REPO_URL>\n", encoding="utf-8")
    assert trackc.cmd_card(SimpleNamespace(path=str(card), execute=True, allow_placeholders=False)) == 2
    assert "<CODE_REPO_URL>" in capsys.readouterr().err


def test_public_passes_a_clean_repo_to_the_go_guard(trackc, hub, monkeypatch, tmp_path, capsys):
    import huggingface_hub

    card = tmp_path / "README.md"
    card.write_text("# Degradis\n\n## Changelog\n- renamed from docrobust-corrupted-core\n", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(card))
    monkeypatch.setattr(trackc, "_has_image_dirs", lambda api, rid, s: False)
    hub.top = {"tatdqa": "RepoFolder", "shiftproject": "RepoFolder", "README.md": "RepoFile"}
    hub.n_commits = 1
    monkeypatch.delenv(trackc.GO_VAR)
    assert trackc.cmd_public(_args()) == 0  # no blockers; refused only by the missing go
    assert "THE PUBLIC FLIP" in capsys.readouterr().out


def test_public_accepts_the_fresh_repository_layout_and_history(trackc, hub, monkeypatch, tmp_path, capsys):
    import huggingface_hub

    card = tmp_path / "README.md"
    card.write_text("# Degradis\nCode: https://github.com/utkarsh-lal/degradis\n", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(card))
    monkeypatch.setattr(trackc, "_has_image_dirs", lambda api, rid, s: False)
    hub.top = {"tatdqa": "RepoFolder", "shiftproject": "RepoFolder", "manifests": "RepoFolder",
               "lookalike": "RepoFolder", "README.md": "RepoFile", ".gitattributes": "RepoFile"}
    hub.n_commits = 6  # card, manifests, look-alike tar and image uploads: never squashed, never needed
    monkeypatch.delenv(trackc.GO_VAR)
    assert trackc.cmd_public(_args()) == 0
    assert "THE PUBLIC FLIP" in capsys.readouterr().out
