"""Tests for docs/release/check_public_tree.py, the blocking scan of the public code tree.

CI-path: no network, no GPU, no real names. Every tree is built in tmp_path; the private repo is a
fake folder with a tiny result store; the machine-derived terms (user name, computer name, git
identity) are replaced by a stub, and made-up terms come in through the stub or the
DEGRADIS_SCAN_EXTRA_TERMS hook, so nothing depends on the machine the tests run on. git runs with
an empty global config. Strings shaped like secrets, absolute paths or e-mail addresses are put
together at run time, so this file itself scans clean (the last test checks that).
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "docs" / "release" / "check_public_tree.py"
_spec = importlib.util.spec_from_file_location("check_public_tree", SCRIPT)
cpt = importlib.util.module_from_spec(_spec)
sys.modules["check_public_tree"] = cpt
_spec.loader.exec_module(cpt)

REAL_MACHINE_TERMS = cpt.machine_terms
EMPLOYER = "Zorblaxine"             # made-up private term, as from --private-terms
HOOK_TERM = "Quuxwarble"            # made-up private term, through the test hook
FAKE_POD = "q1w2e3r4t5y6u7"         # shaped like a RunPod pod id
FAKE_HOST = "0f1e2d3c4b5a"          # shaped like a container host name
PSEUDO_POD, PSEUDO_HOST = "pod-1a2b3c4d", "pod-container-07"
AT, BS = "@", "\\"
GIT_DATE = "2026-10-17T00:00:00+00:00"

CLEAN = {
    "README.md": f"# Demo\n\nBy Utkarsh Lal <{cpt.PUBLIC_EMAIL}>; write to name{AT}example.com.\n",
    "src/demo/mod.py": "def f(x):\n    return x + 1\n",
    "results/store.json": json.dumps({"execution": {"pod_id": PSEUDO_POD, "hostname": PSEUDO_HOST}}) + "\n",
}


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    """No machine-derived terms and no hook terms unless a test sets them."""
    monkeypatch.setattr(cpt, "machine_terms", lambda private_repo: [])
    monkeypatch.delenv(cpt.EXTRA_TERMS_ENV, raising=False)


@pytest.fixture
def isolated_git(tmp_path, monkeypatch):
    """git (in the tests and in the scanner) without the machine's global or system config."""
    config = tmp_path / "empty.gitconfig"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def write_files(root: Path, files: dict) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


class Case:
    """A tree with its allowlist (CRLF, comments) and a fake private repo whose store holds one raw pod id."""

    def __init__(self, root: Path, files: dict | None = None):
        self.root = root
        self.tree = root / "tree"
        self.allowlist = root / "allowlist.txt"
        self.private = root / "private"
        self.terms = self.private / "terms.txt"
        self.listed: list[str] = []
        self.add(CLEAN if files is None else files)
        rows = [{"model_id": "m", "execution": {"pod_id": FAKE_POD, "hostname": FAKE_HOST}},
                {"model_id": "m", "execution": {"pod_id": PSEUDO_POD, "hostname": "dev-laptop"}}]
        write_files(self.private, {"results/run1/results.jsonl": "".join(json.dumps(r) + "\n" for r in rows)})

    def add(self, files: dict) -> None:
        write_files(self.tree, files)
        self.listed = sorted(set(self.listed) | set(files))
        self.allowlist.write_text("# test allowlist\r\n\r\n" + "\r\n".join(self.listed) + "\r\n", encoding="utf-8")

    def run(self, capsys, *extra: str) -> tuple[int, str]:
        rc = cpt.main([str(self.tree), "--allowlist", str(self.allowlist), "--private-repo", str(self.private),
                       "--private-terms", str(self.terms), *extra])
        out, err = capsys.readouterr()
        return rc, out + err


def git(repo: Path, *args: str, date: str = GIT_DATE) -> None:
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def public_git(repo: Path, *args: str) -> None:
    git(repo, "-c", "user.name=Utkarsh Lal", "-c", f"user.email={cpt.PUBLIC_EMAIL}", *args)


def failures(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("FAIL")]


# --------------------------------------------------------------------------- overall and file set

def test_clean_tree_passes(tmp_path, capsys):
    case = Case(tmp_path)
    case.terms.write_text(f"# employer\n{EMPLOYER}\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 0, out
    assert out.rstrip().endswith("RESULT: PASS")
    assert "git: no .git" in out and "git skipped" in out
    assert "EMPLOYER-NAME SCAN DID NOT RUN" not in out


def test_missing_private_terms_file_is_one_loud_warn(tmp_path, capsys):
    rc, out = Case(tmp_path).run(capsys)
    assert rc == 0, out
    banners = [line for line in out.splitlines() if "EMPLOYER-NAME SCAN DID NOT RUN" in line]
    assert len(banners) == 1 and banners[0].startswith("WARN  !!!")
    assert "private-terms 0/1" in out


def test_file_set_against_the_allowlist_and_extra_list(tmp_path, capsys):
    case = Case(tmp_path)
    (case.tree / "notes.txt").write_text("hello\n", encoding="utf-8")
    (case.tree / "src" / "demo" / "mod.py").unlink()
    rc, out = case.run(capsys)
    assert rc == 1
    assert "FAIL  file-set      notes.txt  not on the allowlist" in out
    assert "FAIL  file-set      src/demo/mod.py  listed but missing from the tree" in out

    write_files(case.tree, {"src/demo/mod.py": CLEAN["src/demo/mod.py"]})
    extra = tmp_path / "extra.txt"
    extra.write_text("# files added by the build\r\n./notes.txt\r\n", encoding="utf-8")
    rc, out = case.run(capsys, "--extra", str(extra))
    assert rc == 0, out


def test_symlinks_are_fail(tmp_path, capsys):
    case = Case(tmp_path)
    try:
        os.symlink(case.tree / "README.md", case.tree / "link.md")
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links need extra rights on this machine")
    case.add({})
    rc, out = case.run(capsys)
    assert rc == 1 and "FAIL  file-set      link.md  symbolic link" in out


# --------------------------------------------------------------------------- private terms

def test_private_terms_in_text_binary_and_paths(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(cpt.EXTRA_TERMS_ENV, HOOK_TERM)
    case = Case(tmp_path, {**CLEAN,
                           "docs/a.md": f"Written at {EMPLOYER.upper()} on a weekend.\n",
                           "data/blob.bin": b"\x00\x01" + HOOK_TERM.encode("utf-16-le") + b"\x00\xff",
                           f"docs/{HOOK_TERM.lower()}_notes.txt": "nothing here\n"})
    case.terms.write_text(f"# employer\n{EMPLOYER}\nab\n", encoding="utf-8")  # "ab" is too short
    rc, out = case.run(capsys)
    assert rc == 1
    assert f"FAIL  private-terms docs/a.md:1  private-terms file: {cpt.mask(EMPLOYER)}" in out
    assert "FAIL  private-terms data/blob.bin@0x2  extra terms (test hook)" in out
    assert "the path holds a private term (extra terms (test hook))" in out
    assert "(1 dropped: shorter than 4 characters or public)" in out
    for term in (EMPLOYER, HOOK_TERM):
        assert term.lower() not in out.lower()


def test_user_name_matches_whole_tokens_only(tmp_path, capsys, monkeypatch):
    """A made-up user name that starts a made-up public name: the public name never hits, the paths do."""
    user, public = "Zorbq", "Zorbqani Quill"
    monkeypatch.setattr(cpt, "machine_terms", lambda repo: [cpt.Term(user, "user name", whole=True)])
    case = Case(tmp_path, {**CLEAN, "docs/about.md": f"By {public} (handle zorbqani-quill, also {user}2 and x{user}).\n"})
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 0, out
    assert not failures(out)

    paths = {"docs/win.txt": "C:" + BS + "Users" + BS + user + BS + "x.txt\n",
             "docs/msys.txt": "/c/Users/" + user.lower() + "/x.txt\n",
             "docs/scratch.txt": "C--Users-" + user + "-Downloads-proj\n",
             "docs/escaped.json": json.dumps({"p": "C:" + BS + "Users" + BS + user + BS + "x"}) + "\n"}
    case.add(paths)
    rc, out = case.run(capsys)
    assert rc == 1
    for rel in paths:
        assert f"FAIL  private-terms {rel}:1  user name: {cpt.mask(user)}" in out
    assert "docs/about.md" not in out
    assert user.lower() not in out.lower()


def test_pod_ids_from_the_private_store_are_exact_terms(tmp_path, capsys):
    case = Case(tmp_path, {**CLEAN, "docs/runs.md": f"Run on pod {FAKE_POD} (pseudonym {PSEUDO_POD}).\n",
                           "docs/upper.md": f"Not the same id: {FAKE_POD.upper()}.\n"})
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    assert "pod/host id 2" in out  # FAKE_POD and FAKE_HOST; the pseudonyms are not terms
    assert f"FAIL  private-terms docs/runs.md:1  pod/host id: 1 distinct ({cpt.mask(FAKE_POD)})" in out
    assert "docs/upper.md" not in out  # exact match for pod ids
    assert FAKE_POD not in out


def test_machine_terms_come_from_the_machine_and_git(tmp_path, monkeypatch):
    private_email = "zq.private" + AT + "mail.invalid"
    monkeypatch.setenv("USERNAME", "zq-user")
    monkeypatch.setenv("USER", "zq-user")
    monkeypatch.setenv("COMPUTERNAME", "ZQHOST-77")
    monkeypatch.setattr(cpt.socket, "gethostname", lambda: "zqhost-77.lan")
    monkeypatch.setattr(cpt.Path, "home", lambda: Path("profiles") / "zq-user")
    answers = {("config", "--global", "user.email"): (0, private_email + "\n", ""),
               ("-C", str(tmp_path), "config", "user.name"): (0, "Ada Quintessa\n", "")}
    monkeypatch.setattr(cpt, "run_git", lambda args: answers.get(tuple(args), (1, "", "")))

    terms = {(t.value, t.source, t.whole) for t in REAL_MACHINE_TERMS(tmp_path)}
    assert ("zq-user", "user name", True) in terms
    assert ("ZQHOST-77", "computer name", True) in terms
    assert ("zqhost-77", "computer name", True) in terms
    assert (private_email, "global git e-mail", False) in terms
    assert ("zq.private", "global git e-mail", False) in terms
    assert ("Quintessa", "earlier surname", True) in terms

    for name in ("Utkarsh Lal", "Mononym"):  # the public surname, or no surname at all
        answers[("-C", str(tmp_path), "config", "user.name")] = (0, name + "\n", "")
        assert not [t for t in REAL_MACHINE_TERMS(tmp_path) if t.source == "earlier surname"]


def test_short_and_public_terms_are_dropped():
    terms, dropped = cpt.clean_terms([cpt.Term("abc", "x"), cpt.Term("Utkarsh", "x"), cpt.Term(cpt.PUBLIC_EMAIL, "x"),
                                      cpt.Term("Zorbq", "user name", whole=True), cpt.Term("zorbq", "x"),
                                      cpt.Term("ZORBQ", "pod/host id", exact=True), cpt.Term("Q1w2e3", "id", exact=True)])
    assert dropped == 3
    assert [(t.value, t.whole, t.exact) for t in terms] == [("Zorbq", True, False), ("Q1w2e3", False, True)]
    masker = cpt.Masker(terms)
    prefix = "C:/" + "Users/"  # split so that this file holds no absolute path
    assert masker(prefix + "zorbq/x and Utkarsh Lal and Q1w2e3") == prefix + "zo***/x and Utkarsh Lal and Q1****"


def test_no_private_term_is_ever_printed_in_full(tmp_path, capsys, monkeypatch, isolated_git):
    user = "Kwazimodo"
    monkeypatch.setattr(cpt, "machine_terms", lambda repo: [cpt.Term(user, "user name", whole=True)])
    monkeypatch.setenv(cpt.EXTRA_TERMS_ENV, HOOK_TERM)
    case = Case(tmp_path / f"{user}_{HOOK_TERM}", {
        **CLEAN, f"docs/{HOOK_TERM}.md": f"{HOOK_TERM} and {FAKE_POD} at C:{BS}Users{BS}{user}{BS}x\n"})
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    git(case.tree, "init", "-q", "-b", "main")
    identity = ["-c", f"user.name=Someone {EMPLOYER}", "-c", f"user.email={HOOK_TERM.lower()}{AT}corp-mail.net"]
    git(case.tree, *identity, "add", "-A")
    git(case.tree, *identity, "commit", "-q", "-m", f"built by {user} at {EMPLOYER} on {FAKE_HOST}")
    rc, out = case.run(capsys)
    assert rc == 1
    assert "<git commit message>" in out and "commit: author is Someone " in out
    for term in (user, HOOK_TERM, EMPLOYER, FAKE_POD, FAKE_HOST):
        assert term.lower() not in out.lower(), term
    assert cpt.mask(HOOK_TERM) in out and cpt.mask(FAKE_POD) in out


# --------------------------------------------------------------------------- identifiers, secrets, e-mail, money

def test_absolute_paths_and_unpseudonymized_ids(tmp_path, capsys):
    name = "kwertyu"
    files = {**CLEAN,
             "docs/paths.md": "Copy: C:" + BS + "Users" + BS + name + BS + "data\nUnix: /home/" + name
                              + "/data and /Users/" + name + "/x\n",
             "docs/fixture.md": "Example: C:" + BS + "Users" + BS + "someone" + BS + "x, " + BS * 2 + "server" + BS + "share\n",
             "docs/scrubbed.json": json.dumps({"session": "<scratch>" + BS + "merge" + BS + "p1", "home": "<home>/x"}) + "\n",
             "results/raw.jsonl": json.dumps({"execution": {"pod_id": "abcd1234wxyz99", "hostname": "dev-laptop"}}) + "\n",
             "results/report.json": json.dumps({"pod_ids": [PSEUDO_POD, "zzyyxxwwvvuutt"], "pod_id": None}, indent=1) + "\n"}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    shown = cpt.mask(name)
    assert f"FAIL  identifiers   docs/paths.md:1  absolute user path C:{BS}Users{BS}{shown}" in out
    assert f"FAIL  identifiers   docs/paths.md:2  absolute user path /home/{shown}" in out
    assert f"absolute user path /Users/{shown}" in out
    assert "WARN  identifiers   docs/fixture.md:1" in out and "(generic name)" in out
    assert "docs/fixture.md" not in "\n".join(failures(out))
    assert "docs/scrubbed.json" not in out
    assert f'"pod_id" not pseudonymized: 1 distinct ({cpt.mask("abcd1234wxyz99")})' in out
    assert f'"pod_ids" not pseudonymized: 1 distinct ({cpt.mask("zzyyxxwwvvuutt")})' in out
    assert name not in out


def test_secrets_fail_and_test_fixtures_warn(tmp_path, capsys):
    hf_token = "hf_" + "Zq7Xw9Vb3Nm5Lk1Jh8Gf2Ds4Ap6Ty0Rr"
    aws_key = "AKIA" + "Z7Q2W4E6R8T1Y3U5"
    key_block = "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5
    ssh_key = "ssh-" + "ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIQzv8Lw3"
    password = "Xk29" + "fj3LmQ8vPz7rTt1W"
    fixture = "hf_" + "FAKE_token_for_tests_only"
    files = {**CLEAN,
             "docs/leak.md": f"{hf_token}\n{aws_key}\n{key_block}\n{ssh_key}\n",
             "src/conf.py": f'DB_PASSWORD = "{password}"\nHF_TOKEN = "{fixture}"\nsecret = "rpa_" + "x"\n',
             "docs/prose.md": "Never commit a " + "-" * 5 + "BEGIN ... block.\n",
             "src/ok.py": 'token = os.environ.get("HF_TOKEN")\ntokenizer = "Qwen/Qwen2-VL-2B-Instruct"\n'}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    for kind, line in (("Hugging Face token", 1), ("AWS access key id", 2), ("private key block", 3),
                       ("SSH public key", 4)):
        assert f"FAIL  secrets       docs/leak.md:{line}  {kind} " in out, kind
    assert f"FAIL  secrets       src/conf.py:1  credential-like literal {cpt.mask(password)}" in out
    assert f"WARN  secrets       src/conf.py:2  credential-like literal {cpt.mask(fixture)} (looks like a test fixture)" in out
    assert "WARN  secrets       docs/prose.md:1  key-block marker without a key header" in out
    assert "src/ok.py" not in out
    for value in (hf_token, aws_key, password, fixture):
        assert value not in out


def test_emails(tmp_path, capsys):
    third = "jane.roe" + AT + "corp-mail.net"
    files = {**CLEAN, "docs/contact.md": (
        f"Ask {third}, {cpt.PUBLIC_EMAIL}, noreply{AT}anthropic.com or a{AT}example.org. Clone git{AT}github.com:x/y, "
        f"ssh pod9{AT}ssh.runpod.io; ndcg{AT}5 and recall{AT}10 are metrics; numpy{AT}1.26 is a pin.\n")}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    assert [line for line in failures(out) if "emails" in line] == [
        f"FAIL  emails        docs/contact.md:1  e-mail address {cpt.mask('jane.roe')}{AT}corp-mail.net"]
    assert f"SSH target {cpt.mask('git')}{AT}github.com (not a mailbox)" in out
    assert f"SSH target {cpt.mask('pod9')}{AT}ssh.runpod.io (not a mailbox)" in out

    allow = tmp_path / "allow-emails.txt"
    allow.write_text("# copied from an upstream dataset card\n" + third.upper() + "\n", encoding="utf-8")
    rc, out = case.run(capsys, "--allow-emails", str(allow))
    assert rc == 0, out


def test_money_is_checked_in_markdown_only(tmp_path, capsys):
    text = "The pods cost $31.50 in all; the balance was 12 credits. A balanced split.\n"
    case = Case(tmp_path, {**CLEAN, "docs/costs.md": text, "docs/costs.txt": text})
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 0, out
    assert "WARN  money         docs/costs.md:1  dollar amounts: $31.50" in out
    assert "WARN  money         docs/costs.md:1  'balance' within 40 characters of a number" in out
    assert "docs/costs.txt" not in out


# --------------------------------------------------------------------------- OCR tiers, placeholders, pages, PDF, size, notebooks

REGISTRY = textwrap.dedent("""
    from dataclasses import dataclass


    @dataclass(frozen=True)
    class SubsetSpec:
        key: str
        tier: str


    SUBSETS = {s.key: s for s in (SubsetSpec("opensub", "redistributable"), SubsetSpec("closedsub", "loader_only"))}


    def redistributable_subsets():
        return [s for s in SUBSETS.values() if s.tier == "redistributable"]
""")


def ocr_rows(*subsets: str) -> str:
    return "".join(json.dumps({"subset": s, "image_id": f"p{i}", "text": "words"}) + "\n" for i, s in enumerate(subsets))


def test_ocr_rows_must_be_redistributable(tmp_path, capsys):
    files = {**CLEAN, "src/docrobust/data/registry.py": REGISTRY,
             "docs/calibration/ocr_clean.jsonl": ocr_rows("opensub", "closedsub", "closedsub"),
             "docs/calibration/ocr_clean_public.jsonl": ocr_rows("opensub", "opensub")}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    assert "OCR tiers from the registry of the tree" in out
    assert ("FAIL  ocr-tier      docs/calibration/ocr_clean.jsonl:2  OCR text of subset 'closedsub' "
            "(tier loader_only in the registry of the tree) (2 hits)") in out
    assert "ocr_clean_public.jsonl" not in out
    assert len(failures(out)) == 1
    assert not list(case.tree.rglob("*.pyc"))  # the registry probe writes nothing into the tree


def test_ocr_tiers_fall_back_to_the_private_registry(tmp_path, capsys):
    case = Case(tmp_path, {**CLEAN, "data/x_ocr_clean_v2.jsonl": ocr_rows("closedsub")})
    write_files(case.private, {"src/docrobust/data/registry.py": REGISTRY})
    rc, out = case.run(capsys)
    assert rc == 1
    assert "OCR text of subset 'closedsub' (tier loader_only in the registry of the private repo)" in out


def test_placeholders_warn_and_fail_on_release_day(tmp_path, capsys):
    case = Case(tmp_path, {**CLEAN, "CITATION.cff": "doi: <DOI>\nrepository-code: <CODE_REPO_URL>\n"})
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 0, out
    assert "WARN  placeholders  CITATION.cff:1  release placeholder <DOI>" in out
    rc, out = case.run(capsys, "--release-day")
    assert rc == 1
    assert "FAIL  placeholders  CITATION.cff:2  release placeholder <CODE_REPO_URL>" in out


def test_review_pages_are_fail(tmp_path, capsys):
    page = "<html><body>marks</body></html>\n"
    files = {**CLEAN, "docs/review/page.html": page, "docs/x_query_check.html": page,
             "docs/peer_Review.html": page, "docs/explorer/index.html": page}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    for rel in ("docs/review/page.html", "docs/x_query_check.html", "docs/peer_Review.html"):
        assert f"FAIL  review-pages  {rel}  review page" in out
    assert "docs/explorer/index.html" not in out


def test_pdf_metadata(tmp_path, capsys, monkeypatch):
    pypdf = pytest.importorskip("pypdf")

    def pdf(meta):
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=72, height=72)
        if meta is None:
            writer.metadata = None
        else:
            writer.add_metadata(meta)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    monkeypatch.setenv(cpt.EXTRA_TERMS_ENV, HOOK_TERM)
    files = {**CLEAN, "figs/plain.pdf": pdf(None), "figs/tool.pdf": pdf({"/Producer": "SomePlotter 1.0"}),
             "figs/path.pdf": pdf({"/Title": "D:" + BS + "work" + BS + "fig.pdf"}),
             "figs/term.pdf": pdf({"/Author": f"A. {HOOK_TERM}"})}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    assert "figs/plain.pdf" not in out
    assert "WARN  pdf-metadata  figs/tool.pdf  /Producer = SomePlotter 1.0" in out
    assert "WARN  pdf-metadata  figs/path.pdf  /Title holds an absolute path" in out
    assert "FAIL  pdf-metadata  figs/term.pdf  /Author holds a private term" in out
    assert HOOK_TERM.lower() not in out.lower()


def test_size_limit(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cpt, "MAX_FILE_BYTES", 1000)
    case = Case(tmp_path, {**CLEAN, "data/big.bin": b"\x01" * 1001, "data/small.bin": b"\x01" * 1000})
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    assert "FAIL  size          data/big.bin  0.0 MB (limit 0 MB)" in out
    assert "data/small.bin" not in out


def test_notebooks_must_have_no_outputs(tmp_path, capsys):
    def notebook(outputs):
        cells = [{"cell_type": "markdown", "metadata": {}, "source": ["# Demo"]},
                 {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": outputs, "source": ["1 + 1"]}]
        return json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})

    files = {**CLEAN, "examples/clean.ipynb": notebook([]),
             "examples/run.ipynb": notebook([{"output_type": "stream", "name": "stdout", "text": ["2\n"]}])}
    case = Case(tmp_path, files)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    assert "FAIL  notebooks     examples/run.ipynb  1 cell(s) with outputs (cell 2)" in out
    assert "examples/clean.ipynb" not in out


# --------------------------------------------------------------------------- git state

def test_git_one_public_commit_passes(tmp_path, capsys, isolated_git):
    case = Case(tmp_path)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    git(case.tree, "init", "-q", "-b", "main")
    public_git(case.tree, "add", "-A")
    public_git(case.tree, "commit", "-q", "-m", "Degradis v1.0.0")
    public_git(case.tree, "tag", "-a", "v1.0.0", "-m", "Degradis v1.0.0")
    rc, out = case.run(capsys)
    assert rc == 0, out
    assert "git: checked" in out and "git 0/0" in out


def test_git_wrong_identity_second_commit_and_more(tmp_path, capsys, isolated_git):
    case = Case(tmp_path)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    git(case.tree, "init", "-q", "-b", "main")
    public_git(case.tree, "add", "-A")
    public_git(case.tree, "commit", "-q", "-m", "first")
    public_git(case.tree, "tag", "old")
    (case.tree / "README.md").write_text("# Demo, changed\n", encoding="utf-8")
    git(case.tree, "-c", "user.name=Wrong Person", "-c", "user.email=wrong.person" + AT + "corp-mail.net",
        "commit", "-q", "-am", "second", date="2026-10-17T05:30:00+05:30")
    git(case.tree, "remote", "add", "origin", "https://example.com/x.git")  # configuration only, no network
    git(case.tree, "branch", "extra")
    (case.tree / "untracked.txt").write_text("x\n", encoding="utf-8")
    rc, out = case.run(capsys)
    assert rc == 1
    for text in ("2 commits are reachable from the refs (expected exactly 1)",
                 "the commit has a parent",
                 "commit: author is Wrong Person <",
                 "commit: committer is Wrong Person <",
                 "commit: author time zone +0530 (expected +0000)",
                 "commit: committer time zone +0530 (expected +0000)",
                 "remote 'origin' is configured (the public tree must have none)",
                 "tag 'old' does not point at the commit",
                 "branches: extra, main (expected only main)",
                 "git status: ?? untracked.txt"):
        assert text in out, text
    assert "FAIL  git           untracked.txt  in the folder but not in the commit" in out
    assert "FAIL  file-set      untracked.txt  not on the allowlist" in out


def test_git_history_mode_allows_later_public_commits_only(tmp_path, capsys, isolated_git):
    case = Case(tmp_path)
    case.terms.write_text(EMPLOYER + "\n", encoding="utf-8")
    git(case.tree, "init", "-q", "-b", "main")
    public_git(case.tree, "add", "-A")
    public_git(case.tree, "commit", "-q", "-m", "Degradis v1.0.0")
    public_git(case.tree, "tag", "-a", "v1.0.0", "-m", "Degradis v1.0.0")
    case.add({"leaderboard/README.md": "# Leaderboard\n"})
    public_git(case.tree, "add", "-A")
    public_git(case.tree, "commit", "-q", "-m", "Leaderboard")
    rc, out = case.run(capsys)
    assert rc == 1 and "2 commits are reachable from the refs (expected exactly 1)" in out
    rc, out = case.run(capsys, "--history")
    assert rc == 0, out

    (case.tree / "README.md").write_text("# Demo, changed\n", encoding="utf-8")
    git(case.tree, "-c", "user.name=Wrong Person", "-c", "user.email=wrong.person" + AT + "corp-mail.net",
        "commit", "-q", "-am", "third", date="2026-10-17T05:30:00+05:30")
    git(case.tree, "checkout", "-q", "-b", "side", "HEAD~2")
    public_git(case.tree, "commit", "-q", "--allow-empty", "-m", "side")
    git(case.tree, "checkout", "-q", "main")
    public_git(case.tree, "merge", "-q", "--no-ff", "--no-edit", "side")
    git(case.tree, "branch", "-D", "side")
    rc, out = case.run(capsys, "--history")
    assert rc == 1
    for text in ("is a merge (the history must be a straight line)",
                 "commits outside the line of main are reachable from the refs",
                 "author is Wrong Person <",
                 "committer time zone +0530 (expected +0000)"):
        assert text in out, text
    assert "tag 'v1.0.0' does not point" not in out


# --------------------------------------------------------------------------- command line and self-check

def test_usage_errors_exit_2(tmp_path, capsys):
    case = Case(tmp_path)
    assert cpt.main([str(tmp_path / "missing"), "--allowlist", str(case.allowlist),
                     "--private-repo", str(case.private)]) == 2
    assert cpt.main([str(case.tree), "--allowlist", str(tmp_path / "missing.txt"),
                     "--private-repo", str(case.private)]) == 2
    assert cpt.main([str(case.tree), "--allowlist", str(case.allowlist), "--private-repo", str(case.private),
                     "--allow-emails", str(tmp_path / "missing.txt")]) == 2
    assert capsys.readouterr().err.count("error:") == 3


def test_runs_as_a_script():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert proc.returncode == 0
    assert "--private-terms" in proc.stdout and "--release-day" in proc.stdout


def test_the_scanner_and_these_tests_scan_clean(tmp_path, capsys):
    """Both files are meant for the public tree: they must not trip the scanner themselves.

    This file names its made-up terms and ids, so the private terms here are assembled at run time.
    """
    own = ("docs/release/check_public_tree.py", "docs/release/check_links.py", "tests/test_check_public_tree.py")
    case = Case(tmp_path, {**CLEAN, **{rel: (REPO_ROOT / rel).read_bytes() for rel in own}})
    case.terms.write_text("Plo" + "nkville\n", encoding="utf-8")
    row = {"execution": {"pod_id": "zz" + "9x8w7v6u5t4s", "hostname": "9e" + "8d7c6b5a4f3e"}}
    write_files(case.private, {"results/run1/results.jsonl": json.dumps(row) + "\n"})
    rc, out = case.run(capsys)
    assert rc == 0, out
    assert not [line for line in out.splitlines() if line.startswith(("FAIL", "WARN")) and any(r in line for r in own)]
