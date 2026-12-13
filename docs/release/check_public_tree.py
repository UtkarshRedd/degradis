r"""Blocking scan of the public code tree before anything is pushed (release plan, Phase 2 step 12).

Usage::

    python docs/release/check_public_tree.py <tree> [--allowlist docs/release/public_allowlist.txt]
        [--extra FILE] [--private-repo PATH] [--private-terms release_bundle/private_scan_terms.txt]
        [--allow-emails FILE] [--release-day] [--history]

<tree> is the folder that becomes the public repository: normally the fresh one-commit repo that
``build_public_tree.py`` makes from the allowlist, with the cleaned copies swapped in.
``--private-repo`` defaults to the repository this script lives in, and the default paths of
``--allowlist`` and ``--private-terms`` are relative to it. The scan only reads: no network, no
git command that changes anything, nothing written to disk.

Checks (FAIL blocks the push; WARN is for a person to read):

  1. git            only when <tree>/.git exists: exactly one commit, without a parent; author
                    and committer exactly "Utkarsh Lal <utkarsh.lal.official1@gmail.com>", time
                    zone +0000; no remote; the only branch is main; every tag points at that
                    commit and an annotated tag has the same tagger (time zone +0000 too);
                    `git status --porcelain` is empty and the commit holds exactly the files of
                    the folder. With --history (the released repository, updated by
                    docs/release/public_update.py): any number of commits on main in a straight
                    line from one root, each with that identity and time zone; tags may point
                    at any of them.
  2. file-set       every file is on the allowlist (or an --extra list); every listed path is
                    present; symbolic links are FAIL.
  3. private-terms  terms worked out at run time and never stored: (a) the Windows user name,
                    (b) the computer name, (c) the global git e-mail and its local part, (d) the
                    earlier surname (last word of the private repo's git user.name when that is
                    not "Lal"), (e) the lines of --private-terms, e.g. the employer name (one
                    loud WARN when the file is missing), (f) RunPod pod ids and container host
                    names recorded in the private repo: the pod_id / hostname values of its
                    results/ and docs/ JSON files that are not pseudonymized (matrix sidecar
                    folders are skipped for speed; check 4 still catches a raw id in any
                    sidecar that ships). Terms shorter than 4 characters are ignored. Every
                    file and every path is scanned as bytes (UTF-8, and UTF-16 when the file
                    holds NUL bytes): case-insensitive for (a)-(e), exact for (f). (a), (b) and
                    (d) match whole tokens only (no letter or digit right before or after, so
                    a user name that starts the public first name does not hit the public
                    name, while C:\Users\<name>, /c/Users/<name> and C--Users-<name> do hit);
                    the other terms match anywhere except inside a word of the public identity.
  4. identifiers    absolute user paths (C:\Users\<name>, C:/Users/<name>, /c/Users/<name>,
                    C--Users-<name>, /home/<name>, /Users/<name>, UNC shares); generic names
                    such as "someone" or "server" are WARN, and "<home>" / "<scratch>" are the
                    scrubbed forms. Values of "pod_id" / "hostname" in .json / .jsonl files that are not
                    pseudonymized ("pod-" + 8 hex, "pod-container-NN", "dev-laptop").
  5. secrets        Hugging Face, RunPod, AWS, GitHub, Slack, Google and sk- keys, private-key
                    blocks, SSH public keys, and api_key / token / password / secret values
                    assigned as a long literal. Values that look like test fixtures (fake,
                    test, secret, placeholder, example, dummy, redacted) are WARN, and so is a
                    key-block marker without a key header (prose about key blocks).
  6. emails         any address except the public contact, noreply@anthropic.com, the lines of
                    --allow-emails and reserved example domains (name@example.com, *.test).
                    SSH targets (user "git" at GitHub and other git hosts, any user at
                    ssh.runpod.io) are WARN: they are not mailboxes, and a real pod id in one
                    is caught by check 3.
  7. money          .md files only: "$" followed by a digit, and "balance" near a number (WARN).
  8. ocr-tier       files named *ocr_clean*.jsonl: the "subset" of every row must be
                    redistributable in src/docrobust/data/registry.py of the tree (or of the
                    private repo when the tree has none).
  9. placeholders   find_placeholders() of check_links.py on .md .cff .tex .txt .toml .yaml .yml
                    .json files: WARN, FAIL with --release-day.
 10. review-pages   .html files in a review/ folder or named *review* / *query_check*.
 11. pdf-metadata   Author, Creator, Producer and absolute paths in PDF metadata: WARN (FAIL
                    when a value holds a private term). Needs pypdf.
 12. size           any file over 50 MB.
 13. notebooks      .ipynb cells with outputs.

Output: one line per finding (severity, check, file[:line], masked snippet; repeated hits in one
file share a line), FAIL first, then by path; a summary of the counts per check; "RESULT: PASS"
or "RESULT: FAIL". No private term is ever printed in full: every printed line goes through a
mask that keeps the first 2 characters and replaces the rest with asterisks. Hidden test hook:
the environment variable DEGRADIS_SCAN_EXTRA_TERMS adds comma-separated case-insensitive terms.

Exit codes: 0 = no FAIL (WARNs may remain); 1 = at least one FAIL; 2 = usage error, or the scan
could not run. Stdlib only, plus pypdf for check 11.
"""
from __future__ import annotations

import argparse
import bisect
import fnmatch
import importlib.util
import json
import logging
import os
import re
import socket
import subprocess
import sys
import textwrap
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOWLIST = "docs/release/public_allowlist.txt"
DEFAULT_TERMS = "release_bundle/private_scan_terms.txt"
EXTRA_TERMS_ENV = "DEGRADIS_SCAN_EXTRA_TERMS"  # hidden test hook: comma-separated made-up terms

PUBLIC_NAME = "Utkarsh Lal"
PUBLIC_EMAIL = "utkarsh.lal.official1@gmail.com"
PUBLIC_IDENTITY = f"{PUBLIC_NAME} <{PUBLIC_EMAIL}>"
ALLOWED_EMAILS = frozenset({PUBLIC_EMAIL, "noreply@anthropic.com"})
# Words of the public identity: a hit of a free-matching term inside one of these words is the
# public name, not a leak. Printed lines are masked by the same rule.
PUBLIC_WORDS = frozenset(re.findall(r"[a-z0-9]+", PUBLIC_IDENTITY.lower()))
# A derived term equal to one of these is public already and is dropped (e.g. a public git e-mail).
PUBLIC_STRINGS = frozenset({PUBLIC_NAME.lower(), "utkarsh-lal", *ALLOWED_EMAILS, *PUBLIC_WORDS})

MIN_TERM_LEN = 4
MAX_FILE_BYTES = 50_000_000    # GitHub warns above 50 MB
MAX_SCAN_BYTES = 512_000_000   # bigger files are reported, not read
SHOW_MAX = 20                  # cap on repeated git findings

CHECKS = ("git", "file-set", "private-terms", "identifiers", "secrets", "emails", "money",
          "ocr-tier", "placeholders", "review-pages", "pdf-metadata", "size", "notebooks")
PLACEHOLDER_SUFFIXES = frozenset({".md", ".cff", ".tex", ".txt", ".toml", ".yaml", ".yml", ".json"})

PSEUDONYM_RE = re.compile(r"pod-[0-9a-f]{8}|pod-container-\d+|dev-laptop")
NOT_AN_ID = frozenset({"localhost", "unknown", "none", "null", "local", "host", "container", "laptop"})
ID_SHAPE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{3,63}")  # pod ids and host names; no dots
ID_PAIR_RE = re.compile(r'"(pod_id|hostname)"\s*:\s*"((?:[^"\\\n]|\\.)*)"')
ID_LIST_RE = re.compile(r'"(pod_ids|hostnames)"\s*:\s*\[([^\]]*)\]')
JSON_STR_RE = re.compile(r'"((?:[^"\\\n]|\\.)*)"')

# Patterns that begin with a lookbehind are slow on big files, so each comes with lower-case
# anchors (literals every match contains) and the distance a match can start before its anchor;
# only small windows around the anchors are searched (see near()).
_NAME = r"(?P<name>[^\\/\s\"'`<>|:*?{}$%,;()\[\]]+)"
USER_PATH_RES = (
    (re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\+|/+)Users(?:\\+|/+)" + _NAME, re.I), ("users",), 16),
    (re.compile(r"(?<![A-Za-z0-9._~%+-])(?:/mnt)?/[A-Za-z]/Users/" + _NAME), ("/users/",), 8),
    (re.compile(r"(?<![A-Za-z0-9._~%+-])/(?:home|Users)/" + _NAME), ("/home/", "/users/"), 1),
    (re.compile(r"(?<![A-Za-z0-9])[A-Za-z]--Users-(?P<name>[A-Za-z0-9._]+)"), ("--users-",), 2),
    (re.compile(r"(?<![\\A-Za-z0-9:])(?<!<home>)(?<!<scratch>)(?:\\\\){1,2}"
                r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]{0,62})(?:\\){1,2}[A-Za-z0-9._$-]+"), ("\\\\",), 1),
)
GENERIC_USER_NAMES = frozenset({  # user and UNC server names used in docs and test fixtures
    "someone", "user", "username", "name", "you", "yourname", "your_name", "me", "example", "foo",
    "bar", "alice", "bob", "runner", "jovyan", "public", "default", "shared", "all users", "x", "xxx",
    "server", "host", "fileserver", "attacker", "evil",
})
ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
                         r"|(?<![A-Za-z0-9.~-])/(?:home|Users|root|tmp|var|mnt|opt|srv|workspace|private)/")

FIXTURE_WORDS = ("fake", "test", "secret", "placeholder", "example", "dummy", "redacted", "xxxx")
KEY_BLOCK = "-" * 5 + "BEGIN "  # built at run time, so this file holds no key-block marker itself
KEY_BLOCK_RE = re.compile(re.escape(KEY_BLOCK) + r"[A-Z0-9 ]{3,}-----")
TOKEN_RES = (
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}"), ("hf_",)),
    ("RunPod API key", re.compile(r"(?<![A-Za-z0-9_])rpa_[A-Za-z0-9]{20,}"), ("rpa_",)),
    ("AWS access key id", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Za-z])"), ("akia",)),
    ("GitHub token", re.compile(r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})"),
     ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_")),
    ("sk- API key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}"), ("sk-",)),
    ("Slack token", re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}"), ("xox",)),
    ("Google API key", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{35}"), ("aiza",)),
    ("private key block", KEY_BLOCK_RE, (KEY_BLOCK.lower(),)),
    ("SSH public key", re.compile(r"(?:ssh-(?:ed25519|rsa|dss)|ecdsa-sha2-nistp\d{3}) AAAA[0-9A-Za-z+/]{8,}"),
     ("ssh-", "ecdsa-")),
)
ASSIGN_RE = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?key|secret[_-]?key|client[_-]?secret|secret|token|passw(?:or)?d|pwd)"
    r"[\"']?[ \t]*[:=][ \t]*(?P<q>[\"'])?(?P<value>[A-Za-z0-9_\-+/=.~]{16,})")
ASSIGN_ANCHORS = ("key", "token", "secret", "passw", "pwd")
BEARER_RE = re.compile(r"\bBearer[ \t]+(?P<q>)(?P<value>[A-Za-z0-9_\-+/=.~]{20,})")

# e-mail: the domain is matched from the "@" (a fast literal start), the local part is read backwards
DOMAIN_RE = re.compile(r"@(?P<domain>(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24})(?![A-Za-z0-9-])")
LOCAL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._%+-")
EXAMPLE_DOMAIN_RE = re.compile(r"(?:.+\.)?example\.(?:com|org|net)|.+\.(?:example|test|invalid|localhost)")
GIT_HOSTS = frozenset({"github.com", "gitlab.com", "bitbucket.org", "hf.co", "huggingface.co"})
SSH_HOSTS = frozenset({"ssh.runpod.io"})
DOLLAR_RE = re.compile(r"\$\d[\d,.]*")
BALANCE_RE = re.compile(r"\bbalances?\b", re.I)

IDENT_RE = re.compile(r"(?P<role>author|committer|tagger) (?P<name>.*) <(?P<email>[^>]*)> -?\d+ (?P<tz>[+-]\d{4})")
# Environment variables that would point git at another repository than <tree>.
GIT_LOCATION_VARS = frozenset({"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                               "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE",
                               "GIT_CEILING_DIRECTORIES", "GIT_DISCOVERY_ACROSS_FILESYSTEM"})

# Runs in a subprocess (python -I -B: no .pyc is written into the scanned tree): load the registry
# file by path (no package import, so no numpy or PIL needed).
TIER_PROBE = textwrap.dedent("""
    import importlib.util, json, sys
    sys.dont_write_bytecode = True
    sys.path.insert(0, sys.argv[1])
    spec = importlib.util.spec_from_file_location("_degradis_registry_probe", sys.argv[2])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    print(json.dumps({"tiers": {key: s.tier for key, s in mod.SUBSETS.items()},
                      "redistributable": sorted(s.key for s in mod.redistributable_subsets())}))
""")


# --------------------------------------------------------------------------- terms and masking

@dataclass(frozen=True)
class Term:
    value: str
    source: str
    exact: bool = False  # case-sensitive (pod ids, container host names)
    whole: bool = False  # whole tokens only (user name, computer name, earlier surname)


def mask(value: str) -> str:
    """First 2 characters, then asterisks: the only form in which a private value is printed."""
    return value[:2] + "*" * max(len(value) - 2, 2)


def _word_around(text: str, start: int, end: int) -> str:
    """The ASCII word that contains text[start:end], lower case."""
    while start > 0 and text[start - 1].isascii() and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isascii() and text[end].isalnum():
        end += 1
    return text[start:end].lower()


def _alnum_at(buf: bytes, i: int, width: int, little: bool) -> bool:
    """True when the character at byte i is an ASCII letter or digit (width 2 = UTF-16 LE / BE)."""
    if i < 0 or i + width > len(buf):
        return False
    if width == 1:
        return buf[i:i + 1].isalnum()
    ch, zero = (buf[i:i + 1], buf[i + 1:i + 2]) if little else (buf[i + 1:i + 2], buf[i:i + 1])
    return zero == b"\x00" and ch.isalnum()


def _word_bytes(buf: bytes, start: int, end: int, width: int, little: bool) -> str:
    """The ASCII word that contains buf[start:end], lower case."""
    while _alnum_at(buf, start - width, width, little):
        start -= width
    while _alnum_at(buf, end, width, little):
        end += width
    word = buf[start:end] if width == 1 else (buf[start:end:2] if little else buf[start + 1:end:2])
    return word.decode("ascii", "replace").lower()


class Masker:
    """Replaces every private term in a printed line by its masked form (anywhere, not only whole tokens)."""

    def __init__(self, terms: list[Term]):
        ci = sorted({t.value for t in terms if not t.exact}, key=len, reverse=True)
        ex = sorted({t.value for t in terms if t.exact}, key=len, reverse=True)
        self._res = [re.compile("|".join(map(re.escape, group)), flags)
                     for group, flags in ((ci, re.I), (ex, 0)) if group]

    def __call__(self, text: str) -> str:
        for rx in self._res:
            text = rx.sub(self._sub, text)
        return text

    @staticmethod
    def _sub(m: re.Match) -> str:
        if _word_around(m.string, m.start(), m.end()) in PUBLIC_WORDS:
            return m.group(0)
        return mask(m.group(0))


class TermScanner:
    """Finds private terms in raw bytes: UTF-8 always, UTF-16 (LE and BE) when the data has a NUL byte."""

    def __init__(self, terms: list[Term]):
        self.needles = []
        for t in terms:
            value = t.value if t.exact else t.value.lower()
            for enc, width, little in (("utf-8", 1, True), ("utf-16-le", 2, True), ("utf-16-be", 2, False)):
                self.needles.append((t, value.encode(enc), width, little))

    def scan(self, data: bytes) -> list[tuple[int, int, Term]]:
        """(start, end, term) of every hit; where hits overlap, the longest one is kept."""
        low = data.lower()
        wide = b"\x00" in data
        hits = []
        for term, needle, width, little in self.needles:
            if width == 2 and not wide:
                continue
            buf = data if term.exact else low
            i = buf.find(needle)
            while i >= 0:
                j = i + len(needle)
                if term.whole:
                    hit = not _alnum_at(low, i - width, width, little) and not _alnum_at(low, j, width, little)
                else:
                    hit = _word_bytes(low, i, j, width, little) not in PUBLIC_WORDS
                if hit:
                    hits.append((i, j, term))
                i = buf.find(needle, j)
        hits.sort(key=lambda h: (h[0], h[0] - h[1]))
        kept, end = [], -1
        for hit in hits:
            if hit[0] >= end:
                kept.append(hit)
                end = hit[1]
        return kept


def run_git(args: list[str]) -> tuple[int, str, str]:
    """(exit code, stdout, stderr) of one read-only git command."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_LOCATION_VARS}
    try:
        proc = subprocess.run(["git", *args], capture_output=True, env=env, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", type(exc).__name__
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace")


def machine_terms(private_repo: Path) -> list[Term]:
    """(a)-(d): user name, computer name, global git e-mail (and local part), earlier surname."""
    terms = []
    try:
        home = Path.home().name
    except RuntimeError:
        home = ""
    for value in (os.environ.get("USERNAME"), os.environ.get("USER"), home):
        if value:
            terms.append(Term(value, "user name", whole=True))
    try:
        host = socket.gethostname()
    except OSError:
        host = ""
    for value in (host, os.environ.get("COMPUTERNAME")):
        if value:
            terms.append(Term(value, "computer name", whole=True))
            if "." in value:
                terms.append(Term(value.split(".")[0], "computer name", whole=True))
    rc, out, _ = run_git(["config", "--global", "user.email"])
    email = out.strip() if rc == 0 else ""
    if email:
        terms.append(Term(email, "global git e-mail"))
        if "@" in email:
            terms.append(Term(email.split("@")[0], "global git e-mail"))
    rc, out, _ = run_git(["-C", str(private_repo), "config", "user.name"])
    words = out.split() if rc == 0 else []
    if len(words) > 1 and words[-1].lower() != "lal":
        terms.append(Term(words[-1], "earlier surname", whole=True))
    return terms


def env_terms() -> list[Term]:
    """The test hook: made-up terms from DEGRADIS_SCAN_EXTRA_TERMS."""
    raw = os.environ.get(EXTRA_TERMS_ENV, "")
    return [Term(v.strip(), "extra terms (test hook)") for v in re.split(r"[,\n]", raw) if v.strip()]


def read_list(path: Path) -> list[str]:
    """Entries of a list file: CR stripped, blank lines and '#' comments ignored."""
    out = []
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").split("\n"):
        line = raw.replace("\r", "").strip()
        if line and not line.startswith("#"):
            out.append(line[2:] if line.startswith("./") else line)
    return out


def iter_id_values(text: str):
    """(offset, key, value) of every string value of pod_id / hostname (and pod_ids / hostnames lists)."""
    for m in ID_PAIR_RE.finditer(text):
        yield m.start(2), m.group(1), m.group(2)
    for m in ID_LIST_RE.finditer(text):
        for s in JSON_STR_RE.finditer(m.group(2)):
            yield m.start(2) + s.start(1), m.group(1), s.group(1)


def store_terms(private_repo: Path) -> tuple[list[Term], int]:
    """(f): raw pod ids and container host names in the private repo's results/ and docs/ JSON files.

    .jsonl files are streamed line by line (stores can be 100+ MB) and only lines that name one of
    the keys are parsed. Folders named ``matrices`` (11k+ sidecars that repeat the stores' ids)
    are skipped for speed. Returns the terms and the number of JSON files read.
    """
    keys = (b'"pod_id"', b'"hostname"', b'"pod_ids"', b'"hostnames"')
    values: set[str] = set()
    n_files = 0
    for top in ("results", "docs"):
        for dirpath, dirnames, filenames in os.walk(private_repo / top):
            dirnames[:] = [d for d in dirnames if d != "matrices"]
            for fn in filenames:
                if not fn.endswith((".json", ".jsonl")):
                    continue
                n_files += 1
                path = Path(dirpath) / fn
                try:
                    if fn.endswith(".jsonl"):
                        with open(path, "rb") as fh:
                            for raw in fh:
                                if any(k in raw for k in keys):
                                    values.update(v for _, _, v in iter_id_values(raw.decode("utf-8", "replace")))
                    else:
                        data = path.read_bytes()
                        if any(k in data for k in keys):
                            values.update(v for _, _, v in iter_id_values(data.decode("utf-8", "replace")))
                except OSError:
                    continue
    terms = [Term(v, "pod/host id", exact=True) for v in sorted(values)
             if ID_SHAPE_RE.fullmatch(v) and not PSEUDONYM_RE.fullmatch(v) and v.lower() not in NOT_AN_ID]
    return terms, n_files


def clean_terms(terms: list[Term]) -> tuple[list[Term], int]:
    """Drop short and public terms and duplicates (the first of equal values wins; a case-insensitive
    term covers an exact one)."""
    dropped = 0
    ci: dict[str, Term] = {}
    exact: dict[str, Term] = {}
    for t in terms:
        value = t.value.strip()
        if len(value) < MIN_TERM_LEN or value.lower() in PUBLIC_STRINGS:
            dropped += 1
        elif t.exact:
            exact.setdefault(value, Term(value, t.source, exact=True))
        else:
            ci.setdefault(value.lower(), Term(value, t.source, whole=t.whole))
    out = list(ci.values()) + [t for v, t in exact.items() if v.lower() not in ci]
    return out, dropped


# --------------------------------------------------------------------------- findings

@dataclass
class Finding:
    severity: str          # "FAIL" or "WARN"
    check: str
    path: str              # tree-relative, "/" separators (or a <label>)
    text: str
    line: int | None = None
    offset: bool = False   # line holds a byte offset (binary file)
    count: int = 1

    def location(self) -> str:
        if self.line is None:
            return self.path
        return f"{self.path}@0x{self.line:x}" if self.offset else f"{self.path}:{self.line}"


class Report:
    def __init__(self):
        self.findings: list[Finding] = []
        self.banners: list[str] = []      # loud WARN lines, printed once above the summary
        self.skipped: dict[str, str] = {}
        self._merged: dict[tuple, Finding] = {}

    def add(self, severity: str, check: str, path: str, text: str, line: int | None = None, *,
            offset: bool = False, count: int = 1, key=None) -> None:
        """Record a finding; hits with the same ``key`` in one file add up on one line."""
        if key is not None:
            merged = self._merged.get((severity, check, path, key))
            if merged is not None:
                merged.count += count
                return
        finding = Finding(severity, check, path, text, line, offset, count)
        self.findings.append(finding)
        if key is not None:
            self._merged[(severity, check, path, key)] = finding


class Lines:
    """Line numbers for offsets into one text (index built on first use; None for binary files)."""

    def __init__(self, text: str, binary: bool = False):
        self.text, self.binary, self._starts = text, binary, None

    def at(self, pos: int) -> int | None:
        if self.binary:
            return None
        if self._starts is None:
            self._starts = [m.end() for m in re.finditer("\n", self.text)]
        return bisect.bisect_right(self._starts, pos) + 1


def near(rx: re.Pattern, text: str, low: str, anchors: tuple[str, ...], back: int = 1, ahead: int = 400):
    """Matches of ``rx`` close to an anchor (a lower-case literal that every match contains).

    Searching small windows around the anchors instead of the whole text keeps the patterns that
    begin with a lookbehind fast on big files; a lookbehind still sees the text before a window.
    """
    if len(low) != len(text):  # lower() changed the length (rare Unicode): search everything
        yield from rx.finditer(text)
        return
    spans = []
    for anchor in anchors:
        i = low.find(anchor)
        while i >= 0:
            spans.append((max(0, i - back), i + len(anchor) + ahead))
            i = low.find(anchor, i + 1)
    windows: list[list[int]] = []
    for s, e in sorted(spans):
        if windows and s <= windows[-1][1]:
            windows[-1][1] = max(windows[-1][1], e)
        else:
            windows.append([s, e])
    for s, e in windows:
        yield from rx.finditer(text, s, min(e, len(text)))


def _clip(text: str, n: int = 80) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
    return text if len(text) <= n else text[:n] + "..."


def _examples(values, n: int = 3) -> str:
    values = sorted(values)
    return ", ".join(values[:n]) + (", ..." if len(values) > n else "")


# --------------------------------------------------------------------------- content checks

def check_private_terms(rel: str, data: bytes, binary: bool, scanner: TermScanner, report: Report) -> None:
    groups: dict[str, list] = {}  # one line per term; pod/host ids share one line per file
    for start, _end, term in scanner.scan(data):
        key = term.source if term.exact else term.value.lower()
        group = groups.setdefault(key, [start, 0, set(), term])
        group[1] += 1
        group[2].add(term.value)
    for pos, count, values, term in groups.values():
        line = pos if binary else data.count(b"\n", 0, pos) + 1
        if term.exact:
            text = f"{term.source}: {len(values)} distinct ({_examples(mask(v) for v in values)})"
        else:
            text = f"{term.source}: {mask(term.value)}"
        report.add("FAIL", "private-terms", rel, text, line, offset=binary, count=count)


def check_paths(rel: str, text: str, low: str, lines: Lines, report: Report) -> None:
    for rx, anchors, back in USER_PATH_RES:
        for m in near(rx, text, low, anchors, back):
            name = m.group("name")
            generic = name.lower() in GENERIC_USER_NAMES
            shown = m.group(0)[:m.start("name") - m.start()] + mask(name)
            report.add("WARN" if generic else "FAIL", "identifiers", rel,
                       f"absolute user path {shown}" + (" (generic name)" if generic else ""),
                       lines.at(m.start()), key=("path", m.group(0)[:m.end("name") - m.start()].lower()))


def check_json_ids(rel: str, text: str, lines: Lines, report: Report) -> None:
    if "pod_id" not in text and "hostname" not in text:
        return
    bad: dict[str, list] = {}
    for pos, key, value in iter_id_values(text):
        if value and not PSEUDONYM_RE.fullmatch(value):
            group = bad.setdefault(key, [pos, 0, set()])
            group[1] += 1
            group[2].add(value)
    for key, (pos, count, values) in sorted(bad.items()):
        report.add("FAIL", "identifiers", rel,
                   f'"{key}" not pseudonymized: {len(values)} distinct ({_examples(mask(v) for v in values)})',
                   lines.at(pos), count=count)


def classify_secret(value: str) -> str | None:
    """FAIL for a value that looks like a real secret, WARN for a test fixture, None otherwise."""
    low = value.lower()
    if any(w in low for w in FIXTURE_WORDS):
        return "WARN"
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", value) or re.fullmatch(r"[a-z_][a-z0-9_.]*", value):
        return None  # an environment-variable name, an identifier or a dotted module path
    has_alpha = any(c.isalpha() for c in value)
    has_digit = any(c.isdigit() for c in value)
    mixed = any(c.isupper() for c in value) and any(c.islower() for c in value)
    return "FAIL" if has_alpha and (has_digit or mixed) else None


def check_secrets(rel: str, text: str, low: str, lines: Lines, report: Report) -> None:
    for kind, rx, anchors in TOKEN_RES:
        for m in near(rx, text, low, anchors):
            value = m.group(0)
            severity = "WARN" if any(w in value.lower() for w in FIXTURE_WORDS) else "FAIL"
            note = " (looks like a test fixture)" if severity == "WARN" else ""
            report.add(severity, "secrets", rel, f"{kind} {mask(value)}{note}", lines.at(m.start()), key=value)
    if KEY_BLOCK in text:
        for m in re.finditer(re.escape(KEY_BLOCK), text):
            if not KEY_BLOCK_RE.match(text, m.start()):
                report.add("WARN", "secrets", rel, "key-block marker without a key header",
                           lines.at(m.start()), key="key-block mention")
    for rx, anchors, back in ((ASSIGN_RE, ASSIGN_ANCHORS, 8), (BEARER_RE, ("bearer",), 1)):
        for m in near(rx, text, low, anchors, back):
            value, quote = m.group("value"), m.group("q")
            after = text[m.end("value"):m.end("value") + 1]
            if quote:
                whole_literal = after == quote
            else:
                whole_literal = after in ("", "\n", "\r", " ", "\t", "#", ",", ";", "&")
            if not whole_literal:
                continue  # the literal goes on (or is code: a call, an attribute, an index)
            severity = classify_secret(value)
            if severity:
                note = " (looks like a test fixture)" if severity == "WARN" else ""
                report.add(severity, "secrets", rel, f"credential-like literal {mask(value)}{note}",
                           lines.at(m.start()), key=value)


def iter_emails(text: str):
    """(offset, local part, domain) of every e-mail-shaped string."""
    for m in DOMAIN_RE.finditer(text):
        at = i = m.start()
        while i > 0 and text[i - 1] in LOCAL_CHARS and at - i < 64:
            i -= 1
        if i == at or (i > 0 and text[i - 1] in LOCAL_CHARS):
            continue  # no local part, or one longer than 64 characters
        yield i, text[i:at], m.group("domain")


def check_emails(rel: str, text: str, lines: Lines, report: Report, allowed: set[str]) -> None:
    if "@" not in text:
        return
    for pos, local, domain in iter_emails(text):
        address, dom = f"{local}@{domain}".lower(), domain.lower()
        if address in allowed or EXAMPLE_DOMAIN_RE.fullmatch(dom):
            continue
        shown = f"{mask(local)}@{domain}"
        if (local.lower() == "git" and dom in GIT_HOSTS) or dom in SSH_HOSTS:
            report.add("WARN", "emails", rel, f"SSH target {shown} (not a mailbox)", lines.at(pos), key=address)
        else:
            report.add("FAIL", "emails", rel, f"e-mail address {shown}", lines.at(pos), key=address)


def check_money(rel: str, text: str, low: str, lines: Lines, report: Report) -> None:
    amounts = [(m.start(), m.group(0)) for m in DOLLAR_RE.finditer(text)]
    if amounts:
        report.add("WARN", "money", rel, f"dollar amounts: {_examples({a for _, a in amounts})}",
                   lines.at(amounts[0][0]), count=len(amounts))
    near_number = []
    for m in near(BALANCE_RE, text, low, ("balance",)):
        lo = max(text.rfind("\n", 0, m.start()) + 1, m.start() - 40)
        hi = text.find("\n", m.end())
        hi = min(len(text) if hi < 0 else hi, m.end() + 40)
        if re.search(r"\d", text[lo:hi]):
            near_number.append(m.start())
    if near_number:
        report.add("WARN", "money", rel, "'balance' within 40 characters of a number",
                   lines.at(near_number[0]), count=len(near_number))


def load_tiers(tree: Path, private_repo: Path):
    """(redistributable keys, tier per key, where from), or an error message."""
    for root, label in ((tree, "the tree"), (private_repo, "the private repo")):
        registry = root / "src" / "docrobust" / "data" / "registry.py"
        if not registry.is_file():
            continue
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", "-c", TIER_PROBE, str(root / "src"), str(registry)],
                                  capture_output=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            return f"the registry of {label} could not be loaded ({type(exc).__name__})"
        try:
            data = json.loads(proc.stdout.decode("utf-8"))
            return set(data["redistributable"]), dict(data["tiers"]), label
        except (ValueError, KeyError, TypeError):
            tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
            return f"the registry of {label} could not be loaded ({_clip(' '.join(tail)) or 'no output'})"
    return "no src/docrobust/data/registry.py in the tree or in the private repo"


def check_ocr(rel: str, text: str, report: Report, tiers) -> None:
    if isinstance(tiers, str):
        report.add("FAIL", "ocr-tier", rel, f"cannot check the OCR rows: {tiers}")
        return
    redistributable, tier_of, source = tiers
    bad: dict[tuple, list] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            key: tuple = ("not valid JSON",)
        else:
            subset = row.get("subset") if isinstance(row, dict) else None
            if subset in redistributable:
                continue
            key = ("subset", subset)
        group = bad.setdefault(key, [lineno, 0])
        group[1] += 1
    for key, (first, count) in bad.items():
        if key[0] != "subset":
            message = "row is not valid JSON"
        elif key[1] is None:
            message = "row without a 'subset' field"
        else:
            tier = tier_of.get(key[1], "not in the registry")
            message = f"OCR text of subset '{key[1]}' (tier {tier} in the registry of {source})"
        report.add("FAIL", "ocr-tier", rel, message, first, count=count)


def load_find_placeholders():
    """find_placeholders() from check_links.py next to this file, or an error message."""
    path = Path(__file__).resolve().with_name("check_links.py")
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ written next to it
    try:
        spec = importlib.util.spec_from_file_location("_degradis_check_links", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.find_placeholders
    except Exception as exc:  # noqa: BLE001
        return f"cannot import find_placeholders from {path.name} ({type(exc).__name__})"
    finally:
        sys.dont_write_bytecode = keep


def is_review_page(rel: str) -> bool:
    low = rel.lower()
    name = low.rsplit("/", 1)[-1]
    return name.endswith((".html", ".htm")) and ("/review/" in "/" + low or "review" in name or "query_check" in name)


def check_pdf(rel: str, path: Path, report: Report, scanner: TermScanner) -> None:
    try:
        from pypdf import PdfReader
    except ImportError:
        report.add("WARN", "pdf-metadata", rel, "pypdf is not installed: PDF metadata not checked")
        return
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        reader = PdfReader(str(path))
        info = reader.metadata
        items = [(str(k), str(info[k])) for k in info] if info else []
        root = reader.trailer.get("/Root")
        xmp = root.get_object().get("/Metadata") if root is not None else None
        if xmp is not None:
            items.append(("XMP", xmp.get_object().get_data().decode("utf-8", "replace")))
    except Exception as exc:  # noqa: BLE001
        report.add("WARN", "pdf-metadata", rel, f"cannot read the PDF metadata ({type(exc).__name__})")
        return
    for key, value in items:
        if scanner.scan(value.encode("utf-8")):
            report.add("FAIL", "pdf-metadata", rel, f"{key} holds a private term")
        elif ABS_PATH_RE.search(value):
            report.add("WARN", "pdf-metadata", rel, f"{key} holds an absolute path")
        elif key in ("/Author", "/Creator", "/Producer") and value.strip():
            report.add("WARN", "pdf-metadata", rel, f"{key} = {_clip(value, 60)}")
        elif key == "XMP":
            report.add("WARN", "pdf-metadata", rel, "XMP metadata stream present")


def check_notebook(rel: str, text: str, report: Report) -> None:
    try:
        nb = json.loads(text)
    except ValueError:
        report.add("FAIL", "notebooks", rel, "not valid JSON: the outputs cannot be checked")
        return
    cells = nb.get("cells", []) if isinstance(nb, dict) else []
    with_output = [i for i, cell in enumerate(cells, 1) if isinstance(cell, dict) and cell.get("outputs")]
    if with_output:
        report.add("FAIL", "notebooks", rel,
                   f"{len(with_output)} cell(s) with outputs (cell {_examples(map(str, with_output), 5)})")


# --------------------------------------------------------------------------- git and the file set

def _check_identity(header: str, roles: tuple[str, ...], what: str, fail) -> None:
    found = {}
    for line in header.splitlines():
        m = IDENT_RE.fullmatch(line)
        if m:
            found[m["role"]] = m
    for role in roles:
        m = found.get(role)
        if m is None:
            fail(f"{what}: no {role} line")
            continue
        ident = f"{m['name']} <{m['email']}>"
        if ident != PUBLIC_IDENTITY:
            fail(f"{what}: {role} is {ident} (expected {PUBLIC_IDENTITY})")
        if m["tz"] != "+0000":
            fail(f"{what}: {role} time zone {m['tz']} (expected +0000)")


def check_git(tree: Path, present: set[str], report: Report, scan_text, history: bool = False) -> None:
    """history=False: the fresh release repo (one parentless commit). history=True: the released repo with
    later commits on main: a straight line from one root commit, every commit by the public identity in UTC;
    tags may point at any commit of that line."""
    def git(*args: str) -> tuple[int, str, str]:
        return run_git(["-C", str(tree), *args])

    def fail(text: str, path: str = "<git>") -> None:
        report.add("FAIL", "git", path, text)

    rc, out, err = git("rev-parse", "--verify", "-q", "HEAD^{commit}")
    head = out.strip()
    if rc != 0 or not head:
        fail(f"no commit at HEAD ({_clip(err) or 'empty repository'})")
        return
    _, out, _ = git("rev-list", "--all")
    commits = out.split()
    if not history and commits != [head]:
        fail(f"{len(commits)} commits are reachable from the refs (expected exactly 1)")
    if history:
        _, out, _ = git("rev-list", "--first-parent", "HEAD")
        if sorted(out.split()) != sorted(commits):
            fail("commits outside the line of main are reachable from the refs")
    roots = 0
    for sha in commits if history else [head]:
        _, raw, _ = git("cat-file", "commit", sha)
        header, _, message = raw.partition("\n\n")
        parents = [line for line in header.splitlines() if line.startswith("parent ")]
        what = f"commit {sha[:7]}" if history else "commit"
        if not history and parents:
            fail("the commit has a parent")
        if history and len(parents) > 1:
            fail(f"{what} is a merge (the history must be a straight line)")
        roots += not parents
        _check_identity(header, ("author", "committer"), what, fail)
        if any(line.startswith("gpgsig") for line in header.splitlines()):
            report.add("WARN", "git", "<git>", f"{what} is signed: the signature names the signing key")
        scan_text(f"<git {what} message>" if history else "<git commit message>", message)
    if history and roots != 1:
        fail(f"{roots} root commits (expected exactly 1)")

    _, out, _ = git("remote")
    for name in out.split():
        fail(f"remote '{name}' is configured (the public tree must have none)")
    _, out, _ = git("for-each-ref", "--format=%(refname)%09%(objecttype)%09%(objectname)%09%(*objectname)")
    branches = []
    for line in out.splitlines():
        ref, otype, oid, peeled = (line.split("\t") + ["", "", ""])[:4]
        if ref.startswith("refs/heads/"):
            branches.append(ref[len("refs/heads/"):])
        elif ref.startswith("refs/tags/"):
            tag = ref[len("refs/tags/"):]
            target = peeled if otype == "tag" else oid
            if (target not in commits) if history else (target != head):
                fail(f"tag '{tag}' does not point at " + ("a commit of main" if history else "the commit"))
            if otype == "tag":
                _, raw_tag, _ = git("cat-file", "tag", oid)
                tag_header, _, tag_message = raw_tag.partition("\n\n")
                _check_identity(tag_header, ("tagger",), f"tag '{tag}'", fail)
                scan_text(f"<git tag {tag} message>", tag_message)
        else:
            fail(f"unexpected ref {ref}")
    if branches != ["main"]:
        fail(f"branches: {', '.join(branches) or 'none'} (expected only main)")
    _, out, _ = git("symbolic-ref", "-q", "HEAD")
    if out.strip() != "refs/heads/main":
        fail("HEAD is not on the branch main")

    rc, out, err = git("status", "--porcelain", "--untracked-files=all")
    if rc != 0:
        fail(f"git status failed ({_clip(err)})")
    entries = [e for e in out.splitlines() if e.strip()]
    for entry in entries[:SHOW_MAX]:
        fail(f"git status: {_clip(entry)}")
    if len(entries) > SHOW_MAX:
        fail(f"git status: {len(entries) - SHOW_MAX} more entries")
    _, out, _ = git("ls-tree", "-r", "-z", "--name-only", "HEAD")
    committed = {p for p in out.split("\0") if p}
    for rel in sorted(present - committed)[:SHOW_MAX]:
        fail("in the folder but not in the commit", rel)
    for rel in sorted(committed - present)[:SHOW_MAX]:
        fail("in the commit but not in the folder", rel)


def walk_tree(tree: Path) -> tuple[list[str], list[str]]:
    """(regular files, symbolic links) under tree, '/'-separated, without the top-level .git."""
    files, links = [], []
    for dirpath, dirnames, filenames in os.walk(tree):
        here = Path(dirpath)
        rel_dir = here.relative_to(tree).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        for d in list(dirnames):
            if prefix == "" and d == ".git":
                dirnames.remove(d)
            elif os.path.islink(here / d):
                links.append(prefix + d)
                dirnames.remove(d)
        for f in filenames:
            if prefix == "" and f == ".git":
                continue  # a .git file (worktree link) is git's, not content
            (links if os.path.islink(here / f) else files).append(prefix + f)
    return sorted(files), sorted(links)


# --------------------------------------------------------------------------- driver

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="check_public_tree.py", description=__doc__.splitlines()[0])
    ap.add_argument("tree", type=Path, help="the folder that becomes the public repository")
    ap.add_argument("--allowlist", type=Path, default=None,
                    help=f"path-exact allowlist (default: <private repo>/{DEFAULT_ALLOWLIST})")
    ap.add_argument("--extra", type=Path, action="append", default=[], metavar="FILE",
                    help="more allowed paths, one per line (repeatable)")
    ap.add_argument("--private-repo", type=Path, default=None,
                    help="the private repository (default: the one this script lives in)")
    ap.add_argument("--private-terms", type=Path, default=None,
                    help=f"private terms, one per line (default: <private repo>/{DEFAULT_TERMS})")
    ap.add_argument("--allow-emails", type=Path, default=None, metavar="FILE",
                    help="more allowed e-mail addresses, one per line")
    ap.add_argument("--release-day", action="store_true", help="release placeholders are FAIL, not WARN")
    ap.add_argument("--history", action="store_true",
                    help="the released repository: later commits on main are allowed (a straight line from one root, "
                         "every commit by the public identity in UTC); tags may point at any of them")
    return ap.parse_args(argv)


def _safe_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass


def scan(tree: Path, allowlist: Path, args: argparse.Namespace, private_repo: Path, terms_file: Path,
         base_terms: list[Term], state: dict) -> int:
    report = Report()

    # 3. private terms first: every printed line is masked with them
    file_terms = []
    if terms_file.is_file():
        file_terms = [Term(v, "private-terms file") for v in read_list(terms_file)]
    ids, n_json = store_terms(private_repo)
    terms, dropped = clean_terms(base_terms + file_terms + ids)
    masker = state["masker"] = Masker(terms)
    scanner = TermScanner(terms)
    if not terms_file.is_file():
        report.banners.append(f"private-terms file {terms_file} not found: the EMPLOYER-NAME SCAN DID NOT RUN")
    elif not any(t.source == "private-terms file" for t in terms):
        report.banners.append(f"private-terms file {terms_file} has no usable term: the EMPLOYER-NAME SCAN DID NOT RUN")
    if not ids:
        report.add("WARN", "private-terms", "<private repo>",
                   f"no pod id or host name found in {n_json} JSON files under results/ and docs/: "
                   "the pod-id scan has nothing to look for")

    allowed_emails = set(ALLOWED_EMAILS)
    if args.allow_emails:
        allowed_emails |= {e.lower() for e in read_list(args.allow_emails)}

    # 2. file set
    files, links = walk_tree(tree)
    present = set(files) | set(links)
    allowed = set(read_list(allowlist))
    extra = set()
    for f in args.extra:
        extra |= set(read_list(f))
    for rel in sorted(present - allowed - extra):
        report.add("FAIL", "file-set", rel, "not on the allowlist")
    for rel in sorted((allowed | extra) - present):
        report.add("FAIL", "file-set", rel, "listed but missing from the tree")
    for rel in links:
        report.add("FAIL", "file-set", rel, "symbolic link (git would publish its target path)")
    for rel in sorted(present):
        hits = scanner.scan(rel.encode("utf-8"))
        if hits:
            report.add("FAIL", "private-terms", rel,
                       "the path holds a private term (" + ", ".join(sorted({h[2].source for h in hits})) + ")")

    def scan_text(label: str, text: str) -> None:
        check_private_terms(label, text.encode("utf-8"), False, scanner, report)
        check_emails(label, text, Lines(text), report, allowed_emails)

    # 1. git
    if (tree / ".git").exists():
        check_git(tree, present, report, scan_text, history=args.history)
    else:
        report.skipped["git"] = "no .git"

    # 3.-13. content
    finder = tiers = None
    for rel in files:
        path = tree / rel
        name = rel.rsplit("/", 1)[-1]
        suffix = os.path.splitext(name)[1].lower()
        if ".secrets" in rel.split("/"):
            report.add("FAIL", "file-set", rel, "inside a .secrets folder (not read)")
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            report.add("FAIL", "size", rel, f"{size / 1e6:.1f} MB (limit {MAX_FILE_BYTES / 1e6:.0f} MB)")
        if is_review_page(rel):
            report.add("FAIL", "review-pages", rel, "review page (review pages are never published)")
        if size > MAX_SCAN_BYTES:
            report.add("FAIL", "size", rel, "too large to scan")
            continue
        data = path.read_bytes()
        try:
            text, binary = data.decode("utf-8"), b"\x00" in data
        except UnicodeDecodeError:
            text, binary = data.decode("utf-8", errors="replace"), True
        low = text.lower()
        lines = Lines(text, binary)
        check_private_terms(rel, data, binary, scanner, report)
        check_paths(rel, text, low, lines, report)
        if suffix in (".json", ".jsonl"):
            check_json_ids(rel, text, lines, report)
        check_secrets(rel, text, low, lines, report)
        check_emails(rel, text, lines, report, allowed_emails)
        if suffix == ".md":
            check_money(rel, text, low, lines, report)
        if fnmatch.fnmatch(name, "*ocr_clean*.jsonl"):
            if tiers is None:
                tiers = load_tiers(tree, private_repo)
            check_ocr(rel, text, report, tiers)
        if suffix in PLACEHOLDER_SUFFIXES:
            if finder is None:
                finder = load_find_placeholders()
                if isinstance(finder, str):
                    report.add("FAIL", "placeholders", "<check_links.py>", finder)
            if not isinstance(finder, str):
                severity = "FAIL" if args.release_day else "WARN"
                for lineno, token in finder(text):
                    report.add(severity, "placeholders", rel, f"release placeholder {token}", lineno, key=token)
        if suffix == ".pdf":
            check_pdf(rel, path, report, scanner)
        if suffix == ".ipynb":
            check_notebook(rel, text, report)

    # output
    sources = Counter(t.source for t in terms)
    out = [f"check_public_tree: {tree}",
           f"  {len(present)} files; allowlist {len(allowed)} paths (+{len(extra)} extra); "
           f"git: {report.skipped.get('git', 'checked')}",
           "  private terms: " + (", ".join(f"{s} {n}" for s, n in sorted(sources.items())) or "none")
           + (f" ({dropped} dropped: shorter than {MIN_TERM_LEN} characters or public)" if dropped else "")]
    if isinstance(tiers, tuple):
        out.append(f"  OCR tiers from the registry of {tiers[2]}")
    order = {"FAIL": 0, "WARN": 1}
    for f in sorted(report.findings, key=lambda f: (order[f.severity], f.path, f.line or 0, f.check, f.text)):
        hits = f" ({f.count} hits)" if f.count > 1 else ""
        out.append(f"{f.severity}  {f.check:<13} {f.location()}  {f.text}{hits}")
    for banner in report.banners:
        out.append(f"WARN  !!! {banner} !!!")
    counts = {c: [0, 0] for c in CHECKS}
    for f in report.findings:
        counts[f.check][order[f.severity]] += 1
    counts["private-terms"][1] += len(report.banners)
    n_fail = sum(c[0] for c in counts.values())
    n_warn = sum(c[1] for c in counts.values())
    out.append("summary (FAIL/WARN per check): " + ", ".join(
        f"{c} skipped" if c in report.skipped else f"{c} {counts[c][0]}/{counts[c][1]}" for c in CHECKS))
    out.append(f"totals: {n_fail} FAIL, {n_warn} WARN")
    out.append(f"RESULT: {'FAIL' if n_fail else 'PASS'}")
    for line in out:
        print(masker(line))
    return 1 if n_fail else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _safe_streams()
    private_repo = (args.private_repo or REPO_ROOT).resolve()
    base_terms = machine_terms(private_repo) + env_terms()
    state = {"masker": Masker(clean_terms(base_terms)[0])}

    def usage(message: str) -> int:
        print(state["masker"](f"error: {message}"), file=sys.stderr)
        return 2

    if not private_repo.is_dir():
        return usage(f"--private-repo {private_repo} is not a folder")
    if not args.tree.is_dir():
        return usage(f"{args.tree} is not a folder")
    allowlist = args.allowlist or private_repo / DEFAULT_ALLOWLIST
    if not allowlist.is_file():
        return usage(f"allowlist {allowlist} not found")
    for f in args.extra:
        if not f.is_file():
            return usage(f"--extra {f} not found")
    if args.allow_emails and not args.allow_emails.is_file():
        return usage(f"--allow-emails {args.allow_emails} not found")
    terms_file = args.private_terms or private_repo / DEFAULT_TERMS
    try:
        return scan(args.tree.resolve(), allowlist, args, private_repo, terms_file, base_terms, state)
    except Exception:  # noqa: BLE001 - a traceback must not print a private term unmasked either
        print(state["masker"]("error: the scan could not run\n" + traceback.format_exc()), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
