"""Input checks shared by the canonical-number builders (build_canonical.py and its section modules).

The numbers file can be rebuilt in two trees, and both builds must give the same bytes:

  private tree  this repository: every input is present and every value is recomputed;
  public tree   the released code repository: an allowlisted subset of this one, where
                (a) some inputs are pseudonymized copies (pod ids and host names replaced; the
                    manifests docs/release/PSEUDONYMIZATION_MANIFEST*.json, schema
                    degradis.pseudonymization_manifest.v1, record the private and the public
                    SHA-256 of each such file), and
                (b) a few inputs are private-only and absent (each builder names them where it
                    reads them, with the reason).

The rules that keep the output identical:

  1. input_sha256(rel, recorded_at) gives the SHA-256 a builder writes for an input. The file's
     hash is compared with the hash the committed docs/paper/canonical_numbers.json records at
     the key path `recorded_at`. Equal: fine. Different: accepted only when a manifest entry for
     that path has private_sha256 == the recorded hash, public_sha256 == the file's hash and
     verification == "ok"; the PRIVATE (recorded) hash is then written. Anything else stops the
     build. (A hash not recorded yet, for a section built for the first time, is written as
     found, except that a manifest-listed public copy still writes its private hash.)
  2. check_listed(rel): an input a builder reads without writing its hash. If a manifest lists
     it, the file must be the private copy (its private_sha256) or the public copy
     (public_sha256, verification "ok"); anything else stops the build. Unlisted: no check.
  3. private_input(rel, reason) / optional_input(rel, reason) say whether an input that a tree
     may lack is present. When it is absent, recorded(rel, keys) returns the value the committed
     canonical_numbers.json holds at `keys` and prints one line "recorded, not recomputed: <rel>"
     per input. Nothing is invented: a missing recorded value stops the build.

Public or private is decided per input by what exists; no flag is needed. Environment:
  DEGRADIS_PUBLIC_TREE=1        treat every private-only input as absent (tests the public path
                                in the private tree; optional inputs still follow what exists)
  DEGRADIS_INPUTS_REPORT=<file> write the input lists as JSON at the end of the build (used by
                                docs/paper/check_public_build.py)

All paths here are repository-relative with forward slashes; the report holds no absolute path.
"""
import copy
import glob
import hashlib
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir, os.pardir))
REF_CANONICAL_REL = "docs/paper/canonical_numbers.json"
MANIFEST_GLOB_REL = "docs/release/PSEUDONYMIZATION_MANIFEST*.json"
MANIFEST_SCHEMA = "degradis.pseudonymization_manifest.v1"
REPORT_SCHEMA = "degradis.build_inputs_report.v1"

_MISSING = object()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_glob(rel):
    return any(ch in rel for ch in "*?[")


class InputLedger:
    """Checks and records the inputs of one build (see the module docstring)."""

    def __init__(self, repo, reference_rel=REF_CANONICAL_REL, manifest_glob_rel=MANIFEST_GLOB_REL,
                 force_public=None):
        self.repo = os.path.abspath(repo)
        self.reference_rel = reference_rel
        self.manifest_glob_rel = manifest_glob_rel
        if force_public is None:
            force_public = os.environ.get("DEGRADIS_PUBLIC_TREE") == "1"
        self.force_public = bool(force_public)
        self._reference = _MISSING
        self._manifests = None
        self._sha = {}
        self._reasons = {}
        self.direct = {}            # rel -> {"sha256", "expected_from": [...]}
        self.via_manifest = {}      # rel -> {"public_sha256", "private_sha256", "manifest", "expected_from"}
        self.first_recorded = {}    # rel -> {"sha256", "expected_from"}: no committed value to compare yet
        self.recorded_inputs = {}   # rel -> {"reason", "values": [...]}
        self.present = {}           # rel -> {"kind", "reason"}: may-be-absent inputs found and recomputed

    # ------------------------------------------------------------------ files
    def path(self, rel):
        return os.path.join(self.repo, *rel.split("/"))

    def file_sha256(self, rel):
        if rel not in self._sha:
            self._sha[rel] = sha256_file(self.path(rel))
        return self._sha[rel]

    def reference(self):
        """The committed canonical_numbers.json (None when the file does not exist)."""
        if self._reference is _MISSING:
            p = self.path(self.reference_rel)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    self._reference = json.load(f)
            else:
                self._reference = None
        return self._reference

    def recorded_value(self, keys):
        node = self.reference()
        if node is None:
            return _MISSING
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return _MISSING
            node = node[k]
        return node

    def manifests(self):
        """[(repo-relative path, manifest)] of every pseudonymization manifest, sorted by path."""
        if self._manifests is None:
            out = []
            for p in sorted(glob.glob(self.path(self.manifest_glob_rel))):
                rel = os.path.relpath(p, self.repo).replace("\\", "/")
                with open(p, encoding="utf-8") as f:
                    m = json.load(f)
                if not isinstance(m, dict) or m.get("schema") != MANIFEST_SCHEMA:
                    raise SystemExit("public_inputs: %s is not a %s file (schema %r)"
                                     % (rel, MANIFEST_SCHEMA, m.get("schema") if isinstance(m, dict) else None))
                out.append((rel, m))
            self._manifests = out
        return self._manifests

    def manifest_entries(self, rel):
        """[(manifest path, entry)] of every manifest "files" entry for `rel`."""
        out = []
        for mrel, m in self.manifests():
            e = (m.get("files") or {}).get(rel)
            if isinstance(e, dict):
                out.append((mrel, e))
        return out

    def manifest_entry(self, rel, public_sha, private_sha=_MISSING):
        """(manifest path, entry) mapping `rel` to the public hash `public_sha` (and, when given,
        from the private hash `private_sha`) with verification "ok"; None if there is none."""
        for mrel, e in self.manifest_entries(rel):
            if (e.get("verification") == "ok" and isinstance(e.get("private_sha256"), str)
                    and e.get("public_sha256") == public_sha
                    and (private_sha is _MISSING or e.get("private_sha256") == private_sha)):
                return mrel, e
        return None

    # ------------------------------------------------------------------ rule 1
    def input_sha256(self, rel, recorded_at=None):
        """The SHA-256 to write for input `rel` (rule 1 of the module docstring)."""
        actual = self.file_sha256(rel)
        loc = ".".join(recorded_at) if recorded_at else None
        expected = self.recorded_value(recorded_at) if recorded_at else _MISSING
        if expected is _MISSING:
            hit = self.manifest_entry(rel, actual)
            if hit is not None:
                self._note(self.via_manifest, rel, loc, public_sha256=actual,
                           private_sha256=hit[1]["private_sha256"], manifest=hit[0])
                return hit[1]["private_sha256"]
            self._note(self.first_recorded, rel, loc, sha256=actual)
            return actual
        if actual == expected:
            self._note(self.direct, rel, loc, sha256=actual)
            return actual
        hit = self.manifest_entry(rel, actual, private_sha=expected)
        if hit is not None:
            self._note(self.via_manifest, rel, loc, public_sha256=actual, private_sha256=expected,
                       manifest=hit[0])
            return expected
        raise SystemExit(
            "INPUT HASH MISMATCH: %s has sha256 %s, but the committed %s records %r at %s, and no %s "
            "entry maps that private hash to this file with verification 'ok'"
            % (rel, actual, self.reference_rel, expected, loc, self.manifest_glob_rel))

    # ------------------------------------------------------------------ rule 2
    def check_listed(self, rel):
        """Check an input read without writing its hash against the manifests (rule 2)."""
        entries = self.manifest_entries(rel)
        if not entries:
            return
        actual = self.file_sha256(rel)
        for mrel, e in entries:
            if actual == e.get("private_sha256"):
                self._note(self.direct, rel, mrel + " private_sha256", sha256=actual)
                return
        for mrel, e in entries:
            if e.get("verification") == "ok" and actual == e.get("public_sha256"):
                self._note(self.via_manifest, rel, None, public_sha256=actual,
                           private_sha256=e.get("private_sha256"), manifest=mrel)
                return
        raise SystemExit("INPUT HASH MISMATCH: %s has sha256 %s, which is neither the private nor the "
                         "verified public hash in %s" % (rel, actual, ", ".join(m for m, _ in entries)))

    # ------------------------------------------------------------------ rule 3
    def _present(self, rel, reason, kind):
        self._reasons[rel] = reason
        found = bool(glob.glob(self.path(rel))) if _is_glob(rel) else os.path.exists(self.path(rel))
        if found and not (kind == "private-only" and self.force_public):
            self.present[rel] = {"kind": kind, "reason": reason}
            return True
        return False

    def private_input(self, rel, reason):
        """True when the private-only input `rel` (a path or a glob) is present and the build is
        not forced public; False means: take every value it contributes from recorded()."""
        return self._present(rel, reason, "private-only")

    def optional_input(self, rel, reason):
        """True when `rel` (a path or a glob), an input the public tree may ship (for example as
        pseudonymized copies) or may lack, is present; False means: use recorded()."""
        return self._present(rel, reason, "optional")

    def recorded(self, rel, keys):
        """Deep copy of the value the committed canonical_numbers.json holds at `keys`, standing
        in for the absent input `rel` (rule 3 of the module docstring)."""
        value = self.recorded_value(keys)
        if value is _MISSING:
            raise SystemExit(
                "recorded value missing: %s is absent and the committed %s has no value at %s; values "
                "are never invented, so the build stops" % (rel, self.reference_rel, ".".join(keys)))
        if rel not in self.recorded_inputs:
            print("recorded, not recomputed: %s" % rel)
            self.recorded_inputs[rel] = {"reason": self._reasons.get(rel), "values": []}
        self.recorded_inputs[rel]["values"].append(".".join(keys))
        return copy.deepcopy(value)

    # ------------------------------------------------------------------ report
    def _note(self, table, rel, loc, **fields):
        e = table.setdefault(rel, dict(fields, expected_from=[]))
        if loc is not None and loc not in e["expected_from"]:
            e["expected_from"].append(loc)

    def report(self):
        def rows(table):
            return [dict({"path": rel}, **table[rel]) for rel in sorted(table)]
        return {
            "schema": REPORT_SCHEMA,
            "forced_public": self.force_public,
            "verified_directly": rows(self.direct),
            "verified_through_manifest": rows(self.via_manifest),
            "recorded_not_recomputed": rows(self.recorded_inputs),
            "first_recorded_no_committed_value": rows(self.first_recorded),
            "present_and_recomputed": rows(self.present),
        }

    def summary(self):
        return ("inputs: %d verified directly, %d through a pseudonymization manifest, %d recorded "
                "(not recomputed), %d hashed for the first time%s"
                % (len(self.direct), len(self.via_manifest), len(self.recorded_inputs),
                   len(self.first_recorded), " [DEGRADIS_PUBLIC_TREE=1]" if self.force_public else ""))

    def finish(self):
        """Print the summary line; write the report when DEGRADIS_INPUTS_REPORT is set."""
        print(self.summary())
        out = os.environ.get("DEGRADIS_INPUTS_REPORT")
        if out:
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(self.report(), indent=1) + "\n")


_LEDGER = None


def ledger():
    """The ledger of this build (one per process, rooted at this repository)."""
    global _LEDGER
    if _LEDGER is None:
        _LEDGER = InputLedger(REPO)
    return _LEDGER


def input_sha256(rel, recorded_at=None):
    return ledger().input_sha256(rel, recorded_at)


def check_listed(rel):
    return ledger().check_listed(rel)


def private_input(rel, reason):
    return ledger().private_input(rel, reason)


def optional_input(rel, reason):
    return ledger().optional_input(rel, reason)


def recorded(rel, keys):
    return ledger().recorded(rel, keys)


def finish():
    ledger().finish()
