#!/usr/bin/env python
"""Field-level pseudonymization of infrastructure identifiers for the PUBLIC copy
of the frozen result store (release hygiene, HYGIENE_REPORT.md section 2.5, Option B).

What it does
------------
* Reads the PRIVATE frozen store (results/merged_v2/results.jsonl) and the companion
  files that carry the same identifiers (merge report, raw per-pod pulls, pod
  validation record). The private files are never modified.
* Replaces, byte-for-byte and nowhere else:
    execution.pod_id   -> "pod-" + first 8 hex of sha256(pod_id)
    execution.hostname -> "dev-laptop" for the workstation that recomputed rows locally,
                          "pod-container-NN" for container hostnames (NN = order of first use)
  and, in the .json companions only, local absolute paths: session-scratch paths collapse to
  "<scratch>/...", any other user-profile prefix becomes "<home>".
* Writes the public copies under --out at the same relative paths, plus a manifest with
  BOTH sha256 hashes per file ("dual hash") and the verification result.
* Verifies, by parsing private and public copies side by side, that every value other
  than the identifier strings (and scrubbed path strings) is identical: no metric,
  count, timestamp or key is touched. Exits non-zero otherwise.
* Plain-text companions (.txt, .md, .log; e.g. the pre-launch equivalence checks) are
  rewritten token by token: pod ids are collected from them too ("pod <id>",
  "pod_id(s) ['<id>']", "stamps ['<id>']"), and the check is that undoing the mapping
  gives back the private text exactly and no pod-id-like token is left.

Safety (risk check 2026-10-17): nothing is written unless every file verifies; existing
outputs (any staged file, the manifest, the map) are never replaced without --force;
a later run continues the container numbering with --container-start (v1.0 used
pod-container-01 to -11), so labels of different runs never collide.

The private identifier -> pseudonym table is written to --map-out (keep it out of git).
Nothing in the manifest or on stdout contains a private identifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

POD_RE = re.compile(r"^pod-[0-9a-f]{8}$")
HOST_PSEUDO_RE = re.compile(r"^(dev-laptop|pod-container-\d{2})$")
TEXT_SUFFIXES = (".txt", ".md", ".log")
# a RunPod pod id: 14 lowercase letters and digits; in text it follows "pod", "pod_id(s) [", "stamps ["
_POD_TOKEN = r"(?<![a-z0-9])([a-z0-9]{14})(?![a-z0-9])"
TEXT_POD_RES = (  # (pattern, whether group 1 is a list of quoted ids)
    (re.compile(r"\b(?i:pod)\s+" + _POD_TOKEN), False),
    (re.compile(r"(?:pod_id\(s\)|stamps)\s*\[([^\]]*)\]"), True),
)
# user-profile prefix of an absolute Windows path. Two spellings: the raw JSON text escapes
# each backslash ("C:\\Users\\name"), the parsed string has single backslashes.
HOME_RE = re.compile(r"[A-Za-z]:(?:\\\\|/)+Users(?:\\\\|/)+[^\\/\"]+")
HOME_RE_PARSED = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"]+")
# session scratch directories sit under the profile and repeat the user name further down the
# path, so everything through ".../scratchpad/" collapses to "<scratch>" (checked before HOME_RE)
SCRATCH_RE = re.compile(r"[A-Za-z]:(?:\\\\|/)+Users(?:\\\\|/)+[^\"]*?(?:\\\\|/)scratchpad((?:\\\\|/)+)")
SCRATCH_RE_PARSED = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\"]*?[\\/]scratchpad([\\/]+)")


def scrub_paths_raw(text: str):
    text, n1 = SCRATCH_RE.subn(lambda m: "<scratch>" + m.group(1), text)
    text, n2 = HOME_RE.subn("<home>", text)
    return text, n1 + n2


def scrub_paths_parsed(value: str) -> str:
    value = SCRATCH_RE_PARSED.sub(lambda m: "<scratch>" + m.group(1), value)
    return HOME_RE_PARSED.sub("<home>", value)

DEFAULT_COMPANIONS = (
    "results/merged_v2/merge_report.json",
    "results/pod_validation.json",
    "docs/paper/raw/matrix-w16-p1.results.jsonl",
    "docs/paper/raw/matrix-w16-p2.results.jsonl",
    "docs/paper/raw/matrix-w16-p3.results.jsonl",
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def committed_blob(repo: Path, rel: str):
    """The bytes of ``rel`` at HEAD when ``repo`` is a git repository that tracks it; None otherwise."""
    import subprocess

    try:
        proc = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"HEAD:{rel}"], capture_output=True)
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


def load_records(path: Path, text: str):
    """Return a list of parsed JSON documents: one per line for .jsonl, else one; None for text files."""
    if path.suffix in TEXT_SUFFIXES:
        return None
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return [json.loads(text)]


def collect_text_pod_ids(text: str) -> set:
    """Pod ids named in a plain-text companion (see TEXT_POD_RES); only tokens with a letter and a digit."""
    found = set()
    for rx, is_list in TEXT_POD_RES:
        for m in rx.finditer(text):
            for tok in (re.findall(_POD_TOKEN, m.group(1)) if is_list else [m.group(1)]):
                if re.search(r"[a-z]", tok) and re.search(r"[0-9]", tok):
                    found.add(tok)
    return found


def walk(obj, path=()):
    """Yield (path, value) for every leaf of a JSON document."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, path + (i,))
    else:
        yield path, obj


def collect_identifiers(docs):
    """Pod ids and hostnames found under keys pod_id / pod_ids / hostname, anywhere."""
    pods, hosts = set(), set()
    for doc in docs:
        for path, val in walk(doc):
            if not isinstance(val, str) or not val:
                continue
            keys = [p for p in path if isinstance(p, str)]
            if not keys:
                continue
            last = keys[-1]
            if last.endswith("pod_id") or last == "pod_ids":  # pod_id, runpod_pod_id, pod_ids[]
                pods.add(val)
            elif last == "hostname":
                hosts.add(val)
    return pods, hosts


def build_mapping(store_docs, companion_docs, extra_pods=(), container_start=1):
    pods, hosts = collect_identifiers(store_docs)
    p2, h2 = collect_identifiers(companion_docs)
    pods |= p2 | set(extra_pods)
    hosts |= h2
    if pods and all(POD_RE.match(p) for p in pods) and all(HOST_PSEUDO_RE.match(h) for h in hosts):
        raise SystemExit("input already looks pseudonymized; refusing to pseudonymize twice")
    # the workstation = hostname(s) on rows recomputed locally from persisted matrices
    local = set()
    first_seen = {}
    for doc in list(store_docs) + [d for d in companion_docs if isinstance(d, dict) and "execution" in d]:
        ex = doc.get("execution") if isinstance(doc, dict) else None
        if not isinstance(ex, dict):
            continue
        h = ex.get("hostname")
        if not h:
            continue
        if ex.get("recomputed_from_matrix"):
            local.add(h)
        t = ex.get("started_utc") or ex.get("finished_utc") or ""
        if h not in first_seen or (t and t < first_seen[h]):
            first_seen[h] = t
    if len(local) > 1:
        raise SystemExit(f"expected at most one workstation hostname, found {len(local)}")
    mapping = {}
    for p in pods:
        mapping[p] = "pod-" + hashlib.sha256(p.encode("utf-8")).hexdigest()[:8]
    containers = sorted((h for h in hosts if h not in local),
                        key=lambda h: (first_seen.get(h, ""), hashlib.sha256(h.encode()).hexdigest()))
    for i, h in enumerate(containers, container_start):
        mapping[h] = f"pod-container-{i:02d}"
    for h in local:
        mapping[h] = "dev-laptop"
    if len(set(mapping.values())) != len(mapping):
        raise SystemExit("pseudonym collision; widen the hash prefix")
    return mapping, {"pod_ids": len(pods), "container_hostnames": len(containers), "workstation_hostnames": len(local)}


def rewrite_text(text: str, mapping: dict, scrub_paths: bool):
    """Byte-minimal rewrite: replace identifier tokens only. Returns (new_text, counts)."""
    counts = {"identifier_tokens": 0, "path_prefixes": 0}
    # longest first so that no identifier that is a prefix of another is mangled
    for ident in sorted(mapping, key=len, reverse=True):
        n = text.count(ident)
        if n:
            text = text.replace(ident, mapping[ident])
            counts["identifier_tokens"] += n
    if scrub_paths:
        text, n = scrub_paths_raw(text)
        counts["path_prefixes"] = n
    return text, counts


def verify(private_docs, public_docs, mapping, allow_path_scrub: bool):
    """Every leaf identical except mapped identifiers (and scrubbed path prefixes)."""
    if len(private_docs) != len(public_docs):
        return False, "record count differs", {}
    changed_paths = {}
    n_changed_records = 0
    for a, b in zip(private_docs, public_docs):
        la, lb = list(walk(a)), list(walk(b))
        if [p for p, _ in la] != [p for p, _ in lb]:
            return False, "structure (keys/order) differs", {}
        rec_changed = False
        for (path, va), (_, vb) in zip(la, lb):
            if va == vb and type(va) is type(vb):
                continue
            ok = isinstance(va, str) and isinstance(vb, str)
            if ok:
                expect = va
                for ident in sorted(mapping, key=len, reverse=True):
                    expect = expect.replace(ident, mapping[ident])
                if allow_path_scrub:
                    expect = scrub_paths_parsed(expect)
                ok = expect == vb
            if not ok:
                return False, f"unexpected change at {'.'.join(map(str, path))}", {}
            key = ".".join(str(p) if isinstance(p, str) else "[]" for p in path)
            changed_paths[key] = changed_paths.get(key, 0) + 1
            rec_changed = True
        n_changed_records += rec_changed
    return True, "ok", {"n_changed_records": n_changed_records, "changed_fields": changed_paths}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--store", default="results/merged_v2/results.jsonl")
    ap.add_argument("--companion", action="append", default=None,
                    help="extra file carrying the same identifiers (repeatable; .json, .jsonl or plain text); "
                         "defaults to the known v1.0 set")
    ap.add_argument("--out", default="release_bundle/public_tree")
    ap.add_argument("--map-out", default=".secrets/store_pseudonym_map.json")
    ap.add_argument("--manifest-name", default="PSEUDONYMIZATION_MANIFEST.json",
                    help="file name of the manifest written under --out")
    ap.add_argument("--no-path-scrub", action="store_true", help="do not scrub user-profile path prefixes in .json companions")
    ap.add_argument("--sidecars-root", action="append", default=None,
                    help="directory of score-matrix sidecars (*.json; repeatable; default results/merged_v2/matrices); "
                         "only files carrying identifiers are staged")
    ap.add_argument("--container-start", type=int, default=1,
                    help="first NN of pod-container-NN; continue an earlier run's numbering (v1.0 used 01-11)")
    ap.add_argument("--force", action="store_true", help="replace existing outputs (default: refuse)")
    args = ap.parse_args(argv)

    repo = Path(args.repo)
    rels = [args.store] + list(args.companion if args.companion is not None else DEFAULT_COMPANIONS)
    side_roots = args.sidecars_root if args.sidecars_root is not None else ["results/merged_v2/matrices"]
    texts, docs = {}, {}
    for rel in rels:
        p = repo / rel
        if not p.is_file():
            print(f"skip (missing): {rel}")
            continue
        raw = p.read_bytes()
        committed = committed_blob(repo, rel)
        if committed is not None and committed != raw:
            # the public tree is built from committed blobs, so the private hash must be the blob's
            # (a Windows checkout can hold other line endings than the committed file)
            raise SystemExit(f"{rel}: the working copy differs from the committed file (line endings?); "
                             "restore it from git before pseudonymizing")
        texts[rel] = raw
        docs[rel] = load_records(p, raw.decode("utf-8"))
    if args.store not in docs or docs[args.store] is None:
        raise SystemExit("store not found (or not JSON)")

    companion_docs = [d for rel in docs if rel != args.store and docs[rel] is not None for d in docs[rel]]
    text_pods = set()
    for rel, d in docs.items():
        if d is None:
            text_pods |= collect_text_pod_ids(texts[rel].decode("utf-8"))
    mapping, id_counts = build_mapping(docs[args.store], companion_docs, text_pods, args.container_start)

    out_root = repo / args.out
    map_path = repo / args.map_out
    manifest = {
        "schema": "degradis.pseudonymization_manifest.v1",
        "rule": {
            "execution.pod_id": "'pod-' + first 8 hex of sha256(original pod id)",
            "execution.hostname": "'dev-laptop' for the workstation that recomputed rows from persisted matrices; "
                                  "'pod-container-NN' for container hostnames, NN by order of first use",
            "paths": "in .json companions: absolute session-scratch paths collapse to '<scratch>/...' and any other "
                     "user-profile prefix to '<home>'",
            "everything_else": "byte-identical; verified leaf by leaf",
        },
        "identifier_counts": id_counts,
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "files": {},
    }
    if args.container_start != 1:
        manifest["rule"]["execution.hostname"] += f", starting at {args.container_start:02d}"
    if any(d is None for d in docs.values()):
        manifest["rule"]["text_companions"] = ("plain-text files: the same token replacement; pod ids named in the "
                                               "text are mapped too; verified by undoing the mapping")
    staged = {}  # rel -> public bytes; nothing is written before every file verified
    ok_all = True
    for rel, raw in texts.items():
        text = raw.decode("utf-8")
        is_text = docs[rel] is None
        scrub = (not args.no_path_scrub) and rel.endswith(".json")
        new_text, counts = rewrite_text(text, mapping, scrub)
        new_raw = new_text.encode("utf-8")
        if is_text:
            restored = new_text
            for ident in sorted(mapping, key=len, reverse=True):
                restored = restored.replace(mapping[ident], ident)
            left = collect_text_pod_ids(new_text)
            ok = restored == text and not left
            msg = "ok" if ok else ("pod-id-like tokens remain" if left else "undoing the mapping does not restore the text")
            stats = {"lines": len(text.splitlines())}
        else:
            pub_docs = load_records(Path(rel), new_text)
            ok, msg, stats = verify(docs[rel], pub_docs, mapping, scrub)
        leftovers = sum(new_text.count(ident) for ident in mapping)
        if leftovers:
            ok = False
            msg = f"{leftovers} identifier occurrences remain"
        ok_all &= ok
        staged[rel] = new_raw
        entry = {"private_sha256": sha256_bytes(raw), "public_sha256": sha256_bytes(new_raw),
                 "records": None if is_text else len(docs[rel]), "replacements": counts, "verification": msg, **stats}
        manifest["files"][rel] = entry
        changed = stats.get("n_changed_records", "?") if not is_text else f"{counts['identifier_tokens']} tokens"
        print(f"{'OK ' if ok else 'FAIL'} {rel}: {counts['identifier_tokens']} identifier tokens, "
              f"{counts['path_prefixes']} path prefixes, {changed} records changed -> {msg}")
    # matrix sidecars: only the few written by the pods themselves carry an execution block;
    # stage pseudonymized copies of exactly those (the bundler overlays this tree on the private one)
    side_files = {}
    scanned = rewritten = 0
    present_roots = [r for r in side_roots if (repo / r).is_dir()]
    for root in present_roots:
        for p in sorted((repo / root).rglob("*.json")):
            scanned += 1
            raw = p.read_bytes()
            text = raw.decode("utf-8")
            if not any(ident in text for ident in mapping):
                continue
            new_text, counts = rewrite_text(text, mapping, not args.no_path_scrub)
            ok, msg, _ = verify([json.loads(text)], [json.loads(new_text)], mapping, not args.no_path_scrub)
            if not ok or any(ident in new_text for ident in mapping):
                ok_all = False
                print(f"FAIL sidecar {p.relative_to(repo)}: {msg}")
            rel = p.relative_to(repo).as_posix()
            staged[rel] = new_text.encode("utf-8")
            side_files[rel] = {"private_sha256": sha256_bytes(raw), "public_sha256": sha256_bytes(staged[rel])}
            rewritten += 1
    if present_roots:
        manifest["matrix_sidecars"] = {"root": present_roots[0] if len(present_roots) == 1 else present_roots,
                                       "scanned": scanned, "rewritten": rewritten,
                                       "note": "only sidecars carrying an execution block are staged; all other sidecars "
                                               "and every .npz ship byte-identical from the private tree",
                                       "files": side_files}
        print(f"{'OK ' if ok_all else 'FAIL'} matrix sidecars: {scanned} scanned, {rewritten} rewritten")
    manifest["verified"] = bool(ok_all)
    if not ok_all:
        print("FAIL: verification failed; nothing was written")
        return 1

    targets = [out_root / rel for rel in staged] + [out_root / args.manifest_name, map_path]
    existing = [t for t in targets if t.exists()]
    if existing and not args.force:
        print(f"refused: {len(existing)} output file(s) already exist (for example "
              f"{existing[0].relative_to(repo).as_posix()}); pass --force to replace them", file=sys.stderr)
        return 2
    for rel, data in staged.items():
        dest = out_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (out_root / args.manifest_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"manifest: {args.out}/{args.manifest_name} | private mapping: {args.map_out} "
          f"({len(mapping)} entries, not printed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
