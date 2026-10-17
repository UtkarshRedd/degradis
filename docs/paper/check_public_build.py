"""Rebuild the numbers files and compare them byte for byte with the committed ones.

Runs docs/paper/build_canonical.py in a subprocess with DOCROBUST_PAPER_OUT_DIR set to a separate folder (the
committed docs/paper/*.json are never written), compares canonical_numbers.json and mediation_numbers.json with
the committed copies (or with the copies in --expect-dir), and prints the builder's input lists from
docs/paper/public_inputs.py: verified directly, verified through a pseudonymization manifest, and recorded (not
recomputed). Exit 0 when the build passes and both files are byte-identical, 1 otherwise.

It runs in this repository and in the public code repository alike. The data roots (score matrices, corpora,
per-query caches) come from the usual overrides: DOCROBUST_MATRICES_DIR, DOCROBUST_CORPORA_DIR,
DOCROBUST_PQ_CACHE_DIR (build_registered.py), DOCROBUST_PQ11_CACHE_DIR, DOCROBUST_PQ11_JPEGCTL_CACHE_DIR
(build_v11.py). DEGRADIS_PUBLIC_TREE=1 is passed through (public behaviour in the private tree). CPU only.

Usage: python docs/paper/check_public_build.py [--out-dir DIR] [--expect-dir DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
BUILDER = os.path.join(HERE, "build_canonical.py")
OUTPUTS = ("canonical_numbers.json", "mediation_numbers.json")


def _label(path):
    """Repository-relative label when the path is inside the repository, else the path as given."""
    p = os.path.abspath(path)
    try:
        rel = os.path.relpath(p, REPO)
    except ValueError:  # another drive
        rel = os.pardir
    return (p if rel.startswith(os.pardir) else rel).replace("\\", "/")


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _differing_keys(got, want):
    try:
        a, b = json.loads(got), json.loads(want)
    except ValueError:
        return ["(not JSON)"]
    keys = list(dict.fromkeys(list(b) + list(a)))
    return [k for k in keys if a.get(k, None) != b.get(k, None) or (k in a) != (k in b)]


def _print_lists(report):
    def block(title, rows, fmt):
        print("%s (%d):" % (title, len(rows)))
        for r in rows:
            print("  " + fmt(r))

    block("inputs verified directly", report["verified_directly"],
          lambda r: "%s  [expected: %s]" % (r["path"], "; ".join(r["expected_from"]) or "-"))
    block("inputs verified through a pseudonymization manifest", report["verified_through_manifest"],
          lambda r: "%s  [%s: public %s... -> private %s...]"
                    % (r["path"], r["manifest"], r["public_sha256"][:12], (r["private_sha256"] or "")[:12]))
    block("inputs recorded, not recomputed", report["recorded_not_recomputed"],
          lambda r: "%s  [%s; %d value(s): %s]" % (r["path"], r["reason"], len(r["values"]), ", ".join(r["values"])))
    if report.get("first_recorded_no_committed_value"):
        block("inputs hashed for the first time (no committed value to compare yet)",
              report["first_recorded_no_committed_value"],
              lambda r: "%s  [written at: %s]" % (r["path"], "; ".join(r["expected_from"])))
    if report.get("present_and_recomputed"):
        block("inputs a tree may lack, present here and recomputed", report["present_and_recomputed"],
              lambda r: "%s  [%s]" % (r["path"], r["kind"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", help="keep the rebuilt files here (default: a temporary folder, removed afterwards)")
    ap.add_argument("--expect-dir", default=HERE,
                    help="compare with the two files in this folder (default: docs/paper, the committed files)")
    args = ap.parse_args(argv)

    tmp = None
    out_dir = args.out_dir
    if out_dir is None:
        tmp = out_dir = tempfile.mkdtemp(prefix="degradis_check_")
    if os.path.normcase(os.path.abspath(out_dir)) == os.path.normcase(HERE):
        raise SystemExit("check_public_build: --out-dir must not be docs/paper (it would overwrite the committed files)")
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "inputs_report.json")
    if os.path.exists(report_path):
        os.remove(report_path)

    env = dict(os.environ, DOCROBUST_PAPER_OUT_DIR=out_dir, DEGRADIS_INPUTS_REPORT=report_path,
               CUDA_VISIBLE_DEVICES="-1")
    print("check_public_build: running build_canonical.py (outputs to %s)" % _label(out_dir), flush=True)
    proc = subprocess.run([sys.executable, BUILDER], cwd=REPO, env=env)
    ok = proc.returncode == 0
    print("-" * 78)
    print("build: %s" % ("passed" if ok else "FAILED (exit %d)" % proc.returncode))

    for name in OUTPUTS:
        got, want = os.path.join(out_dir, name), os.path.join(args.expect_dir, name)
        if not ok or not os.path.exists(got):
            print("%s: not built" % name)
            ok = False
            continue
        if not os.path.exists(want):
            print("%s: no file to compare with at %s" % (name, _label(want)))
            ok = False
            continue
        g, w = _read(got), _read(want)
        if g == w:
            print("%s: byte-identical to %s" % (name, _label(want)))
        else:
            ok = False
            print("%s: DIFFERENT from %s; top-level keys that differ: %s"
                  % (name, _label(want), _differing_keys(g, w)))

    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        if report.get("forced_public"):
            print("DEGRADIS_PUBLIC_TREE=1: private-only inputs treated as absent")
        _print_lists(report)
    else:
        print("no input report (the build stopped before its end)")

    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
