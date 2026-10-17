"""Freeze the model-assigned evidence labels (PS-0.1c: "Labels, prompt, model id and revision are frozen
and hashed before any stratified number is computed").

Reads <DATA_ROOT>/data_cache/v1_1/labels/<run>/<subset>.jsonl (label_evidence.py output) for both subsets,
requires every query of the subset to be labelled exactly once, and writes (committed; no question text):
  frozen/<subset>_evidence_labels.jsonl   {qid, labels, primary, parse_mode} sorted by qid
  frozen/labels_manifest.json             SHA-256 of both files, prompts, scripts; model id, revision,
                                          weight and remote-code hashes (from the run manifests); label
                                          and primary-stratum counts; unparseable counts
It refuses to overwrite an existing freeze. The printed hashes go into V1_1_PRESPEC.md before any
stratified number is computed.

  python freeze_labels.py --run internvl2_5-8b_nf4
  python freeze_labels.py --run stub_dryrun --out-dir <scratch> --allow-partial      # tests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT", r"<home>\Downloads\GenAI Research Project\docrobust"))
CORPORA = DATA_ROOT / "data_cache" / "corpora"
OUT_ROOT = DATA_ROOT / "data_cache" / "v1_1" / "labels"
SUBSETS = ("infovqa", "realmmrag_finslides")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE / "frozen")
    ap.add_argument("--allow-partial", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if (args.out_dir / "labels_manifest.json").exists():
        raise SystemExit(f"{args.out_dir} already holds a freeze; a freeze is never overwritten")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": args.run,
                "subsets": {}, "scripts": {p.name: sha256_bytes(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
                "prompts": {}}
    for s in SUBSETS:
        want = sorted(json.loads(l)["qid"] for l in (CORPORA / s / "queries.jsonl").read_text(encoding="utf-8").splitlines()
                      if l.strip())
        recs = {}
        for l in (OUT_ROOT / args.run / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r["qid"] in recs:
                raise SystemExit(f"{s}: {r['qid']} labelled twice")
            recs[r["qid"]] = r
        missing = [q for q in want if q not in recs]
        if missing and not args.allow_partial:
            raise SystemExit(f"{s}: {len(missing)} of {len(want)} queries unlabelled, e.g. {missing[:3]}")
        lines = [json.dumps({"qid": q, "labels": recs[q]["labels"], "primary": recs[q]["primary"],
                             "parse_mode": recs[q]["parse_mode"]}) for q in want if q in recs]
        body = ("\n".join(lines) + "\n").encode("utf-8")
        (args.out_dir / f"{s}_evidence_labels.jsonl").write_bytes(body)
        run_manifest = json.loads((OUT_ROOT / args.run / f"run_manifest_{s}.json").read_text(encoding="utf-8"))
        backends = Counter(r["backend"] for r in recs.values())
        manifest["subsets"][s] = {
            "n_queries": len(want), "n_labelled": len(lines), "missing": len(missing),
            "labels_file_sha256": sha256_bytes(body),
            "label_counts": dict(Counter(l for r in recs.values() for l in r["labels"])),
            "primary_counts": dict(Counter(r["primary"] for r in recs.values())),
            "n_multi_label": sum(len(r["labels"]) > 1 for r in recs.values()),
            "parse_modes": dict(Counter(r["parse_mode"] for r in recs.values())),
            "backends": dict(backends), "run_manifest": run_manifest,
        }
        manifest["prompts"][s] = run_manifest["prompt_sha256"]
        if "stub" in backends:
            manifest["subsets"][s]["WARNING"] = "STUB labels: pipeline dry run, not model output"
        print(f"{s}: {len(lines)}/{len(want)} labelled; sha256 {sha256_bytes(body)}")
    (args.out_dir / "labels_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                                                       encoding="utf-8")
    print(f"labels_manifest.json sha256 {sha256_bytes((args.out_dir / 'labels_manifest.json').read_bytes())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
