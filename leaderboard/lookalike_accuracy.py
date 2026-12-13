#!/usr/bin/env python3
"""Within-family accuracy on the look-alike pages, from the score matrices the harness saved.

A look-alike family has eight pages that share a template and differ only in their printed values. For each
primary query, a system scores a hit when the answering page outranks its seven siblings (a tie with t siblings
counts 1/(t+1)); chance is 0.125. This is the paper's computation (docs/paper/verify_v11_independent.py).

    python leaderboard/lookalike_accuracy.py --model-id org/my-retriever \\
        --matrices results/matrices --corpus data_cache/corpora/template_collapse_v1_1

It prints the [lookalike] table to paste into your submission.toml. "clean" is the lossless clean page; the
defocus levels are the corrupted pages as the harness stores them (JPEG, quality 85), as in the paper.
Needs numpy (installed with the harness).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SUBSET = "template_collapse_v1_1"
CONDITIONS = {"clean": "clean", "defocus_s2": "defocus_blur_s2", "defocus_s4": "defocus_blur_s4"}


def primary_queries(corpus):
    out = []
    with open(Path(corpus) / "query_meta.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["variant"] != "primary":
                continue
            sibs = list(row["hard_distractor_image_ids"])
            if len(sibs) != 7 or row["image_id"] in sibs:
                raise SystemExit(f"unexpected family for {row['qid']}")
            out.append((row["qid"], row["image_id"], sibs))
    if len(out) != 4800:
        raise SystemExit(f"expected 4,800 primary queries, found {len(out)}: is this the full look-alike corpus?")
    return out


def load_matrix(root, model_id, stem):
    base = Path(root) / model_id.replace("/", "__") / SUBSET / stem
    side = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(base.with_suffix(".npz")) as z:
        scores = z["scores"].astype(np.float64)
    qids, docids = side["qids"], side["docids"]
    if scores.shape != (len(qids), len(docids)):
        raise SystemExit(f"{base}: matrix shape {scores.shape} does not match its sidecar")
    return scores, qids, docids


def within_family_accuracy(scores, qids, docids, primary):
    qpos = {q: i for i, q in enumerate(qids)}
    col = {d: j for j, d in enumerate(docids)}
    qi = np.array([qpos[q] for q, _, _ in primary], dtype=np.int64)
    gj = np.array([col[g] for _, g, _ in primary], dtype=np.int64)
    sj = np.array([[col[s] for s in sibs] for _, _, sibs in primary], dtype=np.int64)
    gold = scores[qi, gj][:, None]
    sib = scores[qi[:, None], sj]
    n_gt = np.count_nonzero(sib > gold, axis=1)
    n_tie = np.count_nonzero(sib == gold, axis=1)
    return float(np.where(n_gt == 0, 1.0 / (n_tie + 1.0), 0.0).mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", required=True, help="exactly as in your result rows")
    ap.add_argument("--matrices", default="results/matrices", help="the harness's matrix folder")
    ap.add_argument("--corpus", default="data_cache/corpora/template_collapse_v1_1")
    args = ap.parse_args(argv)
    primary = primary_queries(args.corpus)
    acc = {}
    for key, stem in CONDITIONS.items():
        scores, qids, docids = load_matrix(args.matrices, args.model_id, stem)
        acc[key] = within_family_accuracy(scores, qids, docids, primary)
    print("[lookalike]")
    for key in CONDITIONS:
        print(f"{key} = {acc[key]:.6f}")
    print('source = "leaderboard/lookalike_accuracy.py on the harness score matrices"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
