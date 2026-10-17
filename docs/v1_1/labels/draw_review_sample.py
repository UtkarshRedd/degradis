"""Seeded review samples for the author's evidence-label check (drawn before any label exists).

PS-0.1c: "The author checks a random sample of 200 (seed 20260925)" of the 500 infovqa test queries.
PS-D:    the author checks 200 of the 1,052 realmmrag_finslides queries (no seed given; the same seed and
         procedure are proposed in PS-D.b).
Procedure, per subset: qids sorted as strings (the export order, infovqa_q00000 ...); numpy
default_rng(20260925).choice(n, 200, replace=False); the draw order is the review order. The two subsets
use separate generators, so each draw depends only on its own qid list. 200 + 200 = 400 items, because
each pre-specification carries its own 200-query check and its own agreement gate.

  python draw_review_sample.py   -> review_sample.json (committed with the addendum)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT", r"<home>\Downloads\GenAI Research Project\docrobust"))
CORPORA = DATA_ROOT / "data_cache" / "corpora"
SEED = 20260925
N_SAMPLE = 200
SUBSETS = ("infovqa", "realmmrag_finslides")


def main() -> int:
    out = {"seed": SEED, "n_per_subset": N_SAMPLE,
           "procedure": "sorted qids; numpy.random.default_rng(seed).choice(n, 200, replace=False); draw order = review order",
           "numpy": np.__version__, "subsets": {}}
    for s in SUBSETS:
        qids = sorted(json.loads(l)["qid"] for l in (CORPORA / s / "queries.jsonl").read_text(encoding="utf-8").splitlines()
                      if l.strip())
        draw = np.random.default_rng(SEED).choice(len(qids), N_SAMPLE, replace=False)
        picked = [qids[i] for i in draw]
        out["subsets"][s] = {"n_queries": len(qids),
                             "qids_sha256": hashlib.sha256("\n".join(qids).encode()).hexdigest(),
                             "sample": picked,
                             "sample_sha256": hashlib.sha256("\n".join(picked).encode()).hexdigest()}
        print(f"{s}: {N_SAMPLE} of {len(qids)} drawn; sample sha256 {out['subsets'][s]['sample_sha256'][:16]}...")
    (HERE / "review_sample.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
