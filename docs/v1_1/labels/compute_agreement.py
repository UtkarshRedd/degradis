"""Agreement between the model-assigned evidence labels and the author's check (PS-0.1c; PS-D), from the
JSON exported by the review page (build_review_page.py). Proposed definitions (PS-0.1d / PS-D.b):

  judged items      verdict "correct" or "wrong"; "cannot judge" items are excluded and counted
  author labels     the model's labels when marked correct; the author's label set when marked wrong
  GATE (kappa)      Cohen's kappa between model and author on the PRIMARY stratum (the label the strata
                    use: first present label in the fixed precedence), over the judged items of one subset;
                    the labels are called evidence labels iff kappa >= 0.85 (and every sampled item was
                    marked); otherwise they are reported as model-assigned
  also reported     raw agreement (exact label-set match = share marked correct), agreement on the primary
                    stratum, per-label binary kappa and agreement, pooled binary kappa over (item, label),
                    percentile bootstrap 95% CI of the gate kappa (B = 2,000, seed 20260925, items resampled),
                    and, for items reviewed blind-first, kappa against the author's pre-reveal labels
                    (the independent-rater kappa) with the number overridden after the reveal

  python compute_agreement.py --marks <export.json> [--marks <later export>]  -> agreement.json / .md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUBSETS = ("infovqa", "realmmrag_finslides")
THRESHOLD = 0.85
SEED = 20260925
B = 2000


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def kappa(a: list, b: list) -> float:
    """Cohen's kappa for two nominal ratings of the same items."""
    n = len(a)
    if n == 0:
        return float("nan")
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return float("nan") if pe >= 1.0 else (po - pe) / (1.0 - pe)


def primary(labels, precedence) -> str:
    for k in precedence:
        if labels and k in labels:
            return k
    return "none"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marks", type=Path, nargs="+", required=True)
    ap.add_argument("--frozen-dir", type=Path, default=HERE / "frozen")
    ap.add_argument("--sample", type=Path, default=HERE / "review_sample.json")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args(argv)

    exports = [json.loads(p.read_text(encoding="utf-8")) for p in args.marks]
    manifest = json.loads((args.frozen_dir / "labels_manifest.json").read_text(encoding="utf-8"))
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    problems, marks = [], {}
    for ex in exports:
        if ex.get("schema") != "degradis.evidence_review.marks.v1":
            problems.append(f"unknown schema {ex.get('schema')}")
        for s in SUBSETS:
            if ex["labels_sha256"][s] != manifest["subsets"][s]["labels_file_sha256"]:
                problems.append(f"{s}: export was built on other labels than the frozen ones")
            if ex["sample_sha256"][s] != sample["subsets"][s]["sample_sha256"]:
                problems.append(f"{s}: export was built on another sample than review_sample.json")
        for r in ex["items"]:
            if r.get("verdict") and (r["qid"] not in marks or (r.get("ts") or "") >= (marks[r["qid"]].get("ts") or "")):
                marks[r["qid"]] = r
    if problems:
        raise SystemExit("refusing to compute agreement:\n  " + "\n  ".join(sorted(set(problems))))
    dry = any(ex.get("dry_run") for ex in exports)

    res = {"computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dry_run": dry,
           "threshold": THRESHOLD, "bootstrap": {"B": B, "seed": SEED},
           "exports_sha256": [sha256_bytes(p.read_bytes()) for p in args.marks], "subsets": {}}
    rng = np.random.default_rng(SEED)
    for s in SUBSETS:
        frozen = {}
        for l in (args.frozen_dir / f"{s}_evidence_labels.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                frozen[r["qid"]] = r
        prec = manifest["subsets"][s]["run_manifest"]["precedence"]
        vocab = manifest["subsets"][s]["run_manifest"]["vocabulary"]
        qids = sample["subsets"][s]["sample"]
        unmarked = [q for q in qids if q not in marks]
        cj = [q for q in qids if q in marks and marks[q]["verdict"] == "cannot_judge"]
        judged = [q for q in qids if q in marks and marks[q]["verdict"] in ("correct", "wrong")]
        m_lab, a_lab, bad = [], [], []
        for q in judged:
            r = marks[q]
            ml = frozen[q]["labels"]
            if r["model_labels"] != ml:
                raise SystemExit(f"{q}: model labels in the export differ from the frozen file")
            al = ml if r["verdict"] == "correct" else (r.get("author_labels") or [])
            if r["verdict"] == "wrong" and not al:
                bad.append(q)
            m_lab.append(ml)
            a_lab.append(al)
        mp = [primary(x, prec) for x in m_lab]
        apr = [primary(x, prec) for x in a_lab]
        n = len(judged)
        exact = sum(set(x) == set(y) for x, y in zip(m_lab, a_lab)) / n if n else float("nan")
        k_primary = kappa(mp, apr)
        boot = []
        if n:
            for _ in range(B):
                idx = rng.integers(0, n, n)
                boot.append(kappa([mp[i] for i in idx], [apr[i] for i in idx]))
        boot = np.array(boot, dtype=float)
        per_label = {}
        pooled_a, pooled_b = [], []
        for k in vocab:
            x = [k in l for l in m_lab]
            y = [k in l for l in a_lab]
            pooled_a += x
            pooled_b += y
            per_label[k] = {"kappa": kappa(x, y), "agreement": (sum(i == j for i, j in zip(x, y)) / n) if n else None,
                            "model_positive": sum(x), "author_positive": sum(y)}
        blind = [q for q in judged if marks[q].get("blind_labels")]
        k_blind = kappa([primary(frozen[q]["labels"], prec) for q in blind],
                        [primary(marks[q]["blind_labels"], prec) for q in blind]) if blind else None
        complete = not unmarked and not bad
        verdict = ("incomplete review" if not complete else
                   "evidence labels" if k_primary >= THRESHOLD else "model-assigned")
        res["subsets"][s] = {
            "n_sample": len(qids), "n_judged": n, "n_cannot_judge": len(cj), "n_unmarked": len(unmarked),
            "n_wrong_without_labels": len(bad), "raw_agreement_exact_set": exact,
            "agreement_primary": (sum(x == y for x, y in zip(mp, apr)) / n) if n else None,
            "kappa_primary": k_primary,
            "kappa_primary_ci95": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))] if n else None,
            "kappa_pooled_binary": kappa(pooled_a, pooled_b), "per_label": per_label,
            "primary_confusion": {f"{x}->{y}": c for (x, y), c in sorted(Counter(zip(mp, apr)).items())},
            "modes": dict(Counter(marks[q].get("mode") for q in judged)),
            "blind_first": {"n": len(blind), "kappa_primary_vs_pre_reveal": k_blind,
                            "n_overridden_after_reveal": sum(bool(marks[q].get("overridden_after_reveal")) for q in blind)},
            "verdict": verdict,
        }
    stem = "DRYRUN_agreement" if dry else "agreement"
    (args.out_dir / f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = [("# DRY RUN (stub labels, simulated marks) — NOT DATA\n" if dry else "# Evidence-label agreement\n")]
    for s, r in res["subsets"].items():
        ci = r["kappa_primary_ci95"]
        lines.append(f"## {s}\n")
        lines.append(f"- judged {r['n_judged']}/{r['n_sample']} (cannot judge {r['n_cannot_judge']}, unmarked {r['n_unmarked']})")
        lines.append(f"- raw agreement (exact label set) {r['raw_agreement_exact_set']:.3f}; primary-stratum agreement {r['agreement_primary']:.3f}")
        lines.append(f"- **Cohen's kappa (primary stratum) {r['kappa_primary']:.3f}**"
                     + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") + f"; pooled binary kappa {r['kappa_pooled_binary']:.3f}")
        lines.append(f"- blind-first items {r['blind_first']['n']} (kappa vs pre-reveal labels {r['blind_first']['kappa_primary_vs_pre_reveal']})")
        lines.append(f"- **verdict: {r['verdict']}** (threshold kappa >= {THRESHOLD})\n")
        lines.append("| label | kappa | agreement | model + | author + |")
        lines.append("|---|---:|---:|---:|---:|")
        for k, v in r["per_label"].items():
            lines.append(f"| {k} | {v['kappa']:.3f} | {v['agreement']:.3f} | {v['model_positive']} | {v['author_positive']} |")
        lines.append("")
    (args.out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for s, r in res["subsets"].items():
        print(f"{s}: kappa(primary) {r['kappa_primary']:.3f}  exact {r['raw_agreement_exact_set']:.3f}  -> {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
