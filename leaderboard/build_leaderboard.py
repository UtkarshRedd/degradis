#!/usr/bin/env python3
"""Validate the leaderboard submissions, compute their metrics and write the site data.

Standard library only (Python 3.11 or newer), so it runs the same on a laptop and in GitHub Actions.

    python leaderboard/build_leaderboard.py                     check everything (exit 1 on any problem)
    python leaderboard/build_leaderboard.py --out leaderboard/site/data/leaderboard.json
    python leaderboard/build_leaderboard.py --summary summary.md   also write a Markdown summary (CI job summary)
    python leaderboard/build_leaderboard.py new my-retriever --model-id org/my-retriever \\
        --results results/results.jsonl                         start a submission folder from a harness run

Every metric follows the paper's definitions (docs/paper/build_canonical.py):
  R                 nDCG@5 under a corruption divided by clean nDCG@5 on the same subset.
  mean R            per subset, the mean R over the corrupted conditions; then the mean over subsets (equal weight).
  retr-mCE          error (1 - nDCG@5) summed over severities, averaged over the anchor's panel subsets, divided by
                    the Tesseract -> BM25 anchor's; mean over the corruption types whose anchor sum is at least 0.25.
  relative mCE      the same with the error the corruption adds on top of the clean error.
  financial pages   R divides by the clean page stored as JPEG (condition clean_jpeg:1), as in the paper.
The paper's 15 systems are recomputed from the frozen stores in results/ and must reproduce
docs/paper/canonical_numbers.json; the build fails if they do not.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LB = ROOT / "leaderboard"
SUBMISSIONS = LB / "submissions"
GRID = json.loads((LB / "grid.json").read_text(encoding="utf-8"))
CANON = ROOT / "docs" / "paper" / "canonical_numbers.json"
PAPER_STORES = [ROOT / "results" / "merged_v2" / "results.jsonl", ROOT / "results" / "v1_1" / "results.jsonl",
                ROOT / "results" / "v1_1_jpeg_control" / "results.jsonl"]
LINKS = {
    "code": "https://github.com/utkarsh-lal/degradis",
    "data": "https://huggingface.co/datasets/utkarsh-lal/degradis",
    "archive": "https://doi.org/10.5281/zenodo.24406003",
    "paper": "",  # the arXiv link goes here once the paper is announced
    "submit": "https://github.com/utkarsh-lal/degradis/blob/main/CONTRIBUTING.md",
}

TYPES = list(GRID["corruptions"])
SEVS = GRID["severities"]
V1 = GRID["vidore_v1"]["subsets"]
HARD = GRID["hard_split"]["subsets"]
TC = GRID["lookalike"]["subset"]
ANCHOR = GRID["anchor"]["model_id"]
PANEL = GRID["anchor"]["panel"]
FLOOR = GRID["anchor"]["denominator_floor"]
CONDS = [f"{c}:{s}" for c in TYPES for s in SEVS]
CONDS_S24 = [f"{c}:{s}" for c in TYPES for s in GRID["reduced_severities"]]
CLEAN_JPEG = GRID["hard_split"]["clean_baseline"]
ALL_SUBSETS = {**V1, **HARD, TC: {k: GRID["lookalike"][k] for k in ("n_queries", "n_docs", "upstream_revision")}}

KINDS = {"visual", "ocr"}
VECTORS = {"multi", "single", "keyword"}
GRIDS = {"full", "reduced"}
VERIFICATION = {"paper", "verified", "self-reported"}
DISCLOSURE = {"yes", "no", "unknown"}
SLUG = re.compile(r"^[a-z0-9][a-z0-9.-]{1,62}$")
REV = re.compile(r"^[0-9a-f]{40}$")
MAX_RESULTS_BYTES = 8_000_000


class Problems:
    def __init__(self):
        self.items = []

    def add(self, where, msg):
        self.items.append(f"{where}: {msg}")


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def paper_rows():
    """(model_id, subset, condition) -> nDCG@5 from the frozen stores; the pilot row is not an entry."""
    out = {}
    for path in PAPER_STORES:
        for r in read_jsonl(path):
            if r["model_id"] == "vidore/colSmol-256M":
                continue
            key = (r["model_id"], r["subset"], r["condition"])
            if key in out:
                raise SystemExit(f"duplicate row in the frozen stores: {key}")
            out[key] = float(r["metrics"]["ndcg@5"])
    return out


# ------------------------------------------------------------------ validation
def load_meta(folder, problems):
    path = folder / "submission.toml"
    where = f"{folder.name}/submission.toml"
    if not path.is_file():
        problems.add(folder.name, "submission.toml is missing")
        return None
    try:
        meta = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        problems.add(where, f"not valid TOML: {e}")
        return None
    need = {"name": str, "model_id": str, "kind": str, "vectors": str, "backbone": str, "license": str, "url": str,
            "submitted_by": str, "date": dt.date, "grid": str, "results": str, "verification": str}
    for key, typ in need.items():
        if not isinstance(meta.get(key), typ) or (typ is str and not meta[key].strip()):
            problems.add(where, f"'{key}' is missing or not a {typ.__name__}")
    for key, allowed in (("kind", KINDS), ("vectors", VECTORS), ("grid", GRIDS), ("verification", VERIFICATION)):
        if isinstance(meta.get(key), str) and meta[key] not in allowed:
            problems.add(where, f"'{key}' must be one of {sorted(allowed)}")
    if meta.get("results") not in ("paper", "results.jsonl"):
        problems.add(where, "'results' must be \"results.jsonl\" (or \"paper\" for the paper's own entries)")
    for key in ("url", "paper_url"):
        v = meta.get(key, "")
        if v and not (isinstance(v, str) and v.startswith("https://")):
            problems.add(where, f"'{key}' must be an https:// link")
    rev = meta.get("revision", "")
    if meta.get("kind") == "visual" and meta.get("results") != "paper" and not REV.match(str(rev)):
        problems.add(where, "'revision' must be the 40-character commit of the checkpoint you ran")
    disc = meta.get("disclosure")
    if not isinstance(disc, dict):
        problems.add(where, "the [disclosure] table is missing")
    else:
        for key in ("vidore_v1_test_overlap", "corruption_augmented_training"):
            if disc.get(key) not in DISCLOSURE:
                problems.add(where, f"[disclosure] {key} must be one of {sorted(DISCLOSURE)}")
    la = meta.get("lookalike")
    if la is not None:
        for key in ("clean", "defocus_s2", "defocus_s4"):
            v = la.get(key)
            if not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                problems.add(where, f"[lookalike] {key} must be an accuracy between 0 and 1")
        if not str(la.get("source", "")).strip():
            problems.add(where, "[lookalike] source must say how the accuracies were computed")
    if meta.get("verification") == "paper" and meta.get("results") != "paper":
        problems.add(where, "verification \"paper\" is reserved for the paper's own entries")
    if meta.get("results") == "paper" and meta.get("verification") != "paper":
        problems.add(where, "results \"paper\" is reserved for the paper's own entries")
    return meta


def load_submitted_rows(folder, meta, problems):
    """Validate a submitted results.jsonl row by row; return (subset, condition) -> nDCG@5."""
    where = f"{folder.name}/results.jsonl"
    path = folder / "results.jsonl"
    if not path.is_file():
        problems.add(where, "missing (the harness rows of this model)")
        return {}
    if path.stat().st_size > MAX_RESULTS_BYTES:
        problems.add(where, f"larger than {MAX_RESULTS_BYTES // 1_000_000} MB; submit only this model's rows")
        return {}
    allowed = {"clean", *CONDS}
    nd = {}
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            at = f"{where} line {i}"
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                problems.add(at, "not valid JSON")
                continue
            subset, cond = r.get("subset"), r.get("condition")
            if r.get("model_id") != meta["model_id"]:
                problems.add(at, f"model_id {r.get('model_id')!r} differs from submission.toml")
                continue
            if subset not in ALL_SUBSETS:
                problems.add(at, f"unknown subset {subset!r}")
                continue
            ok_conds = allowed | ({CLEAN_JPEG} if subset in HARD or subset == TC else set())
            if cond not in ok_conds:
                problems.add(at, f"unknown condition {cond!r}")
                continue
            facts = ALL_SUBSETS[subset]
            if r.get("n_queries") != facts["n_queries"] or r.get("n_queries_dropped"):
                problems.add(at, f"{subset}: n_queries {r.get('n_queries')} (expected {facts['n_queries']}; "
                                 "a run with --max-pages is not comparable)")
            if r.get("n_docs") != facts["n_docs"]:
                problems.add(at, f"{subset}: n_docs {r.get('n_docs')} (expected {facts['n_docs']})")
            ver = r.get("versions") or {}
            if ver.get("taxonomy_version") != GRID["taxonomy_version"]:
                problems.add(at, f"taxonomy_version {ver.get('taxonomy_version')!r} (expected {GRID['taxonomy_version']})")
            if ver.get("corruption_code_version") != GRID["corruption_code_version"]:
                problems.add(at, f"corruption_code_version {ver.get('corruption_code_version')!r} "
                                 f"(expected {GRID['corruption_code_version']})")
            if ver.get("upstream_revision") != facts["upstream_revision"]:
                problems.add(at, f"{subset}: upstream_revision {ver.get('upstream_revision')!r} is not the pinned one")
            if meta.get("revision") and ver.get("model_revision") not in (None, meta["revision"]):
                problems.add(at, "model_revision differs from 'revision' in submission.toml")
            try:
                v = float((r.get("metrics") or {})["ndcg@5"])
            except (KeyError, TypeError, ValueError):
                problems.add(at, "metrics.ndcg@5 is missing")
                continue
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                problems.add(at, f"ndcg@5 {v} is not between 0 and 1")
                continue
            if (subset, cond) in nd:
                problems.add(at, f"duplicate row for {subset} {cond}")
                continue
            nd[(subset, cond)] = v
    need = CONDS if meta.get("grid") == "full" else CONDS_S24
    for s in V1:
        missing = [c for c in ["clean", *need] if (s, c) not in nd]
        if missing:
            problems.add(where, f"{s}: {len(missing)} conditions missing (e.g. {', '.join(missing[:3])})")
    for s in [*HARD, TC]:
        present = [c for (sub, c) in nd if sub == s]
        if present:
            missing = [c for c in ["clean", CLEAN_JPEG, *need] if (s, c) not in nd]
            if missing:
                problems.add(where, f"{s}: incomplete ({len(missing)} conditions missing); submit all or none of it")
    hard_present = [s for s in HARD if any(sub == s for (sub, _) in nd)]
    if len(hard_present) == 1:
        problems.add(where, "the financial pages need both subsets (D1 and D2)")
    clean = mean(nd.get((s, "clean")) for s in V1)
    if clean is not None and clean < GRID["clean_sanity_min_ndcg5"]:
        problems.add(where, f"mean clean nDCG@5 on ViDoRe V1 is {clean:.3f}, below the {GRID['clean_sanity_min_ndcg5']} "
                            "sanity floor: check the run")
    return nd


# ------------------------------------------------------------------ metrics
def r_of(nd, s, c, base="clean"):
    num, den = nd.get((s, c)), nd.get((s, base))
    if num is None or den is None or den <= 0:
        return None
    return num / den


def mean_r(nd, subsets, conds, base="clean"):
    per = []
    for s in subsets:
        vals = [r_of(nd, s, c, base) for c in conds if (s, c) in nd]
        vals = [v for v in vals if v is not None]
        if vals:
            per.append(sum(vals) / len(vals))
    return mean(per)


def retr_mce(nd, anchor_nd):
    """The paper's full-ladder retr-mCE and relative mCE on the anchor's panel (build_canonical.mce_block)."""
    ce, rce = {}, {}
    for c in TYPES:
        s_c = [s for s in PANEL if all((s, f"{c}:{k}") in anchor_nd for k in SEVS)]
        tt = [s for s in s_c if all((s, f"{c}:{k}") in nd for k in SEVS) and (s, "clean") in nd]
        if not tt:
            continue

        def a(x, s):
            return sum(1 - x[(s, f"{c}:{k}")] for k in SEVS)

        def b(x, s):
            return sum(x[(s, "clean")] - x[(s, f"{c}:{k}")] for k in SEVS)

        da = sum(a(anchor_nd, s) for s in tt) / len(tt)
        dr = sum(b(anchor_nd, s) for s in tt) / len(tt)
        if da >= FLOOR and da != 0:
            ce[c] = (sum(a(nd, s) for s in tt) / len(tt)) / da
        if dr >= FLOOR and dr != 0:
            rce[c] = (sum(b(nd, s) for s in tt) / len(tt)) / dr
    return mean(ce.values()), mean(rce.values())


def metrics(nd, meta, anchor_nd):
    v1_subsets = [s for s in V1 if (s, "clean") in nd]
    full = all((s, c) in nd for s in V1 for c in CONDS)
    complete_s24 = all((s, c) in nd for s in V1 for c in CONDS_S24)
    vid = {
        "subsets": len(v1_subsets),
        "own_panel": len(v1_subsets) < len(V1),
        "clean": mean(nd.get((s, "clean")) for s in v1_subsets),
        "mean_r": mean_r(nd, v1_subsets, CONDS) if (full or len(v1_subsets) < len(V1)) else None,
        "mean_r_s24": mean_r(nd, v1_subsets, CONDS_S24) if complete_s24 else None,
        "r_defocus_s4": mean(r_of(nd, s, "defocus_blur:4") for s in v1_subsets),
        "per_type_s4": {c: mean(r_of(nd, s, f"{c}:4") for s in v1_subsets) for c in TYPES},
    }
    if full:
        vid["retr_mce"], vid["rel_mce"] = retr_mce(nd, anchor_nd)
    elif meta["model_id"] == ANCHOR:
        vid["retr_mce"], vid["rel_mce"] = 1.0, 1.0
    else:
        vid["retr_mce"] = vid["rel_mce"] = None
    hard = None
    if all((s, "clean") in nd and (s, CLEAN_JPEG) in nd for s in HARD):
        n_cond = min(sum(1 for c in CONDS if (s, c) in nd) for s in HARD)
        hard = {
            "clean_d1": nd[("vidore_v3_finance_en", "clean")],
            "clean_d2": nd[("realmmrag_finslides", "clean")],
            "mean_r": mean(mean_r(nd, [s], CONDS, CLEAN_JPEG) for s in HARD) if n_cond >= len(CONDS_S24) else None,
            "r_defocus_s4": mean(r_of(nd, s, "defocus_blur:4", CLEAN_JPEG) for s in HARD),
            "conditions": n_cond,
        }
    look = None
    if meta.get("lookalike"):
        la = meta["lookalike"]
        look = {k: float(la[k]) for k in ("clean", "defocus_s2", "defocus_s4")} | {"source": la.get("source", "")}
    return vid, hard, look


# ------------------------------------------------------------------ the paper check
def check_paper(entries, problems):
    canon = json.loads(CANON.read_text(encoding="utf-8"))
    by_id = {e["model_id"]: e for e in entries if e["verification"] == "paper"}
    tol = 1.5e-6
    n = 0

    def same(label, mine, theirs):
        nonlocal n
        n += 1
        if mine is None or abs(mine - theirs) > tol:
            problems.add("paper check", f"{label}: leaderboard {mine} vs paper {theirs}")

    lp = canon["registered"]["league_perquery"]
    for row in lp["visual10_all_severities"]["ranked"]:
        same(f"{row['model']} mean R", by_id[row["model"]]["vidore"]["mean_r"], row["macro_mean_R"])
    for row in lp["visual12_s24"]["ranked"]:
        same(f"{row['model']} mean R (s2, s4)", by_id[row["model"]]["vidore"]["mean_r_s24"], row["macro_mean_R"])
    for m, row in lp["ocr_rows_never_pooled_with_visual"].items():
        same(f"{m} mean R (own panel)", by_id[m]["vidore"]["mean_r"], row["macro_mean_R"])
    for row in canon["clean_league"]["visual12_ranked"]:
        same(f"{row['model']} clean nDCG@5", by_id[row["model"]]["vidore"]["clean"], row["mean_clean_ndcg5"])
    mce = canon["extend"]["retr_mce"]["full_ladder_visual10_tesseract_panel"]["per_system"]
    for m, row in mce.items():
        same(f"{m} retr-mCE", by_id[m]["vidore"]["retr_mce"], row["mce_stable"])
        if row.get("rel_mce_stable") is not None:
            same(f"{m} relative mCE", by_id[m]["vidore"]["rel_mce"], row["rel_mce_stable"])
    hard = canon["v1_1"]["analysis"]["clean_jpeg"]["per_system"]["per_system"]
    for m, row in hard.items():
        if m in by_id and by_id[m]["hard"]:
            if by_id[m]["hard"]["mean_r"] is not None:  # the OCR rows ran 7 conditions there: no mean R is shown
                same(f"{m} financial mean R", by_id[m]["hard"]["mean_r"], row["flat_hard"])
            same(f"{m} financial R defocus s4", by_id[m]["hard"]["r_defocus_s4"], row["defocus4_hard"])
    return n


# ------------------------------------------------------------------ output
def fmt(v, d=3):
    return "—" if v is None else f"{v:.{d}f}"


def summary_md(entries, problems, n_paper):
    lines = ["## Degradis leaderboard check", ""]
    if problems.items:
        lines += [f"**{len(problems.items)} problem(s):**", ""] + [f"- {p}" for p in problems.items] + [""]
    else:
        lines += [f"All {len(entries)} entries are valid; the paper's numbers are reproduced ({n_paper} values).", ""]
    lines += ["| Entry | Status | Clean nDCG@5 | Mean R | Mean R (s2, s4) | R, defocus s4 | retr-mCE |",
              "|---|---|---|---|---|---|---|"]
    for e in sorted(entries, key=lambda e: (e["verification"] == "paper", e["name"].lower())):
        v = e["vidore"]
        lines.append(f"| {e['name']} | {e['verification']} | {fmt(v['clean'])} | {fmt(v['mean_r'])} | "
                     f"{fmt(v['mean_r_s24'])} | {fmt(v['r_defocus_s4'])} | {fmt(v['retr_mce'])} |")
    return "\n".join(lines) + "\n"


def git_commit():
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def clean_json(o):
    if isinstance(o, float):
        return None if math.isnan(o) else round(o, 6)
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_json(v) for v in o]
    if isinstance(o, dt.date):
        return o.isoformat()
    return o


def build(args):
    problems = Problems()
    stores = paper_rows()
    anchor_nd = {(s, c): v for (m, s, c), v in stores.items() if m == ANCHOR}
    paper_ids = {m for (m, _, _) in stores}
    entries, seen = [], {}
    for folder in sorted(p for p in SUBMISSIONS.iterdir() if p.is_dir()):
        if not SLUG.match(folder.name):
            problems.add(folder.name, "folder name must be lowercase letters, digits, dots and hyphens")
        meta = load_meta(folder, problems)
        if not meta or not isinstance(meta.get("model_id"), str):
            continue
        mid = meta["model_id"]
        if mid in seen:
            problems.add(folder.name, f"model_id {mid!r} is already on the leaderboard ({seen[mid]})")
            continue
        seen[mid] = folder.name
        if meta.get("results") == "paper":
            if mid not in paper_ids:
                problems.add(folder.name, f"{mid!r} is not one of the paper's systems")
                continue
            nd = {(s, c): v for (m, s, c), v in stores.items() if m == mid}
        else:
            if mid in paper_ids:
                problems.add(folder.name, f"{mid!r} is already on the leaderboard as a paper entry")
            nd = load_submitted_rows(folder, meta, problems)
            if not nd:
                continue
        vid, hard, look = metrics(nd, meta, anchor_nd)
        entries.append({
            "slug": folder.name, "name": meta["name"], "model_id": mid, "revision": meta.get("revision", ""),
            "kind": meta["kind"], "vectors": meta["vectors"], "backbone": meta["backbone"],
            "parameters_billion": meta.get("parameters_billion"), "license": meta["license"], "url": meta["url"],
            "paper_url": meta.get("paper_url", ""), "submitted_by": meta["submitted_by"], "date": meta["date"],
            "grid": meta["grid"], "verification": meta["verification"], "notes": meta.get("notes", ""),
            "disclosure": meta.get("disclosure", {}), "vidore": vid, "hard": hard, "lookalike": look,
        })
    n_paper = check_paper(entries, problems) if not problems.items else 0
    if args.summary:
        Path(args.summary).open("a", encoding="utf-8").write(summary_md(entries, problems, n_paper))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "generated": {"date": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"), "commit": git_commit()},
            "benchmark": {"name": GRID["benchmark"], "version": GRID["benchmark_version"], "types": len(TYPES),
                          "severities": len(SEVS), "subsets_vidore": len(V1),
                          "pages": 13551, "entries": len(entries)},
            "links": LINKS,
            "corruptions": [{"name": c, "family": f} for c, f in GRID["corruptions"].items()],
            "entries": entries,
        }
        out.write_text(json.dumps(clean_json(data), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for p in problems.items:
        print("PROBLEM", p)
    print(f"{len(entries)} entries; paper values reproduced: {n_paper}; problems: {len(problems.items)}")
    return 1 if problems.items else 0


def new_submission(args):
    """Copy one model's harness rows into a new submission folder, with a submission.toml to fill in."""
    if not SLUG.match(args.slug):
        raise SystemExit("the folder name must be lowercase letters, digits, dots and hyphens (e.g. my-retriever-2b)")
    folder = SUBMISSIONS / args.slug
    if folder.exists():
        raise SystemExit(f"{folder} exists already")
    rows = []
    for path in args.results:
        rows += [r for r in read_jsonl(path) if r.get("model_id") == args.model_id]
    if not rows:
        raise SystemExit(f"no rows for {args.model_id!r} in {', '.join(args.results)}")
    keep = {}
    for r in rows:  # a re-run of a cell replaces the earlier row
        keep[(r["subset"], r["condition"])] = r
    folder.mkdir(parents=True)
    with open(folder / "results.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for key in sorted(keep):
            fh.write(json.dumps(keep[key], ensure_ascii=False) + "\n")
    revs = {(r.get("versions") or {}).get("model_revision") for r in keep.values()} - {None}
    template = (LB / "submission_template.toml").read_text(encoding="utf-8")
    template = template.replace('model_id = "org/model-name"', f'model_id = {json.dumps(args.model_id)}')
    if len(revs) == 1:
        template = template.replace('revision = "0000000000000000000000000000000000000000"',
                                    f'revision = "{next(iter(revs))}"')
    template = template.replace("date = 2026-01-01", f"date = {dt.date.today().isoformat()}")
    (folder / "submission.toml").write_text(template, encoding="utf-8", newline="\n")
    print(f"wrote {folder}/results.jsonl ({len(keep)} rows) and {folder}/submission.toml; fill in the toml, then run:\n"
          f"  python leaderboard/build_leaderboard.py")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    n = sub.add_parser("new", help="start a submission folder from harness result rows")
    n.add_argument("slug")
    n.add_argument("--model-id", required=True)
    n.add_argument("--results", nargs="+", required=True, help="harness results.jsonl file(s)")
    ap.add_argument("--out", help="write the site data here (leaderboard/site/data/leaderboard.json)")
    ap.add_argument("--summary", help="append a Markdown summary to this file")
    args = ap.parse_args(argv)
    if args.cmd == "new":
        return new_submission(args)
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
