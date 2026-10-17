#!/usr/bin/env python
"""real_template_families.py -- WS-C real-template families from REAL-MM-RAG FinSlides (PS-C.a (d)).

PS-C.a (d): the plan's source (sibling pages of one report in tatdqa / shiftproject)
is infeasible, so the real-template families are REAL-MM-RAG FinSlides template
siblings ACROSS quarterly decks, queried with FinSlides' own queries; C4 is
evaluated on them; the near-identical cross-deck copies are excluded from family
construction. PS-D.a: the cross-deck template-sibling pairs are hard negatives by
design and feed these families; the visually identical cross-deck pairs are
listed and excluded.

What this script does (CPU only, read-only on the FinSlides export):
 1. Recomputes the WS-D duplicate audit's pair classification with the audit's
    own functions and thresholds (scripts/export_corpus.py: 32x32 DCT pHash
    Hamming <= 6 OR 64x64 grey-thumbnail MSE <= 0.002 -> candidate pairs; the
    10,000 most thumbnail-similar re-read at full resolution; changed fraction =
    share of pixels whose grey level moves by more than 32; classes exact /
    visually_identical (< 0.001) / template_sibling (< 0.02) / similar_layout /
    different_size). The committed audit JSON keeps only examples, so the full
    pair list is rebuilt here, and the class counts must equal the committed
    audit's (the run aborts otherwise).
 2. Builds the families:
    * template edge = a template_sibling pair whose two pages sit in DIFFERENT
      decks (the spec says "across quarterly decks"; within-deck pairs are
      counted, not used);
    * excluded pages = every page in an exact or visually_identical pair (an
      indistinguishable copy must never sit in a family; PS-C.a (d) / PS-D.a);
    * family = a connected component (>= 2 pages from >= 2 decks) of the
      cross-deck template graph on the remaining pages;
    * a family's queries = the FinSlides queries whose gold page is a member;
      each query's hard negatives = the cross-deck template siblings of its gold
      page (the "star", verified sibling-by-sibling at full resolution); the
      component is a secondary, looser pool;
    * query exclusions: gold page excluded (copy) or without a cross-deck sibling;
      query text that recurs with a different gold page inside the same family
      (ill-posed within the family; PS-D.a lists three such texts corpus-wide).
    Each sibling carries its deck's period and two flags for a possible second
    answer, for the author's check to settle: its deck is exactly four quarters
    after the gold deck (year-over-year slides print the year-ago figure), or its
    own quarter is named in the query (e.g. a query about 2Q09 asked on a 2Q10
    slide, where the 2Q09 deck shows the figure as its current value).
    Disclosure: FinSlides' own queries name the period (quarter / year), which
    is printed on the slides, so unlike the synthetic families these queries are
    NOT disambiguator-free; the counts record how many name the gold deck's year.
 3. Writes (under --out, default docs/v1_1/ws_c/real_template/):
    finslides_template_pairs.jsonl   every exact / visually_identical /
                                     template_sibling pair (ids + numbers only)
    real_template_families.json      families, queries, exclusions, counts

Only image ids, deck ids, page numbers, qids, query texts and numbers are
written; no FinSlides pixels (loader tier).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SUBSET = "realmmrag_finslides"
DECK_RE = re.compile(r"^ibm-(?P<q>[1-4])q(?P<yy>\d\d)-earnings-charts$")
YOY_QUARTERS = 4


def load_export_corpus():
    path = REPO_ROOT / "scripts" / "export_corpus.py"
    spec = importlib.util.spec_from_file_location("ws_c_export_corpus", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def deck_period(deck: str) -> dict | None:
    m = DECK_RE.match(deck)
    if not m:
        return None
    q, yy = int(m["q"]), int(m["yy"])
    year = 2000 + yy
    return {"quarter": q, "year": year, "label": f"{q}Q{yy:02d}", "index": year * 4 + (q - 1)}


_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_QUARTER_END = {"march": 1, "june": 2, "september": 3, "december": 4, "mar": 1, "jun": 2, "sep": 3, "sept": 3, "dec": 4}
_YEAR = re.compile(r"\b(20\d\d)\b")
_Q_WORDS = re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)[- ]quarter(?: of| in)?(?: (?:fiscal )?(20\d\d))?", re.I)
_Q_CODES = re.compile(r"\b(?:Q([1-4])[ -]?(20\d\d|\d\d)?|([1-4])Q[ -]?(20\d\d|\d\d)?)\b")
_MONTH = re.compile(r"\b(March|June|September|Sept|December|Mar|Jun|Sep|Dec)\.?,? (?:\d{1,2}, )?(20\d\d)\b", re.I)


def periods_named(text: str) -> tuple[set[tuple[int, int]], set[int], bool]:
    """(quarter-year pairs, years, any quarter mention) named in a query (best effort)."""
    pairs: set[tuple[int, int]] = set()
    years = {int(y) for y in _YEAR.findall(text)}
    any_quarter = False
    for m in _Q_WORDS.finditer(text):
        any_quarter = True
        if m.group(2):
            pairs.add((_ORD[m.group(1).lower()], int(m.group(2))))
        elif len(years) == 1:
            pairs.add((_ORD[m.group(1).lower()], next(iter(years))))
    for m in _Q_CODES.finditer(text):
        any_quarter = True
        q = int(m.group(1) or m.group(3))
        y = m.group(2) or m.group(4)
        if y:
            pairs.add((q, int(y) if len(y) == 4 else 2000 + int(y)))
        elif len(years) == 1:
            pairs.add((q, next(iter(years))))
    for m in _MONTH.finditer(text):
        any_quarter = True
        pairs.add((_QUARTER_END[m.group(1).lower().rstrip(".")], int(m.group(2))))
    return pairs, years, any_quarter


def recompute_pairs(ec, subset_dir: Path, log) -> tuple[list[dict], list[dict], dict]:
    """Replicates export_corpus.duplicate_audit's candidate + class computation (no writes)."""
    t0 = time.time()
    with (subset_dir / "corpus_manifest.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    records, t32s, t64s = [], [], []
    for n, row in enumerate(rows, start=1):
        with Image.open(subset_dir / f"{row['image_id']}.png") as im:
            arr = ec.as_array(im)
        if ec.pixel_checksum(arr) != row["pixel_checksum"]:
            raise RuntimeError(f"{row['image_id']}.png no longer matches its manifest checksum")
        records.append(ec.PageRecord(image_id=row["image_id"], image_filename=row["image_filename"], page=row["page"] or None,
                                     width=int(row["width"]), height=int(row["height"]), checksum=row["pixel_checksum"],
                                     row_indices=[int(i) for i in row["row_indices"].split(";") if i],
                                     upstream_id=row.get("upstream_id") or None))
        t32, t64 = ec._grey_thumbs(arr)
        t32s.append(t32)
        t64s.append(t64)
        if n % 500 == 0:
            log(f"  {n}/{len(rows)} pages read ({time.time() - t0:.0f}s)")
    n = len(records)
    docs = [r.image_filename for r in records]
    # exact groups (pixel-identical under distinct keys), as writer.cross_key_duplicate_groups()
    by_sum = defaultdict(list)
    for i, r in enumerate(records):
        by_sum[r.checksum].append(i)
    exact_pairs = set()
    for group in by_sum.values():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                exact_pairs.add((group[a], group[b]))
    hashes = np.array([ec._phash64(t) for t in t32s], dtype=np.uint64)
    phash_pairs = {}
    for i in range(n - 1):
        d = ec._popcount64(hashes[i] ^ hashes[i + 1:])
        for j in np.nonzero(d <= ec.PHASH_HAMMING_MAX)[0]:
            phash_pairs[(i, i + 1 + int(j))] = int(d[j])
    t64 = np.stack(t64s).reshape(n, -1).astype(np.float64)
    sq = np.einsum("ij,ij->i", t64, t64)
    mse = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (t64 @ t64.T), 0.0) / t64.shape[1]
    iu = np.triu_indices(n, k=1)
    mse_upper = mse[iu]
    mse_pairs = {(int(iu[0][k]), int(iu[1][k])) for k in np.nonzero(mse_upper <= ec.GRAY_MSE_MAX)[0]}
    candidates = sorted(set(phash_pairs) | mse_pairs | exact_pairs)
    selected = sorted(sorted(candidates, key=lambda p: (0 if p in exact_pairs else 1, mse[p[0], p[1]], phash_pairs.get(p, 64)))
                      [:ec.MAX_FULLRES_PAIRS])
    log(f"  {len(phash_pairs)} phash + {len(mse_pairs)} grey-MSE pairs -> {len(candidates)} candidates; "
        f"full-resolution check on {len(selected)} ({time.time() - t0:.0f}s)")
    grey = ec._GreyCache(subset_dir, records)
    changed, resized = {}, set()
    for k, pair in enumerate(selected, start=1):
        if pair in exact_pairs:
            changed[pair] = 0.0
            continue
        m = ec._changed_fraction(grey.get(pair[0]), grey.get(pair[1]))
        if m is None:
            changed[pair] = None
        else:
            changed[pair] = m[0]
            if m[1]:
                resized.add(pair)
        if k % 2000 == 0:
            log(f"  {k}/{len(selected)} full-resolution checks ({time.time() - t0:.0f}s)")

    def classify(pair):
        if pair in exact_pairs:
            return "exact"
        cf = changed.get(pair)
        if cf is None:
            return "different_size" if pair in changed else "not_measured"
        if cf < 0.001:
            return "visually_identical"
        if cf < 0.02:
            return "template_sibling"
        return "similar_layout"

    pairs = []
    for p in candidates:
        a, b = records[p[0]], records[p[1]]
        pairs.append({"a": a.image_id, "b": b.image_id, "deck_a": a.image_filename, "deck_b": b.image_filename,
                      "page_a": a.page, "page_b": b.page, "class": classify(p), "cross_deck": docs[p[0]] != docs[p[1]],
                      "changed_fraction": None if changed.get(p) is None else round(float(changed[p]), 6),
                      "gray_mse": round(float(mse[p[0], p[1]]), 6), "hamming": phash_pairs.get(p),
                      "resized_for_comparison": p in resized})
    stats = {"pages": n, "decks": len(set(docs)), "phash_pairs": len(phash_pairs), "gray_mse_pairs": len(mse_pairs),
             "candidate_pairs_union": len(candidates), "fullres_pairs_measured": len(selected),
             "fullres_pairs_truncated": len(candidates) > len(selected),
             "candidate_pairs_by_class": dict(Counter(p["class"] for p in pairs)),
             "seconds": round(time.time() - t0, 1)}
    page_rows = [{"image_id": r.image_id, "deck": r.image_filename, "page": r.page, "width": r.width, "height": r.height} for r in records]
    return pairs, page_rows, stats


def build_families(pairs, pages, queries, qrels, log) -> dict:
    deck_of = {p["image_id"]: p["deck"] for p in pages}
    page_no = {p["image_id"]: p["page"] for p in pages}
    by_class = Counter(p["class"] for p in pairs)
    cross_by_class = Counter(p["class"] for p in pairs if p["cross_deck"])
    copy_pairs = [p for p in pairs if p["class"] in ("exact", "visually_identical")]
    excluded_pages = sorted({p["a"] for p in copy_pairs} | {p["b"] for p in copy_pairs})
    excluded = set(excluded_pages)
    ts = [p for p in pairs if p["class"] == "template_sibling"]
    edges = [p for p in ts if p["cross_deck"] and p["a"] not in excluded and p["b"] not in excluded]
    dropped_edges = [p for p in ts if p["cross_deck"] and (p["a"] in excluded or p["b"] in excluded)]
    nbr = defaultdict(dict)
    for p in edges:
        nbr[p["a"]][p["b"]] = p["changed_fraction"]
        nbr[p["b"]][p["a"]] = p["changed_fraction"]
    within_deck_ts = defaultdict(set)
    for p in ts:
        if not p["cross_deck"]:
            within_deck_ts[p["a"]].add(p["b"])
            within_deck_ts[p["b"]].add(p["a"])
    # connected components
    comp_of, comps = {}, []
    for start in sorted(nbr):
        if start in comp_of:
            continue
        stack, members = [start], []
        comp_of[start] = len(comps)
        while stack:
            u = stack.pop()
            members.append(u)
            for v in nbr[u]:
                if v not in comp_of:
                    comp_of[v] = len(comps)
                    stack.append(v)
        comps.append(sorted(members, key=lambda x: (deck_period(deck_of[x]) or {"index": 0})["index"]))
    gold_of = {}
    for r in qrels:
        gold_of.setdefault(r["qid"], []).append(r["image_id"])
    qtext = {q["qid"]: q for q in queries}
    text_golds = defaultdict(set)
    for qid, golds in gold_of.items():
        text_golds[qtext[qid]["text"].strip()].update(golds)
    # queries per family
    fam_queries = defaultdict(list)
    q_excl = Counter()
    q_excl_examples = defaultdict(list)
    for qid in sorted(gold_of):
        golds = gold_of[qid]
        if len(golds) != 1:
            q_excl["not exactly one gold page"] += 1
            continue
        g = golds[0]
        if g in excluded:
            q_excl["gold page has an exact / visually identical copy"] += 1
            continue
        if g not in nbr:
            reason = ("gold page has within-deck template siblings only" if g in within_deck_ts
                      else "gold page has no template sibling in any deck")
            q_excl[reason] += 1
            continue
        fam_queries[comp_of[g]].append(qid)
    families, n_in, n_ill = [], 0, 0
    for ci, members in enumerate(comps):
        decks = sorted({deck_of[m] for m in members}, key=lambda d: (deck_period(d) or {"index": 0})["index"])
        fid = f"RT{ci:03d}"
        fqueries = []
        for qid in fam_queries.get(ci, []):
            q = qtext[qid]
            g = gold_of[qid][0]
            others = sorted(text_golds[q["text"].strip()] - {g})
            clash = [o for o in others if comp_of.get(o) == ci]
            gp = deck_period(deck_of[g])
            named_pairs, named_years, any_quarter = periods_named(q["text"])
            star = []
            for s, cf in sorted(nbr[g].items(), key=lambda kv: (deck_period(deck_of[kv[0]]) or {"index": 0})["index"]):
                sp = deck_period(deck_of[s])
                named_by = None
                if sp and (sp["quarter"], sp["year"]) in named_pairs:
                    named_by = "quarter"
                elif sp and not any_quarter and sp["year"] in named_years:
                    named_by = "year"  # the query names only a year (e.g. YTD), which the sibling deck shares
                star.append({"image_id": s, "deck": deck_of[s], "page": page_no[s], "period": sp["label"] if sp else None,
                             "changed_fraction": cf,
                             "four_quarters_after_gold": bool(gp and sp and sp["index"] - gp["index"] == YOY_QUARTERS),
                             "own_period_named_in_query": named_by is not None, "named_by": named_by})
            row = {"qid": qid, "text": q["text"], "answer": q.get("answer"), "gold": g, "gold_deck": deck_of[g],
                   "gold_page": page_no[g], "gold_period": gp["label"] if gp else None,
                   "query_names_gold_year": bool(gp and gp["year"] in named_years),
                   "query_names_gold_quarter": bool(gp and (gp["quarter"], gp["year"]) in named_pairs),
                   "possible_second_answer": any(s["four_quarters_after_gold"] or s["own_period_named_in_query"] for s in star),
                   "hard_negatives": star, "n_candidates_star": 1 + len(star), "n_candidates_family": len(members),
                   "same_text_other_gold_in_family": clash}
            if clash:
                row["excluded"] = "query text recurs with a different gold page inside this family"
                n_ill += 1
                q_excl["query text recurs with a different gold page in the family"] += 1
                q_excl_examples["query text recurs with a different gold page in the family"].append(qid)
            else:
                n_in += 1
            fqueries.append(row)
        families.append({"family_id": fid, "n_pages": len(members), "n_decks": len(decks), "decks": decks,
                         "pages": [{"image_id": m, "deck": deck_of[m], "page": page_no[m],
                                    "period": (deck_period(deck_of[m]) or {}).get("label"), "cross_deck_siblings": len(nbr[m])}
                                   for m in members],
                         "n_edges": sum(len(nbr[m]) for m in members) // 2,
                         "queries": fqueries})
    with_q = [f for f in families if any("excluded" not in q for q in f["queries"])]
    kept = [q for f in families for q in f["queries"] if "excluded" not in q]
    star_sizes = [q["n_candidates_star"] for q in kept]
    fam_sizes = [f["n_pages"] for f in families]
    yoy = sum(1 for q in kept if any(s["four_quarters_after_gold"] for s in q["hard_negatives"]))
    named_sib = sum(1 for q in kept if any(s["own_period_named_in_query"] for s in q["hard_negatives"]))
    gaps = Counter()
    for q in kept:
        gi = deck_period(q["gold_deck"])["index"]
        for s in q["hard_negatives"]:
            gaps[deck_period(s["deck"])["index"] - gi] += 1
    # sensitivity of the copy rule: keep one representative per copy group instead of excluding every copy page
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in copy_pairs:
        ra, rb = find(p["a"]), find(p["b"])
        if ra != rb:
            parent[ra] = rb
    groups = defaultdict(list)
    for x in list(parent):
        groups[find(x)].append(x)
    golds_all = {g for gl in gold_of.values() for g in gl}
    rep_dropped = set()
    for grp in groups.values():
        keep = sorted(grp, key=lambda x: (x not in golds_all, (deck_period(deck_of[x]) or {"index": 0})["index"], x))[0]
        rep_dropped |= set(grp) - {keep}

    def star_stats(edge_list):
        nb = defaultdict(set)
        for p in edge_list:
            nb[p["a"]].add(p["b"])
            nb[p["b"]].add(p["a"])
        negs = [len(nb[gold_of[q][0]]) for q in gold_of if len(gold_of[q]) == 1 and gold_of[q][0] in nb]
        return {"queries": len(negs), "hard_negatives_mean": round(float(np.mean(negs)), 3) if negs else None}

    ts_cross = [p for p in ts if p["cross_deck"]]
    copy_rule_sensitivity = {
        "exclude_every_copy_page (used)": star_stats(edges),
        "one_representative_per_copy_group": star_stats([p for p in ts_cross if p["a"] not in rep_dropped and p["b"] not in rep_dropped]),
        "no_copy_handling": star_stats(ts_cross),
        "copy_groups": len(groups), "gold_pages_among_copy_pages": len(excluded & golds_all),
    }
    counts = {
        "pairs_by_class": dict(by_class), "cross_deck_pairs_by_class": dict(cross_by_class),
        "template_sibling_pairs": by_class.get("template_sibling", 0),
        "template_sibling_pairs_cross_deck": cross_by_class.get("template_sibling", 0),
        "template_sibling_pairs_within_deck": by_class.get("template_sibling", 0) - cross_by_class.get("template_sibling", 0),
        "visually_identical_pairs": by_class.get("visually_identical", 0),
        "visually_identical_pairs_cross_deck": cross_by_class.get("visually_identical", 0),
        "exact_pairs": by_class.get("exact", 0),
        "pages_excluded_as_copies": len(excluded_pages),
        "cross_deck_template_edges_dropped_by_copy_exclusion": len(dropped_edges),
        "cross_deck_template_edges_used": len(edges),
        "pages_in_families": sum(fam_sizes), "families": len(families),
        "families_with_queries": len(with_q),
        "family_size": {"min": min(fam_sizes), "median": float(np.median(fam_sizes)), "max": max(fam_sizes),
                        "histogram": dict(sorted(Counter(fam_sizes).items()))} if fam_sizes else None,
        "queries_total": len(gold_of), "queries_in_families": n_in, "queries_excluded_in_family": n_ill,
        "query_exclusions": dict(q_excl), "query_exclusion_examples": {k: v[:10] for k, v in q_excl_examples.items()},
        "hard_negatives_per_query": {"min": min(star_sizes) - 1, "median": float(np.median(star_sizes)) - 1,
                                     "max": max(star_sizes) - 1, "mean": round(float(np.mean(star_sizes)) - 1, 2)} if star_sizes else None,
        "chance_within_star_mean": round(float(np.mean([1.0 / s for s in star_sizes])), 4) if star_sizes else None,
        "queries_with_a_sibling_four_quarters_after_gold": yoy,
        "queries_with_a_sibling_whose_period_the_query_names": named_sib,
        "queries_flagged_possible_second_answer": sum(1 for q in kept if q["possible_second_answer"]),
        "queries_naming_the_gold_deck_year": sum(1 for q in kept if q["query_names_gold_year"]),
        "queries_naming_the_gold_deck_quarter": sum(1 for q in kept if q["query_names_gold_quarter"]),
        "sibling_quarter_gap_histogram": {str(k): v for k, v in sorted(gaps.items())},
        "decks_in_families": len({d for f in families for d in f["decks"]}),
        "copy_rule_sensitivity": copy_rule_sensitivity,
    }
    log(f"families: {counts['families']} ({counts['families_with_queries']} with queries), pages {counts['pages_in_families']}, "
        f"queries kept {n_in}, excluded in family {n_ill}; exclusions {dict(q_excl)}")
    return {"families": families, "counts": counts, "excluded_pages": excluded_pages}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-root", type=Path, default=REPO_ROOT / "data_cache" / "corpora",
                    help="the corpora root holding realmmrag_finslides/ (read-only)")
    ap.add_argument("--audit-json", type=Path, default=HERE.parent / "ws_d" / "duplicate_audit_realmmrag_finslides.json")
    ap.add_argument("--out", type=Path, default=HERE / "real_template")
    ap.add_argument("--reuse-pairs", action="store_true",
                    help="skip the ~5 min recompute: read the pairs and recompute stats written by a previous full run in --out")
    args = ap.parse_args(argv)

    def log(msg):
        print(msg, flush=True)

    subset_dir = args.corpus_root / SUBSET
    committed = json.loads(args.audit_json.read_text(encoding="utf-8"))
    want = committed["near_duplicates"]["candidate_pairs_by_class"]
    if args.reuse_pairs:
        prev = json.loads((args.out / "real_template_families.json").read_text(encoding="utf-8"))
        stats = prev["recompute_stats"]
        pairs = [json.loads(l) for l in (args.out / "finslides_template_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        with (subset_dir / "corpus_manifest.csv").open(encoding="utf-8", newline="") as fh:
            pages = [{"image_id": r["image_id"], "deck": r["image_filename"], "page": r["page"] or None,
                      "width": int(r["width"]), "height": int(r["height"])} for r in csv.DictReader(fh)]
        kept = Counter(p["class"] for p in pairs)
        if any(kept.get(c, 0) != want.get(c, 0) for c in ("exact", "visually_identical", "template_sibling")):
            raise SystemExit("reused pairs disagree with the committed audit; run without --reuse-pairs")
        log(f"reusing {len(pairs)} pairs from a previous full run (classes {dict(kept)})")
    else:
        ec = load_export_corpus()
        log(f"recomputing the duplicate-audit pair classes on {subset_dir} (read-only)")
        pairs, pages, stats = recompute_pairs(ec, subset_dir, log)
    if stats["candidate_pairs_by_class"] != want or stats["candidate_pairs_union"] != committed["near_duplicates"]["candidate_pairs_union"]:
        raise SystemExit(f"recomputed classes {stats['candidate_pairs_by_class']} != committed audit {want}; aborting")
    log(f"pair classes reproduce the committed audit exactly: {want}")
    queries = [json.loads(l) for l in (subset_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qrels = [json.loads(l) for l in (subset_dir / "qrels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads((subset_dir / "meta.json").read_text(encoding="utf-8"))
    fam = build_families(pairs, pages, queries, qrels, log)
    args.out.mkdir(parents=True, exist_ok=True)
    keep_classes = ("exact", "visually_identical", "template_sibling")
    with (args.out / "finslides_template_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for p in pairs:
            if p["class"] in keep_classes:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    out = {
        "subset": SUBSET, "hf_repo": meta.get("hf_repo"), "hf_revision": meta.get("hf_revision"),
        "spec": "PS-C.a (d) and PS-D.a of docs/paper/V1_1_PRESPEC.md",
        "method": {
            "pairs": "recomputed with scripts/export_corpus.py's duplicate-audit functions and thresholds; class counts "
                     "verified equal to docs/v1_1/ws_d/duplicate_audit_realmmrag_finslides.json",
            "template_edge": "template_sibling pair (full-resolution changed fraction in [0.001, 0.02)) between two different decks",
            "excluded_pages": "every page in an exact or visually_identical pair (never a family member)",
            "family": "connected component (>= 2 pages, >= 2 decks) of the cross-deck template graph on the non-excluded pages",
            "query_pool_primary": "star: the gold page + its cross-deck template siblings (each verified against the gold page)",
            "query_pool_secondary": "the whole family (component)",
            "query_exclusions": "gold page excluded or without a cross-deck template sibling; query text that recurs with a "
                                "different gold page inside the same family",
            "second_answer_flags": "per hard negative: four_quarters_after_gold (year-over-year slides print the year-ago "
                                   "figure) and own_period_named_in_query (the query names that deck's quarter, e.g. a "
                                   "year-ago question); possible_second_answer = any flag; settled by the author's check",
            "disclosure": "FinSlides queries name the period printed on the slides (see counts.queries_naming_the_gold_deck_year), "
                          "so these families are not disambiguator-free in the synthetic sense",
        },
        "recompute_stats": stats, "counts": fam["counts"], "excluded_pages": fam["excluded_pages"], "families": fam["families"],
    }
    (args.out / "real_template_families.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"written: {args.out / 'real_template_families.json'} and finslides_template_pairs.jsonl")
    log(json.dumps(fam["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
