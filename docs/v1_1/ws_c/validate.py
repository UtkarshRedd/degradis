#!/usr/bin/env python
"""validate.py -- validation cascade for a WS-C template-collapse set.

Checks (all from the set's own files; nothing is trusted from the generator's
guard -- everything is recomputed from text_layer.jsonl, manifest.jsonl,
queries.jsonl, families.json and the PNGs):

  A  uniqueness       every queried value occurs exactly once in its gold page's
                      text layer and never in any sibling (raw substring AND
                      digits-only forms); corpus-wide collisions reported
  B  answer-in-source both query variants contain the value; the value is a drawn
                      text item of the gold page; the recorded bbox matches;
                      every hard distractor is on its sibling page
  C  disambiguators   primary variant: no query token (other than the value's own
                      tokens) is present on a strict subset of the family's
                      siblings; >= 2 family-cue strings, at least one of them not
                      an entity name (the query never rests on the company stem
                      alone); pilot-style variant: the same sibling rule and no
                      entity name
  D  glyph size       ink-box width/height, digit height, font px per stratum
                      (recorded boxes + pixel-derived tight boxes at gray < 128);
                      queried values drawn below the family's font size
  E  pixels           PNG checksum round-trip; sibling pixel differences are
                      confined to the varying regions (value boxes + chart plot)
  F  round-trip       generator-disjoint retrieval (ColModernVBERT via the
                      repo's own wrapper, optionally DSE), strictly OFFLINE from
                      the local HF cache; within-family rank-1 accuracy per
                      stratum (pilot: ColModernVBERT 0.731, DSE 0.163), corpus-
                      level accuracy, sibling embedding cosine. Ranks are
                      TIE-AWARE (exact fp16 ties broken uniformly at random, in
                      expectation; see tie_aware_rank) so a fully collapsed model
                      scores chance, never a perfect score. (GPU; not part of
                      the CPU production gate.)
  G  regeneration     a seeded sample of families is re-rendered from the
                      generator (same seed, fonts, K) into a temporary folder:
                      pixel checksums, PNG bytes, manifest rows and queries must
                      be identical
  H  layout           every text item inside the page; no queried value's ink box
                      overlaps another text item; chart plot regions of sane size
  I  provenance       counts (families, siblings, genre balance, queries per
                      stratum); fonts DejaVu-only (PS-C.a (b)) with the recorded
                      SHA-256 equal to the files on disk; the Degradis export (if
                      given): page files match the manifest checksums and the
                      SHA-256 list, both query variants, qrels, the content pin,
                      and a load through docrobust.retrieval.corpus when the
                      subset is in the registry

Usage:
  python validate.py --set <src dir> --export-dir <corpus dir> --retrieval none   # A-E, G-I (CPU)
  python validate.py --set demo --retrieval colmodernvbert                         # + F (GPU)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # docs/v1_1/ws_c -> repository root (worktree-safe)
HOME_HF = Path.home() / ".cache" / "huggingface"
PINNED = {  # mirrors docrobust MODEL_SPECS (adapter sha, base repo, base sha)
    "colmodernvbert": ("ModernVBERT/colmodernvbert", "810a3ed07222eed11376ec516a5744394c7e0a0b",
                       "ModernVBERT/colmodernvbert-base", "17604b47f51828a5e904557094552bf23fdd9fca"),
    "dse": ("MrLight/dse-qwen2-2b-mrl-v1", "3fde4464ea72da2a863ed8fa51f0f1b8045f0426", None, None),
}
# Alphanumeric runs stay whole (codes "TXN-4K7Q2M", "INV-2024-7929", "W38", numbers "1,284.50",
# times "12:26"); splitting codes into letters would make the article "a" look like a sibling
# disambiguator whenever one sibling's code happens to contain an isolated "A".
TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9,./:-]*[A-Za-z0-9]|[A-Za-z0-9]")
STOP = {"which", "the", "a", "an", "of", "for", "to", "in", "its", "on", "at", "shows", "lists", "reports", "states", "notes",
        "records", "charges", "has", "line", "chart", "and", "with", "this", "that", "period", "month", "end", "per"}
DEJAVU_FILES = {"DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf",
                "DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"}


def tokens(s: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(s)]


def digits_only(s: str) -> str:
    return re.sub(r"\D", "", s)


def pixel_checksum(arr: np.ndarray) -> str:
    header = f"{arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}:{arr.dtype}".encode()
    return hashlib.sha256(header + np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_manifest_digest(pairs) -> str:
    h = hashlib.sha256()
    for image_id, checksum in sorted(pairs):
        h.update(f"{image_id}\t{checksum}\n".encode("utf-8"))
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_generator():
    spec = importlib.util.spec_from_file_location("ws_c_gen_families", HERE / "gen_families.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
def check_uniqueness(manifest, queries, text_layer, k):
    items_of = {row["page_id"]: [it["text"] for it in row["items"]] for row in text_layer}
    fam_pages = defaultdict(list)
    for row in manifest:
        fam_pages[row["family_id"]].append(row["page_id"])
    viol = []
    per_stratum = Counter()
    n = Counter()
    for q in queries:
        n[q["stratum"]] += 1
        val = q["value"]
        own = sum(t.count(val) for t in items_of[q["page_id"]])
        if own != 1:
            viol.append((q["qid"], f"value occurs {own}x in own page"))
            per_stratum[q["stratum"]] += 1
            continue
        vd = digits_only(val)
        bad = False
        for pid in fam_pages[q["family_id"]]:
            for t in items_of[pid]:
                if pid != q["page_id"] and val in t:
                    viol.append((q["qid"], f"raw value also on sibling {pid} in {t!r}"))
                    bad = True
                    break
                if len(vd) >= 3 and t != val:
                    td = digits_only(t)
                    if td and vd in td:
                        viol.append((q["qid"], f"digits {vd} inside {t!r} on {pid}"))
                        bad = True
                        break
            if bad:
                break
        if bad:
            per_stratum[q["stratum"]] += 1
    # corpus-wide raw collisions of a queried value with a page of ANOTHER family (informational;
    # the family cues in the primary query disambiguate). One text blob per family.
    blob = {fid: "\x00".join(t for pid in pids for t in items_of[pid]) for fid, pids in fam_pages.items()}
    corpus, by_type = [], Counter()
    for q in queries:
        val = q["value"]
        for fid, b in blob.items():
            if fid != q["family_id"] and val in b:
                corpus.append((q["qid"], fid))
                by_type[f"{q['stratum']}:{q['value_type']}"] += 1
                break
    # exact whole-item collisions (the value string is an entire text item on another family's page);
    # within the same genre these make the PILOT-STYLE variant (no entity names) ambiguous at corpus
    # level, which is why that variant is scored within family only (informational)
    genre_of = {row["family_id"]: row["genre"] for row in manifest}
    item_sets = {fid: set(t for pid in pids for t in items_of[pid]) for fid, pids in fam_pages.items()}
    exact_any = exact_same_genre = 0
    for q in queries:
        hits = [fid for fid, s in item_sets.items() if fid != q["family_id"] and q["value"] in s]
        exact_any += bool(hits)
        exact_same_genre += any(genre_of[f] == q["genre"] for f in hits)
    # corpus-level uniqueness of the PRIMARY variant (structural): the family-cue strings the query
    # carries occur together on the pages of its own family only, so family cues + the within-family
    # uniqueness above make the gold page the only page that satisfies the query in the whole corpus
    cue_fams: dict[str, set] = {}
    corpus_unique_viol = []
    for q in queries:
        present = [c for c in q["family_cues"] if c in q["text"]]
        fams = None
        for c in present:
            if c not in cue_fams:
                cue_fams[c] = {fid for fid, b in blob.items() if c in b}
            fams = cue_fams[c] if fams is None else fams & cue_fams[c]
        if fams != {q["family_id"]}:
            corpus_unique_viol.append((q["qid"], sorted(fams or [])))
    # informational: how many NON-queried varying values are duplicated across siblings
    dup_nonq = 0
    total_nonq = 0
    rows_of_fam = defaultdict(list)
    for r in manifest:
        rows_of_fam[r["family_id"]].append(r)
    for fid, rows in rows_of_fam.items():
        qslots = set()
        for r in rows:
            qslots |= {v["slot"] for v in r["queried"].values()}
        seen = Counter()
        for r in rows:
            for slot, val in r["values"].items():
                if slot not in qslots:
                    seen[(slot, val)] += 1
                    total_nonq += 1
        dup_nonq += sum(c - 1 for c in seen.values() if c > 1)
    return {"queries": sum(n.values()), "violations": len(viol) + len(corpus_unique_viol), "violations_by_stratum": dict(per_stratum),
            "examples": viol[:10], "primary_variant_corpus_unique_violations": len(corpus_unique_viol),
            "primary_variant_corpus_unique_examples": corpus_unique_viol[:10],
            "corpus_wide_value_collisions": len(corpus), "corpus_collisions_by_stratum_type": dict(by_type),
            "corpus_collision_examples": corpus[:10],
            "exact_item_collisions_other_family": exact_any, "exact_item_collisions_same_genre_other_family": exact_same_genre,
            "nonqueried_varying_values": total_nonq, "nonqueried_duplicates_within_family": dup_nonq}


def check_answer_in_source(manifest, queries, text_layer):
    items_of = {row["page_id"]: row["items"] for row in text_layer}
    man = {row["page_id"]: row for row in manifest}
    viol = []
    for q in queries:
        if q["value"] not in q["text"] or q["value"] not in q["text_pilot_style"]:
            viol.append((q["qid"], "value missing from a query variant"))
            continue
        if q["text"].count(q["value"]) != 1 or q["text_pilot_style"].count(q["value"]) != 1:
            viol.append((q["qid"], "value occurs more than once in a query variant"))
            continue
        hits = [it for it in items_of[q["page_id"]] if it["text"] == q["value"] and it.get("role") != "static"]
        if len(hits) != 1:
            viol.append((q["qid"], f"{len(hits)} value items on gold page"))
            continue
        it = hits[0]
        rec = man[q["page_id"]]["queried"][q["stratum"]]
        if it.get("slot") != rec["slot"] or it["bbox_ink"] != rec["bbox_ink"] or not it.get("queried") or it.get("stratum") != q["stratum"]:
            viol.append((q["qid"], "manifest/text-layer mismatch"))
        if len(q["hard_distractors"]) != len([r for r in manifest if r["family_id"] == q["family_id"]]) - 1:
            viol.append((q["qid"], "hard-distractor count != K-1"))
        for h in q["hard_distractors"]:
            same_slot = [x for x in items_of[h["page_id"]] if x.get("slot") == q["slot"] and x.get("role") != "static"]
            if len(same_slot) != 1 or same_slot[0]["text"] != h["value"]:
                viol.append((q["qid"], f"hard distractor {h['value']} not in slot {q['slot']} of {h['page_id']}"))
                break
    return {"queries": len(queries), "violations": len(viol), "examples": viol[:10]}


def check_disambiguators(manifest, queries, text_layer, k, families):
    page_tokens = {row["page_id"]: set(t for it in row["items"] for t in tokens(it["text"])) for row in text_layer}
    fam_pages = defaultdict(list)
    for row in manifest:
        fam_pages[row["family_id"]].append(row["page_id"])
    fam_tokens = {fid: set.intersection(*(page_tokens[p] for p in pids)) for fid, pids in fam_pages.items()}
    n_fam = len(fam_pages)
    df = Counter()
    for toks in fam_tokens.values():
        for t in toks:
            df[t] += 1
    stems = {f["family_id"]: (f["names"]["a_stem"], f["names"]["b_stem"], f["names"]["a"], f["names"]["b"]) for f in families}
    viol, viol_pilot, cue_counts, cue_strings, non_entity_strings, stem_only = [], [], [], [], [], 0
    for q in queries:
        vtoks = set(tokens(q["value"]))
        pids = fam_pages[q["family_id"]]
        for variant, field, sink in (("primary", "text", viol), ("pilot_style", "text_pilot_style", viol_pilot)):
            qtoks = [t for t in tokens(q[field]) if t not in vtoks]
            for t in set(qtoks):
                present = sum(1 for p in pids if t in page_tokens[p])
                if 0 < present < len(pids):
                    sink.append((q["qid"], f"{variant}: token {t!r} on {present}/{len(pids)} siblings"))
        qtoks = [t for t in tokens(q["text"]) if t not in vtoks]
        # family cues: query tokens shared by all siblings and specific (on < 50% of families)
        cues = {t for t in qtoks if t in fam_tokens[q["family_id"]] and df[t] < 0.5 * n_fam and t not in STOP and len(t) > 1}
        a_stem, b_stem, a_name, b_name = stems[q["family_id"]]
        ent = set(tokens(a_name)) | set(tokens(b_name))
        non_entity_cues = cues - ent
        cue_counts.append(len(cues))
        if not non_entity_cues:
            stem_only += 1
            viol.append((q["qid"], "primary: family-specific tokens are entity names only"))
        # explicit cue strings from the generator: >= 2 present, >= 1 of them not an entity name
        present = [c for c in q["family_cues"] if c in q["text"]]
        non_entity = [c for c in present if c not in (a_name, b_name)]
        cue_strings.append(len(present))
        non_entity_strings.append(len(non_entity))
        if len(present) < 2:
            viol.append((q["qid"], f"primary: only {len(present)} family cue string(s)"))
        if not non_entity:
            viol.append((q["qid"], "primary: no family cue besides the entity names"))
        # pilot-style variant: no entity name (neither the full name nor the invented stem)
        low = q["text_pilot_style"].lower()
        if any(s.lower() in low for s in (a_stem, b_stem, a_name, b_name)):
            viol_pilot.append((q["qid"], "pilot_style: contains an entity name"))

    def mmm(v):
        return {"min": min(v), "median": statistics.median(v), "max": max(v)}

    return {"queries": len(queries), "violations": len(viol), "examples": viol[:10],
            "violations_pilot_style": len(viol_pilot), "examples_pilot_style": viol_pilot[:10],
            "family_cue_tokens_per_query": mmm(cue_counts), "family_cue_strings_per_query": mmm(cue_strings),
            "non_entity_cue_strings_per_query": mmm(non_entity_strings),
            "queries_whose_only_family_specific_tokens_are_entity_names": stem_only}


# ---------------------------------------------------------------------------
# per-family pixel work (D + E), run in worker processes
def _family_pixels(args) -> dict:
    set_dir, rows, tl_rows, dilate = args
    set_dir = Path(set_dir)
    out = {"glyph": [], "checksum_mismatch": [], "shape_bad": [], "outside": 0, "worst": (0, None), "frac": []}
    arrays = {}
    for row in rows:
        with Image.open(set_dir / row["image_file"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.shape != (row["height"], row["width"], 3):
            out["shape_bad"].append(row["page_id"])
        if pixel_checksum(arr) != row["pixel_checksum"]:
            out["checksum_mismatch"].append(row["page_id"])
        grey = np.asarray(Image.fromarray(arr).convert("L"))
        for stratum, q in row["queried"].items():
            x0, y0, x1, y1 = q["bbox_ink"]
            ys, xs = np.nonzero(grey[y0:y1, x0:x1] < 128)
            out["glyph"].append({"stratum": stratum, "w": x1 - x0, "h": y1 - y0,
                                 "tight_h": int(ys.max() - ys.min() + 1) if len(ys) else 0,
                                 "tight_w": int(xs.max() - xs.min() + 1) if len(xs) else 0, "digit_h": q["digit_h_px"],
                                 "px": q["font_px"], "genre": row["genre"], "font": q["font"], "chars": len(q["value"])})
        arrays[row["page_id"]] = arr
    pids = sorted(arrays)
    mask = np.zeros(arrays[pids[0]].shape[:2], dtype=bool)
    for t in tl_rows:
        boxes = [it["bbox"] for it in t["items"] if it["role"] != "static"] + [r["bbox"] for r in t["regions"]]
        for x0, y0, x1, y1 in boxes:
            mask[max(0, y0 - dilate):y1 + dilate, max(0, x0 - dilate):x1 + dilate] = True
    base = arrays[pids[0]]
    for pid in pids[1:]:
        diff = (arrays[pid] != base).any(axis=2)
        outside = int((diff & ~mask).sum())
        out["outside"] += outside
        out["frac"].append(float(diff.mean()))
        if outside > out["worst"][0]:
            out["worst"] = (outside, (pids[0], pid))
    out["pairs"] = len(pids) - 1
    out["mask_fraction"] = float(mask.mean())
    return out


def pixel_checks(manifest, text_layer, set_dir: Path, workers: int, dilate: int = 3):
    tl = {row["page_id"]: row for row in text_layer}
    fam = defaultdict(list)
    for row in manifest:
        fam[row["family_id"]].append(row)
    jobs = [(str(set_dir), rows, [tl[r["page_id"]] for r in rows], dilate) for _, rows in sorted(fam.items())]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_family_pixels, jobs, chunksize=2))
    else:
        results = [_family_pixels(j) for j in jobs]
    glyph = [g for r in results for g in r["glyph"]]
    worst = max((r["worst"] for r in results), key=lambda w: w[0])
    e = {"pages": len(manifest), "checksum_mismatch": sum(len(r["checksum_mismatch"]) for r in results),
         "shape_bad": sum(len(r["shape_bad"]) for r in results),
         "sibling_pairs_vs_sibling0": sum(r["pairs"] for r in results),
         "note": "each sibling is compared with sibling 0 of its family; zero differences outside the union of varying "
                 "regions against sibling 0 implies zero for every sibling pair",
         "pixels_differing_outside_varying_regions_total": sum(r["outside"] for r in results), "worst_pair": worst,
         "mean_fraction_of_pixels_differing_between_siblings": round(float(np.mean([f for r in results for f in r["frac"]])), 5),
         "mean_fraction_of_page_in_varying_regions": round(float(np.mean([r["mask_fraction"] for r in results])), 4)}
    return glyph_summary(glyph, manifest), e


def glyph_summary(rows_in, manifest):
    fam_px = {}
    for row in manifest:
        fam_px[row["family_id"]] = row["font_px"]
    rows = defaultdict(list)
    for g in rows_in:
        rows[g["stratum"]].append(g)
    out = {}
    for stratum, lst in rows.items():
        def agg(key):
            v = [r[key] for r in lst]
            return {"min": min(v), "median": float(statistics.median(v)), "mean": round(float(statistics.mean(v)), 1), "max": max(v)}
        out[stratum] = {"n": len(lst), "ink_box_h_px": agg("h"), "ink_box_w_px": agg("w"), "tight_h_px_gray_lt_128": agg("tight_h"),
                        "digit_h_px": agg("digit_h"), "font_px": agg("px"), "chars": agg("chars"),
                        "digit_h_pt_at_200dpi": {k: round(v * 72 / 200, 1) for k, v in agg("digit_h").items()},
                        "by_genre_median_digit_h": {g: float(statistics.median([r["digit_h"] for r in lst if r["genre"] == g]))
                                                    for g in sorted({r["genre"] for r in lst})},
                        "fonts": dict(Counter(r["font"] for r in lst))}
    # queried values drawn below the family's configured size (shrink-to-fit fired on a value)
    shrunk = 0
    for row in manifest:
        want = {"table": row["font_px"]["table"], "figure": row["font_px"]["chart_label"], "body": row["font_px"]["body"]}
        shrunk += sum(1 for s, q in row["queried"].items() if q["font_px"] < want[s])
    out["queried_values_drawn_below_family_font_px"] = shrunk
    return out


# ---------------------------------------------------------------------------
def _boxes_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def check_layout(manifest, text_layer):
    man = {r["page_id"]: r for r in manifest}
    out_of_page, overlaps, examples = 0, 0, []
    plot_h = []
    for t in text_layer:
        row = man[t["page_id"]]
        W, H = row["width"], row["height"]
        for it in t["items"]:
            x0, y0, x1, y1 = it["bbox"]
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                out_of_page += 1
                if len(examples) < 10:
                    examples.append((t["page_id"], "out of page", it["text"]))
        queried = [it for it in t["items"] if it.get("queried")]
        for q in queried:
            for it in t["items"]:
                if it is q:
                    continue
                if _boxes_overlap(q["bbox_ink"], it["bbox"]):
                    overlaps += 1
                    if len(examples) < 10:
                        examples.append((t["page_id"], f"queried {q['text']!r} overlaps", it["text"]))
        for r in t["regions"]:
            if r["name"] == "chart_plot":
                plot_h.append(r["bbox"][3] - r["bbox"][1])
    return {"items_outside_page": out_of_page, "queried_value_overlaps": overlaps, "examples": examples,
            "chart_plot_height_px": {"min": min(plot_h), "median": float(statistics.median(plot_h)), "max": max(plot_h)} if plot_h else None,
            "chart_plots_below_250px": sum(1 for h in plot_h if h < 250)}


# ---------------------------------------------------------------------------
def _regen_one(args) -> dict:
    index, seed, names, fonts, k, tmp, compress = args
    gen = load_generator()
    return gen.generate_family(index, seed, names, fonts, k, tmp, compress)


def check_regeneration(manifest, queries, set_dir: Path, config, families, n_sample: int, sample_seed: int, workers: int):
    gen = load_generator()
    fams = sorted({r["family_id"] for r in manifest})
    by_genre = defaultdict(list)
    fam_index = {f["family_id"]: f["index"] for f in families}
    for f in families:
        by_genre[f["genre"]].append(f["family_id"])
    rng = np.random.default_rng(sample_seed)
    per_genre = max(1, n_sample // max(1, len(by_genre)))
    picks = []
    for g in sorted(by_genre):
        ids = sorted(by_genre[g])
        picks += [ids[i] for i in sorted(rng.choice(len(ids), size=min(per_genre, len(ids)), replace=False))]
    fonts = gen.discover_fonts(config["font_pool"])
    font_hashes_now = gen.font_file_hashes(fonts)
    font_ok = font_hashes_now == config.get("font_files_sha256")
    total = config["family_offset"] + config["n_families"]
    names = gen.assign_names(config["master_seed"], total)
    names_ok = all(names[fam_index[f["family_id"]]] == f["names"] for f in families)
    man = {r["page_id"]: r for r in manifest}
    qs = {q["qid"]: q for q in queries}
    tmp = Path(tempfile.mkdtemp(prefix="wsc_regen_"))
    try:
        jobs = [(fam_index[fid], config["master_seed"], names[fam_index[fid]], fonts, config["siblings_per_family"], str(tmp),
                 config["png_compress_level"]) for fid in picks]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
                results = list(ex.map(_regen_one, jobs))
        else:
            results = [_regen_one(j) for j in jobs]
        pages = pix_mismatch = byte_mismatch = row_mismatch = q_mismatch = 0
        examples = []
        for res in results:
            for row in res["manifest"]:
                pages += 1
                ref = man[row["page_id"]]
                if row["pixel_checksum"] != ref["pixel_checksum"]:
                    pix_mismatch += 1
                    examples.append((row["page_id"], "pixel checksum"))
                if sha256_file(tmp / row["image_file"]) != sha256_file(set_dir / ref["image_file"]):
                    byte_mismatch += 1
                a = json.loads(json.dumps(gen._jsonable({k: v for k, v in row.items() if k != "png_bytes"})))
                b = {k: v for k, v in ref.items() if k != "png_bytes"}
                if a != b:
                    row_mismatch += 1
                    examples.append((row["page_id"], "manifest row"))
            for q in res["queries"]:
                if json.loads(json.dumps(q)) != qs.get(q["qid"]):
                    q_mismatch += 1
                    examples.append((q["qid"], "query"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"sample_seed": sample_seed, "families": picks, "pages": pages, "pixel_checksum_mismatches": pix_mismatch,
            "png_byte_mismatches": byte_mismatch, "manifest_row_mismatches": row_mismatch, "query_mismatches": q_mismatch,
            "font_files_match_recorded_sha256": font_ok, "entity_names_match": names_ok, "examples": examples[:10]}


# ---------------------------------------------------------------------------
def check_provenance(manifest, queries, config, families, set_dir: Path, export_dir: Path | None, subset: str | None):
    k = config["siblings_per_family"]
    fam_sizes = Counter(r["family_id"] for r in manifest)
    genre_fams = Counter(f["genre"] for f in families)
    strata = Counter(q["stratum"] for q in queries)
    one_per_page = Counter(q["stratum"] for q in queries if q["primary"])
    fonts_used = Counter()
    for r in manifest:
        for q in r["queried"].values():
            fonts_used[q["font"]] += 1
    font_files = set(config.get("font_files_sha256", {}))
    out = {
        "families": len(fam_sizes), "pages": len(manifest), "queries": len(queries),
        "siblings_per_family_all_equal_k": all(v == k for v in fam_sizes.values()),
        "families_per_genre": dict(sorted(genre_fams.items())), "queries_per_stratum": dict(sorted(strata.items())),
        "one_per_page_queries_per_stratum": dict(sorted(one_per_page.items())),
        "font_pool": config["font_pool"], "font_files_recorded": sorted(font_files),
        "dejavu_only": config["font_pool"] == "portable" and font_files <= DEJAVU_FILES and set(fonts_used) <= DEJAVU_FILES,
        "queried_value_fonts": dict(sorted(fonts_used.items())),
        "generator_version": config["generator_version"], "master_seed": config["master_seed"],
    }
    problems = []
    if not out["siblings_per_family_all_equal_k"]:
        problems.append("family sizes differ from K")
    if len(queries) != 3 * len(manifest):
        problems.append("queries != 3 per page")
    if len(set(genre_fams.values())) > 1:
        problems.append("genres unbalanced")
    if not out["dejavu_only"]:
        problems.append("non-DejaVu font")
    if export_dir is not None:
        ex = check_export(manifest, queries, config, export_dir, subset)
        out["export"] = ex
        problems += ex["problems"]
    out["problems"] = problems
    out["violations"] = len(problems)
    return out


def check_export(manifest, queries, config, export_dir: Path, subset: str | None) -> dict:
    problems = []
    meta = json.loads((export_dir / "meta.json").read_text(encoding="utf-8"))
    subset = subset or meta["subset_key"]
    with (export_dir / "corpus_manifest.csv").open(encoding="utf-8", newline="") as fh:
        crow = list(csv.DictReader(fh))
    man_by_id = {r["image_id"]: r for r in manifest}
    if len(crow) != len(manifest) or {r["image_id"] for r in crow} != set(man_by_id):
        problems.append("corpus_manifest image_ids != page manifest image_ids")
    for r in crow:
        m = man_by_id.get(r["image_id"])
        if m is None or r["pixel_checksum"] != m["pixel_checksum"] or r["image_filename"] != f"{m['page_id']}.png":
            problems.append(f"corpus_manifest row mismatch {r['image_id']}")
            break
    pngs = sorted(p.name for p in export_dir.glob("*.png"))
    if pngs != sorted(f"{i}.png" for i in man_by_id):
        problems.append("page files in the corpus dir != manifest")
    # SHA-256 list vs files, and decoded pixels vs manifest (every page)
    listed = {}
    for line in (export_dir / "pages.sha256").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        listed[name] = h
    sha_bad = sum(1 for name in pngs if listed.get(name) != sha256_file(export_dir / name))
    if sha_bad or set(listed) != set(pngs):
        problems.append(f"pages.sha256 disagrees with {sha_bad} files")
    pix_bad = 0
    for name in pngs:
        with Image.open(export_dir / name) as im:
            if pixel_checksum(np.asarray(im.convert("RGB"), dtype=np.uint8)) != man_by_id[name[:-4]]["pixel_checksum"]:
                pix_bad += 1
    if pix_bad:
        problems.append(f"{pix_bad} exported pages differ from the manifest pixels")
    digest = pixel_manifest_digest((r["image_id"], r["pixel_checksum"]) for r in crow)
    if digest != meta.get("pixel_manifest_sha256"):
        problems.append("meta.json pixel_manifest_sha256 != recomputed")
    qrows = load_jsonl(export_dir / "queries.jsonl")
    qrels = load_jsonl(export_dir / "qrels.jsonl")
    qmeta = load_jsonl(export_dir / "query_meta.jsonl")
    n = len(queries)
    exp_q = [f"{subset}_q{i:05d}" for i in range(n)] + [f"{subset}_p{i:05d}" for i in range(n)]
    if [r["qid"] for r in qrows] != exp_q:
        problems.append("qid scheme / order")
    src = queries
    texts_ok = all(qrows[i]["text"] == src[i]["text"] and qrows[n + i]["text"] == src[i]["text_pilot_style"] for i in range(n))
    if not texts_ok:
        problems.append("exported query texts != generator queries")
    page_to_id = {r["page_id"]: r["image_id"] for r in manifest}
    rel_ok = len(qrels) == 2 * n and all(qrels[i]["image_id"] == page_to_id[src[i % n]["page_id"]] and qrels[i]["rel"] == 1
                                         for i in range(2 * n))
    if not rel_ok:
        problems.append("qrels != gold pages")
    meta_ok = len(qmeta) == 2 * n and all(m["qid"] == exp_q[i] and m["variant"] == ("primary" if i < n else "pilot_style")
                                          and m["value"] == src[i % n]["value"] for i, m in enumerate(qmeta))
    if not meta_ok:
        problems.append("query_meta.jsonl inconsistent")
    for key in ("generator_version", "master_seed", "font_files_sha256"):
        if meta.get(key) != config.get(key):
            problems.append(f"meta.json {key} != config.json")
    load = {"attempted": False}
    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from docrobust.data.registry import SUBSETS  # noqa: WPS433
        from docrobust.retrieval.corpus import load_dataset_dir  # noqa: WPS433

        if subset in SUBSETS:
            ds = load_dataset_dir(export_dir.parent, subset)
            load = {"attempted": True, "pages": len(ds.pages), "queries": len(ds.queries),
                    "qrels": sum(len(v) for v in ds.qrels.values()), "upstream_revision": ds.upstream_revision}
            if len(ds.pages) != len(manifest) or len(ds.queries) != 2 * n:
                problems.append("load_dataset_dir counts differ")
            spec = SUBSETS[subset]
            gen_src = getattr(spec, "generated", None)
            if gen_src is None:
                problems.append("registry entry has no generated source")
            else:
                if gen_src.pixel_manifest_sha256 != digest:
                    problems.append("registry pixel_manifest_sha256 != export")
                if gen_src.generator_version != config["generator_version"] or gen_src.master_seed != config["master_seed"]:
                    problems.append("registry generator version / seed != config")
                if dict(gen_src.font_sha256) != config.get("font_files_sha256"):
                    problems.append("registry font hashes != config")
            load["registry_import"] = str(Path(sys.modules["docrobust"].__file__).parent)
        else:
            load["skipped"] = f"subset {subset!r} not in the registry"
    except Exception as exc:  # report, never hide
        problems.append(f"load_dataset_dir failed: {type(exc).__name__}: {exc}")
    return {"dir": str(export_dir), "pages": len(pngs), "queries": len(qrows), "qrels": len(qrels), "pixel_manifest_sha256": digest,
            "pages_sha256_mismatches": sha_bad, "exported_pixel_mismatches": pix_bad, "load_dataset_dir": load, "problems": problems}


# ---------------------------------------------------------------------------
def tie_aware_rank(scores: np.ndarray, gold: int) -> dict:
    """Rank of ``scores[gold]`` with EXACT ties broken uniformly at random (in expectation).

    The repository scores on CUDA in fp16, so near-identical sibling pages can tie exactly;
    the optimistic rule ``1 + #greater`` would hand every tie to the gold page and score a
    fully collapsed model (all siblings tied) as perfect. Returned: best/worst rank of the
    tied block, #tied competitors, expected hit@1, expected reciprocal rank, expected
    nDCG@5 contribution (single relevant item)."""
    g = scores[gold]
    others = np.delete(scores, gold)
    n_greater = int((others > g).sum())
    n_tied = int((others == g).sum())
    ranks = np.arange(n_greater + 1, n_greater + n_tied + 2, dtype=np.float64)  # uniform over the tied block
    return {"rank_best": n_greater + 1, "rank_worst": n_greater + n_tied + 1, "n_tied": n_tied,
            "hit": 1.0 / (n_tied + 1) if n_greater == 0 else 0.0, "rr": float(np.mean(1.0 / ranks)),
            "ndcg5": float(np.mean(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1), 0.0)))}


def cached_snapshot(repo_id: str, sha: str) -> Path | None:
    roots = [HOME_HF / "hub", REPO_ROOT / "data_cache" / "hf" / "hub"]
    if os.environ.get("HF_HOME"):
        roots.insert(0, Path(os.environ["HF_HOME"]) / "hub")
    for root in roots:
        p = root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / sha
        if p.is_dir() and any(p.iterdir()):
            return p
    return None


def retrieval_check(manifest, queries, set_dir: Path, model_key: str, k: int, page_batch: int, query_batch: int, log) -> dict | None:
    repo, sha, base_repo, base_sha = PINNED[model_key]
    snap = cached_snapshot(repo, sha)
    base_ok = base_repo is None or cached_snapshot(base_repo, base_sha) is not None
    if snap is None or not base_ok:
        log(f"[{model_key}] pinned snapshot not in the local HF cache -> skipping (no download attempted)")
        return None
    # strictly offline: never touch the Hub
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(HOME_HF))
    import torch

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from docrobust.retrieval.base import score_matrix

    if model_key == "colmodernvbert":
        from docrobust.retrieval.colpali_family import MODEL_SPECS
    else:
        from docrobust.retrieval.single_vector import MODEL_SPECS
    spec = MODEL_SPECS[model_key]
    wrapper = spec["wrapper"]
    # colpali-family rows ship a zero-config factory bound to the pinned shas; single-vector rows
    # are bare classes whose revision the runner passes explicitly -- do the same here.
    retriever = wrapper(revision=spec.get("revision")) if isinstance(wrapper, type) else wrapper()
    t0 = time.time()
    page_ids = [row["page_id"] for row in manifest]
    images = [Image.open(set_dir / row["image_file"]).convert("RGB") for row in manifest]
    log(f"[{model_key}] embedding {len(images)} pages (batch {page_batch}) on {getattr(retriever, 'device', '?')} ...")
    page_embs = []
    chunk = max(page_batch, 16)  # progress granularity; embeddings are per item, so chunking does not change them
    for start in range(0, len(images), chunk):
        page_embs.extend(retriever.embed_pages(images[start:start + chunk], batch_size=page_batch))
        done = len(page_embs)
        el = time.time() - t0
        log(f"[{model_key}]   {done}/{len(images)} pages, {el:.0f}s elapsed, {done / max(el, 1e-6):.2f} p/s")
    t_pages = time.time() - t0
    log(f"[{model_key}] pages done in {t_pages:.0f}s ({len(images) / max(t_pages, 1e-6):.2f} p/s); "
        f"tokens/page={float(np.mean([e.shape[0] for e in page_embs])) if page_embs[0].ndim == 2 else 1:.0f}")
    results = {"model": spec["model_id"], "revision": spec.get("revision"), "scoring": retriever.scoring, "n_pages": len(images),
               "pages_per_s": round(len(images) / max(t_pages, 1e-6), 3), "chance_within_family": 1.0 / k}
    pid_index = {p: i for i, p in enumerate(page_ids)}
    fam_of = {row["page_id"]: row["family_id"] for row in manifest}
    fam_members = defaultdict(list)
    for row in manifest:
        fam_members[row["family_id"]].append(pid_index[row["page_id"]])
    per_query_rows = []
    for variant, field in (("full", "text"), ("pilot_style", "text_pilot_style")):
        texts = [q[field] for q in queries]
        t1 = time.time()
        q_embs = retriever.embed_queries(texts, batch_size=query_batch)
        scores = score_matrix(q_embs, page_embs, retriever.scoring).numpy()  # (nq, npages)
        log(f"[{model_key}] {variant}: {len(texts)} queries embedded+scored in {time.time() - t1:.0f}s")
        summary = {}
        buckets = defaultdict(lambda: {"within_hit": 0.0, "within_hit_ties_to_gold": 0, "within_rr": 0.0, "tied_gold": 0, "corpus_hit": 0.0,
                                        "corpus_rr": 0.0, "corpus_ndcg5": 0.0, "family_top1": 0.0, "margin": 0.0, "n": 0})
        for qi, q in enumerate(queries):
            gold = pid_index[q["page_id"]]
            row = scores[qi]
            members = fam_members[q["family_id"]]
            fam_scores = row[members]
            gold_pos = members.index(gold)
            wr = tie_aware_rank(fam_scores, gold_pos)
            cr = tie_aware_rank(row, gold)
            others = np.delete(fam_scores, gold_pos)
            margin = float(fam_scores[gold_pos] - others.max())
            top = np.flatnonzero(row == row.max())  # tie-aware: share of top-scoring pages in the query's family
            top1_fam = float(np.mean([fam_of[page_ids[int(t)]] == q["family_id"] for t in top]))
            for key in (q["stratum"], "overall", f"genre:{q['genre']}"):
                b = buckets[key]
                b["n"] += 1
                b["within_hit"] += wr["hit"]
                b["within_hit_ties_to_gold"] += wr["rank_best"] == 1
                b["within_rr"] += wr["rr"]
                b["tied_gold"] += wr["n_tied"] > 0
                b["corpus_hit"] += cr["hit"]
                b["corpus_rr"] += cr["rr"]
                b["corpus_ndcg5"] += cr["ndcg5"]
                b["family_top1"] += top1_fam
                b["margin"] += margin
            per_query_rows.append({"retriever": model_key, "variant": variant, "condition": "clean", "qid": q["qid"], "page_id": q["page_id"],
                                   "family": q["family_id"], "stratum": q["stratum"], "genre": q["genre"],
                                   "rank_best": wr["rank_best"], "rank_worst": wr["rank_worst"], "n_tied": wr["n_tied"],
                                   "hit": round(wr["hit"], 4), "rr": round(wr["rr"], 4),
                                   "corpus_rank_best": cr["rank_best"], "corpus_rank_worst": cr["rank_worst"], "margin": round(margin, 5)})
        for key, b in buckets.items():
            n = b["n"]
            summary[key] = {"n": n, "within_family_acc": round(b["within_hit"] / n, 4), "within_family_mrr": round(b["within_rr"] / n, 4),
                            "within_family_acc_if_ties_went_to_gold": round(b["within_hit_ties_to_gold"] / n, 4),
                            "queries_with_gold_tied_to_a_sibling": b["tied_gold"],
                            "corpus_acc1": round(b["corpus_hit"] / n, 4), "corpus_mrr": round(b["corpus_rr"] / n, 4),
                            "corpus_ndcg5": round(b["corpus_ndcg5"] / n, 4), "family_identified_top1": round(b["family_top1"] / n, 4),
                            "mean_gold_minus_best_sibling": round(b["margin"] / n, 5)}
        results[variant] = summary
        del q_embs, scores
    # embedding geometry: mean-pooled page vectors, cosine within vs across families
    pooled = torch.stack([(e.float().mean(dim=0) if e.ndim == 2 else e.float()) for e in page_embs])
    pooled = torch.nn.functional.normalize(pooled, dim=-1)
    cos = (pooled @ pooled.T).numpy()
    within, across = [], []
    fam_ids = [fam_of[p] for p in page_ids]
    for i in range(len(page_ids)):
        for j in range(i + 1, len(page_ids)):
            (within if fam_ids[i] == fam_ids[j] else across).append(cos[i, j])
    results["pooled_cosine"] = {"within_family_mean": round(float(np.mean(within)), 4), "across_family_mean": round(float(np.mean(across)), 4),
                                "note": "mean-pooled page tokens for multi-vector models; single vector for DSE"}
    results["per_query"] = per_query_rows
    if torch.cuda.is_available():
        results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del retriever, page_embs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, required=True, help="the generator's output folder (manifest.jsonl, text_layer.jsonl, pages/)")
    ap.add_argument("--export-dir", type=Path, default=None, help="the Degradis corpus dir written by --export-degradis (check I)")
    ap.add_argument("--subset", default=None, help="registry key of the export (default: meta.json subset_key)")
    ap.add_argument("--retrieval", default="none", choices=["none", "colmodernvbert", "dse", "both"])
    ap.add_argument("--families", type=int, default=None, help="limit retrieval to the first N families")
    ap.add_argument("--page-batch", type=int, default=8)
    ap.add_argument("--query-batch", type=int, default=16)
    ap.add_argument("--regen-families", type=int, default=20, help="check G: families re-rendered (balanced over genres); 0 = skip")
    ap.add_argument("--regen-seed", type=int, default=20260926, help="check G: sampling seed")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args(argv)

    set_dir = args.set
    manifest = load_jsonl(set_dir / "manifest.jsonl")
    queries = load_jsonl(set_dir / "queries.jsonl")
    text_layer = load_jsonl(set_dir / "text_layer.jsonl")
    families = json.loads((set_dir / "families.json").read_text(encoding="utf-8"))
    config = json.loads((set_dir / "config.json").read_text(encoding="utf-8"))
    k = config["siblings_per_family"]
    report_path = args.report or (set_dir / "validation_report.json")
    log_lines = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"set: {set_dir}  pages={len(manifest)} queries={len(queries)} families={len({r['family_id'] for r in manifest})} k={k}")
    report = {"set": str(set_dir), "validator": "docs/v1_1/ws_c/validate.py",
              "config": {kk: config.get(kk) for kk in ("generator_version", "master_seed", "n_families", "siblings_per_family", "font_pool", "production")}}
    t = time.time()
    report["A_uniqueness"] = a = check_uniqueness(manifest, queries, text_layer, k)
    log(f"A uniqueness: {a['violations']} violations / {a['queries']} queries (primary variant not unique at corpus level: "
        f"{a['primary_variant_corpus_unique_violations']}); informational: corpus-wide raw substring collisions "
        f"{a['corpus_wide_value_collisions']} {a['corpus_collisions_by_stratum_type']}, exact whole-item collisions with another "
        f"family {a['exact_item_collisions_other_family']} (same genre {a['exact_item_collisions_same_genre_other_family']}); "
        f"non-queried duplicates within family: {a['nonqueried_duplicates_within_family']}/{a['nonqueried_varying_values']}")
    report["B_answer_in_source"] = b = check_answer_in_source(manifest, queries, text_layer)
    log(f"B answer-in-source: {b['violations']} violations")
    report["C_disambiguators"] = c = check_disambiguators(manifest, queries, text_layer, k, families)
    log(f"C disambiguator-free: primary {c['violations']} violations, pilot-style {c['violations_pilot_style']} violations; "
        f"family-cue strings/query min/median/max = {c['family_cue_strings_per_query']['min']}/{c['family_cue_strings_per_query']['median']}/"
        f"{c['family_cue_strings_per_query']['max']} (non-entity {c['non_entity_cue_strings_per_query']['min']}/"
        f"{c['non_entity_cue_strings_per_query']['median']}/{c['non_entity_cue_strings_per_query']['max']}); family-cue tokens "
        f"{c['family_cue_tokens_per_query']['min']}/{c['family_cue_tokens_per_query']['median']}/{c['family_cue_tokens_per_query']['max']}; "
        f"entity-stem-only queries: {c['queries_whose_only_family_specific_tokens_are_entity_names']}")
    log(f"A-C done in {time.time() - t:.1f}s")
    t = time.time()
    report["D_glyph_size"], report["E_pixels"] = d, e = pixel_checks(manifest, text_layer, set_dir, args.workers)
    for stratum, g in d.items():
        if not isinstance(g, dict):
            continue
        log(f"D glyph [{stratum:6s}] n={g['n']:4d} digit height px median {g['digit_h_px']['median']:.0f} (min {g['digit_h_px']['min']}, max {g['digit_h_px']['max']}) "
            f"= {g['digit_h_pt_at_200dpi']['median']} pt@200dpi; ink box h median {g['ink_box_h_px']['median']:.0f}, w median {g['ink_box_w_px']['median']:.0f}; font px median {g['font_px']['median']:.0f}")
    log(f"D queried values drawn below the family font size: {d['queried_values_drawn_below_family_font_px']}")
    log(f"E pixels: checksum mismatches {e['checksum_mismatch']}/{e['pages']}, shape bad {e['shape_bad']}; sibling pairs (vs sibling 0) {e['sibling_pairs_vs_sibling0']}, "
        f"pixels differing OUTSIDE varying regions: {e['pixels_differing_outside_varying_regions_total']} (worst pair {e['worst_pair']}); "
        f"mean fraction of pixels differing between siblings {e['mean_fraction_of_pixels_differing_between_siblings']}; "
        f"varying regions cover {e['mean_fraction_of_page_in_varying_regions']} of the page")
    log(f"D-E done in {time.time() - t:.1f}s")
    t = time.time()
    if args.regen_families > 0:
        report["G_regeneration"] = gg = check_regeneration(manifest, queries, set_dir, config, families, args.regen_families, args.regen_seed, args.workers)
        log(f"G regeneration: {len(gg['families'])} families / {gg['pages']} pages re-rendered (sample seed {gg['sample_seed']}): "
            f"pixel mismatches {gg['pixel_checksum_mismatches']}, PNG byte mismatches {gg['png_byte_mismatches']}, "
            f"manifest-row mismatches {gg['manifest_row_mismatches']}, query mismatches {gg['query_mismatches']}; "
            f"font files match recorded SHA-256: {gg['font_files_match_recorded_sha256']}; entity names match: {gg['entity_names_match']}")
        log(f"G done in {time.time() - t:.1f}s")
    report["H_layout"] = h = check_layout(manifest, text_layer)
    log(f"H layout: items outside page {h['items_outside_page']}, queried-value overlaps {h['queried_value_overlaps']}, "
        f"chart plot height px {h['chart_plot_height_px']}, plots below 250 px {h['chart_plots_below_250px']}")
    report["I_provenance"] = pv = check_provenance(manifest, queries, config, families, set_dir, args.export_dir, args.subset)
    log(f"I provenance: families {pv['families']}, pages {pv['pages']}, queries {pv['queries']}, per genre {pv['families_per_genre']}, "
        f"per stratum {pv['queries_per_stratum']}, one-per-page {pv['one_per_page_queries_per_stratum']}, DejaVu only {pv['dejavu_only']}; "
        f"problems: {pv['problems'] or 'none'}")
    if "export" in pv:
        ex = pv["export"]
        log(f"I export: {ex['pages']} pages, {ex['queries']} queries, {ex['qrels']} qrels in {ex['dir']}; pixel manifest sha256 "
            f"{ex['pixel_manifest_sha256']}; load_dataset_dir {ex['load_dataset_dir']}")

    if args.retrieval != "none":
        sub_manifest, sub_queries = manifest, queries
        if args.families:
            keep = sorted({r["family_id"] for r in manifest})[: args.families]
            sub_manifest = [r for r in manifest if r["family_id"] in keep]
            sub_queries = [q for q in queries if q["family_id"] in keep]
        report["F_retrieval"] = {}
        for key in (["colmodernvbert", "dse"] if args.retrieval == "both" else [args.retrieval]):
            try:
                pb = args.page_batch
                if key == "dse":
                    # 3.9 MP pages hit DSE's 2,560-token budget; at batch 2 an 8 GB laptop card spills
                    # into WDDM shared memory (measured: 6.85 GB dedicated + 0.72 GB shared, no progress
                    # in 25+ min). Batch 1 fits (6.1 GB, ~0.26 p/s). Large cards keep batch <= 4.
                    import torch

                    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
                    pb = min(args.page_batch, 1 if vram_gb < 12 else 4)
                res = retrieval_check(sub_manifest, sub_queries, set_dir, key, k, pb, args.query_batch, log)
            except Exception as exc:  # report, never hide
                import traceback

                res = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]}
                log(f"[{key}] FAILED: {res['error']}")
            report["F_retrieval"][key] = res
            if res and "full" in res:
                for variant in ("full", "pilot_style"):
                    s = res[variant]
                    log(f"F {key} [{variant:11s}] within-family acc: overall {s['overall']['within_family_acc']:.3f} "
                        f"table {s['table']['within_family_acc']:.3f} figure {s['figure']['within_family_acc']:.3f} body {s['body']['within_family_acc']:.3f} "
                        f"| corpus acc@1 {s['overall']['corpus_acc1']:.3f} nDCG@5 {s['overall']['corpus_ndcg5']:.3f} family-top1 {s['overall']['family_identified_top1']:.3f}")
                log(f"F {key} pooled cosine within/across families: {res['pooled_cosine']['within_family_mean']}/{res['pooled_cosine']['across_family_mean']}; "
                    f"{res['pages_per_s']} p/s; peak VRAM {res.get('peak_vram_gb')} GB")
                with (set_dir / f"per_query_{key}.jsonl").open("w", encoding="utf-8") as fh:
                    for row in res.pop("per_query"):
                        fh.write(json.dumps(row) + "\n")
    # structural gate: A, B, C (both variants), E, G, H (overlaps / out of page) and I must all be zero
    gate = {
        "A_uniqueness": report["A_uniqueness"]["violations"],
        "B_answer_in_source": report["B_answer_in_source"]["violations"],
        "C_primary": report["C_disambiguators"]["violations"],
        "C_pilot_style": report["C_disambiguators"]["violations_pilot_style"],
        "E_checksums": report["E_pixels"]["checksum_mismatch"] + report["E_pixels"]["shape_bad"],
        "E_pixels_outside_varying_regions": report["E_pixels"]["pixels_differing_outside_varying_regions_total"],
        "H_layout": report["H_layout"]["items_outside_page"] + report["H_layout"]["queried_value_overlaps"],
        "I_provenance": report["I_provenance"]["violations"],
    }
    if "G_regeneration" in report:
        gg = report["G_regeneration"]
        gate["G_regeneration"] = (gg["pixel_checksum_mismatches"] + gg["manifest_row_mismatches"] + gg["query_mismatches"]
                                  + (0 if gg["font_files_match_recorded_sha256"] else 1) + (0 if gg["entity_names_match"] else 1))
    report["gate"] = {"counts": gate, "passed": all(v == 0 for v in gate.values())}
    log(f"GATE {'PASSED' if report['gate']['passed'] else 'FAILED'}: {gate}")
    report["log"] = log_lines
    report_path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log(f"report written: {report_path}")
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
