"""PS-0.4 step 2: per-page glyph covariates from the docTR word boxes (CPU, seconds).

Word filter (proposed PS-0.4a, fixed before any word box exists):
  * keep a word if its recognised value contains at least one alphanumeric character
    (drops rules, bullets and punctuation-only detections, whose box height is not a glyph height);
  * drop vertical text: a word of >= 3 characters whose box is more than 2x taller than wide
    (rotated axis labels and stacked text, where box height measures word length);
  * no confidence filter (small, hard-to-read text is exactly what the covariate must count).
Per page and view:
  median_h_px   median word-box height in native pixels (the PS-0.4 "median glyph height")
  share_lt12    share of kept words with box height < 12 px (the PS-0.4 "share of words below 12 px")
  log2_median_h log2(median_h_px) — the primary regressor of the slope analysis
  valid         n_kept >= 5
The tiled view is primary, the whole-page (calibration) view a sensitivity.

Output: page_glyph.csv (committed; numbers and ids only, no page text) + page_glyph_summary.json.
  python page_covariates.py [--word-box-dir DIR] [--out page_glyph.csv]
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_glyph import (HERE, MIN_WORDS, SMALL_PX, V10_SUBSETS, VERTICAL_MIN_CHARS, VERTICAL_RATIO,  # noqa: E402
                          WORD_BOX_DIR, iter_jsonl, sha256_file, write_json)

VIEWS = ("tiled", "page")
FIELDS = ["subset", "image_id", "width", "height"]
for _v in VIEWS:
    FIELDS += [f"{_v}_n_raw", f"{_v}_n_kept", f"{_v}_n_vertical", f"{_v}_n_nonalnum", f"{_v}_median_h_px",
               f"{_v}_share_lt12", f"{_v}_log2_median_h", f"{_v}_p10_h_px", f"{_v}_p25_h_px", f"{_v}_valid"]
FIELDS += ["tiled_n_tiles", "page_det_scale"]


def keep_word(value: str, x0: float, y0: float, x1: float, y1: float) -> tuple[bool, str]:
    if not any(ch.isalnum() for ch in value):
        return False, "nonalnum"
    h, w = y1 - y0, x1 - x0
    if len(value) >= VERTICAL_MIN_CHARS and h > VERTICAL_RATIO * w:
        return False, "vertical"
    return True, ""


def _q(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def view_stats(words: list) -> dict:
    hs, n_vert, n_non = [], 0, 0
    for value, _conf, x0, y0, x1, y1 in words:
        ok, why = keep_word(value, x0, y0, x1, y1)
        if ok:
            hs.append(y1 - y0)
        elif why == "vertical":
            n_vert += 1
        else:
            n_non += 1
    valid = len(hs) >= MIN_WORDS
    med = statistics.median(hs) if hs else float("nan")
    return {
        "n_raw": len(words), "n_kept": len(hs), "n_vertical": n_vert, "n_nonalnum": n_non,
        "median_h_px": round(med, 2) if hs else "",
        "share_lt12": round(sum(h < SMALL_PX for h in hs) / len(hs), 5) if hs else "",
        "log2_median_h": round(math.log2(med), 5) if hs and med > 0 else "",
        "p10_h_px": round(_q(hs, 0.10), 2) if hs else "", "p25_h_px": round(_q(hs, 0.25), 2) if hs else "",
        "valid": int(valid),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--word-box-dir", type=Path, default=WORD_BOX_DIR)
    ap.add_argument("--out", type=Path, default=HERE / "page_glyph.csv")
    ap.add_argument("--allow-partial", action="store_true", help="tests: do not require all 6,729 pages")
    args = ap.parse_args(argv)

    rows, seen = [], set()
    for s in V10_SUBSETS:
        for d in iter_jsonl(args.word_box_dir / f"{s}.jsonl"):
            key = (d["subset"], d["image_id"])
            if key in seen:
                raise SystemExit(f"duplicate page record {key}")
            seen.add(key)
            row = {"subset": d["subset"], "image_id": d["image_id"], "width": d["width"], "height": d["height"],
                   "tiled_n_tiles": d.get("tiled", {}).get("n_tiles", ""),
                   "page_det_scale": d.get("page", {}).get("det_scale", "")}
            for v in VIEWS:
                if v in d:
                    row.update({f"{v}_{k}": val for k, val in view_stats(d[v]["words"]).items()})
            rows.append(row)
    if not args.allow_partial and len(rows) != 6729:
        raise SystemExit(f"expected 6,729 pages, found {len(rows)} (use --allow-partial for tests)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["subset"], r["image_id"])):
            w.writerow(r)

    summ = defaultdict(dict)
    for s in V10_SUBSETS:
        sub = [r for r in rows if r["subset"] == s]
        for v in VIEWS:
            val = [r for r in sub if r.get(f"{v}_valid") == 1]
            meds = [r[f"{v}_median_h_px"] for r in val]
            shr = [r[f"{v}_share_lt12"] for r in val]
            summ[s][v] = {"n_pages": len(sub), "n_valid": len(val),
                          "median_of_median_h_px": statistics.median(meds) if meds else None,
                          "iqr_median_h_px": [_q(meds, .25), _q(meds, .75)] if meds else None,
                          "mean_share_lt12": (sum(shr) / len(shr)) if shr else None}
    write_json(args.out.with_name(args.out.stem + "_summary.json"),
               {"n_pages": len(rows), "per_subset": summ, "page_glyph_csv_sha256": sha256_file(args.out),
                "definition": {"min_words": MIN_WORDS, "small_px": SMALL_PX,
                               "vertical_rule": f">= {VERTICAL_MIN_CHARS} chars and h > {VERTICAL_RATIO} w",
                               "filter": "value has >= 1 alphanumeric character; no confidence filter"}})
    print(f"wrote {args.out} ({len(rows)} pages)")
    for s, d in summ.items():
        t = d["tiled"]
        if t["n_pages"]:
            print(f"  {s:40s} valid {t['n_valid']}/{t['n_pages']}  median h {t['median_of_median_h_px']}  "
                  f"share<12 {t['mean_share_lt12']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
