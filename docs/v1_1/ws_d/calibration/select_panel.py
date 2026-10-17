"""Calibration-panel pages for the hard split: 25 pages each of D1 vidore_v3_finance_en and
D2 realmmrag_finslides (proposed PS-D.c; the rule is fixed before any page is drawn or measured).

Rule
  eligible  every corpus page of the pinned export (data_cache/corpora/<subset>/corpus_manifest.csv)
            except (a) members of pixel-identical groups (same pixel_checksum under different keys:
            D1 17 pages in 4 groups, incl. the blank pages; D2 50 pages in 25 groups), and (b) near-blank
            pages, ink fraction (share of pixels with 8-bit grey < 128) below 0.005, checked only for
            pages the draw reaches;
  D1        six 10-K filings: 25 pages allocated to documents in proportion to their eligible page
            counts (largest remainder, ties by document name), drawn uniformly within each document;
  D2        65 quarterly decks: 25 decks drawn without replacement, then one page per drawn deck;
  seed      numpy default_rng(int(SHA-256("20260925|calibration_panel|<subset>")[:16], 16)); every draw
            is a seeded permutation walked in order, skipping ineligible pages, so the panel is
            reproducible and the reserve order is fixed.
Page ids are the corpus image_ids, so apply_corruption(dataset=<subset key>, image_id=...) seeds exactly
the pixels the shard builder ships (scripts/build_shards.py uses the same keys).

  python select_panel.py            -> panel_pages.csv + panel_selection.json (committed)
  python select_panel.py --stage    -> copies the 50 PNGs to <DATA_ROOT>/data_cache/calibration_pages_ws_d/
                                       and writes its manifest.csv in the July format (hash-checked)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DEGRADIS_DATA_ROOT", r"<home>\Downloads\GenAI Research Project\docrobust"))
CORPORA = DATA_ROOT / "data_cache" / "corpora"
STAGE = DATA_ROOT / "data_cache" / "calibration_pages_ws_d"
SUBSETS = ("vidore_v3_finance_en", "realmmrag_finslides")
N_PER_SUBSET = 25
INK_MIN = 0.005
SEED_BASE = 20260925
FIELDS = ["subset", "rank", "image_id", "doc", "page", "width", "height", "pixel_checksum", "png_sha256",
          "ink_fraction", "stratum_order"]


def seed_for(subset: str) -> int:
    return int(hashlib.sha256(f"{SEED_BASE}|calibration_panel|{subset}".encode()).hexdigest()[:16], 16)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ink_fraction(p: Path) -> float:
    with Image.open(p) as im:
        g = np.asarray(im.convert("L"), dtype=np.uint8)
    return float((g < 128).mean())


def manifest(subset: str) -> list[dict]:
    with (CORPORA / subset / "corpus_manifest.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: r["image_id"])
    return rows


def largest_remainder(counts: dict[str, int], n: int) -> dict[str, int]:
    tot = sum(counts.values())
    quota = {d: n * c / tot for d, c in counts.items()}
    alloc = {d: int(q) for d, q in quota.items()}
    rest = n - sum(alloc.values())
    for d in sorted(quota, key=lambda d: (-(quota[d] - alloc[d]), d))[:rest]:
        alloc[d] += 1
    return alloc


def select(subset: str) -> tuple[list[dict], dict]:
    rows = manifest(subset)
    dup = Counter(r["pixel_checksum"] for r in rows)
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["image_filename"]].append(r)
    rng = np.random.default_rng(seed_for(subset))
    audit = {"seed": seed_for(subset), "seed_label": f"{SEED_BASE}|calibration_panel|{subset}",
             "n_pages": len(rows), "n_documents": len(by_doc),
             "n_pixel_duplicate_members_excluded": sum(1 for r in rows if dup[r["pixel_checksum"]] > 1),
             "near_blank_rejected": [], "ink_min": INK_MIN}

    def eligible(r) -> tuple[bool, float | None]:
        if dup[r["pixel_checksum"]] > 1:
            return False, None
        ink = ink_fraction(CORPORA / subset / f"{r['image_id']}.png")
        if ink < INK_MIN:
            audit["near_blank_rejected"].append({"image_id": r["image_id"], "ink": ink})
            return False, ink
        return True, ink

    picked = []
    if subset == "vidore_v3_finance_en":
        elig_counts = {d: sum(1 for r in rs if dup[r["pixel_checksum"]] == 1) for d, rs in by_doc.items()}
        alloc = largest_remainder(elig_counts, N_PER_SUBSET)
        audit["allocation"] = alloc
        for d in sorted(by_doc):
            order = rng.permutation(len(by_doc[d]))
            k = 0
            for pos, i in enumerate(order):
                if k == alloc[d]:
                    break
                ok, ink = eligible(by_doc[d][i])
                if ok:
                    picked.append((by_doc[d][i], ink, f"{d}#{pos}"))
                    k += 1
    else:
        decks = sorted(by_doc)
        deck_order = rng.permutation(len(decks))
        n = 0
        for dpos, j in enumerate(deck_order):
            if n == N_PER_SUBSET:
                break
            pages = by_doc[decks[j]]
            for pos, i in enumerate(rng.permutation(len(pages))):
                ok, ink = eligible(pages[i])
                if ok:
                    picked.append((pages[i], ink, f"deck{dpos}#{pos}"))
                    n += 1
                    break
        audit["decks_drawn"] = [decks[j] for j in deck_order[:N_PER_SUBSET]]
    if len(picked) != N_PER_SUBSET:
        raise SystemExit(f"{subset}: selected {len(picked)} pages, expected {N_PER_SUBSET}")
    out = []
    for rank, (r, ink, so) in enumerate(picked):
        p = CORPORA / subset / f"{r['image_id']}.png"
        out.append({"subset": subset, "rank": rank, "image_id": r["image_id"], "doc": r["image_filename"],
                    "page": r["page"], "width": r["width"], "height": r["height"],
                    "pixel_checksum": r["pixel_checksum"], "png_sha256": sha256_file(p),
                    "ink_fraction": round(ink, 6), "stratum_order": so})
    return out, audit


def stage(panel: list[dict]) -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subset_key", "image_id", "width", "height", "bytes", "source"])
        for r in panel:
            src = CORPORA / r["subset"] / f"{r['image_id']}.png"
            dst = STAGE / r["subset"] / f"{r['image_id']}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or sha256_file(dst) != r["png_sha256"]:
                shutil.copyfile(src, dst)
            if sha256_file(dst) != r["png_sha256"]:
                raise SystemExit(f"hash mismatch after staging {dst}")
            w.writerow([r["subset"], r["image_id"], r["width"], r["height"], dst.stat().st_size,
                        "corpus_export_v1_1"])
    print(f"staged {len(panel)} pages under {STAGE} (manifest.csv in the July format)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", action="store_true", help="copy the selected pages and write manifest.csv")
    args = ap.parse_args(argv)
    csv_path = HERE / "panel_pages.csv"
    if args.stage:
        with csv_path.open(encoding="utf-8", newline="") as fh:
            panel = list(csv.DictReader(fh))
        stage(panel)
        return 0
    panel, audits = [], {}
    for s in SUBSETS:
        rows, audit = select(s)
        panel += rows
        audits[s] = audit
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(panel)
    audits["panel_pages_csv_sha256"] = sha256_file(csv_path)
    audits["script_sha256"] = sha256_file(Path(__file__))
    (HERE / "panel_selection.json").write_text(json.dumps(audits, indent=1), encoding="utf-8")
    for s in SUBSETS:
        docs = Counter(r["doc"] for r in panel if r["subset"] == s)
        print(f"{s}: {sum(docs.values())} pages from {len(docs)} documents; near-blank rejected "
              f"{len(audits[s]['near_blank_rejected'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
