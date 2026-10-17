#!/usr/bin/env python
"""gen_families.py -- Degradis v1.1 WS-C: template-collapse family generator.

A *family* is one page template (genre layout, synthetic entity names, headings,
static text, row labels, chart categories) rendered as K *sibling* pages that
differ ONLY in fine values.  Every varying value lives in one of three evidence
strata:

  table   -- a table cell (money / count / decimal / date / code)
  figure  -- a printed data label on a bar or line chart (the value exists on
             the page ONLY as that label)
  body    -- a value inside a sentence of running text

Per family one slot per stratum is *queried*; the other varying slots are
hard, non-queried siblings' noise (they also vary, so siblings differ in every
value cell, as in the v1.0 pilot).  Values are drawn per slot with the pilot's
recipe: the K siblings' values fall one per equal-width sub-band of the slot's
range, then shuffled, followed by a well-posedness guard that re-draws the
family until every queried value string occurs exactly once in its own page's
text layer and nowhere in any sibling (also checked on digits-only forms, so
"48,213" never hides inside "48,213.55").

Queries name the value plus family-level context only (entity names, document
type, an identifier or period, the row / category label).  They are
disambiguator-free with respect to siblings by construction: the only token
that is not shared by all K siblings is the value itself, and every query
carries at least two family cues besides the entity stem.  ``query_pilot``
repeats the v1.0 pilot's phrasing (no entity name; e.g. "Which financial report
lists AMER cash of 7,303 thousand in 2018?") for within-family-only evaluation.

Seeds: family f uses ``numpy.random.default_rng([master_seed, f])`` and entity
names come from a prefix-stable greedy assignment, so any family is
reproducible in isolation and adding families never changes earlier ones.
Genre of family f = GENRES[f % 5] (balanced mix).

Outputs (under --out):
  pages/<page_id>.png     RGB uint8, 1654 x 2339 (A4 @ 200 dpi)
  manifest.jsonl / .csv   one row per page (values per stratum, ink bounding
                          boxes, fonts, pixel checksum)
  queries.jsonl           3 queries per page (one per stratum) + hard distractors
  text_layer.jsonl        every drawn string with its bbox (the page's ground
                          truth text layer)
  families.json           per-family template specification
  config.json             seeds, versions, font files with SHA-256
  demo_contact.png        optional contact sheet (--contact-sheet)
  degradis_export/<subset>/  optional Degradis corpus format (--export-degradis;
                          --export-dir puts it elsewhere, --link hard-links pages)

No network access; fonts are DejaVu (bundled with matplotlib) and/or fonts
already installed under C:\\Windows\\Fonts (recorded with SHA-256).

Production set (v1.1, PS-C / PS-C.a of docs/paper/V1_1_PRESPEC.md): ``--production``
fixes 200 families x 8 siblings, master seed PRODUCTION_SEED, the DejaVu-only font
pool (PS-C.a (b)) and refuses any conflicting option. Changes from 0.1.0 (the
20-family development demo): the BASIC text-layout engine is forced (Pillow picks
RAQM when libraqm is installed, which moves glyphs, so pages would not regenerate
bit-identically on such a machine); a font that fails to load raises instead of
silently falling back to Pillow's default face; the guard allows 400 re-draws
(deterministic either way); absolute font paths are kept out of the written
files; the Degradis export carries both query variants, a meta.json with the
generated-source provenance and a SHA-256 list of the page files. The only
change that moves pixels: every printed chart value gets a white knock-out box,
because in 0.1.0 the plotted line crossed labels on steep segments (a legibility
artefact inside the figure stratum that C3 compares against table cells). It
draws no random numbers, so values, names and layout are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL import __version__ as PIL_VERSION

GENERATOR_VERSION = "ws_c_gen-1.0.0"
PAGE_W, PAGE_H = 1654, 2339  # A4 at 200 dpi
MARGIN = 110
CONTENT_W = PAGE_W - 2 * MARGIN
GENRES = ("statement", "invoice", "purchase_order", "kpi_sheet", "lab_report")
STRATA = ("table", "figure", "body")
DEFAULT_SEED = 20260925  # the 20-family development demo (docs/v1_1/ws_c/demo/)
# Production master seed, fixed 2026-09-26 before any production page was rendered. It
# differs from the demo seed on purpose: with 20260925 the first 20 production families
# would repeat the demo's entity names and values (the demo only differs in fonts), so the
# development evidence would overlap the production set.
PRODUCTION_SEED = 20260926
PRODUCTION_FAMILIES = 200
PRODUCTION_SIBLINGS = 8
PRODUCTION_FONT_POOL = "portable"
PRODUCTION_SUBSET = "template_collapse_v1_1"
GUARD_MAX_ATTEMPTS = 400
LAYOUT_ENGINE = ImageFont.Layout.BASIC
BLACK = (20, 20, 20)
GREY = (90, 90, 90)
LIGHT = (225, 225, 225)
ZEBRA = (244, 246, 249)
ACCENTS = {
    "navy": (31, 56, 100),
    "teal": (18, 96, 96),
    "maroon": (110, 30, 40),
    "slate": (60, 70, 85),
    "forest": (30, 90, 50),
    "plum": (80, 40, 90),
}
FOOTER_NOTE = "Synthetic document generated for the Degradis benchmark. Entities, addresses and figures are fictitious."


# ---------------------------------------------------------------------------
# checksums / hashing
# ---------------------------------------------------------------------------
def pixel_checksum(arr: np.ndarray) -> str:
    """Identical to docrobust.corruptions.base.pixel_checksum (header + raw bytes)."""
    try:
        from docrobust.corruptions.base import pixel_checksum as _pc  # type: ignore

        return _pc(arr)
    except Exception:
        header = f"{arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}:{arr.dtype}".encode()
        return hashlib.sha256(header + np.ascontiguousarray(arr).tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# fonts
# ---------------------------------------------------------------------------
PORTABLE_FONTS = {  # shipped with matplotlib (DejaVu / Bitstream Vera licence)
    "dejavu-sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "sans"),
    "dejavu-serif": ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "serif"),
    "dejavu-mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf", "mono"),
}
WINDOWS_FONTS = {  # proprietary system fonts: rendered glyphs only, files never redistributed
    "arial": ("arial.ttf", "arialbd.ttf", "sans"),
    "calibri": ("calibri.ttf", "calibrib.ttf", "sans"),
    "segoe-ui": ("segoeui.ttf", "segoeuib.ttf", "sans"),
    "verdana": ("verdana.ttf", "verdanab.ttf", "sans"),
    "tahoma": ("tahoma.ttf", "tahomabd.ttf", "sans"),
    "trebuchet": ("trebuc.ttf", "trebucbd.ttf", "sans"),
    "times": ("times.ttf", "timesbd.ttf", "serif"),
    "georgia": ("georgia.ttf", "georgiab.ttf", "serif"),
    "consolas": ("consola.ttf", "consolab.ttf", "mono"),
    "courier-new": ("cour.ttf", "courbd.ttf", "mono"),
}


def _mpl_font_dir() -> Path | None:
    try:
        import matplotlib  # noqa: WPS433

        p = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        return p if p.is_dir() else None
    except Exception:
        return None


def discover_fonts(pool: str) -> dict[str, dict]:
    """name -> {regular, bold, kind, source, sha256_regular, sha256_bold}."""
    found: dict[str, dict] = {}
    if pool in ("portable", "mixed"):
        d = _mpl_font_dir()
        if d is not None:
            for name, (reg, bold, kind) in PORTABLE_FONTS.items():
                if (d / reg).exists() and (d / bold).exists():
                    found[name] = {"regular": str(d / reg), "bold": str(d / bold), "kind": kind, "source": "matplotlib mpl-data (DejaVu)"}
    if pool in ("windows", "mixed"):
        wd = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if wd.is_dir():
            for name, (reg, bold, kind) in WINDOWS_FONTS.items():
                if (wd / reg).exists() and (wd / bold).exists():
                    found[name] = {"regular": str(wd / reg), "bold": str(wd / bold), "kind": kind, "source": "Windows system font (rendered glyphs only)"}
    for spec in found.values():
        spec["regular_file"] = os.path.basename(spec["regular"])
        spec["bold_file"] = os.path.basename(spec["bold"])
        spec["sha256_regular"] = sha256_file(Path(spec["regular"]))
        spec["sha256_bold"] = sha256_file(Path(spec["bold"]))
    return dict(sorted(found.items()))


def public_fonts(fonts: dict[str, dict]) -> dict[str, dict]:
    """Font records for written files: file names + SHA-256, no absolute (machine-local) paths."""
    return {name: {k: v for k, v in spec.items() if k not in ("regular", "bold")} for name, spec in fonts.items()}


def font_file_hashes(fonts: dict[str, dict]) -> dict[str, str]:
    """{font file name: sha256} over every face file the pool can use (regular + bold)."""
    out: dict[str, str] = {}
    for spec in fonts.values():
        out[spec["regular_file"]] = spec["sha256_regular"]
        out[spec["bold_file"]] = spec["sha256_bold"]
    return dict(sorted(out.items()))


def text_engine_versions() -> dict[str, str | bool | None]:
    """Library versions that determine the rendered pixels (recorded for regeneration)."""
    from PIL import features

    out: dict[str, str | bool | None] = {
        "pillow": PIL_VERSION,
        "freetype2": features.version("freetype2"),
        "zlib": features.version("zlib"),
        "raqm_available": bool(features.check("raqm")),
        "layout_engine": "BASIC (forced)",
        "numpy": np.__version__,
    }
    try:
        import matplotlib  # noqa: WPS433

        out["matplotlib"] = matplotlib.__version__  # the DejaVu font files ship with it
    except Exception:
        out["matplotlib"] = None
    return out


# ---------------------------------------------------------------------------
# canvas with a recorded text layer
# ---------------------------------------------------------------------------
class Canvas:
    def __init__(self) -> None:
        self.im = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        self.d = ImageDraw.Draw(self.im)
        self.items: list[dict] = []
        self.regions: list[dict] = []
        self._fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._digit_h: dict[tuple[str, int], int] = {}

    def font(self, path: str, px: int) -> ImageFont.FreeTypeFont:
        key = (path, px)
        if key not in self._fonts:
            # BASIC layout forced (RAQM, when installed, shapes text differently); no silent
            # fallback to Pillow's default face -- a missing font must fail the run.
            self._fonts[key] = ImageFont.truetype(path, px, layout_engine=LAYOUT_ENGINE)
        return self._fonts[key]

    def width(self, s: str, path: str, px: int) -> float:
        return self.font(path, px).getlength(s)

    def digit_height(self, path: str, px: int) -> int:
        key = (path, px)
        if key not in self._digit_h:
            f = self.font(path, px)
            mask, _ = f.getmask2("0123456789")
            bb = mask.getbbox()
            self._digit_h[key] = int(bb[3] - bb[1]) if bb else 0
        return self._digit_h[key]

    def text(self, x: float, y: float, s: str, path: str, px: int, *, fill=BLACK, align: str = "left",
             role: str = "static", slot: str | None = None, stratum: str | None = None,
             value_type: str | None = None, queried: bool = False) -> tuple[int, int, int, int]:
        f = self.font(path, px)
        w = f.getlength(s)
        if align == "right":
            x = x - w
        elif align == "center":
            x = x - w / 2
        xi, yi = int(round(x)), int(round(y))
        self.d.text((xi, yi), s, font=f, fill=fill, anchor="la")
        bm = tuple(int(v) for v in self.d.textbbox((xi, yi), s, font=f, anchor="la"))
        item = {"text": s, "role": role, "bbox": list(bm), "font": os.path.basename(path), "px": px}
        if role != "static":
            mask, off = f.getmask2(s)
            bb = mask.getbbox()
            if bb is not None:
                item["bbox_ink"] = [xi + off[0] + bb[0], yi + off[1] + bb[1], xi + off[0] + bb[2], yi + off[1] + bb[3]]
            else:
                item["bbox_ink"] = list(bm)
            item["digit_h_px"] = self.digit_height(path, px)
            item["slot"] = slot
            item["stratum"] = stratum
            item["value_type"] = value_type
            item["queried"] = bool(queried)
        self.items.append(item)
        return bm

    def region(self, name: str, bbox: tuple[int, int, int, int]) -> None:
        self.regions.append({"name": name, "bbox": [int(v) for v in bbox]})

    def rect(self, box, fill=None, outline=None, width=1):
        self.d.rectangle(box, fill=fill, outline=outline, width=width)

    def line(self, xy, fill=BLACK, width=2):
        self.d.line(xy, fill=fill, width=width)


# ---------------------------------------------------------------------------
# small formatting helpers
# ---------------------------------------------------------------------------
def fmt_num(x: float, decimals: int, sep: bool = True) -> str:
    return f"{x:,.{decimals}f}" if sep else f"{x:.{decimals}f}"


def fmt_date(d: dt.date) -> str:
    return d.strftime("%d %b %Y")


def fmt_datetime(d: dt.datetime) -> str:
    return d.strftime("%d %b %Y %H:%M")


def stratified(rng: np.random.Generator, lo: float, hi: float, k: int) -> np.ndarray:
    """K values, one per equal-width sub-band of [lo, hi], shuffled (pilot recipe)."""
    edges = np.linspace(lo, hi, k + 1)
    vals = rng.uniform(edges[:-1], edges[1:])
    rng.shuffle(vals)
    return vals


def code(rng: np.random.Generator, prefix: str, n: int) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I
    return prefix + "".join(alphabet[i] for i in rng.integers(0, len(alphabet), n))


def digits_only(s: str) -> str:
    return re.sub(r"\D", "", s)


# ---------------------------------------------------------------------------
# synthetic names (fictitious; prefix-stable greedy assignment)
# ---------------------------------------------------------------------------
NAME_PREFIX = ["Ostra", "Kelva", "Brin", "Quill", "Tessa", "Corva", "Fenwr", "Lind", "Orrin", "Selm", "Dunm", "Pell",
               "Thornv", "Wexm", "Craven", "Alder", "Beckr", "Ferro", "Halv", "Marrow", "Tind", "Ravens", "Ells", "Grims",
               "Velst", "Ithac", "Mord", "Ardw", "Galb", "Renm", "Talv", "Vorl", "Zelm", "Polm", "Bramh", "Cinder", "Dover",
               "Eskr", "Falc", "Ivorl", "Jessa", "Kestr", "Merrow", "Rossw", "Umber", "Varr", "Winterm", "Zephyr", "Ashv", "Oldr"]
NAME_SUFFIX = ["fell", "ane", "moor", "mere", "line", "alen", "ight", "ell", "by", "ark", "ard", "vale", "holt", "croft",
               "idge", "wick", "orne", "ale", "worthy", "bury", "rand", "ar", "dale", "en", "ury", "oor", "ane", "ark", "ere", "olt"]
NAME_EXCLUDE = {"Selby", "Kirby", "Harley", "Morley", "Norton", "Stanton", "Belford", "Penrose", "Oakhurst", "Ashby"}
ORG_NOUNS = ["Dental Group", "Logistics", "Foundry", "Textiles", "Orchards", "Robotics", "Marine Supply", "Analytics",
             "Bakery Co.", "Instruments", "Architects", "Veterinary Clinic", "Print Works", "Cold Storage", "Landscaping",
             "Bicycle Works", "Optics", "Furniture Co.", "Ceramics", "Software", "Packaging", "Precision Tools", "Brewing Co.",
             "Aquatics", "Timber Merchants", "Studios", "Engineering", "Nurseries", "Catering", "Freight"]
BANK_NOUNS = ["Savings Bank", "Trust Bank", "Mutual Bank", "Credit Union", "Community Bank", "Capital Bank", "Bancorp", "Securities"]
LAB_NOUNS = ["Analytical Laboratories", "Testing Laboratory", "Materials Lab", "Bioanalytics", "Quality Laboratories", "Assay Services"]
TOWNS = ["Halverton", "Brixmoor", "Cindervale", "Northwick Bay", "Eastmere", "Port Callan", "Redfern Cross", "Silverbrook",
         "Wendover Heath", "Kingsmarsh", "Oakenshaw", "Lower Tilby", "Marston Ferry", "Greyfriars", "Ambleside Park"]
STREETS = ["Mill Road", "Harbour Street", "Orchard Lane", "Station Avenue", "Kiln Street", "Foundry Row", "Bridge Street",
           "Quay Walk", "Cathedral Close", "Meadow Way", "Tannery Lane", "Wharf Road", "Chapel Street", "Ironworks Drive"]
REGIONS = ["North", "South", "East", "West", "Central"]
DIVISIONS = ["Retail Division", "Industrial Products", "Digital Services", "Field Operations", "Wholesale Unit"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def assign_names(master_seed: int, n_families: int) -> list[dict]:
    """Two unique fictitious entity names per family (prefix-stable across n_families)."""
    rng = np.random.default_rng([master_seed, 777])
    used_stems: set[str] = set()
    used_pairs: set[tuple[str, str]] = set()
    out: list[dict] = []

    def new_stem() -> str:
        for _ in range(10000):
            pre = NAME_PREFIX[rng.integers(len(NAME_PREFIX))]
            suf = NAME_SUFFIX[rng.integers(len(NAME_SUFFIX))]
            if pre[-1] in "aeiou" and suf[0] in "aeiou":
                pre = pre[:-1]
            if pre[-1].lower() == suf[0]:  # no doubled consonant at the junction (Renm+moor)
                pre = pre[:-1]
            s = pre + suf
            s = s[0].upper() + s[1:]
            if s in NAME_EXCLUDE or s in used_stems:
                continue
            used_stems.add(s)
            return s
        raise RuntimeError("name pool exhausted")

    for f in range(n_families):
        genre = GENRES[f % len(GENRES)]
        if genre == "statement":
            nouns_a, nouns_b = BANK_NOUNS, ORG_NOUNS
        elif genre == "lab_report":
            nouns_a, nouns_b = LAB_NOUNS, ORG_NOUNS
        else:
            nouns_a, nouns_b = ORG_NOUNS, ORG_NOUNS
        names = {}
        for role, nouns in (("a", nouns_a), ("b", nouns_b)):
            while True:
                stem = new_stem()
                noun = nouns[rng.integers(len(nouns))]
                if (stem, noun) not in used_pairs:
                    used_pairs.add((stem, noun))
                    break
            names[role] = f"{stem} {noun}"
            names[role + "_stem"] = stem
        out.append(names)
    return out


def address(rng: np.random.Generator) -> list[str]:
    return [f"{int(rng.integers(3, 480))} {STREETS[rng.integers(len(STREETS))]}",
            f"{TOWNS[rng.integers(len(TOWNS))]} {int(rng.integers(10000, 99999))}"]


# ---------------------------------------------------------------------------
# shared drawing pieces
# ---------------------------------------------------------------------------
def draw_header(cv: Canvas, st: dict, title: str, left_lines: list[str], right_lines: list[tuple[str, str]]) -> int:
    """Entity block left, document title + key/value lines right. Returns bottom y."""
    fb, fr = st["text_bold"], st["text_reg"]
    acc = st["accent_rgb"]
    y = MARGIN
    cv.text(MARGIN, y, st["entity_a"], fb, st["heading_px"], fill=acc)
    yy = y + st["heading_px"] + 14
    for line in left_lines:
        cv.text(MARGIN, yy, line, fr, st["small_px"], fill=GREY)
        yy += st["small_px"] + 8
    cv.text(PAGE_W - MARGIN, y, title, fb, st["title_px"], fill=acc, align="right")
    ty = y + st["title_px"] + 18
    for key, val in right_lines:
        val_font = fb if key.lower().startswith(("invoice no", "po number", "report no", "account n")) else fr
        vpx = st["small_px"]
        while vpx > 18 and cv.width(val, val_font, vpx) > 420:
            vpx -= 1
        cv.text(PAGE_W - MARGIN - 680, ty, key, fr, st["small_px"], fill=GREY)
        cv.text(PAGE_W - MARGIN, ty, val, val_font, vpx, align="right")
        ty += st["small_px"] + 10
    bottom = max(yy, ty) + 16
    cv.line([(MARGIN, bottom), (PAGE_W - MARGIN, bottom)], fill=acc, width=4)
    return bottom + 30


def draw_footer(cv: Canvas, st: dict, ref: str) -> None:
    y = PAGE_H - MARGIN - 40
    cv.line([(MARGIN, y - 18), (PAGE_W - MARGIN, y - 18)], fill=LIGHT, width=2)
    cv.text(MARGIN, y, ref, st["text_reg"], st["tiny_px"], fill=GREY)
    cv.text(PAGE_W - MARGIN, y, "Page 1 of 1", st["text_reg"], st["tiny_px"], fill=GREY, align="right")
    cv.text(MARGIN, y + st["tiny_px"] + 8, FOOTER_NOTE, st["text_reg"], st["tiny_px"] - 4, fill=(150, 150, 150))


def draw_kv_block(cv: Canvas, st: dict, x: int, y: int, heading: str, lines: list[str]) -> int:
    cv.text(x, y, heading, st["text_bold"], st["small_px"], fill=st["accent_rgb"])
    yy = y + st["small_px"] + 10
    for line in lines:
        cv.text(x, yy, line, st["text_reg"], st["body_px"])
        yy += st["body_px"] + 8
    return yy


def draw_table(cv: Canvas, st: dict, x: int, y: int, col_w: list[int], headers: list[str], rows: list[list],
               *, right_cols: set[int], center_cols: set[int] = frozenset(), total_rows: int = 0) -> int:
    """rows: list of rows; each cell is a str or a dict(text, slot, stratum, value_type, queried, derived)."""
    px = st["table_px"]
    row_h = int(px * 1.75)
    acc = st["accent_rgb"]
    fr, fb, fn = st["text_reg"], st["text_bold"], st["num_reg"]
    total_w = sum(col_w)
    # header
    cv.rect([x, y, x + total_w, y + row_h], fill=acc)
    cx = x
    for j, h in enumerate(headers):
        pad = 14
        if j in right_cols:
            cv.text(cx + col_w[j] - pad, y + (row_h - px) // 2 - 2, h, fb, px, fill="white", align="right")
        elif j in center_cols:
            cv.text(cx + col_w[j] / 2, y + (row_h - px) // 2 - 2, h, fb, px, fill="white", align="center")
        else:
            cv.text(cx + pad, y + (row_h - px) // 2 - 2, h, fb, px, fill="white")
        cx += col_w[j]
    yy = y + row_h
    n = len(rows)
    for i, row in enumerate(rows):
        is_total = i >= n - total_rows
        if st["zebra"] and i % 2 == 1 and not is_total:
            cv.rect([x, yy, x + total_w, yy + row_h], fill=ZEBRA)
        if is_total:
            cv.line([(x, yy), (x + total_w, yy)], fill=acc, width=2)
        cx = x
        for j, cell in enumerate(row):
            pad = 14
            if isinstance(cell, dict):
                s = cell["text"]
                font = st["num_bold"] if is_total else fn
                kw = dict(role="value_derived" if cell.get("derived") else "value", slot=cell.get("slot"),
                          stratum=cell.get("stratum"), value_type=cell.get("value_type"), queried=cell.get("queried", False))
            else:
                s = cell
                font = fb if is_total else fr
                kw = dict(role="static")
            cpx = px
            if s:  # shrink-to-fit (static cells normally; value cells only as a last resort)
                while cpx > 16 and cv.width(s, font, cpx) > col_w[j] - 2 * pad:
                    cpx -= 1
            ty = yy + (row_h - cpx) // 2 - 2
            if j in right_cols:
                cv.text(cx + col_w[j] - pad, ty, s, font, cpx, align="right", **kw)
            elif j in center_cols:
                cv.text(cx + col_w[j] / 2, ty, s, font, cpx, align="center", **kw)
            else:
                cv.text(cx + pad, ty, s, font, cpx, **kw)
            cx += col_w[j]
        yy += row_h
        if st["grid"]:
            cv.line([(x, yy), (x + total_w, yy)], fill=LIGHT, width=1)
    if st["grid"]:
        cx = x
        for w in col_w[:-1]:
            cx += w
            cv.line([(cx, y + row_h), (cx, yy)], fill=LIGHT, width=1)
    cv.rect([x, y, x + total_w, yy], outline=acc, width=2)
    return yy


def _nice_ceil(v: float) -> float:
    if v <= 0:
        return 0.0
    mag = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * mag >= v:
            return m * mag
    return 10 * mag


def _nice_floor(v: float) -> float:
    if v <= 0:
        return 0.0
    mag = 10 ** math.floor(math.log10(v))
    best = mag
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8):
        if m * mag <= v:
            best = m * mag
    return best


def draw_chart(cv: Canvas, st: dict, box: tuple[int, int, int, int], title: str, cats: list[str], nums: list[float],
               labels: list[str], *, slot_prefix: str, queried_index: int, value_type: str, y_zero: bool = True,
               unit_note: str = "", axis_range: tuple[float, float] | None = None) -> None:
    """Bar or line chart (st['chart_kind']) whose printed data labels are the figure stratum.

    ``axis_range`` is the FAMILY-level value range of the plotted slots: the axis and its tick
    labels are derived from it (not from the sibling's data), so ticks are identical across
    siblings and only bar heights / points / printed labels vary."""
    x0, y0, x1, y1 = box
    acc = st["accent_rgb"]
    fr, fb = st["text_reg"], st["text_bold"]
    px_axis, px_lab = st["axis_px"], st["chart_label_px"]
    cv.text(x0, y0, title, fb, st["small_px"], fill=acc)
    if unit_note:
        cv.text(x1, y0 + 4, unit_note, fr, st["tiny_px"], fill=GREY, align="right")
    plot_left, plot_top = x0 + 150, y0 + st["small_px"] + 40
    plot_right, plot_bottom = x1 - 30, y1 - px_axis - 30
    cv.region("chart_plot", (plot_left - 4, plot_top - px_lab - 28, plot_right + 4, plot_bottom + 2))
    if axis_range is not None:
        lo_r, hi_r = axis_range
        if y_zero:
            low_v, top_v = 0.0, _nice_ceil(hi_r * 1.15)
        else:
            low_v, top_v = _nice_floor(lo_r * 0.93), _nice_ceil(hi_r * 1.07)
    else:
        vmax = max(nums)
        vmin = 0.0 if y_zero else min(nums)
        span = (vmax - vmin) or 1.0
        top_v = vmax + 0.18 * span
        low_v = vmin if y_zero else vmin - 0.12 * span

    def ypos(v: float) -> float:
        return plot_bottom - (v - low_v) / (top_v - low_v) * (plot_bottom - plot_top)
    # gridlines + y ticks (static: rounded nice numbers)
    n_ticks = 4
    for t in range(n_ticks + 1):
        v = low_v + (top_v - low_v) * t / n_ticks
        yy = ypos(v)
        cv.line([(plot_left, yy), (plot_right, yy)], fill=LIGHT, width=1)
        cv.text(plot_left - 12, yy - px_axis / 2, _nice_tick(v, top_v - low_v), fr, px_axis, fill=GREY, align="right")
    cv.line([(plot_left, plot_top), (plot_left, plot_bottom), (plot_right, plot_bottom)], fill=GREY, width=2)
    n = len(cats)
    slot_w = (plot_right - plot_left) / n
    centers = [plot_left + slot_w * (i + 0.5) for i in range(n)]
    if st["chart_kind"] == "bar":
        bw = slot_w * 0.56
        anchors = []
        for i, (cx, v) in enumerate(zip(centers, nums)):
            yv = ypos(v)
            cv.rect([cx - bw / 2, yv, cx + bw / 2, plot_bottom], fill=acc if i != queried_index or not st["highlight_bar"] else st["accent2_rgb"])
            anchors.append((cx, yv - px_lab - 8))
        pts = []
    else:
        pts = [(cx, ypos(v)) for cx, v in zip(centers, nums)]
        cv.line(pts, fill=acc, width=5)
        anchors = [(cx, cy - px_lab - 22) for cx, cy in pts]
    # 1.0.0: a white knock-out box behind every printed value, so neither the plotted line (0.1.0: it
    # crossed labels on steep segments) nor a gridline runs through the digits. Drawn before the
    # markers, so markers stay visible; inside the chart-plot region, which varies across siblings.
    flab = cv.font(fb, px_lab)
    for (ax, ay), lab in zip(anchors, labels):
        xi, yi = int(round(ax - flab.getlength(lab) / 2)), int(round(ay))
        bb = cv.d.textbbox((xi, yi), lab, font=flab, anchor="la")
        cv.rect([bb[0] - 5, bb[1] - 3, bb[2] + 5, bb[3] + 3], fill="white")
    for cx, cy in pts:
        cv.d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=acc, outline="white", width=2)
    for i, (ax, ay) in enumerate(anchors):
        cv.text(ax, ay, labels[i], fb, px_lab, align="center", role="value", slot=f"{slot_prefix}{i}",
                stratum="figure", value_type=value_type, queried=(i == queried_index))
    for cx, c in zip(centers, cats):
        cv.text(cx, plot_bottom + 12, c, fr, px_axis, fill=GREY, align="center")


def _nice_tick(v: float, span: float) -> str:
    if span >= 1000:
        return f"{v:,.0f}"
    if span >= 50:
        return f"{v:.0f}"
    return f"{v:.1f}"


def draw_paragraph(cv: Canvas, st: dict, x: int, y: int, max_w: int, segments: list[dict], *, px: int | None = None) -> int:
    """Word-wrapped running text; value segments are drawn as their own text items.

    A value token advances the pen by the FAMILY-wide maximum width of that slot
    (``st['slot_widths']``), so the words after it sit at identical positions on
    every sibling page and only the value's own glyphs differ."""
    px = px or st["body_px"]
    path = st["text_reg"]
    f = cv.font(path, px)
    slot_widths = st.get("slot_widths", {})
    tokens: list[dict] = []
    for i, seg in enumerate(segments):
        if seg.get("slot"):
            tokens.append({"t": seg["text"], "slot": seg["slot"], "stratum": seg.get("stratum"), "vt": seg.get("value_type"),
                           "queried": seg.get("queried", False), "glue": False})
        else:
            words = seg["text"].split(" ")
            first = True
            for w in words:
                if not w:
                    continue
                glue = first and i > 0 and not seg["text"].startswith(" ") and segments[i - 1].get("slot") is not None
                tokens.append({"t": w, "slot": None, "glue": glue})
                first = False
    space_w = f.getlength(" ")
    lines: list[list[dict]] = []
    cur: list[dict] = []
    cur_w = 0.0
    for tok in tokens:
        tw = f.getlength(tok["t"])
        if tok["slot"] is not None:
            tw = max(tw, slot_widths.get(tok["slot"], 0.0))
        add = tw if (not cur or tok["glue"]) else tw + space_w
        if cur and cur_w + add > max_w:
            lines.append(cur)
            cur, cur_w = [tok], tw
        else:
            cur.append(tok)
            cur_w += add
    if cur:
        lines.append(cur)
    line_h = int(px * 1.55)
    yy = y
    for line in lines:
        xx = float(x)
        for j, tok in enumerate(line):
            if j > 0 and not tok["glue"]:
                xx += space_w
            if tok["slot"] is None:
                cv.text(xx, yy, tok["t"], path, px)
                xx += f.getlength(tok["t"])
            else:
                cv.text(xx, yy, tok["t"], path, px, role="value", slot=tok["slot"], stratum=tok["stratum"],
                        value_type=tok["vt"], queried=tok["queried"])
                xx += max(f.getlength(tok["t"]), slot_widths.get(tok["slot"], 0.0))
        yy += line_h
    return yy


# ---------------------------------------------------------------------------
# family specification (static part) and sibling values (varying part)
# ---------------------------------------------------------------------------
def base_style(rng: np.random.Generator, fonts: dict[str, dict]) -> dict:
    names = list(fonts)
    text_fonts = [n for n in names if fonts[n]["kind"] != "mono"] or names
    mono_fonts = [n for n in names if fonts[n]["kind"] == "mono"]
    tf = text_fonts[rng.integers(len(text_fonts))]
    use_mono = bool(mono_fonts) and rng.random() < 0.3
    nf = mono_fonts[rng.integers(len(mono_fonts))] if use_mono else tf
    accent_name = list(ACCENTS)[rng.integers(len(ACCENTS))]
    accent2 = list(ACCENTS)[rng.integers(len(ACCENTS))]
    body_px = int(rng.integers(26, 31))
    st = {
        "text_font": tf, "num_font": nf,
        "text_reg": fonts[tf]["regular"], "text_bold": fonts[tf]["bold"],
        "num_reg": fonts[nf]["regular"], "num_bold": fonts[nf]["bold"],
        "accent": accent_name, "accent_rgb": ACCENTS[accent_name], "accent2_rgb": ACCENTS[accent2],
        "heading_px": int(rng.integers(40, 49)), "title_px": int(rng.integers(34, 41)),
        "body_px": body_px, "small_px": body_px - 2, "tiny_px": 20,
        "table_px": int(rng.integers(24, 30)), "chart_label_px": int(rng.integers(20, 27)), "axis_px": 21,
        "zebra": bool(rng.random() < 0.5), "grid": bool(rng.random() < 0.7),
        "chart_kind": "bar" if rng.random() < 0.65 else "line", "highlight_bar": False,
    }
    return st


def month_labels(end_month: int, end_year: int, n: int) -> list[str]:
    out = []
    m, y = end_month, end_year
    for _ in range(n):
        out.append(f"{MONTHS[m - 1]} {str(y)[2:]}")
        m -= 1
        if m == 0:
            m, y = 12, y - 1
    return out[::-1]


class Family:
    """Builds the static spec, draws sibling values, renders pages, composes queries."""

    def __init__(self, index: int, master_seed: int, names: dict, fonts: dict[str, dict], k: int):
        self.index = index
        self.family_id = f"F{index:03d}"
        self.genre = GENRES[index % len(GENRES)]
        self.k = k
        self.master_seed = master_seed
        self.names = names
        self.fonts = fonts
        self.rng = np.random.default_rng([master_seed, index])
        self.st = base_style(self.rng, fonts)
        self.spec = getattr(self, f"spec_{self.genre}")()

    # ---- static specs ------------------------------------------------------
    def _period(self) -> dict:
        year = int(self.rng.integers(2022, 2026))
        month = int(self.rng.integers(1, 13))
        first = dt.date(year, month, 1)
        last = (first.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)
        return {"year": year, "month": month, "first": first, "last": last,
                "label": f"{first.strftime('%B %Y')}", "short": f"{MONTHS[month - 1]} {year}"}

    def spec_statement(self) -> dict:
        r = self.rng
        p = self._period()
        descs_pool = ["Card purchase - office supplies", "Payroll transfer", "Supplier payment - utilities",
                      "Client receipt - invoice settlement", "Merchant services deposit", "Insurance premium",
                      "Rent - commercial premises", "Cash deposit", "Loan repayment", "Software subscription",
                      "Fuel card settlement", "Equipment lease", "Customer refund issued", "Interest on deposit account"]
        credit_like = {"Client receipt - invoice settlement", "Merchant services deposit", "Cash deposit", "Interest on deposit account"}
        idx = r.permutation(len(descs_pool))[:10]
        rows = []
        days = sorted(r.choice(np.arange(1, p["last"].day + 1), size=10, replace=False).tolist())
        for i, j in enumerate(idx):
            d = descs_pool[j]
            lo = float(r.uniform(200, 3000))
            rows.append({"date": fmt_date(dt.date(p["year"], p["month"], int(days[i]))), "desc": d,
                         "side": "Credit" if d in credit_like else "Debit", "lo": lo, "hi": lo * float(r.uniform(1.6, 3.0))})
        q_row = int(r.integers(10))
        q_type = "money" if r.random() < 0.7 else "code"
        chart_cats = month_labels(p["month"], p["year"], 6)
        return {
            "period": p, "rows": rows, "q_row": q_row, "q_table_type": q_type,
            "account_masked": f"**** **** {int(r.integers(1000, 9999))}",
            "statement_date": fmt_date(p["last"] + dt.timedelta(days=2)),
            "addr_a": address(r), "addr_b": address(r), "currency": "USD",
            "opening_range": (20000.0, 90000.0),
            "chart_title": "Month-end balance, last 6 months", "chart_cats": chart_cats,
            "chart_range": (20000.0, 95000.0), "q_bar": int(r.integers(6)),
            "body_range": (100.0, 990.0),
        }

    def spec_invoice(self) -> dict:
        r = self.rng
        p = self._period()
        pool = ["Anodised aluminium bracket, 120 mm", "Stainless hex bolt M8 x 40 (box of 100)", "On-site calibration service",
                "Industrial adhesive, 5 L drum", "Replacement filter cartridge, type F2", "CNC machining, per hour",
                "Powder coating, RAL 7016, per m2", "Freight and handling", "Technical drawing revision", "Safety inspection visit",
                "Bearing assembly 6205-2RS", "Control panel enclosure, IP65", "Hydraulic hose, 3/8 in, per metre", "Extended warranty, 12 months"]
        idx = r.permutation(len(pool))[:7]
        rows = []
        for j in idx:
            lo = float(r.uniform(100, 900))
            rows.append({"desc": pool[j], "lo": lo, "hi": lo * float(r.uniform(1.5, 2.5)), "qty_hi": int(r.integers(6, 48))})
        inv_date = dt.date(p["year"], p["month"], int(r.integers(1, 28)))
        return {
            "period": p, "rows": rows, "q_row": int(r.integers(7)), "q_col": "unit_price" if r.random() < 0.6 else "amount",
            "inv_no": f"INV-{p['year']}-{int(r.integers(100, 9999)):04d}", "inv_date": fmt_date(inv_date),
            "due_date": fmt_date(inv_date + dt.timedelta(days=30)), "cust_ref": code(r, "CR-", 5),
            "tax_rate": float(r.choice([0.0, 5.0, 7.5, 8.25, 10.0, 20.0])), "addr_a": address(r), "addr_b": address(r),
            "shipping_range": (20.0, 480.0), "body_range": (1000.0, 9900.0),
            "chart_title": "Billing history - last 6 invoices to this customer", "chart_cats": month_labels(p["month"], p["year"], 6),
            "chart_range": (2000.0, 30000.0), "q_bar": int(r.integers(6)),
        }

    def spec_purchase_order(self) -> dict:
        r = self.rng
        p = self._period()
        pool = [("MRO-10442", "Nitrile gloves, size L (box of 200)"), ("ELC-20817", "Contactor 3-pole 40 A, 24 V coil"),
                ("PLM-30291", "Ball valve DN25 stainless"), ("FAS-40118", "Rivet nut M6 (bag of 500)"),
                ("PKG-50662", "Stretch film 500 mm x 300 m"), ("TLS-60374", "Cordless drill driver 18 V kit"),
                ("CHM-70915", "Degreaser concentrate, 20 L"), ("SAF-80233", "Hi-vis vest class 2"),
                ("ELC-21590", "LED high-bay fitting 150 W"), ("PLM-31877", "PTFE thread seal tape (pack of 10)"),
                ("MRO-11205", "Lithium grease cartridge 400 g"), ("TLS-61042", "Torque wrench 1/2 in, 40-200 Nm")]
        idx = r.permutation(len(pool))[:7]
        rows = []
        for j in idx:
            lo = float(r.uniform(10, 500))
            rows.append({"code": pool[j][0], "desc": pool[j][1], "lo": lo, "hi": lo * float(r.uniform(1.5, 2.6)), "qty_hi": int(r.integers(8, 160))})
        od = dt.date(p["year"], p["month"], int(r.integers(1, 28)))
        cc = f"CC-{int(r.integers(100, 999))}"
        cost_centres = [f"CC-{int(r.integers(100, 999))} {n}" for n in ["Maintenance", "Production", "Facilities", "Logistics", "Quality"]]
        return {
            "period": p, "rows": rows, "q_row": int(r.integers(7)), "q_col": "unit_cost" if r.random() < 0.5 else "extended",
            "po_no": f"PO-{str(p['year'])[2:]}-{int(r.integers(1000, 99999)):05d}", "order_date": fmt_date(od),
            "delivery_date": fmt_date(od + dt.timedelta(days=int(r.integers(7, 35)))), "terms": str(r.choice(["Net 30", "Net 45", "Net 60", "2/10 net 30"])),
            "cc": cc, "cost_centres": cost_centres, "addr_a": address(r), "addr_b": address(r),
            "freight_range": (50.0, 900.0), "body_range": (50000.0, 400000.0),
            "chart_title": "Committed spend by cost centre - quarter to date", "chart_cats": [c.split(" ")[0] for c in cost_centres],
            "chart_range": (10000.0, 120000.0), "q_bar": int(r.integers(5)),
        }

    def spec_kpi_sheet(self) -> dict:
        r = self.rng
        p = self._period()
        rev_t = float(r.uniform(800, 2500))
        rows = [
            {"kpi": "Net revenue", "unit": "USD k", "target": round(rev_t, 1), "dec": 1, "spread": 0.15, "queryable": True},
            {"kpi": "Gross margin", "unit": "%", "target": round(float(r.uniform(35, 60)), 1), "dec": 1, "spread": 0.12, "queryable": False},
            {"kpi": "Operating expenses", "unit": "USD k", "target": round(float(r.uniform(300, 1200)), 1), "dec": 1, "spread": 0.15, "queryable": True},
            {"kpi": "New customers", "unit": "count", "target": int(r.integers(1000, 5000)), "dec": 0, "spread": 0.25, "queryable": True},
            {"kpi": "Churn rate", "unit": "%", "target": round(float(r.uniform(1.0, 4.5)), 2), "dec": 2, "spread": 0.3, "queryable": False},
            {"kpi": "Net promoter score", "unit": "pts", "target": int(r.integers(20, 70)), "dec": 0, "spread": 0.3, "queryable": False},
            {"kpi": "Support tickets resolved", "unit": "count", "target": int(r.integers(1500, 9000)), "dec": 0, "spread": 0.2, "queryable": True},
            {"kpi": "Platform uptime", "unit": "%", "target": 99.9, "dec": 2, "spread": 0.0045, "queryable": True},
        ]
        queryable = [i for i, row in enumerate(rows) if row["queryable"]]
        body_kind = "cash" if r.random() < 0.5 else "headcount"
        if self.st["chart_kind"] == "line":
            cats = [f"W{int(w):02d}" for w in range(max(1, p['month'] * 4 - 7), p['month'] * 4 + 1)]
            chart = {"title": "Weekly active users, last 8 weeks (thousands)", "cats": cats, "range": (200.0, 900.0), "dec": 1, "unit": "thousands"}
        else:
            chart = {"title": "Net revenue by region (USD k)", "cats": REGIONS, "range": (150.0, 900.0), "dec": 1, "unit": "USD k"}
        return {
            "period": p, "rows": rows, "q_row": int(queryable[r.integers(len(queryable))]), "q_col": "actual" if r.random() < 0.7 else "ytd",
            "division": DIVISIONS[r.integers(len(DIVISIONS))], "body_kind": body_kind,
            "body_range": (1000000.0, 9900000.0) if body_kind == "cash" else (1000.0, 4999.0),
            "covenant": f"{int(r.integers(5, 20)) * 100000:,}", "chart": chart, "q_bar": int(r.integers(len(chart["cats"]))),
            "sheet_no": f"KPI-{p['year']}-{p['month']:02d}-{int(r.integers(10, 99))}",
        }

    def spec_lab_report(self) -> dict:
        r = self.rng
        p = self._period()
        rows = [
            {"param": "Assay (as labelled)", "method": "HPLC, SOP-A-114", "unit": "%", "spec": "95.0 - 105.0", "lo": 95.5, "hi": 104.5, "dec": 2, "queryable": True},
            {"param": "Water content (KF)", "method": "Karl Fischer, SOP-W-021", "unit": "%", "spec": "<= 5.0", "lo": 1.2, "hi": 4.8, "dec": 2, "queryable": False},
            {"param": "pH (1% solution)", "method": "Potentiometric, SOP-P-007", "unit": "-", "spec": "5.5 - 7.5", "lo": 5.6, "hi": 7.4, "dec": 2, "queryable": False},
            {"param": "Lead (Pb)", "method": "ICP-MS, SOP-M-033", "unit": "mg/kg", "spec": "<= 1.0", "lo": 0.05, "hi": 0.95, "dec": 3, "queryable": False},
            {"param": "Viscosity (25 C)", "method": "Rotational, SOP-V-002", "unit": "mPa.s", "spec": "1,500 - 4,500", "lo": 1600, "hi": 4400, "dec": 0, "queryable": True},
            {"param": "Density (20 C)", "method": "Oscillating U-tube, SOP-D-010", "unit": "g/mL", "spec": "1.010 - 1.060", "lo": 1.012, "hi": 1.058, "dec": 4, "queryable": True},
            {"param": "Conductivity", "method": "Conductometry, SOP-C-015", "unit": "uS/cm", "spec": "<= 900", "lo": 150, "hi": 850, "dec": 1, "queryable": True},
            {"param": "Particle size D50", "method": "Laser diffraction, SOP-S-041", "unit": "um", "spec": "30 - 80", "lo": 32, "hi": 78, "dec": 1, "queryable": False},
        ]
        queryable = [i for i, row in enumerate(rows) if row["queryable"]]
        received = dt.date(p["year"], p["month"], int(r.integers(1, 15)))
        q_type = "result" if r.random() < 0.7 else "date"
        return {
            "period": p, "rows": rows, "q_row": int(queryable[r.integers(len(queryable))]) if q_type == "result" else int(r.integers(8)),
            "q_table_type": q_type, "report_no": f"COA-{str(p['year'])[2:]}-{int(r.integers(1000, 99999)):05d}",
            "lot": code(r, "LOT-", 5), "product": str(r.choice(["Sodium citrate solution 30%", "Polymer dispersion grade PD-40",
                                                                   "Industrial cleaning concentrate", "Buffered saline, 10x",
                                                                   "Glycerol USP grade", "Surfactant blend SB-12"])),
            "received": received, "received_s": fmt_date(received), "reported_s": fmt_date(received + dt.timedelta(days=14)),
            "addr_a": address(r), "addr_b": address(r), "body_range": (100.0, 990.0),
            "chart_title": "Dissolution profile (% released)", "chart_cats": ["5 min", "10 min", "15 min", "20 min", "30 min", "45 min"],
            "chart_bands": [(20, 32), (38, 50), (55, 66), (70, 80), (83, 91), (93, 99.5)], "q_bar": int(r.integers(6)),
        }

    # ---- sibling values ---------------------------------------------------------
    def draw_values(self) -> list[dict]:
        return getattr(self, f"values_{self.genre}")()

    def values_statement(self) -> list[dict]:
        r, sp, k = self.rng, self.spec, self.k
        vals = [dict() for _ in range(k)]
        amounts = [stratified(r, row["lo"], row["hi"], k) for row in sp["rows"]]
        opening = stratified(r, *sp["opening_range"], k)
        bars = [stratified(r, *sp["chart_range"], k) for _ in sp["chart_cats"]]
        interest = stratified(r, *sp["body_range"], k)
        for s in range(k):
            v = vals[s]
            bal = round(float(opening[s]), 2)
            v["opening"] = fmt_num(bal, 2)
            tot_d = tot_c = 0.0
            for i, row in enumerate(sp["rows"]):
                a = round(float(amounts[i][s]), 2)
                v[f"ref{i}"] = code(r, "TXN-", 6)
                v[f"amt{i}"] = fmt_num(a, 2)
                if row["side"] == "Debit":
                    bal -= a
                    tot_d += a
                else:
                    bal += a
                    tot_c += a
                v[f"bal{i}"] = fmt_num(bal, 2)
            v["total_debits"], v["total_credits"], v["closing"] = fmt_num(tot_d, 2), fmt_num(tot_c, 2), fmt_num(bal, 2)
            for i in range(len(sp["chart_cats"])):
                v[f"bar{i}"] = fmt_num(round(float(bars[i][s])), 0)
            v["body"] = fmt_num(round(float(interest[s]), 2), 2)
        return vals

    def values_invoice(self) -> list[dict]:
        r, sp, k = self.rng, self.spec, self.k
        vals = [dict() for _ in range(k)]
        unit = [stratified(r, row["lo"], row["hi"], k) for row in sp["rows"]]
        qty = [stratified(r, 1, row["qty_hi"], k) for row in sp["rows"]]
        ship = stratified(r, *sp["shipping_range"], k)
        bars = [stratified(r, *sp["chart_range"], k) for _ in sp["chart_cats"]]
        body = stratified(r, *sp["body_range"], k)
        for s in range(k):
            v = vals[s]
            sub = 0.0
            for i in range(len(sp["rows"])):
                q = max(1, int(round(float(qty[i][s]))))
                u = round(float(unit[i][s]), 2)
                a = round(q * u, 2)
                sub += a
                v[f"qty{i}"], v[f"unit_price{i}"], v[f"amount{i}"] = str(q), fmt_num(u, 2), fmt_num(a, 2)
            tax = round(sub * sp["tax_rate"] / 100.0, 2)
            shp = round(float(ship[s]), 2)
            v["subtotal"], v["tax"], v["shipping"], v["total"] = fmt_num(sub, 2), fmt_num(tax, 2), fmt_num(shp, 2), fmt_num(sub + tax + shp, 2)
            for i in range(len(sp["chart_cats"])):
                v[f"bar{i}"] = fmt_num(round(float(bars[i][s])), 0)
            v["body"] = fmt_num(round(float(body[s]), 2), 2)
        return vals

    def values_purchase_order(self) -> list[dict]:
        r, sp, k = self.rng, self.spec, self.k
        vals = [dict() for _ in range(k)]
        unit = [stratified(r, row["lo"], row["hi"], k) for row in sp["rows"]]
        qty = [stratified(r, 1, row["qty_hi"], k) for row in sp["rows"]]
        freight = stratified(r, *sp["freight_range"], k)
        bars = [stratified(r, *sp["chart_range"], k) for _ in sp["chart_cats"]]
        body = stratified(r, *sp["body_range"], k)
        for s in range(k):
            v = vals[s]
            sub = 0.0
            for i in range(len(sp["rows"])):
                q = max(1, int(round(float(qty[i][s]))))
                u = round(float(unit[i][s]), 2)
                e = round(q * u, 2)
                sub += e
                v[f"qty{i}"], v[f"unit_cost{i}"], v[f"extended{i}"] = str(q), fmt_num(u, 2), fmt_num(e, 2)
            fr = round(float(freight[s]), 2)
            v["subtotal"], v["freight"], v["total"] = fmt_num(sub, 2), fmt_num(fr, 2), fmt_num(sub + fr, 2)
            for i in range(len(sp["chart_cats"])):
                v[f"bar{i}"] = fmt_num(round(float(bars[i][s])), 0)
            v["body"] = fmt_num(round(float(body[s]), 2), 2)
        return vals

    def values_kpi_sheet(self) -> list[dict]:
        r, sp, k = self.rng, self.spec, self.k
        vals = [dict() for _ in range(k)]
        m = sp["period"]["month"]
        actual = [stratified(r, row["target"] * (1 - row["spread"]), row["target"] * (1 + row["spread"]), k) for row in sp["rows"]]
        ytd = [stratified(r, row["target"] * (1 - row["spread"]), row["target"] * (1 + row["spread"]), k) if row["unit"] in ("%", "pts")
               else stratified(r, row["target"] * m * 0.9, row["target"] * m * 1.1, k) for row in sp["rows"]]
        ch = sp["chart"]
        bars = [stratified(r, *ch["range"], k) for _ in ch["cats"]]
        body = stratified(r, *sp["body_range"], k)
        for s in range(k):
            v = vals[s]
            for i, row in enumerate(sp["rows"]):
                a = round(float(actual[i][s]), row["dec"])
                var = a - row["target"]
                v[f"actual{i}"] = fmt_num(a, row["dec"])
                v[f"variance{i}"] = ("+" if var >= 0 else "-") + fmt_num(abs(var), row["dec"])
                v[f"ytd{i}"] = fmt_num(round(float(ytd[i][s]), row["dec"]), row["dec"])  # rates: YTD average level
            for i in range(len(ch["cats"])):
                v[f"bar{i}"] = fmt_num(round(float(bars[i][s]), ch["dec"]), ch["dec"])
            if sp["body_kind"] == "cash":
                v["body"] = fmt_num(round(float(body[s]) / 100.0) * 100, 0)
            else:
                v["body"] = fmt_num(round(float(body[s])), 0)
        return vals

    def values_lab_report(self) -> list[dict]:
        r, sp, k = self.rng, self.spec, self.k
        vals = [dict() for _ in range(k)]
        res = [stratified(r, row["lo"], row["hi"], k) for row in sp["rows"]]
        day_offsets = [stratified(r, 1, 12.99, k) for _ in sp["rows"]]
        minutes = r.integers(8 * 60, 18 * 60, size=(len(sp["rows"]), k))  # LIMS timestamps, 08:00-17:59
        pts = [stratified(r, lo, hi, k) for lo, hi in sp["chart_bands"]]
        body = stratified(r, *sp["body_range"], k)
        received_dt = dt.datetime.combine(sp["received"], dt.time(0, 0))
        for s in range(k):
            v = vals[s]
            for i, row in enumerate(sp["rows"]):
                v[f"result{i}"] = fmt_num(round(float(res[i][s]), row["dec"]), row["dec"])
                v[f"date{i}"] = fmt_datetime(received_dt + dt.timedelta(days=int(day_offsets[i][s]), minutes=int(minutes[i][s])))
            for i in range(len(sp["chart_cats"])):
                v[f"bar{i}"] = fmt_num(round(float(pts[i][s]), 1), 1)
            v["body"] = fmt_num(round(float(body[s]), 2), 2)
        return vals

    # ---- queried slots + query text ------------------------------------------------
    def queried_slots(self) -> dict[str, dict]:
        """stratum -> {slot, value_type, location (human), cue tokens}."""
        sp = self.spec
        g = self.genre
        if g == "statement":
            row = sp["rows"][sp["q_row"]]
            if sp["q_table_type"] == "money":
                table = {"slot": f"amt{sp['q_row']}", "value_type": "money", "location": f"{row['side'].lower()} on the '{row['desc']}' line"}
            else:
                table = {"slot": f"ref{sp['q_row']}", "value_type": "code", "location": f"reference of the '{row['desc']}' transaction"}
            figure = {"slot": f"bar{sp['q_bar']}", "value_type": "int", "location": f"month-end balance for {sp['chart_cats'][sp['q_bar']]}"}
            body = {"slot": "body", "value_type": "money", "location": "interest earned this period"}
        elif g == "invoice":
            row = sp["rows"][sp["q_row"]]
            col = sp["q_col"]
            table = {"slot": f"{col}{sp['q_row']}", "value_type": "money",
                     "location": f"{'unit price' if col == 'unit_price' else 'line amount'} for '{row['desc']}'"}
            figure = {"slot": f"bar{sp['q_bar']}", "value_type": "int", "location": f"billing for {sp['chart_cats'][sp['q_bar']]}"}
            body = {"slot": "body", "value_type": "money", "location": "balance carried forward"}
        elif g == "purchase_order":
            row = sp["rows"][sp["q_row"]]
            col = sp["q_col"]
            table = {"slot": f"{col}{sp['q_row']}", "value_type": "money",
                     "location": f"{'unit cost' if col == 'unit_cost' else 'extended cost'} for '{row['desc']}' ({row['code']})"}
            figure = {"slot": f"bar{sp['q_bar']}", "value_type": "int", "location": f"committed spend for {sp['cost_centres'][sp['q_bar']]}"}
            body = {"slot": "body", "value_type": "money", "location": f"remaining approved budget for cost centre {sp['cc']}"}
        elif g == "kpi_sheet":
            row = sp["rows"][sp["q_row"]]
            col = sp["q_col"]
            table = {"slot": f"{col}{sp['q_row']}", "value_type": "int" if row["dec"] == 0 else "decimal",
                     "location": f"{'actual' if col == 'actual' else 'year-to-date'} {row['kpi']} ({row['unit']})"}
            ch = sp["chart"]
            figure = {"slot": f"bar{sp['q_bar']}", "value_type": "decimal", "location": f"{ch['title'].split(',')[0].split(' by ')[0]} for {ch['cats'][sp['q_bar']]}"}
            body = {"slot": "body", "value_type": "int", "location": "cash on hand at month end" if sp["body_kind"] == "cash" else "headcount at month end"}
        else:
            row = sp["rows"][sp["q_row"]]
            if sp["q_table_type"] == "result":
                table = {"slot": f"result{sp['q_row']}", "value_type": "int" if row["dec"] == 0 else "decimal",
                         "location": f"{row['param']} result ({row['unit']})"}
            else:
                table = {"slot": f"date{sp['q_row']}", "value_type": "datetime", "location": f"analysis timestamp for {row['param']}"}
            figure = {"slot": f"bar{sp['q_bar']}", "value_type": "decimal", "location": f"% released at {sp['chart_cats'][sp['q_bar']]}"}
            body = {"slot": "body", "value_type": "decimal", "location": "sample mass received (g)"}
        return {"table": table, "figure": figure, "body": body}

    def query_text(self, stratum: str, value: str) -> tuple[str, str]:
        """(full query with family cues, pilot-style query without the entity names)."""
        sp, n, g = self.spec, self.names, self.genre
        q = self.queried_slots()[stratum]
        if g == "statement":
            ctx = f"{n['a']} account statement for {n['b']} ({sp['period']['short']})"
            plain = "account statement"
            if stratum == "table":
                row = sp["rows"][sp["q_row"]]
                if sp["q_table_type"] == "money":
                    tail = f"shows a {row['side'].lower()} of {value} on the '{row['desc']}' line?"
                else:
                    tail = f"lists reference {value} for the '{row['desc']}' transaction?"
            elif stratum == "figure":
                tail = f"shows a month-end balance of {value} for {sp['chart_cats'][sp['q_bar']]} in its balance chart?"
            else:
                tail = f"reports interest earned of {value} for the period?"
        elif g == "invoice":
            ctx = f"{n['a']} invoice {sp['inv_no']} to {n['b']}"
            plain = "invoice"
            if stratum == "table":
                row = sp["rows"][sp["q_row"]]
                tail = (f"charges a unit price of {value} for '{row['desc']}'?" if sp["q_col"] == "unit_price"
                        else f"has a line amount of {value} for '{row['desc']}'?")
            elif stratum == "figure":
                tail = f"shows billing of {value} for {sp['chart_cats'][sp['q_bar']]} in its billing-history chart?"
            else:
                tail = f"states a balance carried forward of {value}?"
        elif g == "purchase_order":
            ctx = f"{n['a']} purchase order {sp['po_no']} to {n['b']}"
            plain = "purchase order"
            if stratum == "table":
                row = sp["rows"][sp["q_row"]]
                tail = (f"lists a unit cost of {value} for '{row['desc']}' ({row['code']})?" if sp["q_col"] == "unit_cost"
                        else f"lists an extended cost of {value} for '{row['desc']}' ({row['code']})?")
            elif stratum == "figure":
                tail = f"shows committed spend of {value} for {sp['cost_centres'][sp['q_bar']]} in its cost-centre chart?"
            else:
                tail = f"notes a remaining approved budget of {value} for cost centre {sp['cc']}?"
        elif g == "kpi_sheet":
            ctx = f"{n['a']} {sp['division']} KPI summary for {sp['period']['label']}"
            plain = f"{sp['division']} KPI summary for {sp['period']['label']}"
            if stratum == "table":
                row = sp["rows"][sp["q_row"]]
                unit_sfx = {"count": "", "pts": " points"}.get(row["unit"], f" {row['unit']}")
                tail = (f"reports an actual {row['kpi']} of {value}{unit_sfx}?" if sp["q_col"] == "actual"
                        else f"reports year-to-date {row['kpi']} of {value}{unit_sfx}?")
            elif stratum == "figure":
                ch = sp["chart"]
                what = "weekly active users" if ch["unit"] == "thousands" else "net revenue"
                tail = f"shows {what} of {value} for {ch['cats'][sp['q_bar']]} in its chart?"
            else:
                tail = (f"states cash on hand at month end of {value} USD?" if sp["body_kind"] == "cash"
                        else f"states a month-end headcount of {value} FTE?")
        else:
            ctx = f"{n['a']} certificate of analysis {sp['report_no']} for {n['b']}"
            plain = "certificate of analysis"
            if stratum == "table":
                row = sp["rows"][sp["q_row"]]
                tail = (f"reports a {row['param']} result of {value} {row['unit']}?" if sp["q_table_type"] == "result"
                        else f"shows {row['param']} analysed on {value}?")
            elif stratum == "figure":
                tail = f"shows {value} % released at {sp['chart_cats'][sp['q_bar']]} in its dissolution chart?"
            else:
                tail = f"records a sample mass of {value} g?"
        return f"Which {ctx} {tail}", f"Which {plain} {tail}"

    # ---- text layer preview for the guard ---------------------------------------------
    def texts_static(self) -> list[str]:
        """Static strings that appear on every sibling page (superset is fine: the guard only
        needs every string that could contain a value)."""
        sp, n = self.spec, self.names
        out = [n["a"], n["b"], FOOTER_NOTE, "Page 1 of 1"]
        for key in ("addr_a", "addr_b"):
            out += sp.get(key, [])
        for key, val in sp.items():
            if isinstance(val, str):
                out.append(val)
        p = sp["period"]
        out += [p["label"], p["short"], fmt_date(p["first"]), fmt_date(p["last"])]
        for row in sp["rows"]:
            for kk, vv in row.items():
                if isinstance(vv, str):
                    out.append(vv)
                elif isinstance(vv, (int, float)) and kk in ("target",):
                    out.append(fmt_num(vv, 1 if isinstance(vv, float) else 0))
        out += sp.get("chart_cats", []) + (sp.get("chart", {}).get("cats", []) if isinstance(sp.get("chart"), dict) else [])
        if self.genre == "invoice":
            out.append(f"{sp['tax_rate']:.2f}%")
        if self.genre == "kpi_sheet":
            out.append(sp["covenant"])
        return out

    def static_strings(self, vals0: dict) -> list[str]:
        """Exact static strings as drawn: harvested from a dry render of one sibling
        (the strings do not depend on the values; only positions do)."""
        cv = self.render(vals0, 0)
        drawn = [it["text"] for it in cv.items if it["role"] == "static"]
        return sorted(set(drawn + self.texts_static()))

    def guard(self, vals: list[dict], static: list[str] | None = None) -> tuple[bool, str]:
        """Every queried value: exactly once in its own page, never in a sibling (raw and digits-only)."""
        static = static if static is not None else self.texts_static()
        qs = self.queried_slots()
        per_sib_texts = [static + list(v.values()) for v in vals]
        for s in range(self.k):
            for stratum, q in qs.items():
                val = vals[s][q["slot"]]
                if len(val) < 4:
                    return False, f"short value {val!r}"
                own = sum(t.count(val) for t in per_sib_texts[s])
                if own != 1:
                    return False, f"{stratum} value {val!r} occurs {own}x in sibling {s}"
                vd = digits_only(val)
                for s2 in range(self.k):
                    texts = per_sib_texts[s2]
                    if s2 != s and any(val in t for t in texts):
                        return False, f"{stratum} value {val!r} of sibling {s} also in sibling {s2}"
                    if vd and len(vd) >= 3:
                        for t in texts:
                            if t == val and s2 == s:
                                continue
                            td = digits_only(t)
                            if td and vd in td and t != val:
                                return False, f"{stratum} value {val!r} digits inside {t!r} (sibling {s2})"
        return True, ""

    def draw_values_guarded(self, max_attempts: int = GUARD_MAX_ATTEMPTS) -> tuple[list[dict], int, str]:
        last = ""
        static: list[str] | None = None
        for attempt in range(1, max_attempts + 1):
            vals = self.draw_values()
            if static is None:
                static = self.static_strings(vals[0])
            ok, why = self.guard(vals, static)
            if ok:
                return vals, attempt, ""
            last = why
        raise RuntimeError(f"{self.family_id}: guard failed after {max_attempts} attempts ({last})")

    # ---- rendering ---------------------------------------------------------------------------
    def prepare(self, vals: list[dict]) -> None:
        """Family-wide maximum glyph width per paragraph slot (fixes reflow between siblings)."""
        cv = Canvas()
        widths: dict[str, float] = {}
        for v in vals:
            w = cv.width(v["body"], self.st["text_reg"], self.st["body_px"])
            widths["body"] = max(widths.get("body", 0.0), w)
        self.st["slot_widths"] = widths

    def render(self, vals: dict, sib: int) -> Canvas:
        cv = Canvas()
        st = dict(self.st)
        st["entity_a"] = self.names["a"]
        getattr(self, f"render_{self.genre}")(cv, st, vals)
        return cv

    def _cell(self, vals: dict, slot: str, stratum: str | None, value_type: str, qslots: dict, derived: bool = False) -> dict:
        queried = any(q["slot"] == slot for q in qslots.values())
        return {"text": vals[slot], "slot": slot, "stratum": stratum, "value_type": value_type, "queried": queried, "derived": derived}

    def render_statement(self, cv: Canvas, st: dict, v: dict) -> None:
        sp, n, qs = self.spec, self.names, self.queried_slots()
        p = sp["period"]
        y = draw_header(cv, st, "ACCOUNT STATEMENT", sp["addr_a"] + ["Customer service: 0800 000 000 (fictitious)"],
                        [("Account number", sp["account_masked"]), ("Statement period", f"{fmt_date(p['first'])} - {fmt_date(p['last'])}"),
                         ("Statement date", sp["statement_date"]), ("Currency", sp["currency"])])
        y2 = draw_kv_block(cv, st, MARGIN, y, "ACCOUNT HOLDER", [n["b"]] + sp["addr_b"])
        # summary box
        bx = MARGIN + 640
        cv.rect([bx, y, PAGE_W - MARGIN, y + 150], fill=ZEBRA, outline=st["accent_rgb"], width=2)
        labels = [("Opening balance", "opening"), ("Total credits", "total_credits"), ("Total debits", "total_debits"), ("Closing balance", "closing")]
        cw = (PAGE_W - MARGIN - bx) / 4
        for i, (lab, slot) in enumerate(labels):
            cx = bx + cw * i + cw / 2
            cv.text(cx, y + 22, lab, st["text_reg"], st["tiny_px"], fill=GREY, align="center")
            cv.text(cx, y + 70, v[slot], st["num_bold"], st["table_px"], align="center", role="value_derived", slot=slot)
        y = max(y2, y + 150) + 40
        cv.text(MARGIN, y, "TRANSACTION DETAILS", st["text_bold"], st["small_px"], fill=st["accent_rgb"])
        y += st["small_px"] + 16
        rows = []
        for i, row in enumerate(sp["rows"]):
            amt = self._cell(v, f"amt{i}", "table", "money", qs)
            rows.append([row["date"], self._cell(v, f"ref{i}", "table", "code", qs), row["desc"],
                         amt if row["side"] == "Debit" else "", amt if row["side"] == "Credit" else "",
                         self._cell(v, f"bal{i}", None, "money", qs, derived=True)])
        y = draw_table(cv, st, MARGIN, y, [190, 230, 470, 180, 180, 184], ["Date", "Reference", "Description", "Debit", "Credit", "Balance"],
                       rows, right_cols={3, 4, 5})
        y += 34
        y = draw_paragraph(cv, st, MARGIN, y, CONTENT_W, [
            {"text": "Interest earned this statement period was "},
            {"text": v["body"], "slot": "body", "stratum": "body", "value_type": "money", "queried": True},
            {"text": ", credited on the last business day of the period. No account maintenance fees were charged. "
                     "Please review the entries above and report any discrepancy within 60 days of the statement date."}])
        y += 30
        draw_chart(cv, st, (MARGIN, y, PAGE_W - MARGIN, min(y + 560, PAGE_H - MARGIN - 130)), sp["chart_title"], sp["chart_cats"],
                   [float(v[f"bar{i}"].replace(",", "")) for i in range(6)], [v[f"bar{i}"] for i in range(6)],
                   slot_prefix="bar", queried_index=sp["q_bar"], value_type="int", unit_note=sp["currency"], axis_range=sp["chart_range"])
        draw_footer(cv, st, f"{n['a']} - statement {sp['account_masked']} - {p['short']}")

    def render_invoice(self, cv: Canvas, st: dict, v: dict) -> None:
        sp, n, qs = self.spec, self.names, self.queried_slots()
        y = draw_header(cv, st, "INVOICE", sp["addr_a"] + ["VAT/Tax ID: FICT-000-000"],
                        [("Invoice no.", sp["inv_no"]), ("Invoice date", sp["inv_date"]), ("Due date", sp["due_date"]), ("Customer ref.", sp["cust_ref"])])
        y2 = draw_kv_block(cv, st, MARGIN, y, "BILL TO", [n["b"]] + sp["addr_b"])
        y3 = draw_kv_block(cv, st, MARGIN + 720, y, "SHIP TO", [n["b"], "Goods inwards, dock 2"] + sp["addr_b"][1:])
        y = max(y2, y3) + 36
        rows = []
        for i, row in enumerate(sp["rows"]):
            rows.append([str(i + 1), row["desc"], self._cell(v, f"qty{i}", None, "int", qs), self._cell(v, f"unit_price{i}", "table", "money", qs),
                         self._cell(v, f"amount{i}", "table", "money", qs, derived=True)])
        rows.append(["", "Subtotal", "", "", self._cell(v, "subtotal", None, "money", qs, derived=True)])
        rows.append(["", f"Tax ({sp['tax_rate']:.2f}%)", "", "", self._cell(v, "tax", None, "money", qs, derived=True)])
        rows.append(["", "Shipping and handling", "", "", self._cell(v, "shipping", None, "money", qs)])
        rows.append(["", "TOTAL DUE", "", "", self._cell(v, "total", None, "money", qs, derived=True)])
        y = draw_table(cv, st, MARGIN, y, [70, 720, 130, 240, 274], ["#", "Description", "Qty", "Unit price", "Amount"], rows,
                       right_cols={2, 3, 4}, total_rows=4)
        y += 34
        y = draw_paragraph(cv, st, MARGIN, y, CONTENT_W, [
            {"text": "Balance carried forward from previous invoices on this account: "},
            {"text": v["body"], "slot": "body", "stratum": "body", "value_type": "money", "queried": True},
            {"text": ". Payment terms: Net 30 days from the invoice date. Please quote the invoice number with your remittance; "
                     "bank details are shown at the foot of this page."}])
        y += 30
        draw_chart(cv, st, (MARGIN, y, PAGE_W - MARGIN, min(y + 540, PAGE_H - MARGIN - 130)), sp["chart_title"], sp["chart_cats"],
                   [float(v[f"bar{i}"].replace(",", "")) for i in range(6)], [v[f"bar{i}"] for i in range(6)],
                   slot_prefix="bar", queried_index=sp["q_bar"], value_type="int", unit_note="USD", axis_range=sp["chart_range"])
        draw_footer(cv, st, f"{n['a']} - {sp['inv_no']} - remit to account **** 0000 (fictitious)")

    def render_purchase_order(self, cv: Canvas, st: dict, v: dict) -> None:
        sp, n, qs = self.spec, self.names, self.queried_slots()
        y = draw_header(cv, st, "PURCHASE ORDER", sp["addr_a"] + ["Procurement department"],
                        [("PO number", sp["po_no"]), ("Order date", sp["order_date"]), ("Requested delivery", sp["delivery_date"]), ("Payment terms", sp["terms"])])
        y2 = draw_kv_block(cv, st, MARGIN, y, "VENDOR", [n["b"]] + sp["addr_b"])
        y3 = draw_kv_block(cv, st, MARGIN + 720, y, "SHIP TO", [n["a"], "Receiving bay B"] + sp["addr_a"][1:])
        y = max(y2, y3) + 36
        rows = []
        for i, row in enumerate(sp["rows"]):
            rows.append([str(i + 1), row["code"], row["desc"], self._cell(v, f"qty{i}", None, "int", qs),
                         self._cell(v, f"unit_cost{i}", "table", "money", qs), self._cell(v, f"extended{i}", "table", "money", qs, derived=True)])
        rows.append(["", "", "Subtotal", "", "", self._cell(v, "subtotal", None, "money", qs, derived=True)])
        rows.append(["", "", "Freight (estimated)", "", "", self._cell(v, "freight", None, "money", qs)])
        rows.append(["", "", "ORDER TOTAL", "", "", self._cell(v, "total", None, "money", qs, derived=True)])
        y = draw_table(cv, st, MARGIN, y, [70, 190, 560, 120, 240, 254], ["Line", "Item code", "Description", "Qty", "Unit cost", "Extended"],
                       rows, right_cols={3, 4, 5}, total_rows=3)
        y += 34
        y = draw_paragraph(cv, st, MARGIN, y, CONTENT_W, [
            {"text": f"Budget note: after this order, the remaining approved budget for cost centre {sp['cc']} in the current quarter is "},
            {"text": v["body"], "slot": "body", "stratum": "body", "value_type": "money", "queried": True},
            {"text": ". Deliveries must reference the PO number; partial shipments require prior written approval from the buyer."}])
        y += 30
        draw_chart(cv, st, (MARGIN, y, PAGE_W - MARGIN, min(y + 540, PAGE_H - MARGIN - 130)), sp["chart_title"], sp["chart_cats"],
                   [float(v[f"bar{i}"].replace(",", "")) for i in range(5)], [v[f"bar{i}"] for i in range(5)],
                   slot_prefix="bar", queried_index=sp["q_bar"], value_type="int", unit_note="USD", axis_range=sp["chart_range"])
        draw_footer(cv, st, f"{n['a']} - {sp['po_no']} - vendor {n['b']}")

    def render_kpi_sheet(self, cv: Canvas, st: dict, v: dict) -> None:
        sp, n, qs = self.spec, self.names, self.queried_slots()
        p = sp["period"]
        y = draw_header(cv, st, "MONTHLY KPI SUMMARY", [sp["division"], "Prepared by the FP&A team - internal distribution"],
                        [("Reporting period", p["label"]), ("Sheet no.", sp["sheet_no"]), ("Basis", "Management accounts, unaudited")])
        rows = []
        for i, row in enumerate(sp["rows"]):
            vt = "int" if row["dec"] == 0 else "decimal"
            rows.append([row["kpi"], row["unit"], fmt_num(row["target"], row["dec"]), self._cell(v, f"actual{i}", "table", vt, qs),
                         self._cell(v, f"variance{i}", None, vt, qs, derived=True), self._cell(v, f"ytd{i}", "table", vt, qs)])
        y = draw_table(cv, st, MARGIN, y, [420, 140, 210, 210, 210, 244], ["KPI", "Unit", "Target", "Actual", "Variance", "YTD"], rows,
                       right_cols={2, 3, 4, 5})
        y += 34
        if sp["body_kind"] == "cash":
            segs = [{"text": "Cash on hand at month end closed at "}, {"text": v["body"], "slot": "body", "stratum": "body", "value_type": "int", "queried": True},
                    {"text": f" USD, against a covenant minimum of {sp['covenant']} USD. Variances above 10% of target are commented in the appendix."}]
        else:
            segs = [{"text": "Headcount at month end stood at "}, {"text": v["body"], "slot": "body", "stratum": "body", "value_type": "int", "queried": True},
                    {"text": " full-time equivalents, including contractors on assignments longer than three months. Variances above 10% of target are commented in the appendix."}]
        y = draw_paragraph(cv, st, MARGIN, y, CONTENT_W, segs)
        y += 30
        ch = sp["chart"]
        draw_chart(cv, st, (MARGIN, y, PAGE_W - MARGIN, min(y + 600, PAGE_H - MARGIN - 130)), ch["title"], ch["cats"],
                   [float(v[f"bar{i}"].replace(",", "")) for i in range(len(ch["cats"]))], [v[f"bar{i}"] for i in range(len(ch["cats"]))],
                   slot_prefix="bar", queried_index=sp["q_bar"], value_type="decimal", y_zero=(st["chart_kind"] == "bar"), unit_note=ch["unit"],
                   axis_range=ch["range"])
        draw_footer(cv, st, f"{n['a']} - {sp['division']} - {sp['sheet_no']}")

    def render_lab_report(self, cv: Canvas, st: dict, v: dict) -> None:
        sp, n, qs = self.spec, self.names, self.queried_slots()
        y = draw_header(cv, st, "CERTIFICATE OF ANALYSIS", sp["addr_a"] + ["Accredited testing laboratory (fictitious)"],
                        [("Report no.", sp["report_no"]), ("Sample received", sp["received_s"]), ("Report issued", sp["reported_s"]), ("Batch / lot", sp["lot"])])
        y2 = draw_kv_block(cv, st, MARGIN, y, "CLIENT", [n["b"]] + sp["addr_b"])
        y3 = draw_kv_block(cv, st, MARGIN + 720, y, "SAMPLE", [sp["product"], f"Lot {sp['lot']}", "Condition on receipt: intact, sealed"])
        y = max(y2, y3) + 36
        rows = []
        for i, row in enumerate(sp["rows"]):
            vt = "int" if row["dec"] == 0 else "decimal"
            rows.append([row["param"], row["method"], self._cell(v, f"result{i}", "table", vt, qs), row["unit"], row["spec"],
                         self._cell(v, f"date{i}", "table", "datetime", qs)])
        y = draw_table(cv, st, MARGIN, y, [280, 300, 160, 110, 240, 344], ["Parameter", "Method", "Result", "Unit", "Specification", "Analysed (date, time)"],
                       rows, right_cols={2}, center_cols={3, 5})
        y += 34
        y = draw_paragraph(cv, st, MARGIN, y, CONTENT_W, [
            {"text": "The sample mass received was "},
            {"text": v["body"], "slot": "body", "stratum": "body", "value_type": "decimal", "queried": True},
            {"text": " g; the sample was stored at 2-8 C until analysis and tested within the validated holding time. "
                     "Results relate only to the item tested. This certificate shall not be reproduced except in full."}])
        y += 30
        draw_chart(cv, st, (MARGIN, y, PAGE_W - MARGIN, min(y + 540, PAGE_H - MARGIN - 130)), sp["chart_title"], sp["chart_cats"],
                   [float(v[f"bar{i}"]) for i in range(6)], [v[f"bar{i}"] for i in range(6)],
                   slot_prefix="bar", queried_index=sp["q_bar"], value_type="decimal", unit_note="% of label claim",
                   axis_range=(sp["chart_bands"][0][0], sp["chart_bands"][-1][1]))
        draw_footer(cv, st, f"{n['a']} - {sp['report_no']} - lot {sp['lot']}")


# ---------------------------------------------------------------------------
# family job (runs in a worker process)
# ---------------------------------------------------------------------------
def generate_family(index: int, master_seed: int, names: dict, fonts: dict[str, dict], k: int, out_dir: str,
                    compress: int) -> dict:
    fam = Family(index, master_seed, names, fonts, k)
    vals, attempts, _ = fam.draw_values_guarded()
    fam.prepare(vals)
    qslots = fam.queried_slots()
    pages_dir = Path(out_dir) / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows, text_rows, queries = [], [], []
    for s in range(k):
        page_id = f"{fam.family_id}_S{s}"
        cv = fam.render(vals[s], s)
        arr = np.asarray(cv.im, dtype=np.uint8)
        assert arr.shape == (PAGE_H, PAGE_W, 3)
        png = pages_dir / f"{page_id}.png"
        cv.im.save(png, format="PNG", compress_level=compress)
        checksum = pixel_checksum(arr)
        # queried value items
        qinfo = {}
        for stratum, q in qslots.items():
            items = [it for it in cv.items if it.get("slot") == q["slot"] and it["role"] != "static"]
            if len(items) != 1:
                raise RuntimeError(f"{page_id}: expected exactly one drawn item for slot {q['slot']}, found {len(items)}")
            it = items[0]
            qinfo[stratum] = {"slot": q["slot"], "value": it["text"], "value_type": q["value_type"], "location": q["location"],
                              "bbox_ink": it["bbox_ink"], "bbox_metric": it["bbox"], "font": it["font"], "font_px": it["px"],
                              "digit_h_px": it["digit_h_px"]}
        primary = STRATA[(s + index) % 3]
        manifest_rows.append({
            "page_id": page_id, "image_id": make_image_id(f"{page_id}.png", None), "family_id": fam.family_id, "sibling_id": s,
            "genre": fam.genre, "image_file": f"pages/{page_id}.png",
            "width": PAGE_W, "height": PAGE_H, "pixel_checksum": checksum, "png_bytes": png.stat().st_size,
            "entity_a": names["a"], "entity_b": names["b"], "chart_kind": fam.st["chart_kind"],
            "fonts": {"text": fam.st["text_font"], "numbers": fam.st["num_font"]},
            "font_px": {"body": fam.st["body_px"], "table": fam.st["table_px"], "chart_label": fam.st["chart_label_px"]},
            "queried": qinfo, "values": vals[s], "pilot_stratum": "table" if s < k // 2 else "figure", "primary_stratum": primary,
            "n_text_items": len(cv.items),
        })
        text_rows.append({"page_id": page_id, "items": cv.items, "regions": cv.regions})
        for stratum, q in qslots.items():
            value = vals[s][q["slot"]]
            full, pilot = fam.query_text(stratum, value)
            queries.append({
                "qid": f"{page_id}_{stratum}", "page_id": page_id, "family_id": fam.family_id, "sibling_id": s, "genre": fam.genre,
                "stratum": stratum, "value": value, "value_type": q["value_type"], "slot": q["slot"], "location": q["location"],
                "text": full, "text_pilot_style": pilot, "primary": stratum == primary,
                "family_cues": [names["a"], names["b"]] + fam_cues(fam),
                "hard_distractors": [{"page_id": f"{fam.family_id}_S{s2}", "sibling_id": s2, "value": vals[s2][q["slot"]]} for s2 in range(k) if s2 != s],
            })
    style_paths = ("text_reg", "text_bold", "num_reg", "num_bold")  # absolute font paths: machine-local, not written
    family_entry = {
        "family_id": fam.family_id, "index": index, "genre": fam.genre, "seed": [master_seed, index], "guard_attempts": attempts,
        "names": names, "style": {kk: (os.path.basename(vv) if kk in style_paths else vv) for kk, vv in fam.st.items() if not kk.endswith("_rgb")},
        "queried_slots": qslots, "static_spec": _jsonable(fam.spec),
    }
    return {"manifest": manifest_rows, "text": text_rows, "queries": queries, "family": family_entry}


def seed_schedule(master_seed: int) -> dict:
    """The complete seed schedule (every random draw of a set derives from these streams)."""
    return {
        "master_seed": master_seed,
        "family_stream": "numpy.random.default_rng([master_seed, f]) for family index f; in order it draws the family style "
                         "(fonts, sizes, colours, chart kind), the static template spec, then the sibling value sets; the guard "
                         f"re-draws all sibling values from the same stream until the family passes (at most {GUARD_MAX_ATTEMPTS} "
                         "attempts; guard_attempts_by_family records how many were used)",
        "names_stream": "numpy.random.default_rng([master_seed, 777]); greedy, prefix-stable assignment of two unique "
                        "fictitious entity names per family in index order (adding families never changes earlier ones)",
        "genre": "GENRES[f % 5] with GENRES = " + ", ".join(GENRES),
        "values": "per slot, stratified(): one value per equal-width sub-band of the slot's family range, shuffled across siblings",
        "page_id": "F<f:03d>_S<s> for sibling s = 0..K-1",
        "one_per_page_stratum": "STRATA[(s + f) % 3] with STRATA = table, figure, body",
        "numpy_bit_generator": "PCG64 (numpy.random.default_rng)",
    }


def fam_cues(fam: Family) -> list[str]:
    sp = fam.spec
    g = fam.genre
    if g == "statement":
        return [sp["period"]["short"], sp["account_masked"]]
    if g == "invoice":
        return [sp["inv_no"]]
    if g == "purchase_order":
        return [sp["po_no"]]
    if g == "kpi_sheet":
        return [sp["division"], sp["period"]["label"]]
    return [sp["report_no"]]


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# ---------------------------------------------------------------------------
# contact sheet + Degradis export
# ---------------------------------------------------------------------------
def contact_sheet(out_dir: Path, manifest: list[dict], dest: Path, n: int = 6, cols: int = 3, thumb_w: int = 540) -> None:
    by_family: dict[str, list[dict]] = {}
    for row in manifest:
        by_family.setdefault(row["family_id"], []).append(row)
    picks: list[dict] = []
    fams = sorted(by_family)
    for fid in fams:  # one sibling per genre first
        if len(picks) >= n - 1:
            break
        picks.append(by_family[fid][0])
    if fams:  # then a second sibling of the first family to show near-identity
        sibs = by_family[fams[0]]
        picks.append(sibs[1] if len(sibs) > 1 else sibs[0])
    picks = picks[:n]
    th = int(thumb_w * PAGE_H / PAGE_W)
    pad, cap = 24, 72
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (thumb_w + pad) + pad, rows * (th + cap + pad) + pad), (235, 235, 235))
    d = ImageDraw.Draw(sheet)
    try:
        fpath = _mpl_font_dir() / "DejaVuSans.ttf" if _mpl_font_dir() else None
        font = ImageFont.truetype(str(fpath), 24) if fpath else ImageFont.load_default(size=24)
        font_small = ImageFont.truetype(str(fpath), 19) if fpath else ImageFont.load_default(size=19)
    except Exception:
        font = font_small = ImageFont.load_default()
    for i, row in enumerate(picks):
        im = Image.open(out_dir / row["image_file"]).convert("RGB").resize((thumb_w, th), Image.LANCZOS)
        x = pad + (i % cols) * (thumb_w + pad)
        y = pad + (i // cols) * (th + cap + pad)
        sheet.paste(im, (x, y))
        d.rectangle([x, y, x + thumb_w, y + th], outline=(120, 120, 120), width=2)
        d.text((x, y + th + 8), f"{row['page_id']}  -  {row['genre']}", fill=(30, 30, 30), font=font)
        sub = f"{row['entity_a']}  |  table {row['queried']['table']['value']}  figure {row['queried']['figure']['value']}"
        while len(sub) > 8 and font_small.getlength(sub) > thumb_w:
            sub = sub[:-4] + "..."
        d.text((x, y + th + 40), sub, fill=(90, 90, 90), font=font_small)
    sheet.save(dest)


_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


def make_image_id(image_filename: str, page: str | None = None) -> str:
    """Same scheme as scripts/export_corpus.py (sanitized 60-char tail + 10-hex SHA-256)."""
    key_text = image_filename if page is None else f"{image_filename}_pg{page}"
    tail = _SAFE.sub("_", key_text)[-60:].strip("_")
    h10 = hashlib.sha256(f"{image_filename}|{'' if page is None else page}".encode("utf-8")).hexdigest()[:10]
    return f"{tail}_{h10}" if tail else h10


def pixel_manifest_digest(pairs) -> str:
    """Content pin of a generated subset: SHA-256 over ``"<image_id>\\t<pixel_checksum>\\n"`` lines
    sorted by image_id (UTF-8). Platform-independent (decoded pixels, not PNG bytes); mirrors
    ``docrobust.data.registry.pixel_manifest_digest``."""
    h = hashlib.sha256()
    for image_id, checksum in sorted(pairs):
        h.update(f"{image_id}\t{checksum}\n".encode("utf-8"))
    return h.hexdigest()


QUERY_VARIANTS = (("primary", "text", "q"), ("pilot_style", "text_pilot_style", "p"))  # (variant, source field, qid letter)


def export_degradis(out_dir: Path, subset: str, manifest: list[dict], queries: list[dict], *, dest: Path | None = None,
                    link: bool = False, copy_png: bool = True, meta_extra: dict | None = None) -> Path:
    """Write the Degradis corpus format (dialect A of docrobust.retrieval.corpus).

    Both query phrasings of PS-C.a (c) are exported, row-aligned: ``<subset>_q<row:05d>`` = the
    primary variant (family cues + value), ``<subset>_p<row:05d>`` = the pilot-style variant of the
    same (page, stratum); row = position in the generator's query order (family, sibling,
    stratum), so qids are stable across re-exports. ``query_meta.jsonl`` tells them apart
    (``variant``); a harness aggregate over the whole subset mixes the two and is not a WS-C
    statistic. ``link`` hard-links the page files instead of copying them (same volume)."""
    dest = dest if dest is not None else out_dir / "degradis_export" / subset
    dest.mkdir(parents=True, exist_ok=True)
    id_of = {row["page_id"]: make_image_id(f"{row['page_id']}.png", None) for row in manifest}
    if len(set(id_of.values())) != len(id_of):
        raise RuntimeError("image_id collision in the export")
    rows_of: dict[str, list[int]] = {}
    qout, qrels, qmeta = [], [], []
    for variant, field, letter in QUERY_VARIANTS:
        other = "p" if letter == "q" else "q"
        for idx, q in enumerate(queries):
            page = q["page_id"]
            image_id = id_of[page]
            if variant == "primary":
                rows_of.setdefault(page, []).append(idx)
            qid = f"{subset}_{letter}{idx:05d}"
            qout.append({"qid": qid, "text": q[field]})
            qrels.append({"qid": qid, "image_id": image_id, "rel": 1})
            qmeta.append({"qid": qid, "variant": variant, "pair_qid": f"{subset}_{other}{idx:05d}", "row": idx, "source_qid": q["qid"],
                          "image_id": image_id, "page_id": page, "family_id": q["family_id"], "sibling_id": q["sibling_id"],
                          "genre": q["genre"], "stratum": q["stratum"], "value": q["value"], "value_type": q["value_type"],
                          "one_per_page": q["primary"],
                          "hard_distractor_image_ids": [id_of[h["page_id"]] for h in q["hard_distractors"]]})
    fields = ("subset", "image_id", "image_filename", "width", "height", "pixel_checksum", "row_indices", "page")
    with (dest / "corpus_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields))
        w.writeheader()
        for row in manifest:
            page = row["page_id"]
            image_id = id_of[page]
            w.writerow({"subset": subset, "image_id": image_id, "image_filename": f"{page}.png", "width": row["width"], "height": row["height"],
                        "pixel_checksum": row["pixel_checksum"], "row_indices": ";".join(str(i) for i in rows_of.get(page, [])), "page": ""})
            if copy_png:
                src, dst = out_dir / row["image_file"], dest / f"{image_id}.png"
                if dst.exists():
                    dst.unlink()
                if link:
                    os.link(src, dst)
                else:
                    shutil.copyfile(src, dst)
    for name, rows in (("queries.jsonl", qout), ("qrels.jsonl", qrels), ("query_meta.jsonl", qmeta)):
        with (dest / name).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (dest / "families.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "page_id", "family_id", "sibling_id", "genre", "one_per_page_stratum", "pilot_stratum"])
        for row in manifest:
            w.writerow([id_of[row["page_id"]], row["page_id"], row["family_id"], row["sibling_id"], row["genre"], row["primary_stratum"], row["pilot_stratum"]])
    sha_lines = []
    if copy_png:
        for row in sorted(manifest, key=lambda r: id_of[r["page_id"]]):
            name = f"{id_of[row['page_id']]}.png"
            sha_lines.append(f"{sha256_file(dest / name)}  {name}\n")
        (dest / "pages.sha256").write_text("".join(sha_lines), encoding="utf-8")
    meta = {
        "subset_key": subset, "source": "generated", "hf_repo": None, "hf_revision": None,
        "pages": len(manifest), "families": len({r["family_id"] for r in manifest}),
        "queries": {"primary": len(queries), "pilot_style": len(queries), "total": len(qout)}, "qrels": len(qrels),
        "qid_scheme": f"{subset}_q<row:05d> primary variant; {subset}_p<row:05d> pilot-style variant of the same row",
        "image_id_scheme": "scripts/export_corpus.py make_image_id('<page_id>.png', None)",
        "pixel_manifest_sha256": pixel_manifest_digest((id_of[r["page_id"]], r["pixel_checksum"]) for r in manifest),
        "page_files_sha256_list": "pages.sha256" if copy_png else None,
        "sidecars": {"families.csv": "image_id -> family / sibling / genre", "query_meta.jsonl": "qid -> variant, pair qid, stratum, value, hard-distractor image_ids"},
        "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    meta.update(meta_extra or {})
    (dest / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--production", action="store_true",
                    help=f"the v1.1 production set: {PRODUCTION_FAMILIES} families x {PRODUCTION_SIBLINGS} siblings, seed "
                         f"{PRODUCTION_SEED}, DejaVu-only fonts (PS-C.a (b)); conflicting options are refused")
    ap.add_argument("--n-families", type=int, default=None, help="default 20 (production: 200)")
    ap.add_argument("--family-offset", type=int, default=None, help="first family index (default 0)")
    ap.add_argument("--siblings", type=int, default=None, help="default 8")
    ap.add_argument("--seed", type=int, default=None, help=f"default {DEFAULT_SEED} (demo); production {PRODUCTION_SEED}")
    ap.add_argument("--font-pool", choices=["portable", "windows", "mixed"], default=None,
                    help="default portable (DejaVu only, PS-C.a (b)); the 0.1.0 demo used mixed")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--png-compress", type=int, default=6)
    ap.add_argument("--contact-sheet", type=Path, default=None, help="write a contact sheet PNG of 6 example pages")
    ap.add_argument("--export-degradis", type=str, default=None, metavar="SUBSET", help="also write the Degradis corpus format under out/degradis_export/<SUBSET>/")
    ap.add_argument("--export-dir", type=Path, default=None, help="write the Degradis export here instead (the corpus dir <root>/<SUBSET>)")
    ap.add_argument("--link", action="store_true", help="hard-link the exported page files instead of copying them")
    ap.add_argument("--list-fonts", action="store_true")
    args = ap.parse_args(argv)

    if args.production:
        fixed = {"n_families": PRODUCTION_FAMILIES, "family_offset": 0, "siblings": PRODUCTION_SIBLINGS, "seed": PRODUCTION_SEED,
                 "font_pool": PRODUCTION_FONT_POOL}
        for key, want in fixed.items():
            got = getattr(args, key)
            if got is not None and got != want:
                ap.error(f"--production fixes --{key.replace('_', '-')} {want}; got {got}")
            setattr(args, key, want)
        if args.export_degradis not in (None, PRODUCTION_SUBSET):
            ap.error(f"--production exports the subset {PRODUCTION_SUBSET!r}")
        args.export_degradis = PRODUCTION_SUBSET
    else:
        args.n_families = 20 if args.n_families is None else args.n_families
        args.family_offset = 0 if args.family_offset is None else args.family_offset
        args.siblings = 8 if args.siblings is None else args.siblings
        args.seed = DEFAULT_SEED if args.seed is None else args.seed
        args.font_pool = "portable" if args.font_pool is None else args.font_pool

    fonts = discover_fonts(args.font_pool)
    if args.list_fonts or not fonts:
        print(json.dumps(public_fonts(fonts), indent=1))
        if not fonts:
            print("no TrueType fonts found; aborting", file=sys.stderr)
            return 2
        if args.list_fonts:
            return 0
    if args.production and sorted(fonts) != sorted(PORTABLE_FONTS):
        print(f"production needs exactly the DejaVu faces {sorted(PORTABLE_FONTS)}; found {sorted(fonts)}", file=sys.stderr)
        return 2
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    total = args.family_offset + args.n_families
    names = assign_names(args.seed, total)
    indices = list(range(args.family_offset, total))
    t0 = time.time()
    results: dict[int, dict] = {}
    if args.workers > 1 and len(indices) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(generate_family, i, args.seed, names[i], fonts, args.siblings, str(out), args.png_compress): i for i in indices}
            for fut in as_completed(futs):
                i = futs[fut]
                results[i] = fut.result()
                print(f"  family {i:03d} ({results[i]['family']['genre']}) done, guard attempts={results[i]['family']['guard_attempts']}", flush=True)
    else:
        for i in indices:
            results[i] = generate_family(i, args.seed, names[i], fonts, args.siblings, str(out), args.png_compress)
            print(f"  family {i:03d} ({results[i]['family']['genre']}) done, guard attempts={results[i]['family']['guard_attempts']}", flush=True)
    manifest, text_rows, queries, families = [], [], [], []
    for i in indices:
        r = results[i]
        manifest += r["manifest"]
        text_rows += r["text"]
        queries += r["queries"]
        families.append(r["family"])
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        cols = ["page_id", "family_id", "sibling_id", "genre", "chart_kind", "image_file", "width", "height", "pixel_checksum", "entity_a", "entity_b",
                "text_font", "num_font", "table_px", "chart_label_px", "body_px",
                "table_value", "table_value_type", "table_bbox_ink", "figure_value", "figure_bbox_ink", "body_value", "body_bbox_ink", "primary_stratum", "pilot_stratum"]
        w = csv.writer(fh)
        w.writerow(cols)
        for row in manifest:
            q = row["queried"]
            w.writerow([row["page_id"], row["family_id"], row["sibling_id"], row["genre"], row["chart_kind"], row["image_file"], row["width"], row["height"],
                        row["pixel_checksum"], row["entity_a"], row["entity_b"], row["fonts"]["text"], row["fonts"]["numbers"], row["font_px"]["table"],
                        row["font_px"]["chart_label"], row["font_px"]["body"], q["table"]["value"], q["table"]["value_type"], " ".join(map(str, q["table"]["bbox_ink"])),
                        q["figure"]["value"], " ".join(map(str, q["figure"]["bbox_ink"])), q["body"]["value"], " ".join(map(str, q["body"]["bbox_ink"])),
                        row["primary_stratum"], row["pilot_stratum"]])
    with (out / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for q in queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    with (out / "text_layer.jsonl").open("w", encoding="utf-8") as fh:
        for row in text_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "families.json").open("w", encoding="utf-8") as fh:
        json.dump(_jsonable(families), fh, indent=1, ensure_ascii=False)
    config = {
        "generator": "docs/v1_1/ws_c/gen_families.py", "generator_version": GENERATOR_VERSION, "production": bool(args.production),
        "master_seed": args.seed, "seed_schedule": seed_schedule(args.seed),
        "n_families": args.n_families, "family_offset": args.family_offset, "siblings_per_family": args.siblings, "n_pages": len(manifest), "n_queries": len(queries),
        "genre_of_family": "GENRES[f % 5]", "genres": list(GENRES), "strata": list(STRATA), "page_size": [PAGE_W, PAGE_H], "dpi_equivalent": 200,
        "font_pool": args.font_pool, "fonts": public_fonts(fonts), "font_files_sha256": font_file_hashes(fonts),
        "text_engine": text_engine_versions(), "python": sys.version.split()[0], "pillow": PIL_VERSION, "numpy": np.__version__,
        "guard_max_attempts": GUARD_MAX_ATTEMPTS, "guard_attempts_by_family": {f["family_id"]: f["guard_attempts"] for f in families},
        "platform": platform.platform(), "png_compress_level": args.png_compress, "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "wall_seconds": round(time.time() - t0, 1),
    }
    with (out / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=1)
    if args.contact_sheet:
        contact_sheet(out, manifest, args.contact_sheet)
    if args.export_degradis:
        meta_extra = {
            "generator": config["generator"], "generator_version": GENERATOR_VERSION, "master_seed": args.seed,
            "seed_schedule": config["seed_schedule"], "font_pool": args.font_pool, "font_files_sha256": config["font_files_sha256"],
            "text_engine": config["text_engine"], "siblings_per_family": args.siblings, "production": bool(args.production),
        }
        dest = export_degradis(out, args.export_degradis, manifest, queries, dest=args.export_dir, link=args.link, meta_extra=meta_extra)
        print(f"Degradis export written to {dest}")
    genre_counts = {}
    for f in families:
        genre_counts[f["genre"]] = genre_counts.get(f["genre"], 0) + 1
    print(f"done: {len(families)} families, {len(manifest)} pages, {len(queries)} queries in {time.time() - t0:.1f}s; genres={genre_counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
