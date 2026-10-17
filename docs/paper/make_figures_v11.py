# -*- coding: utf-8 -*-
"""Figures of the long paper (docs/paper/latex/main_long.tex), from the numbers file and the frozen stores.

  figures/fig_examples.pdf               one generated look-alike page under six corruption types at s1-s4, with
                                         each step's held-out dCER (calibration panel C7)
  figures/fig_calibration.pdf            held-out dCER and pixel change (1 - MS-SSIM) at s1-s4, all 13 types (C7)
  figures/fig_pixels_vs_ocr.pdf          fleet mean R per ViDoRe V1 condition (V10) against pixel change
                                         (1 - SSIM) and against dCER
  figures/fig_readability.pdf            fleet mean R per condition against dCER: ViDoRe V1 (frozen store
                                         results/merged_v2, panel C7) and the two financial subsets (own-panel
                                         dCER, clean-JPEG baseline: canonical v1_1.figures.readability_points)
  figures/fig_response_curves.pdf        fleet mean R from clean to s4 for each type, ViDoRe V1 (V10) and the hard
                                         split, with per-query 95% CIs
  figures/fig_engine_verdict.pdf         per type: mean R of each OCR pipeline minus that of the visual fleet on
                                         the same cells, all severities pooled
  figures/fig_quality_vs_robustness.pdf  clean nDCG@5 against flat mean R per system, ViDoRe V1 and the hard split
  figures/fig_lookalike.pdf              within-family accuracy on the look-alike pages (primary phrasing) along
                                         the defocus ladder (canonical v1_1.figures.tc_curves)
  figures/fig_where.pdf                  H3 per system (answer page, all pages, other pages corrupted), fleet R
                                         against the share of corrupted pages, and H5: table- versus
                                         text-answered queries along the defocus ladder (tatdqa, D1, D2)
  figures/fig_pair.pdf                   two look-alike siblings, the pixels that differ, and the queried value
  figures/fig_heatmap_s4.pdf             R at s4 for every visual system and type, ViDoRe V1 and the hard split
                                         (frozen stores; appendix)

Each figure writes a CSV of exactly the plotted values next to it; crosscheck_long.py compares them with the
numbers file and the paper's tables. Style (the author's choice of 2026-10-25, docs/paper/FIGURES_PLAN.md): the
paper's typeface, Latin Modern Roman in its 8 pt design (the one LaTeX uses for 8 pt text), embedded as outlines;
drawn at the exact LNCS text width (122 mm), so LaTeX never rescales them; 8 pt labels, 7.5 pt ticks and legends;
Okabe-Ito colours plus a marker shape or dash for black-and-white print; PDFs without dates, so a rerun gives
identical bytes. Single-panel and line figures use open axes with a light grid; the small-multiple figures use
framed panels with header strips.
Run: .venv/Scripts/python.exe docs/paper/make_figures_v11.py   (CPU only, no network)
"""
from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CANON = REPO / "docs" / "paper" / "canonical_numbers.json"
STORE_V10 = REPO / "results" / "merged_v2" / "results.jsonl"
CAL_V10 = REPO / "docs" / "calibration" / "calibration_table.csv"
TC_DIR = REPO / "data_cache" / "corpora" / "template_collapse_v1_1"
FIG_DIR = Path(os.environ.get("DOCROBUST_FIG_DIR") or REPO / "docs" / "paper" / "latex" / "figures")

MM = 1 / 25.4
WIDTH = 122 * MM                                  # llncs.cls: \textwidth = 12.2 cm
PDF_META = {"Creator": None, "Producer": None, "CreationDate": None}
INK, SOFT, GRAY, LIGHT, GRID, STRIP, FRAME = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#cfcfcf", "#e6e6e6", "#efefef", "#a0a0a0"
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "vermillion": "#D55E00", "purple": "#CC79A7"}         # Okabe & Ito: distinct for colour-blind readers
FAMILIES = ["blur", "physical", "compression", "geometric", "photometric"]
FAM_STYLE = {"blur": (OI["vermillion"], "o"), "physical": (OI["purple"], "s"), "compression": (OI["green"], "^"),
             "geometric": (OI["blue"], "D"), "photometric": (OI["orange"], "v"), "compound": (GRAY, "X")}
NICE = {"bad_photocopy": "bad photocopy", "brightness": "brightness", "contrast": "contrast",
        "defocus_blur": "defocus blur", "dim_scan": "dim scan (compound)", "ink_bleed": "ink bleed",
        "jpeg_compression": "JPEG", "motion_blur": "motion blur", "perspective": "perspective", "pixelate": "pixelate",
        "resolution_loss": "resolution loss", "rotation": "rotation", "shadow_lighting": "shadow lighting"}
# the order of Table 4: largest mean drop at s4 on ViDoRe V1 first
TYPE_ORDER = ["defocus_blur", "motion_blur", "ink_bleed", "pixelate", "rotation", "resolution_loss", "contrast",
              "perspective", "brightness", "jpeg_compression", "shadow_lighting", "bad_photocopy"]

SHORT = {"Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": "GME", "ModernVBERT/colmodernvbert": "ColModernVBERT",
         "MrLight/dse-qwen2-2b-mrl-v1": "DSE", "OpenSearch-AI/Ops-Colqwen3-4B": "Ops-Colqwen3-4B",
         "vidore/colpali-v1.3": "ColPali", "vidore/colqwen2-v1.0": "ColQwen2", "vidore/colqwen2.5-v0.2": "ColQwen2.5",
         "Qwen/Qwen3-VL-Embedding-2B": "Qwen3-VL-Emb.", "jinaai/jina-embeddings-v4#multi": "jina-v4 multi",
         "jinaai/jina-embeddings-v4#single": "jina-v4 single", "nvidia/llama-nemotron-colembed-vl-3b-v2": "Nemotron",
         "TomoroAI/tomoro-colqwen3-embed-8b": "Tomoro", "ocr/bm25-tesseract": "Tesseract → BM25",
         "ocr/bm25-surya": "Surya → BM25", "ocr/bge-m3-surya": "Surya → BGE-M3"}
# multi-vector rows, best clean within-family accuracy first, each with its own colour and marker
MULTI = ["nvidia/llama-nemotron-colembed-vl-3b-v2", "TomoroAI/tomoro-colqwen3-embed-8b", "ModernVBERT/colmodernvbert",
         "OpenSearch-AI/Ops-Colqwen3-4B", "jinaai/jina-embeddings-v4#multi", "vidore/colqwen2.5-v0.2",
         "vidore/colqwen2-v1.0", "vidore/colpali-v1.3"]
MULTI_STYLE = dict(zip(MULTI, [(OI["blue"], "o"), (OI["sky"], "s"), (OI["green"], "^"), (OI["orange"], "D"),
                               (OI["purple"], "v"), (OI["vermillion"], "P"), (OI["black"], "X"), ("#8C564B", "h")]))
SINGLEV = ["MrLight/dse-qwen2-2b-mrl-v1", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "Qwen/Qwen3-VL-Embedding-2B",
           "jinaai/jina-embeddings-v4#single"]
OCR = ["ocr/bm25-surya", "ocr/bm25-tesseract", "ocr/bge-m3-surya"]
OCR_STYLE = {"ocr/bm25-surya": (OI["blue"], "o"), "ocr/bm25-tesseract": (OI["vermillion"], "s"),
             "ocr/bge-m3-surya": (OI["green"], "^")}
PAIRS = [("vidore/colqwen2-v1.0", "MrLight/dse-qwen2-2b-mrl-v1"),
         ("vidore/colqwen2-v1.0", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"),
         ("jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single")]


# ---------------------------------------------------------------- style
def style():
    """The paper's typeface and the shared sizes; stops if Latin Modern is missing, so nothing falls back silently."""
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    try:
        hit = subprocess.run(["kpsewhich", "lmroman8-regular.otf"], capture_output=True, text=True).stdout.strip()
    except OSError:
        hit = ""
    if not hit:
        sys.exit("kpsewhich cannot find lmroman8-regular.otf: the figures must use the paper's typeface, Latin Modern")
    for name in ("lmroman8-regular.otf", "lmroman8-italic.otf", "lmroman8-bold.otf"):
        font_manager.fontManager.addfont(str(Path(hit).parent / name))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Latin Modern Roman"], "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "legend.title_fontsize": 7.5, "mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Roman",
        "mathtext.it": "Latin Modern Roman:italic", "mathtext.bf": "Latin Modern Roman:bold",
        "mathtext.fallback": None, "axes.unicode_minus": True, "pdf.fonttype": 42,
        "axes.linewidth": 0.6, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
        "axes.titlecolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.8, "ytick.major.size": 2.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.titlelocation": "left", "lines.linewidth": 1.1, "lines.markersize": 3.6,
        "legend.frameon": True, "legend.framealpha": 0.95, "legend.edgecolor": LIGHT, "legend.fancybox": False,
        "legend.borderpad": 0.45, "legend.handlelength": 1.6, "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03, "savefig.dpi": 600})


def framed(ax):
    """A full thin frame: the small-multiple look."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(FRAME)
        ax.spines[side].set_linewidth(0.5)


def reserve_strip(ax, height_pt):
    """Keeps room above a panel for its header strip when the layout is computed."""
    ax.set_title(" ", fontsize=8, pad=max(height_pt - 9.6, 0) + 1.5)


def draw_strips(fig, items, height_pt):
    """Header strips of a fixed height above framed panels: the layout is fixed first, then each strip is drawn."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    h = height_pt / 72 / fig.get_figheight()
    pad = 3 / 72 / fig.get_figwidth()
    for ax, text in items:
        b = ax.get_window_extent().transformed(fig.transFigure.inverted())  # figure coordinates, also in subfigures
        fig.add_artist(Rectangle((b.x0, b.y1), b.width, h, transform=fig.transFigure, facecolor=STRIP,
                                 edgecolor=FRAME, linewidth=0.5))
        fig.text(b.x0 + pad, b.y1 + h / 2, text, ha="left", va="center_baseline", fontsize=8)


def save(fig, name, header, rows):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}.pdf"
    fig.savefig(out, metadata=PDF_META)
    plt.close(fig)
    with open(FIG_DIR / f"{name}.csv", "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return out


def family_handles(families=FAMILIES, size=4.2):
    return [Line2D([], [], ls="none", marker=FAM_STYLE[f][1], color=FAM_STYLE[f][0], markeredgecolor="white",
                   markeredgewidth=0.3, markersize=size, label=f) for f in families]


def f6(x):
    return f"{x:.6f}"


# ---------------------------------------------------------------- data
def calibration_table():
    """Held-out docTR dCER and pixel similarity per (type, severity) on the 175-page panel C7."""
    cal = {}
    with open(CAL_V10, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cal[(row["corruption"], int(row["severity"]))] = {k: float(row[k]) for k in
                                                               ("cer_mean", "ssim_mean", "ms_ssim_mean")}
    return cal


def v10_points(vis10, cal):
    """Per condition: mean over V10's cells (10 subsets) of R = corrupted / clean nDCG@5 (frozen store)."""
    cells = {}
    for line in STORE_V10.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["model_id"] in vis10:
                cells[(r["model_id"], r["subset"], r["condition"])] = float(r["metrics"]["ndcg@5"])
    by_cond = defaultdict(list)
    for (m, s, c), v in cells.items():
        if c != "clean" and (m, s, "clean") in cells and not c.startswith("dim_scan"):
            by_cond[c].append(v / cells[(m, s, "clean")])
    out = []
    for c, v in sorted(by_cond.items()):
        t, sev = c.split(":")
        k = cal[(t, int(sev))]
        out.append({"condition": c, "dcer": k["cer_mean"], "ssim": k["ssim_mean"], "fleet_R": sum(v) / len(v),
                    "n_cells": len(v)})
    return out


# ---------------------------------------------------------------- Fig.: example grid
EX_TYPES = ["defocus_blur", "ink_bleed", "rotation", "pixelate", "contrast", "shadow_lighting"]
EX_PAGE = ("template_collapse_v1_1", "F000_S0_png_be618d8086")   # one generated look-alike page (CC-BY-4.0)
EX_BOX = (527, 1118, 927, 1268)                                  # x0, y0, x1, y1: body text with a printed value


def fig_examples(cal):
    page_file = TC_DIR / f"{EX_PAGE[1]}.png"
    if not page_file.exists():
        print("fig_examples skipped: the look-alike page is not in data_cache (the committed figure stays)")
        return None
    from PIL import Image
    sys.path.insert(0, str(REPO / "src"))
    from docrobust.corruptions import base
    import docrobust.corruptions  # noqa: F401  (registers the types)

    page = np.asarray(Image.open(page_file).convert("RGB"))
    with open(TC_DIR / "corpus_manifest.csv", encoding="utf-8") as fh:
        want = next(r["pixel_checksum"] for r in csv.DictReader(fh) if r["image_id"] == EX_PAGE[1])
    assert base.pixel_checksum(page) == want, "the look-alike page differs from its manifest checksum"
    x0, y0, x1, y1 = EX_BOX
    tiles = {t: [page[y0:y1, x0:x1]] + [base.apply_corruption(page, t, s, dataset=EX_PAGE[0],
                                                               image_id=EX_PAGE[1])[y0:y1, x0:x1]
                                        for s in range(1, 5)] for t in EX_TYPES}
    label_w, gap, row_gap, head = 24 * MM, 1.0 * MM, 3.6 * MM, 4.2 * MM
    tile_w = (WIDTH - label_w - 4 * gap) / 5
    tile_h = tile_w * (y1 - y0) / (x1 - x0)
    height = head + len(EX_TYPES) * (tile_h + row_gap)
    fig = plt.figure(figsize=(WIDTH, height), layout="none")
    rows = []
    for i, t in enumerate(EX_TYPES):
        top = head + i * (tile_h + row_gap)
        for j in range(5):
            left = label_w + j * (tile_w + gap)
            ax = fig.add_axes((left / WIDTH, 1 - (top + tile_h) / height, tile_w / WIDTH, tile_h / height))
            ax.imshow(tiles[t][j], interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(FRAME)
                side.set_linewidth(0.4)
            if i == 0:
                ax.set_title("clean" if j == 0 else f"s{j}", loc="center", fontsize=8, pad=2.5)
            if j == 0:
                ax.text(-0.06, 0.5, NICE[t], transform=ax.transAxes, ha="right", va="center", fontsize=8)
            else:
                d = cal[(t, j)]["cer_mean"]
                ax.text(0.5, -0.1, f"ΔCER {d:.3f}".replace("0.", ".", 1), transform=ax.transAxes,
                        ha="center", va="top", fontsize=7, color=SOFT)
                rows.append([t, j, f6(d), EX_PAGE[1], " ".join(map(str, EX_BOX))])
    return save(fig, "fig_examples", ["type", "severity", "dcer_C7", "page", "crop_x0_y0_x1_y1"], rows)


# ---------------------------------------------------------------- Fig.: calibration ladders
def fig_calibration(cal, fam):
    types = sorted({t for t, _ in cal}, key=lambda t: -cal[(t, 4)]["cer_mean"])
    offsets = [-0.27, -0.09, 0.09, 0.27]                 # s1 at the top of its row, s4 at the bottom
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 74 * MM), sharey=True)
    rows = []
    unordered = {}
    for k, (metric, title) in enumerate((("cer_mean", "(a) OCR error, ΔCER"),
                                         ("ms_ssim_mean", "(b) pixel change, 1 − MS-SSIM"))):
        ax = axes[k]
        for i, t in enumerate(types):
            c, mk = FAM_STYLE[fam.get(t, "compound")]
            xs = [cal[(t, s)][metric] if metric == "cer_mean" else 1 - cal[(t, s)][metric] for s in range(1, 5)]
            ys = [i + o for o in offsets]
            ax.plot(xs, ys, color=c, lw=0.7, zorder=2)
            ax.scatter(xs, ys, s=11, marker=mk, color=c, edgecolors="white", linewidths=0.3, zorder=3)
            ordered = all(b >= a for a, b in zip(xs, xs[1:]))
            if not ordered:
                unordered.setdefault(metric, []).append((t, min(xs), max(xs)))
            rows += [[metric, t, s, f6(x)] for s, x in zip(range(1, 5), xs)]
        ax.set_xscale("log")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(types) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(0.0008, 1.4)
    axes[0].set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    axes[1].set_xlim(0.002, 0.9)
    axes[1].set_xticks([0.01, 0.1], ["0.01", "0.1"])
    axes[0].set_yticks(range(len(types)), [NICE[t] for t in types])
    for t, lo, hi in unordered.get("ms_ssim_mean", []):          # beside the row, on its free side
        left = hi > 0.2
        axes[1].text(lo / 1.25 if left else hi * 1.25, types.index(t), "levels not in order", fontsize=7, color=SOFT,
                     ha="right" if left else "left", va="center")
    fig.legend(handles=family_handles(FAMILIES + ["compound"]), loc="outside lower center", ncol=6, frameon=False,
               title="Within each row: s1 (top) to s4 (bottom). Marker: corruption family", handletextpad=0.3,
               columnspacing=1.0)
    return save(fig, "fig_calibration", ["metric", "type", "severity", "value"], rows), {
        m: [u[0] for u in v] for m, v in unordered.items()}


# ---------------------------------------------------------------- Fig.: pixels against OCR error (ViDoRe V1)
def fig_pixels_vs_ocr(v10, fam):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 66 * MM), sharey=True)
    for ax in axes:
        framed(ax)
        reserve_strip(ax, 10.5)
    panels = ((axes[0], lambda p: 1 - p["ssim"], (-0.01, 0.37), [0, 0.1, 0.2, 0.3]),
              (axes[1], lambda p: p["dcer"], (-0.03, 1.03), [0, 0.25, 0.5, 0.75, 1]))
    for ax, fx, lim, ticks in panels:
        for f in FAMILIES:
            sel = [p for p in v10 if fam[p["condition"].split(":")[0]] == f]
            c, mk = FAM_STYLE[f]
            ax.scatter([fx(p) for p in sel], [p["fleet_R"] for p in sel], s=15, marker=mk, color=c,
                       edgecolors="white", linewidths=0.3, zorder=3)
        ax.axhline(1.0, color=GRAY, lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_ylim(-0.03, 1.07)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    pick = {p["condition"]: p for p in v10}
    for ax, fx, notes in ((axes[0], lambda p: 1 - p["ssim"],
                           (("defocus_blur:4", "defocus s4", (-5, 0), "right"),
                            ("rotation:4", "rotation s4", (-4, -16), "right"),
                            ("shadow_lighting:4", "shadow lighting s4", (-4, -24), "right"))),
                          (axes[1], lambda p: p["dcer"],
                           (("defocus_blur:4", "defocus s4", (-5, 0), "right"),
                            ("rotation:4", "rotation s4", (-6, -16), "right")))):
        for cond, text, off, ha in notes:
            p = pick[cond]
            ax.annotate(text, (fx(p), p["fleet_R"]), xytext=off, textcoords="offset points", ha=ha, va="center",
                        fontsize=7, color=SOFT, arrowprops=None if off[1] == 0 else
                        dict(arrowstyle="-", lw=0.4, color=GRAY, shrinkA=0.5, shrinkB=2.5))
    axes[0].set_xlabel("pixel change, 1 − SSIM")
    axes[1].set_xlabel("ΔCER (held-out docTR)")
    axes[0].set_ylabel("fleet mean $R$ (10 visual systems)")
    fig.legend(handles=family_handles(), loc="outside lower center", ncol=5, frameon=False,
               title="Each point is one corruption type at one severity level (48 per panel). Marker: family",
               handletextpad=0.3, columnspacing=1.2)
    draw_strips(fig, [(axes[0], "(a) Pixel change"), (axes[1], "(b) OCR error")], 10.5)
    rows = [[p["condition"], fam[p["condition"].split(":")[0]], f6(1 - p["ssim"]), f6(p["dcer"]), f6(p["fleet_R"])]
            for p in v10]
    return save(fig, "fig_pixels_vs_ocr", ["condition", "family", "pixel_change_1_minus_ssim", "dcer", "fleet_R"],
                rows)


# ---------------------------------------------------------------- Fig.: loss against illegibility, three page sets
def fig_readability(canon, v10, fam):
    pts = canon["v1_1"]["figures"]["readability_points"]
    sets = [("V1", "(a) ViDoRe V1", [(p["condition"], p["dcer"], p["fleet_R"]) for p in v10]),
            ("D1", "(b) Annual reports (D1)", [(p["condition"], p["dcer_own_panel"], p["fleet_R_clean_jpeg"])
                                               for p in pts["vidore_v3_finance_en"]]),
            ("D2", "(c) Earnings slides (D2)", [(p["condition"], p["dcer_own_panel"], p["fleet_R_clean_jpeg"])
                                                for p in pts["realmmrag_finslides"]])]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 68 * MM), sharey=True)
    rows = []
    for k, (key, _, cells) in enumerate(sets):
        ax = axes[k]
        framed(ax)
        reserve_strip(ax, 10.5)
        if k:                                          # the ViDoRe V1 points behind, for comparison
            ax.scatter([c[1] for c in sets[0][2]], [c[2] for c in sets[0][2]], s=7, color=LIGHT, linewidths=0,
                       zorder=2)
        for f in FAMILIES:
            sel = [c for c in cells if fam[c[0].split(":")[0]] == f]
            col, mk = FAM_STYLE[f]
            ax.scatter([c[1] for c in sel], [c[2] for c in sel], s=13, marker=mk, color=col, edgecolors="white",
                       linewidths=0.3, zorder=3)
        ax.axhline(1.0, color=GRAY, lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_ylim(-0.04, 1.07)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        x, y = next((c[1], c[2]) for c in cells if c[0] == "defocus_blur:4")
        ax.annotate("defocus s4", (x, y), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=7, color=SOFT)
        if key == "V1":
            x, y = next((c[1], c[2]) for c in cells if c[0] == "rotation:4")
            ax.annotate("rotation s4", (x, y), xytext=(0.43, 0.74), ha="center", va="center", fontsize=7,
                        color=SOFT, arrowprops=dict(arrowstyle="-", lw=0.4, color=GRAY, shrinkA=1, shrinkB=2.5))
        rows += [[key, c[0], fam[c[0].split(":")[0]], f6(c[1]), f6(c[2])] for c in cells]
    axes[0].set_ylabel("fleet mean $R$ (10 visual systems)")
    axes[1].set_xlabel("held-out OCR error of the condition, ΔCER (docTR)")
    handles = family_handles() + [Line2D([], [], ls="none", marker="o", color=LIGHT, markersize=3.6,
                                         label="ViDoRe V1, behind (b) and (c)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, handletextpad=0.3,
               columnspacing=1.4, title="Each point is one corruption type at one severity level (48 per panel)")
    draw_strips(fig, [(ax, s[1]) for ax, s in zip(axes, sets)], 10.5)
    return save(fig, "fig_readability", ["set", "condition", "family", "dcer", "fleet_R"], rows)


# ---------------------------------------------------------------- Fig.: two look-alike siblings
PAIR = ("F000_S2_png_2b7321e421", "F000_S5_png_5249c11ea7")      # two siblings of the statement of Fig. 1
PAIR_QUERY = "template_collapse_v1_1_q00008"                      # names the body value of the first sibling
TC_MANIFEST = REPO / "docs" / "v1_1" / "ws_c" / "production" / "manifest.jsonl"


def fig_pair():
    files = [TC_DIR / f"{p}.png" for p in PAIR]
    if not all(f.exists() for f in files):
        print("fig_pair skipped: the look-alike pages are not in data_cache (the committed figure stays)")
        return None
    from PIL import Image
    sys.path.insert(0, str(REPO / "src"))
    from docrobust.corruptions import base

    pages = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    with open(TC_DIR / "corpus_manifest.csv", encoding="utf-8") as fh:
        want = {r["image_id"]: r["pixel_checksum"] for r in csv.DictReader(fh) if r["image_id"] in PAIR}
    for p, page in zip(PAIR, pages):
        assert base.pixel_checksum(page) == want[p], f"{p} differs from its manifest checksum"
    meta = {r["image_id"]: r for r in map(json.loads, TC_MANIFEST.read_text(encoding="utf-8").splitlines())
            if r["image_id"] in PAIR}
    body = [meta[p]["queried"]["body"] for p in PAIR]
    query = next(json.loads(line)["text"] for line in (TC_DIR / "queries.jsonl").open(encoding="utf-8")
                 if json.loads(line)["qid"] == PAIR_QUERY)
    assert body[0]["value"] in query and body[1]["value"] not in query
    differs = np.any(pages[0] != pages[1], axis=2)
    gray = pages[0].mean(axis=2)
    shown = np.where(differs, 25.0, 255.0 - (255.0 - gray) * 0.16)            # differing pixels on a faint page
    gap, head, crop_gap = 3.0 * MM, 4.4 * MM, 2.2 * MM
    pw = (WIDTH - 2 * gap) / 3
    ph = pw * pages[0].shape[0] / pages[0].shape[1]
    x0, y0, x1, y1 = EX_BOX
    ch = pw * (y1 - y0) / (x1 - x0)
    height = head + ph + crop_gap + ch + 4.2 * MM
    fig = plt.figure(figsize=(WIDTH, height), layout="none")

    def axes_at(left, top, w, h):
        ax = fig.add_axes((left / WIDTH, 1 - (top + h) / height, w / WIDTH, h / height))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(FRAME)
            side.set_linewidth(0.4)
        return ax

    titles = ("(a) sibling 2", "(b) sibling 5", "(c) pixels that differ")
    for k in range(3):
        ax = axes_at(k * (pw + gap), head, pw, ph)
        if k < 2:
            ax.imshow(pages[k], interpolation="none")
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=OI["vermillion"], lw=0.7))
        else:
            ax.imshow(shown, cmap="gray", vmin=0, vmax=255, interpolation="none")
        ax.set_title(titles[k], loc="left", fontsize=8, pad=2.5)
    for k in range(2):
        ax = axes_at(k * (pw + gap), head + ph + crop_gap, pw, ch)
        ax.imshow(pages[k][y0:y1, x0:x1], interpolation="none")
        bx0, by0, bx1, by1 = body[k]["bbox_metric"]
        ax.add_patch(Rectangle((bx0 - x0 - 5, by0 - y0 - 5), bx1 - bx0 + 10, by1 - by0 + 10, fill=False,
                               edgecolor=OI["vermillion"], lw=0.8))
        ax.text(0.0, -0.08, f"{titles[k][:3]} detail: interest earned {body[k]['value']}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color=SOFT)
    fig.text((2 * (pw + gap)) / WIDTH, 1 - (head + ph + crop_gap) / height,
             "In (c), black marks the\npixels that differ between\n(a) and (b); light gray, the\npixels that are equal.",
             ha="left", va="top", fontsize=7, color=SOFT, linespacing=1.3)
    rows = [[p, want[p], body[k]["value"], " ".join(map(str, body[k]["bbox_metric"])), int(differs.sum()),
             PAIR_QUERY if k == 0 else "", query if k == 0 else ""] for k, p in enumerate(PAIR)]
    return save(fig, "fig_pair", ["page", "pixel_checksum", "body_value", "body_bbox_metric", "pixels_differing",
                                  "query_id", "query"], rows)


# ---------------------------------------------------------------- Fig.: every system at s4 (appendix)
STORE_V11 = REPO / "results" / "v1_1" / "results.jsonl"
STORE_V11_JPEG = REPO / "results" / "v1_1_jpeg_control" / "results.jsonl"
HARD = ("vidore_v3_finance_en", "realmmrag_finslides")
# the row order of Table 6 (tab:league: the ten full-grid systems by flat mean R), then the reduced-grid systems
LEAGUE_ORDER = ["Qwen/Qwen3-VL-Embedding-2B", "MrLight/dse-qwen2-2b-mrl-v1", "vidore/colqwen2-v1.0",
                "OpenSearch-AI/Ops-Colqwen3-4B", "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct",
                "jinaai/jina-embeddings-v4#multi", "jinaai/jina-embeddings-v4#single", "vidore/colqwen2.5-v0.2",
                "vidore/colpali-v1.3", "ModernVBERT/colmodernvbert", "nvidia/llama-nemotron-colembed-vl-3b-v2",
                "TomoroAI/tomoro-colqwen3-embed-8b"]


def store_cells(path, models):
    cells = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["model_id"] in models:
                key = (r["model_id"], r["subset"], r["condition"])
                assert key not in cells, key
                cells[key] = float(r["metrics"]["ndcg@5"])
    return cells


def s4_grids(canon):
    """R at s4 per (system, type). ViDoRe V1: corrupted / clean nDCG@5 per cell, averaged over the 10 subsets. Hard
    split: corrupted / the clean page stored as JPEG (results/v1_1_jpeg_control), averaged over D1 and D2."""
    models = set(LEAGUE_ORDER)
    v1 = store_cells(STORE_V10, models)
    subsets = sorted({s for (m, s, c) in v1 if m in canon["provenance"]["systems"]["visual10_full_490"]})
    assert len(subsets) == 10
    hard, jpeg = store_cells(STORE_V11, models), store_cells(STORE_V11_JPEG, models)
    grid_v1, grid_hard = {}, {}
    for m in LEAGUE_ORDER:
        for t in TYPE_ORDER:
            grid_v1[(m, t)] = sum(v1[(m, s, f"{t}:4")] / v1[(m, s, "clean")] for s in subsets) / len(subsets)
            grid_hard[(m, t)] = sum(hard[(m, s, f"{t}:4")] / jpeg[(m, s, "clean_jpeg:1")] for s in HARD) / 2
    return grid_v1, grid_hard


def fig_heatmap(canon):
    grid_v1, grid_hard = s4_grids(canon)
    panels = [("V1", "(a) ViDoRe V1: mean over the 10 subsets", grid_v1),
              ("hard", "(b) Hard split: mean of D1 and D2 (clean page stored as JPEG)", grid_hard)]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 128 * MM))
    rows = []
    n = len(LEAGUE_ORDER)
    for ax, (key, title, grid) in zip(axes, panels):
        vals = np.array([[grid[(m, t)] for t in TYPE_ORDER] for m in LEAGUE_ORDER])
        shade = np.clip(1 - vals, 0, 1) * 0.85                     # darker = more of the clean score lost
        ax.imshow(plt.cm.Greys(shade), aspect="auto", interpolation="none")
        for i, m in enumerate(LEAGUE_ORDER):
            for j, t in enumerate(TYPE_ORDER):
                v = vals[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if shade[i, j] > 0.58 else INK)
                rows.append([key, m, t, f6(v)])
        ax.axhline(n - 2.5, color=INK, lw=0.8)                     # reduced-grid systems below the line
        ax.set_yticks(range(n), [SHORT[m] for m in LEAGUE_ORDER])
        ax.set_xticks(range(len(TYPE_ORDER)), [NICE[t] for t in TYPE_ORDER], rotation=40, ha="left",
                      rotation_mode="anchor")
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=2)
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, loc="left", pad=4)
    return save(fig, "fig_heatmap_s4", ["set", "system", "type", "R_s4"], rows)


# ---------------------------------------------------------------- Fig.: where the damage lands (H3, H5)
RHO_KEYS = [("rho_0.0_clean_anchor", 0.0), ("rho_0.1", 0.1), ("rho_0.25", 0.25), ("rho_0.5", 0.5),
            ("rho_1.0_full_corpus", 1.0)]
H3_SETTINGS = [("targeted_dndcg5_pts", "answer page", "o", OI["vermillion"], OI["vermillion"]),
               ("full_corpus_dndcg5_pts", "all pages", "D", "white", INK),
               ("background_dndcg5_pts", "other pages", "s", "white", OI["blue"])]


def fig_where(canon):
    """(a) H3 per system: dnDCG@5 when only the answering page, all pages or only the other pages are corrupted
    (48 conditions pooled); (b) fleet R against the share of corrupted pages (s2 and s4); (c) H5: R of
    table- and text-answered queries along the defocus ladder on tatdqa, D1 and D2."""
    h3 = canon["registered"]["h3"]
    pm = h3["per_model_visual10"]
    systems = sorted(pm, key=lambda m: pm[m]["targeted_minus_background_pts"])  # largest gap first, drawn on top
    curve = h3["mixed_rho_curve_visual10"]
    tat = canon["ps0_exploratory"]["tatdqa_strata"]["contrasts_table_minus_text"]
    d1 = canon["v1_1"]["confirmatory"]["DH2"]["clean_jpeg"]["ladders_fleet_R_by_stratum"]["defocus_blur"]
    d2 = canon["v1_1"]["strata"]["finslides_clean_jpeg"]["ladders"]["defocus_blur"]
    ladders = [("tatdqa", "(c) tatdqa (ViDoRe V1)", [tat[f"defocus_blur:{s}"]["R_table"] for s in range(1, 5)],
                [tat[f"defocus_blur:{s}"]["R_text"] for s in range(1, 5)]),
               ("D1", "D1 (the H5 test)", [d1[f"s{s}"]["Table"] for s in range(1, 5)],
                [d1[f"s{s}"]["Text"] for s in range(1, 5)]),
               ("D2", "D2 (labels indicative)", [d2[f"s{s}"]["table_cell"] for s in range(1, 5)],
                [d2[f"s{s}"]["body_text"] for s in range(1, 5)])]
    fig = plt.figure(figsize=(WIDTH, 104 * MM))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.12, 1], hspace=0.02)
    ax_a, ax_b = top.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax_c = bottom.subplots(1, 3, sharey=True)
    for ax in (ax_a, ax_b, *ax_c):
        framed(ax)
        reserve_strip(ax, 10.5)
    rows = []

    # (a) H3 per system
    y = np.arange(len(systems))[::-1]
    for yi, m in zip(y, systems):
        xs = [pm[m][k] for k, *_ in H3_SETTINGS]
        ax_a.plot([min(xs), max(xs)], [yi, yi], color=LIGHT, lw=0.8, zorder=1)
        rows.append(["a", m, "targeted_minus_background_pts", f6(pm[m]["targeted_minus_background_pts"]), ""])
        for k, _, mk, face, edge in H3_SETTINGS:
            ax_a.scatter(pm[m][k], yi, s=15, marker=mk, facecolor=face, edgecolor=edge, linewidths=0.8, zorder=3)
            rows.append(["a", m, k, f6(pm[m][k]), ""])
    ax_a.axvline(0, color=GRAY, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax_a.set_yticks(y, [SHORT[m] for m in systems])
    ax_a.tick_params(axis="y", length=0)
    ax_a.set_ylim(-0.7, len(systems) - 0.3)
    ax_a.set_xlim(-6.4, 2.0)
    ax_a.set_xticks([-6, -4, -2, 0, 2])
    ax_a.set_xlabel("ΔnDCG@5 (points), 48 conditions")
    ax_a.grid(axis="y", visible=False)
    ax_a.legend(handles=[Line2D([], [], ls="none", marker=mk, markerfacecolor=face, markeredgecolor=edge,
                                markeredgewidth=0.8, markersize=4, label=lab) for _, lab, mk, face, edge in H3_SETTINGS],
                loc="lower left", title="corrupted:", handlelength=0.8, handletextpad=0.35, borderaxespad=0.3,
                borderpad=0.3, labelspacing=0.3)

    # (b) share of corrupted pages: blur and the fleet stand out, the other four families stay light
    xs = [r for _, r in RHO_KEYS]
    for f in FAMILIES:
        ys = [curve["per_family_mean_R"][f][k] for k, _ in RHO_KEYS]
        if f == "blur":
            col, mk = FAM_STYLE[f]
            ax_b.plot(xs, ys, color=col, lw=1.0, marker=mk, ms=3.2, markeredgecolor="white", markeredgewidth=0.3,
                      zorder=3)
        else:
            ax_b.plot(xs, ys, color=LIGHT, lw=0.8, marker=FAM_STYLE[f][1], ms=2.6, zorder=2)
        rows += [["b", f, f"{r:g}", f6(v), ""] for r, v in zip(xs, ys)]
    ys = [curve["mean_R"][k] for k, _ in RHO_KEYS]
    ax_b.plot(xs, ys, color=INK, lw=1.3, marker="o", ms=3.2, zorder=4)
    rows += [["b", "all_types", f"{r:g}", f6(v), ""] for r, v in zip(xs, ys)]
    blur_end = curve["per_family_mean_R"]["blur"]["rho_1.0_full_corpus"]
    ax_b.annotate("blur", (1.0, blur_end), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                  fontsize=7.5, color=FAM_STYLE["blur"][0])
    ax_b.annotate("all types", (1.0, ys[-1]), xytext=(-4, -5), textcoords="offset points", ha="right", va="top",
                  fontsize=7.5, color=INK)
    ax_b.annotate("the other four families", (0.55, 1.0), xytext=(0, 5), textcoords="offset points", ha="center",
                  va="bottom", fontsize=7, color=GRAY)
    ax_b.set_xlim(-0.04, 1.04)
    ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax_b.set_ylim(0.815, 1.03)
    ax_b.set_xlabel("share corrupted (s2, s4)")
    ax_b.set_ylabel("fleet mean $R$")

    # (c) H5: answers in tables versus text
    for k, (key, _, tab, txt) in enumerate(ladders):
        ax = ax_c[k]
        lx = list(range(5))
        ax.plot(lx, [1.0] + tab, color=OI["vermillion"], lw=1.0, marker="s", ms=3.0, zorder=4, label="table")
        ax.plot(lx, [1.0] + txt, color=OI["blue"], lw=1.0, ls=(0, (3, 1.2)), marker="o", ms=3.0,
                markerfacecolor="white", zorder=3, label="text")
        ax.set_xticks(lx, ["c", "1", "2", "3", "4"])
        ax.set_xlim(-0.3, 4.3)
        ax.set_ylim(-0.04, 1.08)
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        rows += [["c", key, f"s{s}", f6(tab[s - 1]), f6(txt[s - 1])] for s in range(1, 5)]
    ax_c[0].set_ylabel("$R$ within the group")
    ax_c[1].set_xlabel("defocus blur level (c = clean page)")
    ax_c[0].legend(loc="lower left", title="answered by:", handletextpad=0.3, borderaxespad=0.3, borderpad=0.35,
                   handlelength=1.8, labelspacing=0.3)
    draw_strips(fig, [(ax_a, "(a) which pages are corrupted"), (ax_b, "(b) share of pages corrupted")]
                + [(ax, lad[1]) for ax, lad in zip(ax_c, ladders)], 10.5)
    return save(fig, "fig_where", ["panel", "series", "key", "value", "value2"], rows)


# ---------------------------------------------------------------- Fig.: response curves per type
def fig_response(canon):
    v1 = canon["registered"]["headline_drops_perquery"]["visual10_full_table"]
    hard = canon["v1_1"]["analysis"]["clean_jpeg"]["type_tables"]
    fig, axes = plt.subplots(3, 4, figsize=(WIDTH, 92 * MM), sharex=True, sharey=True)
    rows = []
    xs = list(range(5))
    for ax, t in zip(axes.flat, TYPE_ORDER):
        framed(ax)
        reserve_strip(ax, 9.5)
        r1 = [1.0] + [1 - v1[t][f"s{s}"]["mean_rel_drop_pct"] / 100 for s in range(1, 5)]
        lo1 = [1.0] + [1 - v1[t][f"s{s}"]["ci95"][1] / 100 for s in range(1, 5)]
        hi1 = [1.0] + [1 - v1[t][f"s{s}"]["ci95"][0] / 100 for s in range(1, 5)]
        r2 = [1.0] + [hard[t][f"s{s}"]["hard_fleet_R"] for s in range(1, 5)]
        lo2 = [1.0] + [hard[t][f"s{s}"]["hard_fleet_R_ci95"][0] for s in range(1, 5)]
        hi2 = [1.0] + [hard[t][f"s{s}"]["hard_fleet_R_ci95"][1] for s in range(1, 5)]
        ax.fill_between(xs, lo2, hi2, color=OI["vermillion"], alpha=0.18, linewidth=0, zorder=1)
        ax.fill_between(xs, lo1, hi1, color=INK, alpha=0.15, linewidth=0, zorder=1)
        ax.plot(xs, r2, color=OI["vermillion"], lw=0.9, ls=(0, (3, 1.2)), marker="s", ms=2.4, zorder=3)
        ax.plot(xs, r1, color=INK, lw=0.9, marker="o", ms=2.4, zorder=4)
        ax.axhline(1.0, color=GRAY, lw=0.4, ls=(0, (2, 2)), zorder=0)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xticks(xs, ["c", "1", "2", "3", "4"])  # c = the clean page, never "severity 0"
        ax.set_xlim(-0.3, 4.3)
        rows += [[t, "V1", s, f6(r1[s]), f6(lo1[s]), f6(hi1[s])] for s in range(5)]
        rows += [[t, "hard", s, f6(r2[s]), f6(lo2[s]), f6(hi2[s])] for s in range(5)]
    fig.supxlabel("severity level (c = clean page)", fontsize=8)
    fig.supylabel("fleet mean $R$ (10 visual systems)", fontsize=8)
    handles = [Line2D([], [], color=INK, lw=0.9, marker="o", ms=2.8, label="ViDoRe V1"),
               Line2D([], [], color=OI["vermillion"], lw=0.9, ls=(0, (3, 1.2)), marker="s", ms=2.8,
                      label="hard split (annual reports and slides)"),
               Patch(facecolor=GRAY, alpha=0.35, linewidth=0, label="95% CI")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, columnspacing=1.6)
    draw_strips(fig, [(ax, NICE[t]) for ax, t in zip(axes.flat, TYPE_ORDER)], 9.5)
    return save(fig, "fig_response_curves", ["type", "set", "severity", "fleet_R", "ci95_lo", "ci95_hi"], rows)


# ---------------------------------------------------------------- Fig.: OCR pipelines against the visual fleet
def fig_engine(canon):
    league = canon["extend"]["ocr_vs_visual_league"]
    order = ["ocr/bm25-tesseract", "ocr/bm25-surya", "ocr/bge-m3-surya"]
    offs = dict(zip(order, (-0.2, 0.0, 0.2)))
    fig, ax = plt.subplots(figsize=(WIDTH, 66 * MM))
    rows = []
    for m in order:
        pt = league[m]["per_type_pooled_severities"]
        c, mk = OCR_STYLE[m]
        xs = [100 * (pt[t]["ocr_mean_R"] - pt[t]["visual10_macro_mean_R"]) for t in TYPE_ORDER]
        ys = [i + offs[m] for i in range(len(TYPE_ORDER))]
        ax.scatter(xs, ys, s=17, marker=mk, color=c, edgecolors="white", linewidths=0.35, zorder=3, label=SHORT[m])
        rows += [[m, t, f6(pt[t]["ocr_mean_R"]), f6(pt[t]["visual10_macro_mean_R"]), f6(x)]
                 for t, x in zip(TYPE_ORDER, xs)]
    ax.axvline(0, color=SOFT, lw=0.7, zorder=2)
    ax.set_yticks(range(len(TYPE_ORDER)), [NICE[t] for t in TYPE_ORDER])
    ax.set_ylim(len(TYPE_ORDER) - 0.5, -1.4)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    for i in range(len(TYPE_ORDER)):
        ax.axhline(i, color=GRID, lw=0.4, zorder=0)
    ax.set_xlim(-50, 17)
    ax.set_xticks([-50, -40, -30, -20, -10, 0, 10])
    ax.set_xlabel("difference in mean $R$, OCR pipeline minus visual fleet ($R$ points)")
    ax.text(-0.8, -1.05, "← visual fleet more robust", ha="right", va="center", fontsize=7, color=SOFT)
    ax.text(0.8, -1.05, "OCR pipeline more robust →", ha="left", va="center", fontsize=7, color=SOFT)
    ax.legend(loc="lower left", handletextpad=0.3)
    return save(fig, "fig_engine_verdict", ["ocr_row", "type", "ocr_mean_R", "visual10_macro_mean_R",
                                            "diff_R_points"], rows)


# ---------------------------------------------------------------- Fig.: clean quality against robustness
def fig_quality(canon):
    clean_v1 = {r["model"]: r["mean_clean_ndcg5"] for r in canon["clean_league"]["visual12_ranked"]}
    league = {r["model"]: r for r in canon["registered"]["league_perquery"]["visual10_all_severities"]["ranked"]}
    clean_h = canon["v1_1"]["analysis"]["registered"]["clean"]["per_row"]
    hard = canon["v1_1"]["analysis"]["clean_jpeg"]["per_system"]["per_system"]
    systems = MULTI[2:] + SINGLEV                        # the ten systems run on every condition (V10)
    data = {"V1": {m: (clean_v1[m], league[m]["macro_mean_R"], *league[m]["macro_mean_R_ci95"]) for m in systems},
            "hard": {m: ((clean_h[m]["D1_clean_ndcg5"] + clean_h[m]["D2_clean_ndcg5"]) / 2, hard[m]["flat_hard"],
                         *hard[m]["flat_hard_ci95"]) for m in systems}}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 74 * MM))
    rows = []
    panels = ((axes[0], "V1", "(a) ViDoRe V1", (0.735, 0.995), (0.937, 0.999)),
              (axes[1], "hard", "(b) hard split", (0.46, 0.8), (0.862, 0.958)))
    for ax, key, title, xlim, ylim in panels:
        d = data[key]
        for a, b in PAIRS:
            ax.plot([d[a][0], d[b][0]], [d[a][1], d[b][1]], color=GRAY, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
        for m in systems:
            x, y, lo, hi = d[m]
            multi = m in MULTI
            col = OI["blue"] if multi else OI["orange"]
            ax.plot([x, x], [lo, hi], color=col, lw=0.6, zorder=2)
            if multi:
                ax.scatter([x], [y], s=24, marker="o", color=col, linewidths=0, zorder=3)
            else:
                ax.scatter([x], [y], s=20, marker="o", color="white", edgecolors=col, linewidths=0.9, zorder=3)
            rows.append([key, m, f6(x), f6(y), f6(lo), f6(hi)])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("clean nDCG@5" + (" (mean of D1 and D2)" if key == "hard" else ""))
    axes[0].set_ylabel("flat mean $R$ over the corrupted conditions")
    handles = [Line2D([], [], ls="none", marker="o", color=OI["blue"], markeredgewidth=0, markersize=4.6,
                      label="multi-vector"),
               Line2D([], [], ls="none", marker="o", color="white", markeredgecolor=OI["orange"], markeredgewidth=0.9,
                      markersize=4.2, label="single-vector"),
               Line2D([], [], color=GRAY, lw=0.6, ls=(0, (2, 1.5)), label="same backbone (the H1 pairs)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, columnspacing=1.6)
    # names placed by hand next to their own points (offsets in points; the clusters are too tight for a rule)
    names = {"V1": {"Qwen/Qwen3-VL-Embedding-2B": (9, -11, "center"), "MrLight/dse-qwen2-2b-mrl-v1": (-4, 7, "right"),
                    "vidore/colqwen2-v1.0": (0, 13, "center"), "OpenSearch-AI/Ops-Colqwen3-4B": (5, 0, "left"),
                    "jinaai/jina-embeddings-v4#multi": (5, -5, "left"),
                    "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": (-4, -11, "right"),
                    "jinaai/jina-embeddings-v4#single": (-6.5, 0, "right"), "vidore/colqwen2.5-v0.2": (4, -7, "left"),
                    "vidore/colpali-v1.3": (5, 0, "left"), "ModernVBERT/colmodernvbert": (5, 0, "left")},
             "hard": {"vidore/colqwen2-v1.0": (-5, 0, "right"), "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct": (0, 9, "center"),
                      "MrLight/dse-qwen2-2b-mrl-v1": (5, 0, "left"), "OpenSearch-AI/Ops-Colqwen3-4B": (4, 17, "right"),
                      "jinaai/jina-embeddings-v4#multi": (0, 9, "center"),
                      "jinaai/jina-embeddings-v4#single": (0, 9, "center"), "Qwen/Qwen3-VL-Embedding-2B": (5, 3, "left"),
                      "vidore/colqwen2.5-v0.2": (5, 0, "left"), "ModernVBERT/colmodernvbert": (5, 0, "left"),
                      "vidore/colpali-v1.3": (0, -9, "center")}}
    for ax, key, *_ in panels:
        for m in systems:
            dx, dy, ha = names[key][m]
            ax.annotate(SHORT[m], data[key][m][:2], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=7, color=SOFT, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85))
    return save(fig, "fig_quality_vs_robustness", ["set", "system", "clean_ndcg5", "flat_mean_R", "ci95_lo",
                                                   "ci95_hi"], rows)


# ---------------------------------------------------------------- Fig.: look-alike pages along the defocus ladder
def fig_lookalike(canon):
    tc = canon["v1_1"]["figures"]["tc_curves"]["per_row"]
    # clean point = the lossless page (the paper reports clean-page accuracy on it); the damaged points are
    # stored as JPEG like every corrupted cell
    ladder = ["clean_lossless", "defocus_blur:1", "defocus_blur:2", "defocus_blur:3", "defocus_blur:4"]
    ticks = ["clean", "s1", "s2", "s3", "s4"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 68 * MM), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    rows = []

    def draw(ax, m, color, ls, lw, label, marker, hollow=False):
        xs = [i for i, k in enumerate(ladder) if k in tc[m]]
        ys = [tc[m][ladder[i]] for i in xs]
        extra = dict(markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.9) if hollow else {}
        ax.plot(xs, ys, color=color, ls=ls, lw=lw, marker=marker, ms=3.2, label=label, zorder=3, **extra)
        rows.extend([(SHORT[m], ticks[i], f6(tc[m][ladder[i]])) for i in xs])

    for m in MULTI:
        draw(axes[0], m, *MULTI_STYLE[m][:1], "-", 1.0, SHORT[m], MULTI_STYLE[m][1])
    for j, m in enumerate(SINGLEV):
        draw(axes[0], m, GRAY, (0, (3, 1.5)), 0.8, "single-vector (4)" if j == 0 else None, None)
    for m in OCR:
        draw(axes[1], m, OCR_STYLE[m][0], (0, (5, 1.5, 1, 1.5)), 1.0, SHORT[m], OCR_STYLE[m][1], hollow=True)
    for ax, title in zip(axes, ("(a) image models", "(b) OCR pipelines")):
        ax.axhline(0.125, color=GRAY, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.text(0.0, 0.085, "chance", fontsize=7, color=GRAY, ha="left", va="center")
        ax.set_xticks(range(5), ticks)
        ax.set_xlabel("defocus blur level")
        ax.set_title(title)
        ax.set_ylim(0, 1.04)
    axes[0].set_ylabel("within-family accuracy")
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="outside lower center", ncol=4, frameon=False, handlelength=1.5,
               handletextpad=0.5, columnspacing=1.0)
    return save(fig, "fig_lookalike", ["system", "level", "within_family_accuracy"], rows)


def main():
    style()
    canon = json.loads(CANON.read_text(encoding="utf-8"))
    fam = canon["extend"]["family_means"]["family_map"]
    cal = calibration_table()
    v10 = v10_points(set(canon["provenance"]["systems"]["visual10_full_490"]), cal)
    out = [fig_examples(cal), fig_calibration(cal, fam)[0], fig_pixels_vs_ocr(v10, fam), fig_readability(canon, v10, fam),
           fig_response(canon), fig_engine(canon), fig_quality(canon), fig_lookalike(canon), fig_where(canon),
           fig_pair(), fig_heatmap(canon)]
    for f in out:
        if f:
            print("wrote", f)


if __name__ == "__main__":
    main()
