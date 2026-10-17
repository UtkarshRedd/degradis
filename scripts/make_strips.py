"""Visual-QA severity strips for the W2-3 calibration gate.

For each (page, corruption type) renders ONE JPEG strip [clean | s1 | s2 | s3 | s4]
with labels (+ per-severity grayscale SSIM-to-clean as a quantitative aid), using
docrobust.corruptions.apply_corruption with the canonical dataset/image_id seeding.

Large pages: horizontal strip, 5 panels x 400 px wide (total ~2000 px), each panel =
full page downscaled + a 1:1 zoom crop of a fixed text region so s1 visibility can be
judged at reading size. Tiny tabfquad crop: vertical strip at native resolution
(a 5x horizontal layout of a 680x184 crop would be unreadable at 2000 px total).

Output: qa_output/strips/<type>__<page_id>.jpg  + strip_stats.csv (mean gray + SSIM).

Run from anywhere with the repo venv: paths are derived from this file's location
(scripts/ -> repo root).
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from docrobust.corruptions import apply_corruption, names  # noqa: E402
from skimage.metrics import structural_similarity as ssim  # noqa: E402

PAGES_DIR = REPO / "data_cache" / "calibration_pages"
OUT_DIR = REPO / "qa_output" / "strips"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_TYPES = [
    "brightness", "contrast",
    "rotation", "perspective", "resolution_loss",
    "jpeg_compression", "pixelate",
    "defocus_blur", "motion_blur",
    "ink_bleed", "shadow_lighting", "bad_photocopy",
    "dim_scan",
]

# Short per-severity parameter notes for the labels (LOCKED 2026-07-02 tables).
PARAM_NOTES = {
    "brightness": ["+0.2V", "+0.3V", "+0.4V", "+0.5V"],
    "contrast": ["f0.4", "f0.3", "f0.2", "f0.1"],
    "rotation": ["1.5deg", "3.5deg", "7deg", "12deg"],
    "perspective": ["j0.02", "j0.045", "j0.08", "j0.13"],
    "resolution_loss": ["x0.7", "x0.5", "x0.35", "x0.25"],
    "jpeg_compression": ["q25", "q15", "q10", "q7"],
    "pixelate": ["x0.6", "x0.5", "x0.4", "x0.25"],
    "defocus_blur": ["r3", "r4", "r6", "r10"],
    "motion_blur": ["r10s3", "r15s5", "r15s8", "r20s15"],
    "ink_bleed": ["i.3-.45 k5", "i.5-.6 k5", "i.65-.75 k7", "i.8-.95 k9"],
    "shadow_lighting": ["mb96 t.80", "mb64 t.70", "mb32 t.60", "mb0 t.45"],
    "bad_photocopy": ["nv96-144", "nv64-112", "nv32-96", "nv16-64"],
    "dim_scan": ["-0.2 s.08", "-0.3 s.12", "-0.4 s.18", "-0.5 s.26"],
}

# (subset, image_id, layout, zoom_rect(x, y, w, h) in original coords or None)
PAGES = {
    "shiftproject_page_35": ("shiftproject", "page_35", "h", (200, 660, 400, 300)),
    "tatdqa_1bcc157b": ("tatdqa", "1bcc157b8f0fb5225f4f574489e4c8a1", "h", (880, 370, 400, 300)),
    "tabfquad_2129": ("tabfquad", "2129", "v", None),
}

# 8 most size/severity-sensitive types for the tiny 680x184 tabfquad crop:
# fixed-pixel-size operations (blur kernels, jpeg 8x8 blocks, ink kernels, toner
# blobs) and the resize-back geometric/interpolation paths. Skipped: brightness,
# contrast, dim_scan (pixel-wise transfer functions, scale-invariant — appearance
# already fully characterized on the two large pages), shadow_lighting (gradient
# scales with canvas dims), perspective (shares the expanded-canvas/restore_shape
# machinery with rotation, which covers the tiny-page interpolation question).
TABFQUAD_TYPES = [
    "rotation", "resolution_loss", "jpeg_compression", "pixelate",
    "defocus_blur", "motion_blur", "ink_bleed", "bad_photocopy",
]

PANEL_W = 400
LABEL_H = 30
TITLE_H = 36
GAP = 4
JPEG_Q = 90


def load_page(subset: str, image_id: str) -> np.ndarray:
    path = PAGES_DIR / subset / f"{image_id}.png"
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(bgr[:, :, ::-1])  # RGB


def label_bar(text: str, width: int, height: int, scale: float = 0.55) -> np.ndarray:
    bar = np.full((height, width, 3), 235, np.uint8)
    cv2.putText(bar, text, (6, height - 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def gray_stats(img: np.ndarray, clean_gray: np.ndarray | None):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mean = float(g.mean())
    s = 1.0 if clean_gray is None else float(ssim(clean_gray, g, data_range=255))
    return g, mean, s


def panel_h_layout(img: np.ndarray, label: str, zoom: tuple | None) -> np.ndarray:
    h, w = img.shape[:2]
    ph = int(round(h * PANEL_W / w))
    page = cv2.resize(img, (PANEL_W, ph), interpolation=cv2.INTER_AREA)
    parts = [label_bar(label, PANEL_W, LABEL_H), page]
    if zoom is not None:
        x, y, zw, zh = zoom
        crop = img[y:y + zh, x:x + zw]
        if crop.shape[1] != PANEL_W or crop.shape[0] != zh:  # page edge safety
            canvas = np.full((zh, PANEL_W, 3), 255, np.uint8)
            canvas[:crop.shape[0], :crop.shape[1]] = crop
            crop = canvas
        parts += [np.full((GAP, PANEL_W, 3), 160, np.uint8), crop]
    return np.vstack(parts)


def make_strip(page_key: str, ctype: str, writer: csv.writer) -> None:
    subset, image_id, layout, zoom = PAGES[page_key]
    clean = load_page(subset, image_id)
    clean_gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)

    imgs = [("clean", clean)]
    for s in (1, 2, 3, 4):
        t0 = time.perf_counter()
        out = apply_corruption(clean, ctype, s, dataset=subset, image_id=image_id)
        dt = time.perf_counter() - t0
        imgs.append((f"s{s}", out))
        print(f"  {ctype} s{s}: {dt:.2f}s", flush=True)

    panels = []
    for tag, img in imgs:
        _, mean, sv = gray_stats(img, None if tag == "clean" else clean_gray)
        note = "" if tag == "clean" else f" {PARAM_NOTES[ctype][int(tag[1]) - 1]}"
        lbl = f"{tag}{note} | m{mean:.0f}" + ("" if tag == "clean" else f" SSIM {sv:.3f}")
        writer.writerow([page_key, ctype, tag, f"{mean:.2f}", f"{sv:.4f}"])
        if layout == "h":
            panels.append(panel_h_layout(img, lbl, zoom))
        else:  # vertical, native resolution
            panels.append(np.vstack([label_bar(lbl, img.shape[1], LABEL_H, 0.5), img]))

    gap_axis = 1 if layout == "h" else 0
    joined = []
    for i, p in enumerate(panels):
        if i:
            shape = (p.shape[0], GAP, 3) if gap_axis == 1 else (GAP, p.shape[1], 3)
            joined.append(np.full(shape, 120, np.uint8))
        joined.append(p)
    body = np.concatenate(joined, axis=gap_axis)
    title = label_bar(f"{ctype}  |  {subset}/{image_id}  ({clean.shape[1]}x{clean.shape[0]})"
                      f"  |  top: full page, bottom: 1:1 crop" if layout == "h" and zoom else
                      f"{ctype}  |  {subset}/{image_id}  ({clean.shape[1]}x{clean.shape[0]}) native res",
                      body.shape[1], TITLE_H, 0.65)
    strip = np.vstack([title, body])

    out_path = OUT_DIR / f"{ctype}__{page_key}.jpg"
    cv2.imwrite(str(out_path), strip[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    print(f"  -> {out_path.name}  {strip.shape[1]}x{strip.shape[0]}", flush=True)


def main() -> None:
    jobs = []
    for page_key in ("shiftproject_page_35", "tatdqa_1bcc157b"):
        jobs += [(page_key, t) for t in ALL_TYPES]
    jobs += [("tabfquad_2129", t) for t in TABFQUAD_TYPES]

    reg = set(names())
    missing = {t for _, t in jobs} - reg
    if missing:
        raise SystemExit(f"types not in registry: {missing}; registry has {sorted(reg)}")

    stats_path = OUT_DIR / "strip_stats.csv"
    with open(stats_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["page", "type", "severity", "gray_mean", "ssim_to_clean"])
        for i, (page_key, ctype) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {page_key} / {ctype}", flush=True)
            make_strip(page_key, ctype, writer)
            f.flush()
    print(f"done. stats: {stats_path}", flush=True)


if __name__ == "__main__":
    main()
