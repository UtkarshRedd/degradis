"""BadPhotoCopy noise_type comparison (METHODS open question).

Instantiates augraphy.BadPhotoCopy directly at noise_type 1, 2, 3, 5 (the safe,
non-Worley set) with the severity-2 and severity-4 parameter rows from
physical.BAD_PHOTOCOPY_PARAMS, on the shiftproject dense-text page, with the
pinned checksum-derived noise_side and apply_corruption-style global seeding.
Renders a single 2x4 sheet (rows = s2-eq / s4-eq, cols = noise types), each
panel = downscaled full page + 1:1 zoom crop, labeled with mean gray level.

Run from anywhere with the repo venv: paths are derived from this file's location
(scripts/ -> repo root).
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from augraphy import BadPhotoCopy  # noqa: E402

from docrobust.corruptions.base import derive_seed  # noqa: E402
from docrobust.corruptions.physical import (  # noqa: E402
    BAD_PHOTOCOPY_PARAMS,
    _run_augraphy,
    bad_photocopy_noise_side,
)

SUBSET, IMAGE_ID = "shiftproject", "page_35"
PAGE = REPO / "data_cache" / "calibration_pages" / SUBSET / f"{IMAGE_ID}.png"
OUT = REPO / "qa_output" / "strips" / "bad_photocopy_noise_types__shiftproject_page_35.jpg"

PANEL_W = 490
ZOOM = (200, 660, PANEL_W, 260)  # 1:1 text region (x, y, w, h)
NOISE_TYPES = [1, 2, 3, 5]
SEVS = [2, 4]


def seed_globals(seed: int) -> None:
    """Replicate apply_corruption's global seeding (augraphy uses global state)."""
    random.seed(seed)
    u64 = seed & 0xFFFFFFFFFFFFFFFF
    np.random.seed([u64 & 0xFFFFFFFF, u64 >> 32])


def label_bar(text: str, width: int, height: int = 30, scale: float = 0.55) -> np.ndarray:
    bar = np.full((height, width, 3), 235, np.uint8)
    cv2.putText(bar, text, (6, height - 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def panel(img: np.ndarray, text: str) -> np.ndarray:
    h, w = img.shape[:2]
    page = cv2.resize(img, (PANEL_W, int(round(h * PANEL_W / w))), cv2.INTER_AREA)
    x, y, zw, zh = ZOOM
    crop = img[y:y + zh, x:x + zw]
    return np.vstack([label_bar(text, PANEL_W), page,
                      np.full((4, PANEL_W, 3), 160, np.uint8), crop])


def main() -> None:
    bgr = cv2.imread(str(PAGE), cv2.IMREAD_COLOR)
    clean = np.ascontiguousarray(bgr[:, :, ::-1])
    side = bad_photocopy_noise_side(clean)
    print(f"pinned noise_side for {SUBSET}/{IMAGE_ID}: {side}", flush=True)

    rows = []
    for sev in SEVS:
        row_panels = []
        for nt in NOISE_TYPES:
            # unique seed per cell; same derivation style as the benchmark
            seed = derive_seed(SUBSET, IMAGE_ID, f"bad_photocopy_nt{nt}", sev)
            seed_globals(seed)
            aug = BadPhotoCopy(
                noise_type=nt,
                noise_side=side,
                blur_noise=1,
                blur_noise_kernel=(5, 5),
                wave_pattern=0,
                edge_effect=0,
                p=1,
                **BAD_PHOTOCOPY_PARAMS[sev],
            )
            out = _run_augraphy(aug, clean)
            mean = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).mean()
            print(f"  nt={nt} s{sev}-eq: mean gray {mean:.1f}", flush=True)
            row_panels.append(panel(out, f"noise_type {nt} | s{sev}-eq | m{mean:.0f}"))
        joined = []
        for i, p in enumerate(row_panels):
            if i:
                joined.append(np.full((p.shape[0], 4, 3), 120, np.uint8))
            joined.append(p)
        rows.append(np.hstack(joined))

    body = np.vstack([rows[0], np.full((8, rows[0].shape[1], 3), 120, np.uint8), rows[1]])
    title = label_bar(
        f"bad_photocopy noise_type sweep | {SUBSET}/{IMAGE_ID} | side={side} | "
        f"row1 s2-eq, row2 s4-eq | cols nt 1,2,3,5 | top page, bottom 1:1 crop",
        body.shape[1], 36, 0.65)
    sheet = np.vstack([title, body])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"-> {OUT}  {sheet.shape[1]}x{sheet.shape[0]}", flush=True)


if __name__ == "__main__":
    main()
