"""Tests for the vendored ImageNet-C functions and the photometric /
compression / blur families + the dim_scan compound.

Covers: registration vs taxonomy.yaml, shape/dtype preservation on
non-square pages, byte-level determinism through base.apply_corruption,
cheap severity-monotonicity checks, fast-reimplementation parity, and the
dim_scan darker-and-noisier property.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from docrobust.corruptions import base
from docrobust.corruptions import vendored_ic as ic
import docrobust.corruptions  # noqa: F401  (imports register the taxonomy)

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"

# Families/types owned by this module's implementation.
MY_FAMILIES = ("photometric", "compression", "blur", "compound")
MY_NAMES = (
    "brightness",
    "contrast",
    "jpeg_compression",
    "pixelate",
    "defocus_blur",
    "motion_blur",
    "dim_scan",
)
STOCHASTIC = ("motion_blur", "dim_scan")  # draw from the passed rng
PAGE_SIZES = ((640, 480), (300, 500))  # non-square, both orientations


def make_page(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Synthetic document page: near-white background, dark 'text' lines,
    grey figure block, colored logo, pure-black patch (V=0 HSV edge case)."""
    rng = np.random.default_rng(seed)
    page = np.full((h, w, 3), 245, np.uint8)
    x0, x1 = int(w * 0.1), int(w * 0.9)
    for y in range(int(h * 0.15), int(h * 0.9), max(8, h // 40)):
        page[y:y + 2, x0:x1] = 20
        for g in rng.integers(x0, x1 - 5, size=6):  # word gaps
            page[y:y + 2, g:g + 5] = 245
    page[int(h * 0.65):int(h * 0.85), int(w * 0.55):int(w * 0.9)] = 150
    page[int(h * 0.05):int(h * 0.12), int(w * 0.05):int(w * 0.2)] = (180, 60, 40)
    page[0:8, w - 8:w] = 0
    return page


@pytest.fixture(scope="module")
def page() -> np.ndarray:
    return make_page(640, 480)


def load_taxonomy() -> dict:
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def highpass_std(image: np.ndarray) -> float:
    """Noise proxy: std of the 3x3-gaussian high-pass residual."""
    x = image.astype(np.float64)
    return float((x - cv2.GaussianBlur(x, (3, 3), 0)).std())


def lap_var(image: np.ndarray) -> float:
    """Sharpness proxy: variance of the grayscale Laplacian."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


# ---------------------------------------------------------------- registry

@pytest.mark.parametrize("family", MY_FAMILIES)
def test_registry_matches_taxonomy(family: str) -> None:
    tax = load_taxonomy()
    expected = sorted(entry["name"] for entry in tax["families"][family])
    got = sorted(c.spec.name for c in base.by_family(family))
    assert got == expected


def test_registry_membership() -> None:
    assert load_taxonomy()["severities"] == base.N_SEVERITIES
    registered = base.names()
    for name in MY_NAMES:
        assert name in registered
    core = base.core_names()
    assert "dim_scan" not in core  # compound reported separately
    for name in set(MY_NAMES) - {"dim_scan"}:
        assert name in core


# ------------------------------------------------- shape/dtype preservation

@pytest.mark.parametrize("name", MY_NAMES)
@pytest.mark.parametrize("size", PAGE_SIZES)
def test_shape_dtype_preserved(name: str, size: tuple[int, int]) -> None:
    img = make_page(*size)
    for severity in range(1, base.N_SEVERITIES + 1):
        out = base.apply_corruption(img, name, severity, seed=1234)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, img), f"{name} s{severity} was a no-op"


# --------------------------------------------------------------- determinism

@pytest.mark.parametrize("name", MY_NAMES)
def test_determinism_same_seed(name: str, page: np.ndarray) -> None:
    ref = base.pixel_checksum(
        base.apply_corruption(page, name, 2, dataset="ds", image_id="p1"))
    for _ in range(2):  # byte-identical, twice
        out = base.apply_corruption(page, name, 2, dataset="ds", image_id="p1")
        assert base.pixel_checksum(out) == ref


@pytest.mark.parametrize("name", STOCHASTIC)
def test_stochastic_types_vary_with_seed(name: str, page: np.ndarray) -> None:
    a = base.apply_corruption(page, name, 2, dataset="ds", image_id="p1")
    b = base.apply_corruption(page, name, 2, dataset="ds", image_id="p2")
    assert base.pixel_checksum(a) != base.pixel_checksum(b)


# ------------------------------------------------------ severity monotonicity

def severity_sweep(page: np.ndarray, name: str) -> list[np.ndarray]:
    # Same seed at every severity => stochastic draws (e.g. motion-blur
    # angle) are held fixed, isolating the severity parameter.
    return [base.apply_corruption(page, name, s, seed=7)
            for s in range(1, base.N_SEVERITIES + 1)]


def test_brightness_mean_strictly_increases(page: np.ndarray) -> None:
    means = [float(out.mean()) for out in severity_sweep(page, "brightness")]
    assert float(page.mean()) < means[0]
    assert all(a < b for a, b in zip(means, means[1:]))


def test_contrast_std_strictly_decreases(page: np.ndarray) -> None:
    stds = [float(out.std()) for out in severity_sweep(page, "contrast")]
    assert float(page.std()) > stds[0]
    assert all(a > b for a, b in zip(stds, stds[1:]))


def test_jpeg_psnr_strictly_decreases(page: np.ndarray) -> None:
    psnrs = [cv2.PSNR(page, out) for out in severity_sweep(page, "jpeg_compression")]
    assert all(a > b for a, b in zip(psnrs, psnrs[1:]))


def test_defocus_sharpness_strictly_decreases(page: np.ndarray) -> None:
    lvs = [lap_var(out) for out in severity_sweep(page, "defocus_blur")]
    assert lap_var(page) > lvs[0]
    assert all(a > b for a, b in zip(lvs, lvs[1:]))


def test_motion_blur_reduces_sharpness(page: np.ndarray) -> None:
    lvs = [lap_var(out) for out in severity_sweep(page, "motion_blur")]
    assert lap_var(page) > lvs[0]
    assert all(a > b for a, b in zip(lvs, lvs[1:]))


def test_dim_scan_darker_and_noisier(page: np.ndarray) -> None:
    outs = severity_sweep(page, "dim_scan")
    means = [float(out.mean()) for out in outs]
    assert float(page.mean()) > means[0]
    assert all(a > b for a, b in zip(means, means[1:]))  # darkening dominates
    clean_noise = highpass_std(page)
    noises = [highpass_std(out) for out in outs]
    assert all(n > clean_noise for n in noises)


# ------------------------------------------------------- fast-version parity

@pytest.mark.parametrize("severity", [1, 2, 3, 4, 5])
def test_brightness_fast_parity(severity: int) -> None:
    # brightness_fast is a closed form of the skimage HSV round-trip (RGB
    # scales linearly in V at fixed H,S), so agreement should be near-exact;
    # tolerance only covers float rounding inside skimage's H/S conversion.
    page = make_page(300, 500)
    orig = ic.brightness(page, severity)
    fast = ic.brightness_fast(page, severity)
    diff = np.abs(orig.astype(np.float64) - fast.astype(np.float64))
    assert diff.mean() < 0.05
    assert diff.max() < 0.5


@pytest.mark.parametrize("severity,angle", [(1, 30.0), (3, 30.0), (3, -20.0), (5, 12.5)])
def test_motion_blur_fast_parity(severity: int, angle: float) -> None:
    # The angle is FIXED (the original draws it from global np.random, which
    # cannot be routed through filter2D); with identical taps/weights the only
    # divergence is float32-vs-float64 accumulation order, well under 0.5.
    radius, sigma = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][severity - 1]
    page = make_page(300, 500)
    orig = np.clip(ic._motion_blur(page, radius=radius, sigma=sigma, angle=angle), 0, 255)
    fast = ic.motion_blur_fast(page, severity, angle=angle)
    diff = np.abs(orig.astype(np.float64) - fast.astype(np.float64))
    assert diff.mean() < 0.5
    assert diff.max() < 2.0


# ------------------------------------------------------ vendored smoke tests

def test_vendored_gaussian_noise_global_seed_reproducible(page: np.ndarray) -> None:
    # gaussian_noise draws from GLOBAL np.random (the Augraphy-compatible
    # path that base.apply_corruption seeds per call).
    np.random.seed(99)
    a = ic.gaussian_noise(page, 2)
    np.random.seed(99)
    b = ic.gaussian_noise(page, 2)
    assert np.array_equal(a, b)
    np.random.seed(99)
    stronger = ic.gaussian_noise(page, 4)
    x = page.astype(np.float64)
    assert np.abs(stronger - x).mean() > np.abs(a - x).mean()
