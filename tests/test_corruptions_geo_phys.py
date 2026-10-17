"""Tests for the geometric (canvas policy) and Augraphy physical families.

Pages are kept small (~300-500px) so Augraphy/numba stays manageable; the
first BadPhotoCopy call may take ~30-60s on a cold numba cache (JIT compile) —
that is expected, not a hang.
"""

from __future__ import annotations

import numpy as np
import pytest

import docrobust.corruptions  # noqa: F401  (imports register the full taxonomy)
from docrobust.corruptions import base, physical

GEO_NAMES = ["rotation", "perspective", "resolution_loss"]
PHYS_NAMES = ["ink_bleed", "shadow_lighting", "bad_photocopy"]
ALL_NAMES = GEO_NAMES + PHYS_NAMES
SEVERITIES = list(range(1, base.N_SEVERITIES + 1))

_SAFE_NOISE_TYPES = {1, 2, 3, 5}  # noise_type=4 (Worley) crashes under numba 0.65.1


def make_page(h: int = 400, w: int = 300) -> np.ndarray:
    """Synthetic text page: white background, dark horizontal 'text' lines."""
    img = np.full((h, w, 3), 255, np.uint8)
    for y in range(20, h - 20, 14):
        img[y : y + 6, 20 : w - 20] = 30
    return img


@pytest.fixture(scope="module")
def page() -> np.ndarray:
    return make_page(400, 300)


# ---------------------------------------------------------------- registration


def test_all_registered(page):
    registered = base.names()
    for name in ALL_NAMES:
        assert name in registered


@pytest.mark.parametrize("name", GEO_NAMES)
def test_geometric_family(name):
    assert base.get(name).spec.family == "geometric"


@pytest.mark.parametrize("name", PHYS_NAMES)
def test_physical_family(name):
    assert base.get(name).spec.family == "physical"


def test_by_family_contents():
    assert sorted(c.spec.name for c in base.by_family("geometric")) == sorted(GEO_NAMES)
    assert sorted(c.spec.name for c in base.by_family("physical")) == sorted(PHYS_NAMES)


# ------------------------------------------------------------- geometry policy


@pytest.mark.parametrize("severity", SEVERITIES)
@pytest.mark.parametrize("name", ALL_NAMES)
def test_shape_preserved_nonsquare(page, name, severity):
    # apply_corruption itself asserts the geometry policy; this locks it in for
    # every type x severity on a non-square page (Augraphy BookBinding-style
    # dimension changes must never leak).
    out = base.apply_corruption(page, name, severity, seed=99)
    assert out.shape == page.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("name", ALL_NAMES)
def test_shape_preserved_odd_and_wide(name):
    # Odd dims and landscape orientation; severity extremes only (speed).
    for shape in [(401, 307), (300, 480)]:
        pg = make_page(*shape)
        for severity in (1, base.N_SEVERITIES):
            out = base.apply_corruption(pg, name, severity, seed=7)
            assert out.shape == pg.shape


# ----------------------------------------------------------------- determinism


@pytest.mark.parametrize("name", ALL_NAMES)
def test_determinism_double_run(page, name):
    for severity in (1, 3):
        a = base.apply_corruption(page, name, severity, seed=1234)
        b = base.apply_corruption(page, name, severity, seed=1234)
        assert base.pixel_checksum(a) == base.pixel_checksum(b)


def test_derive_seed_path_deterministic(page):
    a = base.apply_corruption(page, "perspective", 2, dataset="ds", image_id="img0")
    b = base.apply_corruption(page, "perspective", 2, dataset="ds", image_id="img0")
    assert base.pixel_checksum(a) == base.pixel_checksum(b)


@pytest.mark.parametrize("name", ["perspective", "bad_photocopy"])
def test_seed_sensitivity(page, name):
    # Continuous rng draws: different seeds should give different pixels.
    a = base.apply_corruption(page, name, 3, seed=1)
    b = base.apply_corruption(page, name, 3, seed=2)
    assert base.pixel_checksum(a) != base.pixel_checksum(b)


def test_resolution_loss_ignores_seed(page):
    # resolution_loss is rng-free by design: seed must not matter.
    a = base.apply_corruption(page, "resolution_loss", 2, seed=1)
    b = base.apply_corruption(page, "resolution_loss", 2, seed=2)
    assert base.pixel_checksum(a) == base.pixel_checksum(b)


def test_global_np_seed_uses_full_64_bits(page):
    # Regression: legacy int seeding truncated derive_seed's 64 bits to 32,
    # so seeds colliding mod 2^32 shared identical global np.random streams
    # (correlated Augraphy noise between unrelated grid cells). The global
    # state left behind by apply_corruption must differ for such seed pairs.
    lo, hi = 12345, 12345 + (1 << 32)
    draws = {}
    for seed in (lo, hi):
        base.apply_corruption(page, "resolution_loss", 1, seed=seed)
        draws[seed] = np.random.rand(4).tolist()
    assert draws[lo] != draws[hi]


# ------------------------------------------------- geometric visual invariants


@pytest.mark.parametrize("severity", SEVERITIES)
@pytest.mark.parametrize("name", ["rotation", "perspective"])
def test_white_fill_no_black_wedges(page, name, severity):
    # White-fill canvas policy shrinks content into a white margin, so the mean
    # must not drop below the input's; black corner wedges would sink it.
    out = base.apply_corruption(page, name, severity, seed=42)
    assert out.mean() >= page.mean() - 1.0
    assert out.mean() > 150.0
    assert base.pixel_checksum(out) != base.pixel_checksum(page)


@pytest.mark.parametrize("severity", SEVERITIES)
def test_resolution_loss_changes_image(page, severity):
    out = base.apply_corruption(page, "resolution_loss", severity, seed=0)
    assert base.pixel_checksum(out) != base.pixel_checksum(page)


# --------------------------------------------------------- physical/Augraphy


def test_bad_photocopy_noise_type_pinned():
    # noise_type=4 (Worley) must be unreachable; -1 (random draw) is also
    # forbidden because it can select 4.
    assert physical.BAD_PHOTOCOPY_NOISE_TYPE in _SAFE_NOISE_TYPES
    for severity in SEVERITIES:
        aug = physical.build_bad_photocopy(severity, "left")
        assert aug.noise_type in _SAFE_NOISE_TYPES
        assert aug.noise_type != -1
        assert aug.p == 1


def test_bad_photocopy_side_pinned_per_page(page):
    # "random" would be re-drawn per (image, severity) from the seeded global
    # stream (derive_seed hashes severity) and dominate the effect size;
    # "none"/"all" jump noise coverage ~5-10x vs a single side.
    assert not {"random", "none", "all"} & set(physical.BAD_PHOTOCOPY_SIDES)
    side = physical.bad_photocopy_noise_side(page)
    assert side in physical.BAD_PHOTOCOPY_SIDES
    assert physical.bad_photocopy_noise_side(page) == side  # pixel-derived: severity-invariant
    for severity in SEVERITIES:
        assert physical.build_bad_photocopy(severity, side).noise_side == side
    for bad in ("random", "none", "all"):
        with pytest.raises(ValueError):
            physical.build_bad_photocopy(1, bad)


def test_shadow_lighting_placement_pinned_per_page(page):
    # Regression: light_position/direction were previously drawn from the
    # seeded global stream per (page, severity) — derive_seed hashes severity,
    # so gradient placement re-randomized along the severity ladder (the same
    # structural confound as the pre-pin bad_photocopy noise side). Placement
    # is now checksum-derived per page: identical at every severity.
    pos, direction = physical.shadow_lighting_placement(page)
    h, w = page.shape[:2]
    assert 0 <= pos[0] <= w and 0 <= pos[1] <= h  # augraphy randint(0, dim) ranges
    assert 0 <= direction <= 360
    assert physical.shadow_lighting_placement(page) == (pos, direction)  # pixel-derived: severity-invariant
    for severity in SEVERITIES:
        aug = physical.build_shadow_lighting(severity, pos, direction)
        assert aug.light_position == pos
        assert aug.direction == direction
    assert physical.shadow_lighting_placement(make_page(400, 302)) != (pos, direction)
    with pytest.raises(ValueError):
        physical.build_shadow_lighting(1, None, None)


def test_rotation_oversized_page_fallback():
    # w14 incident 2026-07-10: extreme-aspect pages explode rotation's white-
    # pad fraction past OpenCV's SHRT_MAX warp limit (infovqa 2921x24978
    # failed s2-s4). The PIL fallback must rotate deterministically, preserve
    # shape, and actually move content (corners gain white fill).
    from docrobust.corruptions import geometric

    tall = np.full((17200, 300, 3), 40, np.uint8)  # dark page: fill is visible
    corruption = geometric.RotationCorruption()
    for severity in SEVERITIES:
        rng1, rng2 = np.random.default_rng(11), np.random.default_rng(11)
        out1 = corruption.apply(tall.copy(), severity, rng1)
        out2 = corruption.apply(tall.copy(), severity, rng2)
        assert out1.shape == tall.shape and out1.dtype == np.uint8
        assert np.array_equal(out1, out2)  # deterministic
        assert float(out1.mean()) > float(tall.mean())  # white fill entered


def test_rotation_normal_pages_never_take_the_fallback(page, monkeypatch):
    # Locked-taxonomy guard: cv2-renderable pages keep their exact pixels.
    from docrobust.corruptions import geometric

    def _boom(*a, **k):
        raise AssertionError("PIL fallback taken for a normal-size page")

    import PIL.Image

    monkeypatch.setattr(PIL.Image, "fromarray", _boom)
    rng = np.random.default_rng(11)
    out = geometric.RotationCorruption().apply(page, 4, rng)
    assert out.shape == page.shape


def test_shadow_lighting_oversized_page_fallback():
    # w14 incident 2026-07-10: augraphy's LightingGradient warp canvas
    # breaches OpenCV's cv::remap SHRT_MAX limit on very large pages (docvqa
    # 7035x9660; infovqa infographics up to 2921x24978 - 4 of 6,729 corpus
    # pages). The mask-downscale fallback must render deterministically,
    # preserve shape, and actually darken (it is still a lighting gradient).
    rng = np.random.default_rng(7)
    tall = np.full((17200, 400, 3), 235, np.uint8)  # w+h > the observed trigger
    tall[::37, :, :] = 40  # some structure
    corruption = physical.ShadowLightingCorruption()
    for severity in SEVERITIES:
        out1 = corruption.apply(tall.copy(), severity, rng)
        out2 = corruption.apply(tall.copy(), severity, rng)
        assert out1.shape == tall.shape and out1.dtype == np.uint8
        assert np.array_equal(out1, out2)  # deterministic
        assert float(out1.mean()) < float(tall.mean())  # gradient darkens
    # severity monotone on the fallback path too (mean brightness falls):
    means = [float(corruption.apply(tall.copy(), s, rng).mean()) for s in SEVERITIES]
    assert means == sorted(means, reverse=True)


def test_shadow_lighting_normal_pages_never_take_the_fallback(page, monkeypatch):
    # Locked-taxonomy guard: every page the normal augraphy path can render
    # must keep its EXACT pixels - the fallback may only fire on the OpenCV
    # limit breach, never as a silent substitute.
    def _boom(*a, **k):
        raise AssertionError("fallback taken for a normal-size page")

    monkeypatch.setattr(physical, "_shadow_lighting_fallback", _boom)
    rng = np.random.default_rng(7)
    out = physical.ShadowLightingCorruption().apply(page, 2, rng)
    assert out.shape == page.shape


def test_bad_photocopy_per_image_severity_monotone():
    # Regression: with noise_side="random" the side was re-drawn per severity,
    # making most per-image severity ladders non-monotone in darkening (some
    # pages strictly darker at sev1 than sev4). Side is now fixed per page.
    agg = {s: [] for s in SEVERITIES}
    for k, (spacing, margin) in enumerate([(12, 15), (13, 17), (14, 19), (15, 21), (16, 15), (12, 21)]):
        pg = np.full((400, 300, 3), 255, np.uint8)
        for y in range(20, 380, spacing):
            pg[y : y + 6, margin : 300 - margin] = 30
        means = []
        for severity in SEVERITIES:
            out = base.apply_corruption(pg, "bad_photocopy", severity, dataset="mono", image_id=f"pg{k}")
            means.append(float(out.mean()))
            agg[severity].append(means[-1])
        assert means[-1] < means[0], f"page {k}: sev4 not darker than sev1: {means}"
        for a, b in zip(means, means[1:]):
            # weak per-step monotonicity; small tolerance because the LOCKED
            # (2026-07-02) parameter ranges overlap between adjacent severities
            assert b <= a + 3.0, f"page {k}: severity ladder inverted: {means}"
    agg_means = [float(np.mean(agg[s])) for s in SEVERITIES]
    assert all(b < a for a, b in zip(agg_means, agg_means[1:])), agg_means


@pytest.mark.parametrize("name", PHYS_NAMES)
def test_physical_changes_image(page, name):
    for severity in (1, base.N_SEVERITIES):
        out = base.apply_corruption(page, name, severity, seed=5)
        assert base.pixel_checksum(out) != base.pixel_checksum(page)


@pytest.mark.parametrize("name", PHYS_NAMES)
def test_physical_crash_sweep(name):
    # Every physical type x severity x 5 seeds completes without exception.
    pg = make_page(400, 300)
    for severity in SEVERITIES:
        for seed in range(5):
            out = base.apply_corruption(pg, name, severity, seed=seed)
            assert out.shape == pg.shape


@pytest.mark.slow
@pytest.mark.parametrize("name", PHYS_NAMES)
def test_physical_crash_sweep_20_seeds(name):
    pg = make_page(400, 300)
    for severity in SEVERITIES:
        for seed in range(20):
            out = base.apply_corruption(pg, name, severity, seed=seed)
            assert out.shape == pg.shape
