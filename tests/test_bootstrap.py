"""Tests for docrobust.eval.bootstrap: paired bootstrap, Holm, severity trend, mCE CIs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from docrobust.eval.bootstrap import (
    bootstrap_mce,
    holm_correction,
    paired_bootstrap,
    severity_trend,
)
from docrobust.eval.robustness import retr_mce

TRUE_DELTA = 0.05


def _shifted_fixture(seed: int = 2, shift: float = TRUE_DELTA):
    """Two unbalanced subsets; a = b + shift + small paired noise."""
    rng = np.random.default_rng(seed)
    per_a, per_b = {}, {}
    for subset, n in (("s1", 80), ("s2", 40)):
        b = rng.normal(0.6, 0.05, n)
        a = b + shift + rng.normal(0.0, 0.02, n)
        qids = [f"{subset}_q{i}" for i in range(n)]
        per_a[subset] = dict(zip(qids, a.tolist()))
        per_b[subset] = dict(zip(qids, b.tolist()))
    return per_a, per_b


class TestPairedBootstrap:
    def test_ci_contains_true_delta_and_p_small(self):
        per_a, per_b = _shifted_fixture()
        result = paired_bootstrap(per_a, per_b, n_resamples=5000, seed=0)
        assert result.delta == pytest.approx(TRUE_DELTA, abs=0.01)
        assert result.ci_low < TRUE_DELTA < result.ci_high
        assert result.ci_low < result.delta < result.ci_high
        assert result.p_value < 0.001  # ~25x the resample noise: sign-flip never reaches it

    def test_p_large_when_no_shift(self):
        per_a, per_b = _shifted_fixture(seed=11, shift=0.0)
        result = paired_bootstrap(per_a, per_b, n_resamples=5000, seed=0)
        assert result.p_value > 0.05
        assert result.ci_low < 0.0 < result.ci_high

    def test_deterministic_given_seed(self):
        per_a, per_b = _shifted_fixture()
        r1 = paired_bootstrap(per_a, per_b, n_resamples=2000, seed=42)
        r2 = paired_bootstrap(per_a, per_b, n_resamples=2000, seed=42)
        assert r1 == r2  # bit-identical dataclass fields
        r3 = paired_bootstrap(per_a, per_b, n_resamples=2000, seed=43)
        assert (r3.ci_low, r3.ci_high) != (r1.ci_low, r1.ci_high)

    def test_min_p_is_one_over_resamples_plus_one(self):
        per_a, per_b = _shifted_fixture(shift=1.0)  # overwhelming effect
        result = paired_bootstrap(per_a, per_b, n_resamples=999, seed=0)
        assert result.p_value == pytest.approx(1.0 / 1000.0)

    def test_macro_weighting_of_subsets(self):
        # constant deltas: +0.2 in a 100-query subset, 0.0 in a 10-query subset
        # macro delta = 0.1 (query pooling would give 0.1818...)
        per_b = {
            "big": {f"q{i}": 0.5 for i in range(100)},
            "small": {f"r{i}": 0.5 for i in range(10)},
        }
        per_a = {
            "big": {q: v + 0.2 for q, v in per_b["big"].items()},
            "small": dict(per_b["small"]),
        }
        result = paired_bootstrap(per_a, per_b, n_resamples=500, seed=1)
        assert result.delta == pytest.approx(0.1)
        # constant per-query deltas -> resampling cannot change subset means
        assert result.ci_low == pytest.approx(0.1)
        assert result.ci_high == pytest.approx(0.1)

    def test_broken_pairing_raises(self):
        per_a = {"s": {"q1": 0.5, "q2": 0.6}}
        per_b = {"s": {"q1": 0.5, "qX": 0.6}}
        with pytest.raises(ValueError):
            paired_bootstrap(per_a, per_b, n_resamples=10, seed=0)
        with pytest.raises(ValueError):
            paired_bootstrap(per_a, {"other": per_a["s"]}, n_resamples=10, seed=0)


class TestHolm:
    def test_textbook_example(self):
        # p = [0.01, 0.04, 0.03, 0.005], m = 4. Sorted: 0.005, 0.01, 0.03, 0.04
        # multipliers (m - rank): 4, 3, 2, 1 -> 0.02, 0.03, 0.06, 0.04
        # running max (monotonicity):        -> 0.02, 0.03, 0.06, 0.06
        # back in input order: 0.01->0.03, 0.04->0.06, 0.03->0.06, 0.005->0.02
        adjusted = holm_correction([0.01, 0.04, 0.03, 0.005])
        assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])

    def test_capped_at_one(self):
        assert holm_correction([0.5, 0.9]) == pytest.approx([1.0, 1.0])

    def test_single_p_unchanged(self):
        assert holm_correction([0.04]) == pytest.approx([0.04])

    def test_empty_and_invalid(self):
        assert holm_correction([]) == []
        with pytest.raises(ValueError):
            holm_correction([0.1, 1.5])
        with pytest.raises(ValueError):
            holm_correction([-0.1])

    def test_ties_handled(self):
        # sorted [0.01, 0.01, 0.02]: 3*0.01=0.03, 2*0.01=0.02 -> max 0.03, 1*0.02 -> max 0.03
        assert holm_correction([0.01, 0.02, 0.01]) == pytest.approx([0.03, 0.03, 0.03])


def _trend_fixture(seed: int, slope: float, n_queries: int = 60, noise: float = 0.01):
    rng = np.random.default_rng(seed)
    severities = (1, 2, 3, 4)
    data: dict[int, dict[str, float]] = {s: {} for s in severities}
    for i in range(n_queries):
        qid = f"q{i}"
        for s in severities:
            data[s][qid] = slope * s + float(rng.normal(0.0, noise))
    return data


class TestSeverityTrend:
    def test_detects_negative_trend(self):
        data = _trend_fixture(seed=3, slope=-0.05)
        result = severity_trend(data)
        assert result.slope == pytest.approx(-0.05, abs=0.005)
        assert result.p_value < 1e-6
        assert result.t_stat < 0
        assert result.n_queries == 60

    def test_no_trend_p_large(self):
        data = _trend_fixture(seed=5, slope=0.0)
        result = severity_trend(data)
        assert result.p_value > 0.05
        assert result.slope == pytest.approx(0.0, abs=0.005)

    def test_mean_slope_identity(self):
        # complete cases: linregress slope on per-severity means == mean of per-query slopes
        data = _trend_fixture(seed=9, slope=-0.02)
        result = severity_trend(data)
        assert result.slope == pytest.approx(np.mean(list(result.per_query_slopes.values())), abs=1e-12)

    def test_only_complete_cases_used(self):
        data = _trend_fixture(seed=1, slope=-0.05, n_queries=10)
        del data[4]["q0"]  # q0 now incomplete -> dropped
        result = severity_trend(data)
        assert result.n_queries == 9
        assert "q0" not in result.per_query_slopes

    def test_deterministic(self):
        data = _trend_fixture(seed=2, slope=-0.03)
        assert severity_trend(data) == severity_trend(data)

    def test_input_validation(self):
        with pytest.raises(ValueError):
            severity_trend({1: {"q": 0.1}})  # <2 severities
        with pytest.raises(ValueError):
            severity_trend({1: {"a": 0.1}, 2: {"b": 0.1}})  # no complete case


class TestSeverityTrendDegenerate:
    """Regressions: exactly-flat inputs must give p = 1.0 (never rounding-noise
    significance or nan), so severity_trend output is always Holm-safe."""

    def test_all_zero_deltas(self):
        # corruption changed no query's ranking at any severity
        data = {s: {f"q{i}": 0.0 for i in range(30)} for s in (1, 2, 3, 4)}
        result = severity_trend(data)
        assert result.slope == 0.0
        assert result.p_value == 1.0
        assert math.isnan(result.t_stat)

    def test_identical_nonzero_flat_deltas(self):
        # every query at a constant severity-INDEPENDENT delta: BLAS rounding
        # leaves ~1e-18 slope residue that must not fabricate p ~ 1e-18
        data = {s: {f"q{i}": -0.2 for i in range(30)} for s in (1, 2, 3, 4)}
        result = severity_trend(data)
        assert result.slope == pytest.approx(0.0, abs=1e-12)
        assert result.p_value == 1.0
        assert math.isnan(result.t_stat)

    def test_heterogeneous_flat_deltas(self):
        # per-query constant deltas (different across queries), no severity trend
        data = {s: {f"q{i}": -0.01 * i for i in range(30)} for s in (1, 2, 3, 4)}
        assert severity_trend(data).p_value == 1.0

    def test_exactly_linear_noise_free_still_significant(self):
        # all queries share one exact nonzero slope: degenerate spread but a
        # real trend -> linregress fallback on the per-severity means
        data = {s: {f"q{i}": -0.05 * s + 0.001 * i for i in range(10)} for s in (1, 2, 3, 4)}
        result = severity_trend(data)
        assert result.slope == pytest.approx(-0.05)
        assert result.p_value < 0.01
        assert math.isnan(result.t_stat)

    def test_single_constant_query_p_one(self):
        # <2 queries AND constant series: linregress p is nan -> coerced to 1.0
        data = {s: {"q": 0.5} for s in (1, 2, 3, 4)}
        assert severity_trend(data).p_value == 1.0

    def test_degenerate_p_is_holm_safe(self):
        data = {s: {f"q{i}": 0.0 for i in range(30)} for s in (1, 2, 3, 4)}
        p = severity_trend(data).p_value
        assert holm_correction([0.03, p]) == pytest.approx([0.06, 1.0])


def _mce_grid(seed: int, level: float, noise: float = 0.08):
    """{corruption: {severity: {subset: {qid: E}}}} with E ~ level * s / 2."""
    rng = np.random.default_rng(seed)
    grid: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for c in ("blur", "jpeg"):
        grid[c] = {}
        for s in (1, 2):
            cell: dict[str, dict[str, float]] = {}
            for sub, n in (("s1", 25), ("s2", 15)):
                cell[sub] = {
                    f"{sub}_q{i}": float(np.clip(rng.normal(level * s / 2.0, noise), 0.0, 1.0))
                    for i in range(n)
                }
            grid[c][s] = cell
    return grid


def _aggregate(grid) -> dict[str, dict[int, float]]:
    """Macro-averaged (equal subset weight) {corruption: {severity: E}} table."""
    return {
        c: {
            s: float(np.mean([np.mean(list(cell[sub].values())) for sub in sorted(cell)]))
            for s, cell in by_sev.items()
        }
        for c, by_sev in grid.items()
    }


class TestBootstrapMce:
    def test_point_estimate_matches_retr_mce(self):
        model, baseline = _mce_grid(seed=1, level=0.3), _mce_grid(seed=2, level=0.6)
        result = bootstrap_mce(model, baseline, n_resamples=200, seed=0)
        expected = retr_mce(_aggregate(model), _aggregate(baseline))
        assert result.mce == pytest.approx(expected.mce)
        assert result.mce_stable == pytest.approx(expected.mce_stable)

    def test_ci_brackets_point_and_deterministic(self):
        model, baseline = _mce_grid(seed=1, level=0.3), _mce_grid(seed=2, level=0.6)
        r1 = bootstrap_mce(model, baseline, n_resamples=500, seed=7)
        r2 = bootstrap_mce(model, baseline, n_resamples=500, seed=7)
        assert r1 == r2  # bit-identical dataclass fields
        assert r1.mce_ci_low < r1.mce < r1.mce_ci_high
        assert r1.mce_stable_ci_low < r1.mce_stable < r1.mce_stable_ci_high
        assert r1.n_degenerate == 0
        r3 = bootstrap_mce(model, baseline, n_resamples=500, seed=8)
        assert (r3.mce_ci_low, r3.mce_ci_high) != (r1.mce_ci_low, r1.mce_ci_high)

    def test_constant_errors_zero_width_ci(self):
        # constant per-query errors: resampling cannot move any subset mean
        model = {"c": {1: {"s": {f"q{i}": 0.2 for i in range(10)}}}}
        baseline = {"c": {1: {"s": {f"q{i}": 0.4 for i in range(10)}}}}
        r = bootstrap_mce(model, baseline, n_resamples=100, seed=0)
        assert r.mce == pytest.approx(0.5)
        assert r.mce_ci_low == pytest.approx(0.5)
        assert r.mce_ci_high == pytest.approx(0.5)
        assert r.mce_stable == pytest.approx(0.5)

    def test_zero_denominator_corruption_excluded(self):
        # a perfect-baseline corruption (den == 0) must not nan-poison the CI
        model = {
            "blur": {1: {"s": {f"q{i}": 0.2 for i in range(10)}}},
            "perfect": {1: {"s": {f"q{i}": 0.1 for i in range(10)}}},
        }
        baseline = {
            "blur": {1: {"s": {f"q{i}": 0.4 for i in range(10)}}},
            "perfect": {1: {"s": {f"q{i}": 0.0 for i in range(10)}}},
        }
        r = bootstrap_mce(model, baseline, n_resamples=50, seed=0)
        assert r.mce == pytest.approx(0.5)
        assert r.mce_ci_low == pytest.approx(0.5)
        assert r.mce_ci_high == pytest.approx(0.5)

    def test_structure_mismatch_raises(self):
        model = {"c": {1: {"s": {"q1": 0.1, "q2": 0.2}}}}
        with pytest.raises(ValueError):  # qids differ between model and baseline
            bootstrap_mce(model, {"c": {1: {"s": {"q1": 0.1, "qX": 0.2}}}}, n_resamples=10, seed=0)
        with pytest.raises(ValueError):  # corruption keys differ
            bootstrap_mce(model, {"d": model["c"]}, n_resamples=10, seed=0)
        # subset structure must be identical across cells (shared resample indices)
        model2 = {"c": {1: {"s": {"q1": 0.1}}, 2: {"other": {"q1": 0.1}}}}
        with pytest.raises(ValueError):
            bootstrap_mce(model2, model2, n_resamples=10, seed=0)
