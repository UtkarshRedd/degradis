"""Tests for docrobust.eval.robustness: R, retr-mCE (+relative), macro-average."""

from __future__ import annotations

import math

import pytest

from docrobust.eval.robustness import (
    MCE_DENOMINATOR_FLOOR,
    errors_from_ndcg,
    macro_average,
    relative_retr_mce,
    relative_robustness,
    retr_mce,
)


class TestRelativeRobustness:
    def test_ratio(self):
        assert relative_robustness(0.6, 0.8) == pytest.approx(0.75)
        assert relative_robustness(0.8, 0.8) == pytest.approx(1.0)

    def test_zero_clean_is_nan(self):
        assert math.isnan(relative_robustness(0.5, 0.0))
        assert math.isnan(relative_robustness(0.5, -0.1))


class TestErrorsFromNdcg:
    def test_conversion(self):
        errors = errors_from_ndcg({"blur": {1: 0.9, 2: 0.7}})
        assert errors["blur"][1] == pytest.approx(0.1)
        assert errors["blur"][2] == pytest.approx(0.3)


# model:    blur  Σ_s E = 0.1+0.2+0.2+0.3 = 0.8
#           jpeg  Σ_s E = 0.05+0.05+0.1+0.1 = 0.3
# baseline: blur  Σ_s E = 0.3+0.4+0.4+0.5 = 1.6  (>= 0.25 floor -> stable)
#           jpeg  Σ_s E = 0.04+0.05+0.05+0.06 = 0.2 (< 0.25 -> UNSTABLE)
# CE_blur = 0.8/1.6 = 0.5;  CE_jpeg = 0.3/0.2 = 1.5
MODEL_ERRORS = {
    "blur": {1: 0.1, 2: 0.2, 3: 0.2, 4: 0.3},
    "jpeg": {1: 0.05, 2: 0.05, 3: 0.1, 4: 0.1},
}
BASELINE_ERRORS = {
    "blur": {1: 0.3, 2: 0.4, 3: 0.4, 4: 0.5},
    "jpeg": {1: 0.04, 2: 0.05, 3: 0.05, 4: 0.06},
}


class TestRetrMce:
    def test_values_and_floor(self):
        result = retr_mce(MODEL_ERRORS, BASELINE_ERRORS)
        blur, jpeg = result.per_corruption["blur"], result.per_corruption["jpeg"]
        assert blur.value == pytest.approx(0.5)
        assert blur.stable is True
        assert blur.denominator == pytest.approx(1.6)
        assert jpeg.value == pytest.approx(1.5)
        assert jpeg.stable is False  # 0.2 < MCE_DENOMINATOR_FLOOR
        assert jpeg.denominator == pytest.approx(0.2)
        assert result.mce == pytest.approx((0.5 + 1.5) / 2.0)
        assert result.mce_stable == pytest.approx(0.5)
        assert result.n_unstable == 1

    def test_floor_boundary(self):
        # denominator exactly at the floor counts as stable
        model = {"c": {1: 0.1}}
        base = {"c": {1: MCE_DENOMINATOR_FLOOR}}
        assert retr_mce(model, base).per_corruption["c"].stable is True

    def test_all_unstable_gives_nan_stable_mean(self):
        model = {"c": {1: 0.1}}
        base = {"c": {1: 0.1}}
        result = retr_mce(model, base)
        assert result.n_unstable == 1
        assert math.isnan(result.mce_stable)
        assert result.mce == pytest.approx(1.0)

    def test_zero_denominator_is_nan_value(self):
        result = retr_mce({"c": {1: 0.1}}, {"c": {1: 0.0}})
        assert math.isnan(result.per_corruption["c"].value)
        assert result.per_corruption["c"].stable is False
        assert math.isnan(result.mce)  # no corruption with a finite CE

    def test_nan_cell_does_not_poison_aggregate_mce(self):
        # Regression: one zero-denominator corruption must not turn the
        # aggregate mce into nan; it is excluded (and flagged/counted).
        result = retr_mce(
            {"blur": {1: 0.1, 2: 0.2}, "perfect": {1: 0.1, 2: 0.1}},
            {"blur": {1: 0.4, 2: 0.5}, "perfect": {1: 0.0, 2: 0.0}},
        )
        assert math.isnan(result.per_corruption["perfect"].value)
        assert result.mce == pytest.approx(0.3 / 0.9)
        assert result.mce_stable == pytest.approx(0.3 / 0.9)
        assert result.n_unstable == 1

    def test_mismatched_keys_raise(self):
        with pytest.raises(ValueError):
            retr_mce({"blur": {1: 0.1}}, {"jpeg": {1: 0.1}})
        with pytest.raises(ValueError):
            retr_mce({"blur": {1: 0.1}}, {"blur": {2: 0.1}})


class TestRelativeRetrMce:
    def test_hendrycks_excess_errors(self):
        # model:    clean E = 0.1; blur Σ_s(E - clean) = (0.2-0.1)+(0.3-0.1) = 0.3
        # baseline: clean E = 0.2; blur Σ_s(E - clean) = (0.5-0.2)+(0.6-0.2) = 0.7 (stable)
        # jpeg baseline excess = (0.25-0.2)+(0.3-0.2) = 0.15 < 0.25 -> UNSTABLE
        model = {"blur": {1: 0.2, 2: 0.3}, "jpeg": {1: 0.15, 2: 0.2}}
        base = {"blur": {1: 0.5, 2: 0.6}, "jpeg": {1: 0.25, 2: 0.3}}
        result = relative_retr_mce(model, base, model_clean_error=0.1, baseline_clean_error=0.2)
        blur, jpeg = result.per_corruption["blur"], result.per_corruption["jpeg"]
        assert blur.value == pytest.approx(0.3 / 0.7)
        assert blur.stable is True
        assert jpeg.denominator == pytest.approx(0.15)
        assert jpeg.stable is False
        assert result.n_unstable == 1

    def test_negative_baseline_excess_is_unstable(self):
        # baseline "improves" under corruption -> denominator negative -> unstable
        result = relative_retr_mce(
            {"c": {1: 0.2}}, {"c": {1: 0.1}}, model_clean_error=0.1, baseline_clean_error=0.3
        )
        assert result.per_corruption["c"].denominator == pytest.approx(-0.2)
        assert result.per_corruption["c"].stable is False


class TestMacroAverage:
    def test_macro_differs_from_pooled_on_unbalanced_subsets(self):
        # big subset: 100 queries at 0.9; small subset: 10 queries at 0.5
        per_subset = {
            "tatdqa_like": {f"q{i}": 0.9 for i in range(100)},
            "small": {f"q{i}": 0.5 for i in range(10)},
        }
        subset_means, macro = macro_average(per_subset)
        assert subset_means == {"tatdqa_like": pytest.approx(0.9), "small": pytest.approx(0.5)}
        assert macro == pytest.approx(0.7)  # equal subset weight
        pooled = (100 * 0.9 + 10 * 0.5) / 110  # what query-pooling would give
        assert pooled == pytest.approx(0.8636363636)
        assert abs(macro - pooled) > 0.15  # macro must NOT be query-pooled

    def test_accepts_precomputed_means(self):
        _, macro = macro_average({"a": 0.4, "b": {"q1": 0.6, "q2": 0.8}})
        assert macro == pytest.approx((0.4 + 0.7) / 2.0)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            macro_average({})
        with pytest.raises(ValueError):
            macro_average({"a": {}})
