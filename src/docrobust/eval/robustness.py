"""Robustness metrics per the amended design (Amendments v1.1 §4.5).

Headline metric hierarchy: ΔnDCG and relative robustness R with bootstrap CIs;
retr-mCE is a SECONDARY league-table metric normalized by a uniformly weak
baseline (OCR(Tesseract)->BM25), with a denominator floor flagging instability.

Error convention: E = 1 - nDCG for a (corruption, severity) condition.
Error tables are ``{corruption_name: {severity_int: E_float}}``.

Aggregation policy: macro-average with EQUAL subset weight, never query-pooled
(tatdqa is ~42% of all 10 subsets' pooled queries — ~81% of the redistributable
core's after the 2026-07-02 tier revision — and would dominate otherwise).

The 0.25 denominator floor is the amendment-specified value (not provisional).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

# Flag mCE unstable when the baseline error sum over severities is below this.
MCE_DENOMINATOR_FLOOR = 0.25

ErrorTable = Mapping[str, Mapping[int, float]]


def relative_robustness(metric_corrupted: float, metric_clean: float) -> float:
    """R = metric_corrupted / metric_clean for one (model, corruption, severity).

    Returns nan when metric_clean <= 0 (R undefined for a broken clean run).
    """
    if metric_clean <= 0.0:
        return math.nan
    return metric_corrupted / metric_clean


def errors_from_ndcg(ndcg: Mapping[str, Mapping[int, float]]) -> dict[str, dict[int, float]]:
    """Convert {corruption: {severity: nDCG}} to the E = 1 - nDCG error table."""
    return {c: {s: 1.0 - v for s, v in by_sev.items()} for c, by_sev in ndcg.items()}


@dataclass(frozen=True)
class CorruptionCE:
    value: float  # CE_c (nan if denominator == 0)
    stable: bool  # denominator >= MCE_DENOMINATOR_FLOOR
    denominator: float  # baseline error sum over severities


@dataclass(frozen=True)
class MCEResult:
    per_corruption: dict[str, CorruptionCE]
    # Mean CE over corruptions with a FINITE CE: zero-denominator nan cells are
    # excluded (they are already flagged stable=False and counted in
    # n_unstable) so one degenerate baseline cannot nan-poison the aggregate.
    # nan only when NO corruption has a finite CE.
    mce: float
    mce_stable: float  # mean over stable corruptions only; nan if none stable
    n_unstable: int


def _validate_aligned(model_errors: ErrorTable, baseline_errors: ErrorTable) -> None:
    if set(model_errors) != set(baseline_errors):
        raise ValueError(
            f"corruption keys differ: model={sorted(model_errors)} baseline={sorted(baseline_errors)}"
        )
    for c in model_errors:
        if set(model_errors[c]) != set(baseline_errors[c]):
            raise ValueError(f"severity keys differ for corruption {c!r}")


def _aggregate_ce(per_corruption: dict[str, CorruptionCE]) -> MCEResult:
    # nan CE values (zero denominator) are excluded from mce; they are always
    # unstable (den == 0 < floor) so mce_stable never sees a nan.
    values = [ce.value for ce in per_corruption.values() if not math.isnan(ce.value)]
    stable_values = [ce.value for ce in per_corruption.values() if ce.stable]
    return MCEResult(
        per_corruption=per_corruption,
        mce=float(np.mean(values)) if values else math.nan,
        mce_stable=float(np.mean(stable_values)) if stable_values else math.nan,
        n_unstable=sum(1 for ce in per_corruption.values() if not ce.stable),
    )


def retr_mce(model_errors: ErrorTable, baseline_errors: ErrorTable) -> MCEResult:
    """retr-mCE: CE_c = Σ_s E_{c,s} / Σ_s E^baseline_{c,s}, averaged over corruptions.

    A corruption is flagged unstable when its baseline denominator
    Σ_s E^baseline < MCE_DENOMINATOR_FLOOR (value still returned, flag False).
    A denominator of exactly 0 makes that corruption's CE nan; nan cells are
    excluded from MCEResult.mce (see MCEResult), never poisoning the aggregate.
    """
    _validate_aligned(model_errors, baseline_errors)
    per_corruption: dict[str, CorruptionCE] = {}
    for c in sorted(model_errors):
        num = float(sum(model_errors[c].values()))
        den = float(sum(baseline_errors[c].values()))
        per_corruption[c] = CorruptionCE(
            value=num / den if den != 0.0 else math.nan,
            stable=den >= MCE_DENOMINATOR_FLOOR,
            denominator=den,
        )
    return _aggregate_ce(per_corruption)


def relative_retr_mce(
    model_errors: ErrorTable,
    baseline_errors: ErrorTable,
    *,
    model_clean_error: float,
    baseline_clean_error: float,
) -> MCEResult:
    """Hendrycks-style relative mCE: Σ_s (E_{c,s} - E_clean) / Σ_s (E^base_{c,s} - E^base_clean).

    Same MCE_DENOMINATOR_FLOOR applies to the baseline excess-error denominator
    (a near-zero or negative baseline excess makes the ratio meaningless).
    """
    _validate_aligned(model_errors, baseline_errors)
    per_corruption: dict[str, CorruptionCE] = {}
    for c in sorted(model_errors):
        n_sev = len(model_errors[c])
        num = float(sum(model_errors[c].values()) - n_sev * model_clean_error)
        den = float(sum(baseline_errors[c].values()) - n_sev * baseline_clean_error)
        per_corruption[c] = CorruptionCE(
            value=num / den if den != 0.0 else math.nan,
            stable=den >= MCE_DENOMINATOR_FLOOR,
            denominator=den,
        )
    return _aggregate_ce(per_corruption)


def macro_average(per_subset: Mapping[str, Mapping[str, float] | float]) -> tuple[dict[str, float], float]:
    """(per-subset means, macro-average) with EQUAL subset weight.

    Each value is either a per-query {qid: value} mapping (averaged first) or an
    already-computed subset mean. NEVER pools queries across subsets.
    """
    if not per_subset:
        raise ValueError("no subsets to average")
    subset_means: dict[str, float] = {}
    for subset in sorted(per_subset):
        value = per_subset[subset]
        if isinstance(value, Mapping):
            if not value:
                raise ValueError(f"subset {subset!r} has no queries")
            subset_means[subset] = float(np.mean(list(value.values())))
        else:
            subset_means[subset] = float(value)
    return subset_means, float(np.mean(list(subset_means.values())))
