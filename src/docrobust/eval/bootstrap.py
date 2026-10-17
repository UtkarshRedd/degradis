"""Paired bootstrap, Holm correction, severity-trend tests, mCE bootstrap CIs
(Amendments v1.1 §4.5-6).

All statistics operate on the macro-average convention: queries are resampled
WITHIN each subset and subsets contribute with equal weight, never pooled.
Everything is deterministic given ``seed`` (single np.random.default_rng; no
global state). RNG consumption order is fixed: bootstrap resamples first, then
sign-flip permutations, each over subsets in sorted-name order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from docrobust.eval.robustness import MCE_DENOMINATOR_FLOOR, retr_mce

PerQueryBySubset = Mapping[str, Mapping[str, float]]

# {corruption: {severity: {subset: {qid: E}}}} per-query errors (E = 1 - nDCG).
PerQueryErrorGrid = Mapping[str, Mapping[int, PerQueryBySubset]]


@dataclass(frozen=True)
class BootstrapResult:
    delta: float  # observed macro-averaged mean(a) - mean(b)
    ci_low: float
    ci_high: float
    p_value: float
    n_resamples: int
    alpha: float


def _paired_deltas(per_query_a: PerQueryBySubset, per_query_b: PerQueryBySubset) -> list[np.ndarray]:
    """Per-subset arrays of paired per-query deltas a - b, subsets sorted by name."""
    if set(per_query_a) != set(per_query_b):
        raise ValueError(f"subset keys differ: {sorted(per_query_a)} vs {sorted(per_query_b)}")
    if not per_query_a:
        raise ValueError("no subsets")
    deltas = []
    for subset in sorted(per_query_a):
        a, b = per_query_a[subset], per_query_b[subset]
        if set(a) != set(b):
            raise ValueError(f"query ids differ within subset {subset!r} (pairing broken)")
        if not a:
            raise ValueError(f"subset {subset!r} has no queries")
        qids = sorted(a)
        deltas.append(np.array([a[q] - b[q] for q in qids], dtype=np.float64))
    return deltas


def paired_bootstrap(
    per_query_a: PerQueryBySubset,
    per_query_b: PerQueryBySubset,
    n_resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Paired bootstrap for the macro-averaged delta of system a vs system b.

    Inputs: {subset: {qid: per_query_metric}} with identical subsets/qids in a
    and b (paired by qid). Statistic: mean over subsets of the subset-mean of
    per-query deltas (equal subset weight).

    CI: percentile interval of the statistic over n_resamples resamples drawn
    with replacement WITHIN each subset (subset sizes preserved).

    p-value: two-sided sign-flip permutation convention — under H0 each paired
    per-query delta is symmetric about 0, so signs are flipped independently
    per query; p = (1 + #{|stat*| >= |observed|}) / (1 + n_resamples), so the
    smallest attainable p is 1/(1 + n_resamples).
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    deltas = _paired_deltas(per_query_a, per_query_b)
    n_subsets = len(deltas)
    observed = float(np.mean([d.mean() for d in deltas]))

    rng = np.random.default_rng(seed)

    boot = np.zeros(n_resamples, dtype=np.float64)
    for d in deltas:
        idx = rng.integers(0, d.size, size=(n_resamples, d.size))
        boot += d[idx].mean(axis=1)
    boot /= n_subsets
    ci_low, ci_high = np.percentile(boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

    flipped = np.zeros(n_resamples, dtype=np.float64)
    for d in deltas:
        signs = rng.integers(0, 2, size=(n_resamples, d.size)).astype(np.float64) * 2.0 - 1.0
        flipped += (signs * d).mean(axis=1)
    flipped /= n_subsets
    p_value = (1 + int(np.count_nonzero(np.abs(flipped) >= abs(observed)))) / (1 + n_resamples)

    return BootstrapResult(
        delta=observed,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=float(p_value),
        n_resamples=n_resamples,
        alpha=alpha,
    )


def holm_correction(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order.

    adj p_(i) = min(1, max_{j<=i} (m - j + 1) * p_(j)) over ascending-sorted
    p-values (1-based ranks); the running max enforces monotonicity.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    if p.size == 0:
        return []
    if np.any((p < 0.0) | (p > 1.0)) or np.any(np.isnan(p)):
        raise ValueError("p-values must be in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):  # rank 0-based -> multiplier m - rank
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


# Per-query slope spreads at or below this are degeneracy, not signal: BLAS
# rounding in the slope matmul leaves ~1e-18..1e-16 residue on exactly-flat or
# exactly-linear deltas, and a t-test on that residue fabricates p ~ 1e-18.
# Deltas are nDCG-scale (|delta| <= 1, |slope| <= ~1), so absolute is safe.
SLOPE_DEGENERACY_ATOL = 1e-12


@dataclass(frozen=True)
class TrendResult:
    slope: float  # linregress slope on (severity, mean-over-queries delta)
    intercept: float
    r_value: float
    p_value: float  # two-sided test that the per-query slopes have mean 0; always in [0, 1]
    t_stat: float  # nan when degenerate (t-test not run; see severity_trend)
    per_query_slopes: dict[str, float]
    n_queries: int


def severity_trend(per_query_deltas_by_severity: Mapping[int, Mapping[str, float]]) -> TrendResult:
    """Test for a monotone severity trend in per-query deltas.

    Input: {severity: {qid: delta}}. Only complete cases are used (qids present
    at EVERY severity). Statistic (Page-style, documented): each query gets an
    OLS slope of delta on severity; the two-sided one-sample t-test of those
    slopes against 0 gives p_value. The reported slope/intercept/r_value come
    from scipy.stats.linregress on the per-severity means — for complete cases
    that slope equals the mean of the per-query slopes exactly.

    Degenerate cases (<2 queries, or slope spread <= SLOPE_DEGENERACY_ATOL,
    i.e. all slopes numerically identical): a ~0 common slope is no evidence
    of a trend -> p_value = 1.0; a nonzero common slope falls back to the
    linregress p on the per-severity means, with nan coerced to 1.0 (constant
    mean series). p_value is therefore always a valid Holm input in [0, 1].
    """
    severities = sorted(per_query_deltas_by_severity)
    if len(severities) < 2:
        raise ValueError("need at least 2 severities for a trend")
    qids = set(per_query_deltas_by_severity[severities[0]])
    for s in severities[1:]:
        qids &= set(per_query_deltas_by_severity[s])
    if not qids:
        raise ValueError("no query appears at every severity (complete cases required)")
    qid_list = sorted(qids)

    s_arr = np.array(severities, dtype=np.float64)
    mat = np.array(
        [[per_query_deltas_by_severity[s][q] for q in qid_list] for s in severities],
        dtype=np.float64,
    )  # (n_severities, n_queries)

    s_centered = s_arr - s_arr.mean()
    # per-query OLS slope; the per-query mean term cancels because sum(s_centered) == 0
    slopes = (s_centered @ mat) / float(s_centered @ s_centered)

    reg = stats.linregress(s_arr, mat.mean(axis=1))
    if len(qid_list) >= 2 and float(np.ptp(slopes)) > SLOPE_DEGENERACY_ATOL:
        test = stats.ttest_1samp(slopes, 0.0)
        p_value, t_stat = float(test.pvalue), float(test.statistic)
    else:
        t_stat = math.nan
        if abs(float(slopes.mean())) <= SLOPE_DEGENERACY_ATOL:
            p_value = 1.0  # flat trend: fail to reject, never rounding-noise t
        else:
            p_value = float(reg.pvalue)
            if math.isnan(p_value):  # constant mean series -> undefined regression
                p_value = 1.0

    return TrendResult(
        slope=float(reg.slope),
        intercept=float(reg.intercept),
        r_value=float(reg.rvalue),
        p_value=p_value,
        t_stat=t_stat,
        per_query_slopes={q: float(v) for q, v in zip(qid_list, slopes)},
        n_queries=len(qid_list),
    )


@dataclass(frozen=True)
class MceBootstrapResult:
    mce: float  # point estimate: retr_mce on the macro-aggregated tables
    mce_ci_low: float
    mce_ci_high: float
    mce_stable: float  # point estimate over stable corruptions only
    mce_stable_ci_low: float
    mce_stable_ci_high: float
    n_resamples: int
    alpha: float
    n_degenerate: int  # resamples with no stable corruption (excluded from the stable CI)


def bootstrap_mce(
    model_errors: PerQueryErrorGrid,
    baseline_errors: PerQueryErrorGrid,
    n_resamples: int = 2_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> MceBootstrapResult:
    """Percentile bootstrap CIs on retr-mCE itself (Amendments v1.1 §4.5 item 5d).

    Inputs: per-query error grids {corruption: {severity: {subset: {qid: E}}}}
    for the model and the normalizing baseline, with IDENTICAL subset/qid
    structure in EVERY cell of both grids (the same query set scores every
    condition). mCE is a ratio of sums, not a linear function of per-query
    means, so paired_bootstrap cannot be composed for this — the full statistic
    is recomputed per resample: qids are redrawn with replacement WITHIN each
    subset, ONE draw per subset shared across all cells and both systems
    (preserves the paired / cross-condition correlation structure), then the
    macro-averaged (equal subset weight) error tables and retr_mce are rebuilt.

    Point estimates equal retr_mce on the macro-aggregated tables exactly.
    Per-resample aggregation matches retr_mce: a corruption whose baseline
    denominator resamples to exactly 0 is excluded (nan) from that resample's
    mce; resamples with no stable corruption are counted in n_degenerate and
    excluded from the stable CI. CIs are percentile intervals over the finite
    resample values, (nan, nan) if none are finite.

    Deterministic given seed; RNG consumption order fixed: one integers block
    per subset in sorted-name order. Default n_resamples is lower than
    paired_bootstrap's because each resample re-scores the full grid.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if set(model_errors) != set(baseline_errors):
        raise ValueError(
            f"corruption keys differ: model={sorted(model_errors)} baseline={sorted(baseline_errors)}"
        )
    if not model_errors:
        raise ValueError("no corruptions")
    cells: list[tuple[str, int]] = []
    for c in sorted(model_errors):
        if set(model_errors[c]) != set(baseline_errors[c]):
            raise ValueError(f"severity keys differ for corruption {c!r}")
        if not model_errors[c]:
            raise ValueError(f"corruption {c!r} has no severities")
        cells.extend((c, s) for s in sorted(model_errors[c]))

    # Reference subset/qid structure from the first cell; every cell of both
    # grids must match it exactly (resample indices are shared across cells).
    first = model_errors[cells[0][0]][cells[0][1]]
    ref: dict[str, tuple[str, ...]] = {sub: tuple(sorted(first[sub])) for sub in first}
    if not ref:
        raise ValueError("no subsets")
    if any(not qids for qids in ref.values()):
        raise ValueError("subset with no queries")
    subsets = sorted(ref)

    def _cell_arrays(grid: PerQueryErrorGrid, c: str, s: int, which: str) -> dict[str, np.ndarray]:
        cell = grid[c][s]
        if set(cell) != set(ref):
            raise ValueError(f"{which} cell ({c!r}, {s}) subsets differ from reference cell")
        arrays: dict[str, np.ndarray] = {}
        for sub in subsets:
            if tuple(sorted(cell[sub])) != ref[sub]:
                raise ValueError(f"{which} cell ({c!r}, {s}) qids differ in subset {sub!r}")
            arrays[sub] = np.array([cell[sub][q] for q in ref[sub]], dtype=np.float64)
        return arrays

    model_arrs = {(c, s): _cell_arrays(model_errors, c, s, "model") for c, s in cells}
    base_arrs = {(c, s): _cell_arrays(baseline_errors, c, s, "baseline") for c, s in cells}

    def _macro_table(arrs: Mapping[tuple[str, int], Mapping[str, np.ndarray]]) -> dict[str, dict[int, float]]:
        table: dict[str, dict[int, float]] = {}
        for (c, s), by_sub in arrs.items():
            table.setdefault(c, {})[s] = float(np.mean([by_sub[sub].mean() for sub in subsets]))
        return table

    point = retr_mce(_macro_table(model_arrs), _macro_table(base_arrs))

    rng = np.random.default_rng(seed)
    idx = {
        sub: rng.integers(0, len(ref[sub]), size=(n_resamples, len(ref[sub]))) for sub in subsets
    }

    def _macro_boot(by_sub: Mapping[str, np.ndarray]) -> np.ndarray:
        acc = np.zeros(n_resamples, dtype=np.float64)
        for sub in subsets:
            acc += by_sub[sub][idx[sub]].mean(axis=1)
        return acc / len(subsets)

    corruptions = sorted(model_errors)
    num = np.zeros((len(corruptions), n_resamples), dtype=np.float64)
    den = np.zeros((len(corruptions), n_resamples), dtype=np.float64)
    for i, c in enumerate(corruptions):
        for s in sorted(model_errors[c]):
            num[i] += _macro_boot(model_arrs[(c, s)])
            den[i] += _macro_boot(base_arrs[(c, s)])

    with np.errstate(divide="ignore", invalid="ignore"):
        ce = num / den
    ce[den == 0.0] = np.nan  # matches retr_mce's zero-denominator nan cells
    stable = den >= MCE_DENOMINATOR_FLOOR  # stable implies den > 0, so ce finite there

    finite = ~np.isnan(ce)
    n_finite = finite.sum(axis=0)
    mce_boot = np.where(finite, ce, 0.0).sum(axis=0) / np.maximum(n_finite, 1)
    mce_boot[n_finite == 0] = np.nan
    n_stable = stable.sum(axis=0)
    mce_stable_boot = np.where(stable, ce, 0.0).sum(axis=0) / np.maximum(n_stable, 1)
    mce_stable_boot[n_stable == 0] = np.nan

    def _ci(boot: np.ndarray) -> tuple[float, float]:
        vals = boot[~np.isnan(boot)]
        if vals.size == 0:
            return math.nan, math.nan
        lo, hi = np.percentile(vals, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        return float(lo), float(hi)

    mce_lo, mce_hi = _ci(mce_boot)
    stable_lo, stable_hi = _ci(mce_stable_boot)
    return MceBootstrapResult(
        mce=point.mce,
        mce_ci_low=mce_lo,
        mce_ci_high=mce_hi,
        mce_stable=point.mce_stable,
        mce_stable_ci_low=stable_lo,
        mce_stable_ci_high=stable_hi,
        n_resamples=n_resamples,
        alpha=alpha,
        n_degenerate=int(np.count_nonzero(n_stable == 0)),
    )
