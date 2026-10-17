"""Evaluation stack: IR metrics (pytrec_eval-parity), robustness metrics, statistics."""

from docrobust.eval.bootstrap import (
    BootstrapResult,
    MceBootstrapResult,
    TrendResult,
    bootstrap_mce,
    holm_correction,
    paired_bootstrap,
    severity_trend,
)
from docrobust.eval.metrics import (
    cross_check,
    evaluate_with_pytrec,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from docrobust.eval.robustness import (
    MCE_DENOMINATOR_FLOOR,
    CorruptionCE,
    MCEResult,
    errors_from_ndcg,
    macro_average,
    relative_retr_mce,
    relative_robustness,
    retr_mce,
)

__all__ = [
    "BootstrapResult",
    "CorruptionCE",
    "MCEResult",
    "MCE_DENOMINATOR_FLOOR",
    "MceBootstrapResult",
    "TrendResult",
    "bootstrap_mce",
    "cross_check",
    "errors_from_ndcg",
    "evaluate_with_pytrec",
    "holm_correction",
    "macro_average",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_bootstrap",
    "recall_at_k",
    "relative_retr_mce",
    "relative_robustness",
    "retr_mce",
    "severity_trend",
]
