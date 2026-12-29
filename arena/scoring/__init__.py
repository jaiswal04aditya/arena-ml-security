"""Scoring exports: ML-Severity, Trade-Off Index, sensitivity, and bootstrap CIs."""

from arena.scoring.sensitivity import bootstrap_ci, severity_sensitivity_analysis
from arena.scoring.severity import (
    BAND_ORDER,
    SeverityScore,
    compute_severity,
    meets_threshold,
    normalize_threshold,
    score_to_band,
)
from arena.scoring.tradeoff import TradeoffResult, compute_tradeoff_index

__all__ = [
    "BAND_ORDER",
    "SeverityScore",
    "TradeoffResult",
    "bootstrap_ci",
    "compute_severity",
    "compute_tradeoff_index",
    "meets_threshold",
    "normalize_threshold",
    "score_to_band",
    "severity_sensitivity_analysis",
]
