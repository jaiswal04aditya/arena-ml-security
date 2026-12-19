"""CVSS-style ML-Severity scoring (0-10) with component transparency and zero-guard."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from arena.attacks.base import AttackResult

BAND_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def score_to_band(score: float) -> str:
    """Map a 0-10 severity score to its risk band."""
    s = float(score)
    if s <= 0.05:
        return "none"
    if s < 4.0:
        return "low"
    if s < 7.0:
        return "medium"
    if s < 9.0:
        return "high"
    return "critical"


def meets_threshold(band: str, threshold: str) -> bool:
    """Return True if `band` meets or exceeds `threshold` (e.g. 'high')."""
    if threshold == "none":
        return False
    return BAND_ORDER.get(band.lower(), 0) >= BAND_ORDER.get(threshold.lower(), 99)


@dataclass
class SeverityScore:
    """ML-Severity score plus every constituent component."""

    score: float
    band: str
    impact: float
    exploitability: float
    k_score: float
    c_score: float
    v_score: float
    impact_weight: float
    exploitability_weight: float
    owasp_id: str
    clean_zero_guarded: bool = False
    metric_basis: str = "relative_drop"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_severity(
    result: AttackResult,
    *,
    k_score: float | None = None,
    c_score: float | None = None,
    v_score: float | None = None,
    impact_weight: float = 0.7,
    exploitability_weight: float = 0.3,
) -> SeverityScore:
    """Compute S = 10 * (w_I * I + w_E * E) with E = mean(K, C, V).

    For backdoor poisoning, I = clipped attack success rate.
    For all other threats, I = clipped (clean_metric - robust_metric) / clean_metric,
    guarding against clean_metric <= 1e-12.

    DECISION (CVSS analogue): if I == 0 the score is 0 / band "none". Otherwise an attack that
    changes nothing would still score up to 3.0 purely from exploitability, inflating rankings.
    """
    from arena.attacks import ATTACK_REGISTRY

    atk_cls = ATTACK_REGISTRY.get(result.attack_name.lower())
    k = float(np.clip(k_score if k_score is not None else (atk_cls.k_score if atk_cls else 0.5), 0.0, 1.0))
    c = float(np.clip(c_score if c_score is not None else (atk_cls.c_score if atk_cls else 0.5), 0.0, 1.0))
    v = float(np.clip(v_score if v_score is not None else (atk_cls.v_score if atk_cls else 0.5), 0.0, 1.0))
    exploitability = float((k + c + v) / 3.0)

    clean_zero_guarded = False
    if result.status != "ok":
        impact = 0.0
        basis = "not_applicable"
        raw_score = 0.0
    elif result.attack_name.lower() == "backdoor":
        impact = float(np.clip(result.attack_success_rate, 0.0, 1.0))
        basis = "backdoor_asr"
        raw_score = 10.0 * (impact_weight * impact + exploitability_weight * exploitability)
    else:
        if result.clean_metric <= 1e-12:
            impact = 0.0
            clean_zero_guarded = True
            basis = "zero_clean_guard"
        else:
            impact = float(np.clip((result.clean_metric - result.robust_metric) / result.clean_metric, 0.0, 1.0))
            basis = "relative_drop"
        raw_score = 10.0 * (impact_weight * impact + exploitability_weight * exploitability)

    if impact <= 0.0:
        raw_score = 0.0
    score = float(np.round(np.clip(raw_score, 0.0, 10.0), 2))
    band = "none" if result.status != "ok" else score_to_band(score)
    return SeverityScore(
        score=score,
        band=band,
        impact=round(impact, 4),
        exploitability=round(exploitability, 4),
        k_score=round(k, 4),
        c_score=round(c, 4),
        v_score=round(v, 4),
        impact_weight=round(float(impact_weight), 4),
        exploitability_weight=round(float(exploitability_weight), 4),
        owasp_id=result.owasp_id,
        clean_zero_guarded=clean_zero_guarded,
        metric_basis=basis,
    )
