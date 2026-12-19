"""Sensitivity analysis (Kendall tau) and 95% bootstrap CIs with explicit unit."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.stats import kendalltau

from arena.scoring.severity import SeverityScore


def severity_sensitivity_analysis(
    severities: list[SeverityScore],
    labels: list[str] | None = None,
    base_impact_weight: float = 0.7,
    delta: float = 0.1,
) -> dict[str, Any]:
    """Vary impact/exploitability weights by +/- delta and compute Kendall tau of rankings."""
    if len(severities) < 2:
        return {
            "delta": delta,
            "base_impact_weight": base_impact_weight,
            "kendall_tau_plus": 1.0,
            "kendall_tau_minus": 1.0,
            "p_value_plus": 1.0,
            "p_value_minus": 1.0,
            "rankings": {},
            "note": "Need >= 2 findings for rank correlation.",
        }

    impacts = np.array([s.impact for s in severities], dtype=np.float64)
    exploits = np.array([s.exploitability for s in severities], dtype=np.float64)
    w_base = float(base_impact_weight)
    w_plus = min(1.0, w_base + delta)
    w_minus = max(0.0, w_base - delta)

    s_base = 10.0 * (w_base * impacts + (1.0 - w_base) * exploits)
    s_plus = 10.0 * (w_plus * impacts + (1.0 - w_plus) * exploits)
    s_minus = 10.0 * (w_minus * impacts + (1.0 - w_minus) * exploits)

    tau_p, p_p = kendalltau(s_base, s_plus)
    tau_m, p_m = kendalltau(s_base, s_minus)
    tau_p = 1.0 if np.isnan(tau_p) else float(tau_p)
    tau_m = 1.0 if np.isnan(tau_m) else float(tau_m)
    p_p = 1.0 if np.isnan(p_p) else float(p_p)
    p_m = 1.0 if np.isnan(p_m) else float(p_m)

    names = labels or [f"finding_{i}" for i in range(len(severities))]
    order_base = [names[i] for i in np.argsort(-s_base)]
    order_plus = [names[i] for i in np.argsort(-s_plus)]
    order_minus = [names[i] for i in np.argsort(-s_minus)]

    return {
        "delta": round(float(delta), 3),
        "base_impact_weight": round(w_base, 3),
        "weights_tested": {
            "minus": [round(w_minus, 3), round(1.0 - w_minus, 3)],
            "base": [round(w_base, 3), round(1.0 - w_base, 3)],
            "plus": [round(w_plus, 3), round(1.0 - w_plus, 3)],
        },
        "kendall_tau_plus": round(tau_p, 4),
        "kendall_tau_minus": round(tau_m, 4),
        "p_value_plus": round(p_p, 4),
        "p_value_minus": round(p_m, 4),
        "rankings": {
            "minus": order_minus,
            "base": order_base,
            "plus": order_plus,
        },
    }


def bootstrap_ci(
    values: list[float] | np.ndarray,
    *,
    unit: Literal["samples", "seeds"] = "seeds",
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute percentile bootstrap CI and explicitly record the bootstrap unit."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "unit": unit, "confidence": confidence}
    if len(arr) == 1:
        val = float(arr[0])
        return {"mean": round(val, 4), "ci_low": round(val, 4), "ci_high": round(val, 4), "n": 1, "unit": unit, "confidence": confidence}

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for i in range(n_boot):
        draw = rng.choice(arr, size=n, replace=True)
        means[i] = np.mean(draw)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "std": round(float(np.std(arr, ddof=1)), 4),
        "n": int(n),
        "unit": unit,
        "confidence": confidence,
    }
