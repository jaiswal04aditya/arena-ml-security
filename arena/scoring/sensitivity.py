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


def hierarchical_bootstrap(
    groups: dict[str, list[np.ndarray]],
    statistic: Any,
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-level bootstrap (Saravanan et al., 2020): resample seeds, then samples within each seed.

    `groups` maps a condition name to its per-seed arrays of per-sample values (e.g. 0/1 attack
    success). `statistic(means)` receives {condition: mean over resampled seeds of resampled
    sample means} and returns a float effect. Paired conditions (same samples) should be passed
    as ONE condition of stacked rows -- shape (n_samples, k) -- so pairing is preserved.
    Bootstrap unit: seeds (outer) then samples (inner); reported in the result.
    """
    rng = np.random.default_rng(seed)

    def _draw(per_seed: list[np.ndarray]) -> np.ndarray:
        picks = rng.integers(0, len(per_seed), size=len(per_seed))
        vals = []
        for i in picks:
            a = np.asarray(per_seed[i], dtype=np.float64)
            vals.append(a[rng.integers(0, len(a), size=len(a))].mean(axis=0) if len(a) else np.nan)
        return np.nanmean(np.stack(vals), axis=0)

    point = float(statistic({k: np.nanmean([np.asarray(a, float).mean(axis=0) for a in v], axis=0)
                             for k, v in groups.items()}))
    boots = np.array([statistic({k: _draw(v) for k, v in groups.items()}) for _ in range(n_boot)], float)
    boots = boots[np.isfinite(boots)]
    alpha = (1.0 - confidence) / 2.0
    lo, hi = (np.quantile(boots, [alpha, 1 - alpha]) if len(boots) else (np.nan, np.nan))
    return {"estimate": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "n_boot": int(len(boots)), "unit": "seeds>samples", "confidence": confidence}


MIN_SEEDS = 3


def decide(ci: dict[str, Any], threshold: float, direction: str, n_seeds: int, min_seeds: int = MIN_SEEDS) -> str:
    """Pre-registered rule plus a data-sufficiency gate.

    DECISIONS (Phase A5, P7): with fewer than `min_seeds` independent runs the outer bootstrap
    cannot represent run-to-run variance (one seed gives a zero-width CI), so the verdict is
    "INSUFFICIENT DATA" whatever the CI says. The estimate and CI are still reported.
    """
    if n_seeds < min_seeds:
        return "INSUFFICIENT DATA"
    return verdict(ci, threshold, direction)


def verdict(ci: dict[str, Any], threshold: float, direction: str = ">") -> str:
    """ACCEPT if the whole CI lies on the hypothesised side of `threshold`, REJECT if it lies
    wholly on the other side, else INCONCLUSIVE (pre-registered decision rule)."""
    lo, hi = ci["ci_low"], ci["ci_high"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "INCONCLUSIVE"
    above, below = lo > threshold, hi < threshold
    if direction == ">":
        return "ACCEPT" if above else "REJECT" if below else "INCONCLUSIVE"
    return "ACCEPT" if below else "REJECT" if above else "INCONCLUSIVE"
