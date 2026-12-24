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
    return_boots: bool = False,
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
    out = {"estimate": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
           "n_boot": int(len(boots)), "unit": "seeds>samples", "confidence": confidence}
    if return_boots:
        out["boots"] = boots
    return out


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


def weight_sensitivity(findings: Any, deltas: tuple[float, ...] = (0.1, 0.2), base_impact_weight: float = 0.7,
                       top_k: int = 3) -> Any:
    """Phase C4: how model rankings move when each severity weight changes by +/- each delta.

    Weights perturbed one at a time: w_I (with w_E = 1 - w_I), and each of w_K, w_C, w_V inside
    E = w_K K + w_C C + w_V V (base 1/3 each; the other two are renormalised so the three sum to 1).
    Scores are recomputed from the stored components with the same I == 0 floor, models are ranked
    per scope (each threat family, test_time, overall) by worst severity (`family_severity`), and the
    perturbed ranking is compared with the base ranking by Kendall tau-b and top-k overlap.
    """
    import pandas as pd

    from arena.scoring.tables import SCOPES, family_severity

    f = findings[findings["status"] == "ok"].copy()
    imp, K, C, V = (f[c].astype(float).to_numpy() for c in ("impact", "k_score", "c_score", "v_score"))

    def score(w_i: float, w: tuple[float, float, float]) -> np.ndarray:
        e = w[0] * K + w[1] * C + w[2] * V
        return np.where(imp > 0, np.round(np.clip(10 * (w_i * imp + (1 - w_i) * e), 0, 10), 2), 0.0)

    def ranks(col: str) -> dict[str, pd.Series]:
        long = family_severity(f, score_col=col)
        return {s: g.set_index(["modality", "dataset", "model"])["worst_mean"] for s, g in long.groupby("scope")}

    base_w = (1 / 3, 1 / 3, 1 / 3)
    f["s_base"] = score(base_impact_weight, base_w)
    base = ranks("s_base")
    rows = []
    for d in deltas:
        for sign in (+1, -1):
            perts = {"w_I": (float(np.clip(base_impact_weight + sign * d, 0, 1)), base_w)}
            for j, name in enumerate(("w_K", "w_C", "w_V")):
                w = np.array(base_w)
                w[j] = max(0.0, w[j] + sign * d)
                others = [i for i in range(3) if i != j]
                w[others] = (1 - w[j]) * w[others] / w[others].sum()
                perts[name] = (base_impact_weight, tuple(w))
            for name, (w_i, w) in perts.items():
                f["s_pert"] = score(w_i, w)
                pert = ranks("s_pert")
                for scope in SCOPES:
                    if scope not in base or scope not in pert or len(base[scope]) < 2:
                        continue
                    b, p = base[scope].align(pert[scope], join="inner")
                    tau, _ = kendalltau(b.to_numpy(), p.to_numpy())
                    k = min(top_k, len(b))
                    overlap = len(set(b.nlargest(k).index) & set(p.nlargest(k).index)) / k
                    rows.append({"weight": name, "delta": sign * d, "w_I": round(w_i, 3),
                                 "w_KCV": "/".join(f"{x:.3f}" for x in w), "scope": scope, "n_models": len(b),
                                 "kendall_tau": round(float(tau), 4) if np.isfinite(tau) else 1.0,
                                 f"top{top_k}_overlap": round(overlap, 4)})
    return pd.DataFrame(rows)


def gate_sensitivity(findings: Any, impact_weights: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9), delta: float = 0.2,
                     bands: tuple[str, ...] = ("high", "medium")) -> Any:
    """Do release decisions change when the severity weights change? (secondary, post hoc)

    Each model run is failed if its worst test-time finding reaches the band under the default weights and
    again under the changed weights; band limits stay fixed. `w_I` varies with K, C, V equal; `w_K`, `w_C`
    and `w_V` move by +/- delta inside E at the default w_I.
    """
    import pandas as pd

    from arena.scoring.severity import BAND_FLOOR

    f = findings[(findings["status"] == "ok") & (findings["family"] != "poisoning")]
    imp, kcv = f["impact"].astype(float).to_numpy(), f[["k_score", "c_score", "v_score"]].astype(float).to_numpy()
    runs = [f[c] for c in ("modality", "dataset", "model", "seed")]

    def worst(w_i: float, w: Any) -> Any:
        s = np.where(imp > 0, np.round(np.clip(10 * (w_i * imp + (1 - w_i) * (kcv @ np.asarray(w))), 0, 10), 2), 0.0)
        return pd.Series(s, index=f.index).groupby(runs).max()

    eq = np.full(3, 1 / 3)
    settings = [("w_I", w, w, eq) for w in impact_weights if w != 0.7]
    for j, name in enumerate(("w_K", "w_C", "w_V")):
        for sign in (-1, 1):
            w = np.full(3, (1 - (1 / 3 + sign * delta)) / 2)
            w[j] = 1 / 3 + sign * delta
            settings.append((name, round(float(w[j]), 3), 0.7, w))
    base, rows = worst(0.7, eq), []
    for name, value, w_i, w in settings:
        new = worst(w_i, w)
        for band in bands:
            cut = BAND_FLOOR[band]
            b, n = base >= cut, new >= cut
            changed = sorted({"/".join(k[1:3]) for k in base.index[(b != n).to_numpy()]})
            rows.append({"weight": name, "value": value, "band": band, "n_runs": len(base), "fail_default": int(b.sum()),
                         "fail_changed": int(n.sum()), "pass_to_fail": int((~b & n).sum()), "fail_to_pass": int((b & ~n).sum()),
                         "flipped_frac": float((b != n).mean()), "models_flipped": "; ".join(changed)})
    return pd.DataFrame(rows)


# ---- Phase F: multiplicity, p-values, effect sizes ------------------------------------------------
def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down (Holm, 1979). NaN p-values are excluded from the family.

    Returns {name: {"p": raw, "p_adj": adjusted (monotone), "reject_null": bool}}.
    """
    items = sorted(((k, float(p)) for k, p in pvals.items() if p is not None and np.isfinite(p)), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    stop = False
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        stop = stop or p > alpha / (m - i)
        out[k] = {"p": p, "p_adj": running, "reject_null": not stop}
    for k, p in pvals.items():
        out.setdefault(k, {"p": p, "p_adj": np.nan, "reject_null": False})
    return out


def bootstrap_p(boots: np.ndarray, threshold: float, direction: str) -> float:
    """One-sided bootstrap p-value: share of replicates on the null side of the threshold."""
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    if not len(b):
        return np.nan
    return float(np.mean(b <= threshold) if direction == ">" else np.mean(b >= threshold))


def wilcoxon_less(a: np.ndarray, b: np.ndarray) -> float:
    """One-sided paired Wilcoxon signed-rank p-value for a < b (zero differences dropped)."""
    from scipy.stats import wilcoxon

    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if len(d) < 1:
        return 1.0
    return float(wilcoxon(d, alternative="less", zero_method="wilcox").pvalue)


def cluster_bootstrap(values: dict[str, np.ndarray], clusters: np.ndarray, stat: Any, n_boot: int = 2000,
                      seed: int = 0) -> dict[str, float]:
    """Percentile CI of `stat(values)` resampling whole clusters (e.g. targets) with replacement."""
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    point = float(stat(values))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([np.where(clusters == c)[0] for c in pick])
        boots.append(stat({k: np.asarray(v)[idx] for k, v in values.items()}))
    boots = np.asarray(boots, float)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [0.025, 0.975]) if len(boots) else (np.nan, np.nan)
    return {"estimate": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "n_clusters": int(len(ids)), "unit": "clusters (targets)"}


def h6_secondary(q_ucb: np.ndarray, q_rr: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    """Secondary (post hoc) H6 statistics, added in Phase F after the pilot exposed the instability.

    Why: the pilot's original statistic, the mean of per-run ratios 1 - q_UCB/q_RR, is dominated by
    a single run (adult/MLP seed 2: round-robin hit the target in 24 queries, UCB was censored at
    56,000, so that run alone contributed 1 - 56000/24 = -2332). Ratios of a heavy-tailed, censored
    quantity are unstable. The registered statistic (ratio of means, PAPER.md) is reported unchanged;
    these are reported alongside, labelled post hoc:
      * pooled reduction 1 - sum(q_UCB) / sum(q_RR)  (CI: bootstrap over targets);
      * median log-ratio log(q_UCB / q_RR)           (CI: bootstrap over targets);
      * win rate P(q_UCB < q_RR) + 0.5 P(tie);
      * one-sided paired Wilcoxon signed-rank p (q_UCB < q_RR);
      * the pilot's mean of per-run ratios, for transparency only.
    """
    u, r = np.asarray(q_ucb, float), np.asarray(q_rr, float)
    v = {"u": u, "r": r}
    return {
        "label": "secondary (post hoc)",
        "pooled_reduction": cluster_bootstrap(v, clusters, lambda d: 1 - d["u"].sum() / d["r"].sum()),
        "median_log_ratio": cluster_bootstrap(v, clusters, lambda d: float(np.median(np.log(d["u"] / d["r"])))),
        "win_rate": round(float(np.mean((u < r) + 0.5 * (u == r))), 4),
        "wilcoxon_p_less": round(wilcoxon_less(u, r), 6),
        "mean_per_run_ratio_pilot_statistic": round(float(np.mean(1 - u / r)), 4),
        "n_runs": int(len(u)),
    }
