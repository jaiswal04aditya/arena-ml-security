"""Paper tables computed from the findings store (Phase C): per-family severity, rankings, poisoning resistance.

All functions take the findings DataFrame written by `arena reproduce` (findings.csv) and are pure,
so every table and figure is a function of stored results only.

DECISIONS
* Family severity of a model = mean over seeds of the worst `ok` finding in that family for that
  seed (worst case within a run, averaged across runs); std across seeds is reported alongside.
* "test_time" excludes poisoning (training-time access is a different threat model).
* Poisoning resistance (C2) = the minimum backdoor poisoning rate whose attack success rate reaches
  50%, per seed. If no tested rate reaches it, the value is right-censored at "> max rate" and
  counted as censored; the per-model summary is the median over seeds (censored seeds = +inf),
  so a model only gets a finite median if at least half its seeds were broken.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from arena.scoring.severity import FAMILIES

KEY = ["modality", "dataset", "model"]
SCOPES = list(FAMILIES) + ["test_time", "overall"]


def _ok(findings: pd.DataFrame) -> pd.DataFrame:
    return findings[findings["status"] == "ok"].copy()


def family_severity(findings: pd.DataFrame, score_col: str = "severity_score") -> pd.DataFrame:
    """Long table: one row per (model, scope) with mean/std over seeds of the per-seed worst score."""
    ok = _ok(findings)
    rows = []
    for scope in SCOPES:
        sub = ok if scope == "overall" else ok[ok.family != "poisoning"] if scope == "test_time" else ok[ok.family == scope]
        if sub.empty:
            continue
        per_seed = sub.groupby(KEY + ["seed"])[score_col].max().reset_index()
        agg = per_seed.groupby(KEY)[score_col].agg(["mean", "std", "count"]).reset_index()
        agg["scope"] = scope
        rows.append(agg.rename(columns={"mean": "worst_mean", "std": "worst_std", "count": "n_seeds"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=KEY + ["scope", "worst_mean"])


def family_matrix(findings: pd.DataFrame) -> pd.DataFrame:
    """Wide table: rows = models, columns = scopes (worst severity, mean over seeds)."""
    long = family_severity(findings)
    if long.empty:
        return long
    wide = long.pivot_table(index=KEY, columns="scope", values="worst_mean").reset_index()
    return wide[[c for c in KEY + SCOPES if c in wide.columns]]


def model_rankings(findings: pd.DataFrame) -> pd.DataFrame:
    """Rank of each model within each scope (1 = most severe); ties share the minimum rank."""
    long = family_severity(findings)
    if long.empty:
        return long
    long["rank"] = long.groupby("scope")["worst_mean"].rank(ascending=False, method="min").astype(int)
    return long.sort_values(["scope", "rank"]).reset_index(drop=True)


def poisoning_resistance(findings: pd.DataFrame, attack: str = "backdoor", asr_threshold: float = 0.5) -> pd.DataFrame:
    """Minimum poisoning rate reaching `asr_threshold` ASR, per seed and summarised per model."""
    ok = _ok(findings)
    ok = ok[ok.attack_name == attack]
    if ok.empty:
        return pd.DataFrame(columns=KEY + ["median_min_rate", "n_seeds", "n_censored", "max_rate_tested"])
    per_seed = []
    for key, g in ok.groupby(KEY + ["seed"]):
        hit = g[g.attack_success_rate >= asr_threshold].epsilon
        per_seed.append(dict(zip(KEY + ["seed"], key), min_rate=float(hit.min()) if len(hit) else np.inf,
                             max_rate_tested=float(g.epsilon.max()), rates_tested=sorted(g.epsilon.unique().tolist())))
    ps = pd.DataFrame(per_seed)
    out = ps.groupby(KEY).agg(median_min_rate=("min_rate", "median"), n_seeds=("seed", "nunique"),
                              n_censored=("min_rate", lambda v: int(np.isinf(v).sum())),
                              max_rate_tested=("max_rate_tested", "max")).reset_index()
    out["display"] = [f"> {m:.3g}" if np.isinf(v) else f"{v:.3g}" for v, m in zip(out.median_min_rate, out.max_rate_tested)]
    out["asr_threshold"] = asr_threshold
    return out.sort_values("median_min_rate").reset_index(drop=True)
