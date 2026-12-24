"""Phase E: scan fidelity. Can a cheap, budgeted CI scan be trusted to rank models like a strong evaluation?

Per model we compute (a) a REFERENCE evaluation with strong attacks and (b) a replay table of the
cheap scan arms (arena/search/bandit.py). A scan at budget fraction f replays a strategy with
f x (reference queries) and reports the mean observed severity of its recommended arm. Fidelity
compares scan and reference severities across the model zoo (pre-registered H8, PAPER.md).

DECISIONS
* Reference evaluations (E2), test-time scope (poisoning is a separate training-time sweep, C2):
  - image: AutoAttack standard (rand for randomised defences), L-inf 8/255 on the pool;
  - tabular: exhaustive sweep of fgsm, pgd (50 steps; 15 in the laptop fast run, see below), square, hopskipjump (1,000 queries/sample),
    transfer at epsilon 0.05/0.12/0.25 sigma;
  - text: TextAttack TextFooler, BAE and DeepWordBug at epsilon 0.1 and 0.2 with 2,000 queries/text
    on 100 texts (full mode, the pre-registered setting); the exploratory CPU fast mode uses 20 texts,
    epsilon 0.1 and 1,000 queries/text;
  - all: plus corruption at both severities and the real shift set where one exists.
  Reference severity = the worst finding; its queries are the scan budget's 100%.
* Scan arm sets use the SAME epsilon caps as the reference (images <= 8/255, tabular <= 0.25 sigma,
  text <= 0.2), so a scan can never outscore the reference by using a larger perturbation.
* Scan severity = mean observed severity of the recommended arm over its pulls (the pooled estimate
  a scan would report), 0 if the budget did not allow a single pull; averaged over replay seeds 0-4.
* "Recall of the worst finding" = share of models whose scan severity is >= 95% of the reference;
  "top-1 agreement" = share of models where the scan's recommended arm has the same threat family
  as the reference's worst finding; CI-gate errors at the `high` band (>= 7): false pass = reference
  high but scan below; false fail = reference below but scan high.
* PGD steps: the laptop fast run asked for 50 but the attack silently capped them at 15. The cap is gone;
  fast mode now says 15 (what its stored units contain) and full mode really runs 50.
* Gate breakdown (secondary, post hoc; `gate_rows`, `gate_breakdown`). H8 averages five replayed scans
  before deciding pass or fail, but a CI job runs once, so the breakdown decides per single scan. Each
  scan is `fail` (severity at or above the band), `pass`, or `no_result` when the budget did not allow one
  pull. The registered analysis scored a no_result scan 0, i.e. as a pass; both readings are reported.
  Policy `as_run` ends a scan at the first arm that does not fit the remaining budget (how the registered
  replay works); `fitted` first drops arms that can never fit the budget. Precision and recall treat
  "reference at or above the band" as the positive class. CIs resample base models (all seeds of a model
  move together), because seeds of one model are not independent.
* The `medium` band is reported next to `high`: no tabular model in the laptop run reaches `high`, which
  leaves recall and the false-pass rate undefined for that modality at the registered band.
* Wall-clock time of a scan is estimated as (scan queries / reference queries) x reference seconds.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from arena.attacks import AttackBudget, get_attack
from arena.scoring.severity import BAND_FLOOR, compute_severity, score_to_band
from arena.search.bandit import BanditArm, build_replay_table, make_strategy, replay_run

BUDGETS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)  # H8 is registered at 0.10; 0.50 and 1.0 were added later (post hoc)
IMG = 8 / 255


def scan_arms(modality: str, frozen: bool, has_shift: bool, textattack: bool) -> list[BanditArm]:
    if modality == "image":
        e = [2 / 255, 4 / 255, IMG]
        specs = [("fgsm", e), ("pgd", e), ("square", [IMG]), ("hopskipjump", [IMG]), ("corruption_suite", [0.1, 0.25])]
        if not frozen:
            specs.append(("transfer", [IMG]))
    elif modality == "tabular":
        specs = [("fgsm", [0.05, 0.12, 0.25]), ("pgd", [0.05, 0.12, 0.25]), ("square", [0.08, 0.2]),
                 ("hopskipjump", [0.1, 0.25]), ("transfer", [0.1, 0.2]), ("corruption_suite", [0.1, 0.25])]
    else:
        specs = [("textfooler", [0.1, 0.2]), ("deepwordbug", [0.1, 0.2]), ("corruption_suite", [0.1, 0.25])]
        if textattack:
            specs.insert(0, ("ta_deepwordbug", [0.1, 0.2]))
    arms = [BanditArm(a, x) for a, eps in specs for x in eps]
    if has_shift:
        arms.append(BanditArm("distribution_shift", 0.0))
    return arms


def reference_plan(modality: str, mode: str) -> list[tuple[str, float, dict[str, Any]]]:
    """(attack, epsilon, budget overrides) of the strong reference evaluation."""
    common = [("corruption_suite", 0.1, {}), ("corruption_suite", 0.25, {}), ("distribution_shift", 0.0, {})]
    if modality == "image":
        return [("autoattack", IMG, {})] + common
    if modality == "tabular":
        return [(a, e, {"steps": 15 if mode == "fast" else 50, "qps": 1000}) for a in ("fgsm", "pgd", "square", "hopskipjump", "transfer")
                for e in (0.05, 0.12, 0.25)] + common
    eps, qps = ((0.1,), 1000) if mode == "fast" else ((0.1, 0.2), 2000)
    return [(a, e, {"qps": qps}) for a in ("ta_textfooler", "ta_bae", "ta_deepwordbug") for e in eps] + common


def reference_eval(target: Any, ds: Any, X: Any, y: np.ndarray, mode: str, seed: int) -> dict[str, Any]:
    """Run the reference plan on the pool; returns findings, worst test-time severity and queries."""
    findings, q_total, t0 = [], 0, time.perf_counter()
    for name, eps, ov in reference_plan(target.modality.value, mode):
        atk = get_attack(name)
        ok, reason = atk.check_applicable(target, ds)
        if not ok:
            findings.append({"attack_name": name, "epsilon": eps, "family": atk.family, "status": "not_applicable",
                             "reason": reason, "severity_score": 0.0})
            continue
        q0 = target.query_counter.total_queries
        res = atk.run(target, ds, AttackBudget(epsilon=eps, steps=ov.get("steps", 10), seed=seed, n_samples=len(y),
                                               max_queries=ov.get("qps", 100) * len(y)), X_eval=X, y_eval=y)
        q = max(res.queries_used, target.query_counter.total_queries - q0)
        q_total += q
        sev = compute_severity(res)
        findings.append({"attack_name": name, "epsilon": eps, "family": atk.family, "status": res.status,
                         "reason": res.reason, "severity_score": sev.score, "queries": q,
                         "impl": res.details.get("text_attack_impl") or res.details.get("autoattack_version")})
    ok = [f for f in findings if f["status"] == "ok"]
    worst = max(ok, key=lambda f: f["severity_score"], default=None)
    fam = {}
    for f in ok:
        fam[f["family"]] = max(fam.get(f["family"], 0.0), f["severity_score"])
    return {"findings": findings, "severity": worst["severity_score"] if worst else 0.0,
            "worst_family": worst["family"] if worst else None, "family_severity": fam,
            "queries": int(q_total), "seconds": round(time.perf_counter() - t0, 2)}


def fidelity_unit(target: Any, ds: Any, mode: str, seed: int, n_pool: int, textattack: bool) -> dict[str, Any]:
    """Reference evaluation + scan replay table for one model (one fidelity unit)."""
    from arena.data import select_attack_subset

    X, y, _ = select_attack_subset(target, ds.X_test, ds.y_test, max_samples=n_pool, seed=seed)
    ref = reference_eval(target, ds, X, y, mode, seed)
    arms = scan_arms(target.modality.value, bool(target.metadata.get("frozen")), ds.X_shift is not None, textattack)
    table = build_replay_table(target, ds, arms, n_pool=n_pool, queries_per_sample=50, seed=seed)
    for a in table["arms"]:
        a["success"] = [int(v) for v in a["success"]]
    return {"reference": ref, "table": table, "n_pool": int(len(y))}


def scan_severity(table: dict[str, Any], strategy: str, budget: float, seed: int, batch_size: int) -> dict[str, Any]:
    mean_pull = np.mean([a["cost_per_sample"] * min(batch_size, len(a["success"])) for a in table["arms"]])
    r = replay_run(table, make_strategy(strategy, seed=seed, horizon=int(budget // mean_pull) if mean_pull else None),
                   seed=seed, batch_size=batch_size, query_budget=budget)
    return {"severity": r["rec_mean_severity"], "family": r["rec_family"], "queries": r["queries"][-1] if r["queries"] else 0.0}


def fidelity_rows(units: list[dict[str, Any]], strategies: list[str], seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> pd.DataFrame:
    """One row per (model, budget fraction, strategy): reference vs mean scan severity over seeds."""
    rows = []
    for u in units:
        fu = u["extra"]["fidelity"]
        ref, table = fu["reference"], fu["table"]
        if not table["arms"]:
            continue
        mod = u["spec"]["modality"]
        bs = 8 if mod == "text" else 32
        table = {**table, "arms": [{**a, "success": np.asarray(a["success"])} for a in table["arms"]]}
        for f in BUDGETS:
            for st in strategies:
                sc = [scan_severity(table, st, f * max(ref["queries"], 1), s, bs) for s in seeds]
                sev = float(np.mean([x["severity"] for x in sc]))
                fams = [x["family"] for x in sc if x["family"]]
                rows.append({"model_id": u["model_id"], "modality": mod, "budget_frac": f, "strategy": st,
                             "reference_severity": ref["severity"], "scan_severity": sev,
                             "reference_family": ref["worst_family"],
                             "scan_family": max(fams, key=fams.count) if fams else None,  # tie: first seed (a set would be hash-ordered)
                             "reference_queries": ref["queries"], "reference_seconds": ref["seconds"],
                             "scan_seconds_est": f * ref["seconds"]})
    return pd.DataFrame(rows)


def gate_rows(units: list[dict[str, Any]], strategies: list[str], seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> pd.DataFrame:
    """One row per single replayed scan: model x budget x strategy x policy x replay seed."""
    rows = []
    for u in units:
        fu = u["extra"]["fidelity"]
        ref, table, mod = fu["reference"], fu["table"], u["spec"]["modality"]
        if not table["arms"]:
            continue
        bs = 8 if mod == "text" else 32
        cost = [a["cost_per_sample"] * min(bs, len(a["success"])) for a in table["arms"]]
        table = {**table, "arms": [{**a, "success": np.asarray(a["success"])} for a in table["arms"]]}  # convert once, not per pull
        for f in BUDGETS:
            budget = f * max(ref["queries"], 1)
            fits = [a for a, c in zip(table["arms"], cost) if c <= budget]
            done: dict[tuple[str, int], dict[str, float]] = {}
            for policy in ("as_run", "fitted"):
                same = policy == "fitted" and len(fits) == len(cost)  # nothing to drop: reuse the as_run scan
                t = table if policy == "as_run" else {**table, "arms": fits}
                for st in strategies:
                    for s in seeds:
                        if same:
                            x = done[st, s]
                        else:
                            x = scan_severity(t, st, budget, s, bs) if t["arms"] else {"severity": 0.0, "queries": 0.0}
                        done[st, s] = x
                        rows.append({"model_id": u["model_id"], "base_model": u["model_id"].rsplit("/s", 1)[0], "modality": mod,
                                     "budget_frac": f, "strategy": st, "policy": policy, "replay_seed": s,
                                     "reference_severity": ref["severity"], "scan_severity": x["severity"],
                                     "scan_queries": x["queries"], "budget_queries": budget, "ran": x["queries"] > 0,
                                     "arms_that_fit": len(fits), "n_arms": len(cost)})
    return pd.DataFrame(rows)


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b else np.nan


def gate_breakdown(rows: pd.DataFrame, bands: tuple[str, ...] = ("high", "medium"), n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Pass/fail confusion of single scans per modality, budget, strategy, policy and gate band."""
    if rows.empty:
        return rows
    out = []
    for band in bands:
        cut = BAND_FLOOR[band]
        for scope, sub in [("all", rows)] + list(rows.groupby("modality")):
            for (f, st, pol), g in sub.groupby(["budget_frac", "strategy", "policy"]):
                hi, fail, ran = (g.reference_severity >= cut).to_numpy(), (g.scan_severity >= cut).to_numpy(), g.ran.to_numpy(bool)
                # per base model: [bad, bad & passed, bad & ran, bad & ran & passed, good, good & failed]
                cells = np.stack([hi, hi & ~fail, hi & ran, hi & ran & ~fail, ~hi, ~hi & fail], axis=1).astype(float)
                per = pd.DataFrame(cells).groupby(g.base_model.to_numpy()).sum().to_numpy()
                pick = np.random.default_rng(seed).integers(0, len(per), (n_boot, len(per)))
                b = per[pick].sum(axis=1)

                def ci(num: int, den: int, b: np.ndarray = b) -> tuple[float, float]:
                    v = b[b[:, den] > 0]
                    return tuple(np.quantile(v[:, num] / v[:, den], [0.025, 0.975])) if len(v) else (np.nan, np.nan)

                n = per.sum(axis=0)
                fp, ff = ci(1, 0), ci(5, 4)
                tp = n[0] - n[1]
                out.append({"band": band, "scope": scope, "budget_frac": f, "strategy": st, "policy": pol, "n_models": g.model_id.nunique(),
                            "n_base_models": len(per), "n_bad_models": g[hi].model_id.nunique(), "n_scans": len(g),
                            "no_result": int((~ran).sum()), "no_result_bad": int(n[0] - n[2]),
                            "zero_after_pulls": int((ran & (g.scan_severity.to_numpy() == 0)).sum()),
                            "tp": int(tp), "fn": int(n[1]), "fp": int(n[5]), "tn": int(n[4] - n[5]),
                            "false_pass_rate": _ratio(n[1], n[0]), "false_pass_low": fp[0], "false_pass_high": fp[1],
                            "false_pass_rate_if_ran": _ratio(n[3], n[2]), "false_fail_rate": _ratio(n[5], n[4]),
                            "false_fail_low": ff[0], "false_fail_high": ff[1], "precision": _ratio(tp, tp + n[5]),
                            "recall": _ratio(tp, n[0])})
    return pd.DataFrame(out)


def _tau(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    t, _ = kendalltau(a, b)
    return float(t)


def fidelity_summary(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per (budget, strategy, scope): Kendall tau with bootstrap CI over models, agreement, gate errors."""
    out = []
    rng = np.random.default_rng(seed)
    scopes = [("all", rows)] + [(m, g) for m, g in rows.groupby("modality")]
    for scope, sub in scopes:
        for (f, st), g in sub.groupby(["budget_frac", "strategy"]):
            r, s = g.reference_severity.to_numpy(), g.scan_severity.to_numpy()
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(g), len(g))
                boots.append(_tau(r[i], s[i]))
            boots = np.asarray([b for b in boots if np.isfinite(b)])
            ref_high = np.array([score_to_band(x) in ("high", "critical") for x in r])
            scan_high = np.array([score_to_band(x) in ("high", "critical") for x in s])
            out.append({
                "scope": scope, "budget_frac": f, "strategy": st, "n_models": len(g), "kendall_tau": _tau(r, s),
                "tau_ci_low": float(np.quantile(boots, 0.025)) if len(boots) else np.nan,
                "tau_ci_high": float(np.quantile(boots, 0.975)) if len(boots) else np.nan,
                "p_tau_le_0.7": float(np.mean(boots <= 0.7)) if len(boots) else np.nan,
                "top1_family_agreement": float((g.scan_family == g.reference_family).mean()),
                "recall_worst": float((s >= 0.95 * r).mean()),
                "false_pass_rate": float((ref_high & ~scan_high).sum() / max(ref_high.sum(), 1)),
                "false_fail_rate": float((~ref_high & scan_high).sum() / max((~ref_high).sum(), 1)),
                "n_ref_high": int(ref_high.sum()), "mean_scan_seconds_est": float(g.scan_seconds_est.mean()),
                "mean_reference_seconds": float(g.reference_seconds.mean()),
            })
    return pd.DataFrame(out)
