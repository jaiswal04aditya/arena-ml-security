"""Budget-aware red-team search: UCB1 over (attack, epsilon) arms vs a fixed round-robin suite.

Formulation (best-arm identification under a query budget)
---------------------------------------------------------
* An arm is an (attack, epsilon) pair. A *pull* attacks a fresh random mini-batch of
  `batch_size` initially-correct samples drawn from a fixed pool; its reward is the ML-Severity
  of that batch / 10. Mini-batch pulls make each pull cheap, so allocation actually matters.
* After every pull a method *recommends* the arm with the highest empirical mean severity.
* Ground truth comes from an exhaustive sweep (`exhaustive_reference`): every arm run once on the
  whole pool. The worst-case severity is the max over arms.
* H6 metric: queries until the recommended arm's TRUE severity reaches, and holds for the rest of
  the run, >= 95% of the exhaustive worst case ("reach-and-hold" avoids crediting lucky streaks).

DECISIONS: UCB1 with c = sqrt(2) on rewards in [0, 1]; ties broken by a seeded permutation; both
methods share the batch-sampling scheme and per-pull query cap so they differ only in allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from arena.attacks import AttackBudget, get_attack
from arena.core.target import Target
from arena.data.base import DatasetBundle, select_attack_subset
from arena.scoring.severity import compute_severity


@dataclass
class BanditArm:
    """One (attack_name, epsilon) arm with running statistics."""

    attack_name: str
    epsilon: float
    pulls: int = 0
    reward_sum: float = 0.0
    max_reward: float = 0.0
    queries_sum: int = 0

    @property
    def label(self) -> str:
        return f"{self.attack_name}@{self.epsilon:.2f}"

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.pulls if self.pulls > 0 else 0.0

    def ucb_score(self, total_pulls: int, c: float = 1.414) -> float:
        if self.pulls == 0:
            return float("inf")
        return self.mean_reward + c * float(np.sqrt(np.log(max(total_pulls, 1)) / self.pulls))


def default_arms_for_modality(modality: str) -> list[BanditArm]:
    """Standard attack x epsilon arm grid per modality."""
    if modality.lower() == "text":
        specs = [
            ("textfooler", [0.10, 0.20, 0.30]),
            ("deepwordbug", [0.10, 0.20, 0.30]),
            ("corruption_suite", [0.15, 0.30]),
        ]
    elif modality.lower() == "image":
        # Standard L-inf budgets on [0, 1] pixels; > 16/255 is visibly perceptible.
        e = [2 / 255, 4 / 255, 8 / 255, 16 / 255]
        specs = [("fgsm", e[1:]), ("pgd", e[1:]), ("square", e[2:]), ("hopskipjump", e[2:]),
                 ("transfer", e[2:]), ("corruption_suite", [0.10, 0.25])]
    else:  # tabular: epsilon in per-feature standard deviations
        specs = [
            ("fgsm", [0.05, 0.12, 0.25]),
            ("pgd", [0.05, 0.12, 0.25]),
            ("square", [0.08, 0.20]),
            ("hopskipjump", [0.10, 0.25]),
            ("transfer", [0.10, 0.20]),
            ("corruption_suite", [0.10, 0.25]),
        ]
    return [BanditArm(name, eps) for name, eps_list in specs for eps in eps_list]


def _active(arms: list[BanditArm], target: Target, dataset: DatasetBundle) -> list[BanditArm]:
    return [
        BanditArm(a.attack_name, a.epsilon)
        for a in arms
        if get_attack(a.attack_name).check_applicable(target, dataset)[0]
    ]


def _pool(target: Target, dataset: DatasetBundle, X_eval: Any, y_eval: Any, n_pool: int, seed: int):
    if X_eval is not None and y_eval is not None:
        return X_eval, np.asarray(y_eval, dtype=int)
    X, y, _ = select_attack_subset(target, dataset.X_test, dataset.y_test, max_samples=n_pool, seed=seed)
    return X, y


def _take(X: Any, idx: np.ndarray) -> Any:
    return X[idx] if isinstance(X, np.ndarray) else [X[int(i)] for i in idx]


def _pull(arm: BanditArm, target, dataset, X, y, n_queries: int, seed: int, weights) -> tuple[float, int]:
    """Run one arm on (X, y); return (severity score, queries used)."""
    q0 = target.query_counter.total_queries
    budget = AttackBudget(epsilon=arm.epsilon, max_queries=n_queries, steps=10, seed=seed, n_samples=len(y))
    res = get_attack(arm.attack_name).run(target, dataset, budget, X_eval=X, y_eval=y)
    sev = compute_severity(res, impact_weight=weights[0], exploitability_weight=weights[1])
    return sev.score, max(1, target.query_counter.total_queries - q0)


def exhaustive_reference(
    target: Target,
    dataset: DatasetBundle,
    arms: list[BanditArm],
    *,
    n_pool: int = 200,
    queries_per_sample: int = 100,
    seed: int = 42,
    weights: tuple[float, float] = (0.7, 0.3),
    X_eval: Any | None = None,
    y_eval: Any | None = None,
) -> dict[str, Any]:
    """Run every applicable arm once on the whole pool: the ground-truth severity per arm."""
    X, y = _pool(target, dataset, X_eval, y_eval, n_pool, seed)
    out: dict[str, float] = {}
    total_q = 0
    for arm in _active(arms, target, dataset):
        sev, q = _pull(arm, target, dataset, X, y, queries_per_sample * len(y), seed, weights)
        out[arm.label] = sev
        total_q += q
    worst = max(out.values(), default=0.0)
    return {"arm_severity": out, "worst_severity": worst,
            "worst_arm": max(out, key=out.get) if out else "none", "queries_used": total_q,
            "n_pool": int(len(y))}


def _search(
    policy: str,
    target: Target,
    dataset: DatasetBundle,
    arms: list[BanditArm],
    *,
    query_budget: int,
    batch_size: int,
    queries_per_sample: int,
    n_pool: int,
    ucb_c: float,
    seed: int,
    weights: tuple[float, float],
    X_eval: Any | None,
    y_eval: Any | None,
    reference: dict[str, Any] | None,
    on_step: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    active = _active(arms, target, dataset)
    X, y = _pool(target, dataset, X_eval, y_eval, n_pool, seed)
    if not active or len(y) == 0:
        return {"method": policy, "seed": seed, "query_budget": query_budget, "queries_used": 0,
                "best_severity": 0.0, "best_arm": "none", "history": [], "arms": []}

    order = rng.permutation(len(active)).tolist()
    truth = (reference or {}).get("arm_severity", {})
    history: list[dict[str, Any]] = []
    queries_used, total_pulls, best_sev, best_arm = 0, 0, 0.0, ""
    while queries_used < query_budget:
        if policy == "round_robin":
            i = order[total_pulls % len(active)]
        else:
            unpulled = [j for j in order if active[j].pulls == 0]
            i = unpulled[0] if unpulled else int(np.argmax([a.ucb_score(total_pulls, ucb_c) for a in active]))
        arm = active[i]
        idx = rng.choice(len(y), size=min(batch_size, len(y)), replace=False)
        sev, q = _pull(arm, target, dataset, _take(X, idx), y[idx],
                       queries_per_sample * len(idx), int(rng.integers(1 << 31)), weights)
        queries_used += q
        total_pulls += 1
        arm.pulls += 1
        arm.reward_sum += sev / 10.0
        arm.max_reward = max(arm.max_reward, sev / 10.0)
        arm.queries_sum += q
        if sev > best_sev:
            best_sev, best_arm = sev, arm.label
        rec = max((a for a in active if a.pulls), key=lambda a: a.mean_reward)
        event = {
            "step": total_pulls, "arm": arm.label, "attack_name": arm.attack_name,
            "epsilon": arm.epsilon, "severity": sev, "queries_delta": q,
            "queries_cumulative": queries_used, "best_severity": best_sev, "pulls": arm.pulls,
            "recommended_arm": rec.label,
            "recommended_true_severity": truth.get(rec.label),
        }
        history.append(event)
        if on_step is not None:
            on_step(event)

    return {
        "method": policy, "seed": seed, "query_budget": query_budget, "queries_used": queries_used,
        "best_severity": best_sev, "best_arm": best_arm,
        "recommended_arm": history[-1]["recommended_arm"], "history": history,
        "arms": [{"arm": a.label, "pulls": a.pulls, "mean_severity": round(a.mean_reward * 10, 2),
                  "max_severity": round(a.max_reward * 10, 2), "queries_sum": a.queries_sum}
                 for a in active],
    }


class UCBBanditSearch:
    """UCB1 allocation of a query budget over attack arms (see module docstring)."""

    def __init__(
        self,
        arms: list[BanditArm],
        query_budget: int = 20000,
        ucb_c: float = 1.414,
        seed: int = 42,
        impact_weight: float = 0.7,
        exploitability_weight: float = 0.3,
        batch_size: int = 8,
        queries_per_sample: int = 100,
        n_pool: int = 200,
    ) -> None:
        self.arms = arms
        self.kw = {"query_budget": int(query_budget), "batch_size": batch_size,
                   "queries_per_sample": queries_per_sample, "n_pool": n_pool, "ucb_c": float(ucb_c),
                   "seed": int(seed), "weights": (impact_weight, exploitability_weight)}

    def run(self, target: Target, dataset: DatasetBundle, *, X_eval: Any | None = None,
            y_eval: np.ndarray | None = None, reference: dict[str, Any] | None = None,
            on_step: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        return _search("ucb_bandit", target, dataset, self.arms, X_eval=X_eval, y_eval=y_eval,
                       reference=reference, on_step=on_step, **self.kw)


def run_round_robin_baseline(
    target: Target,
    dataset: DatasetBundle,
    arms: list[BanditArm],
    query_budget: int = 20000,
    seed: int = 42,
    X_eval: Any | None = None,
    y_eval: np.ndarray | None = None,
    reference: dict[str, Any] | None = None,
    batch_size: int = 8,
    queries_per_sample: int = 100,
    n_pool: int = 200,
) -> dict[str, Any]:
    """Fixed suite: cycle through arms in a seeded order with the same pull mechanics as UCB."""
    return _search("round_robin", target, dataset, arms, query_budget=query_budget,
                   batch_size=batch_size, queries_per_sample=queries_per_sample, n_pool=n_pool,
                   ucb_c=0.0, seed=seed, weights=(0.7, 0.3), X_eval=X_eval, y_eval=y_eval,
                   reference=reference, on_step=None)


def queries_to_reach_fraction(
    history: list[dict[str, Any]], target_value: float, key: str = "best_severity", hold: bool = False
) -> int | None:
    """Cumulative queries at which `history[key] >= target_value` (with `hold`: and stays so)."""
    hit: int | None = None
    for h in history:
        ok = h.get(key) is not None and float(h[key]) >= target_value
        if ok and hit is None:
            hit = int(h["queries_cumulative"])
            if not hold:
                return hit
        elif not ok and hold:
            hit = None
    return hit


def benchmark_bandit(
    target: Target,
    dataset: DatasetBundle,
    arms: list[BanditArm] | None = None,
    *,
    seeds: list[int] = (0, 1, 2, 3, 4),
    query_budget: int = 20000,
    fraction: float = 0.95,
    n_pool: int = 200,
    batch_size: int = 8,
    queries_per_sample: int = 100,
) -> dict[str, Any]:
    """H6 benchmark on one target: exhaustive reference, then UCB vs round-robin over seeds.

    A method that never reaches-and-holds the threshold is charged the full `query_budget`
    (a conservative, censored value; the `censored` flags are reported alongside).
    """
    arms = arms or default_arms_for_modality(dataset.modality.value)
    X, y = _pool(target, dataset, None, None, n_pool, 0)
    ref = exhaustive_reference(target, dataset, arms, X_eval=X, y_eval=y,
                               queries_per_sample=queries_per_sample)
    thresh = fraction * ref["worst_severity"]
    rows = []
    for s in seeds:
        kw = {"query_budget": query_budget, "seed": s, "batch_size": batch_size,
              "queries_per_sample": queries_per_sample, "X_eval": X, "y_eval": y, "reference": ref}
        u = UCBBanditSearch(arms, query_budget=query_budget, seed=s, batch_size=batch_size,
                            queries_per_sample=queries_per_sample).run(
            target, dataset, X_eval=X, y_eval=y, reference=ref)
        r = run_round_robin_baseline(target, dataset, arms, **kw)
        qu = queries_to_reach_fraction(u["history"], thresh, "recommended_true_severity", hold=True)
        qr = queries_to_reach_fraction(r["history"], thresh, "recommended_true_severity", hold=True)
        rows.append({"seed": s, "ucb_queries": qu or query_budget, "rr_queries": qr or query_budget,
                     "ucb_censored": qu is None, "rr_censored": qr is None,
                     "ucb_recommended": u["recommended_arm"], "rr_recommended": r["recommended_arm"]})
    return {"reference": ref, "threshold": thresh, "fraction": fraction, "runs": rows,
            "query_budget": query_budget, "n_pool": int(len(y)), "batch_size": batch_size}
