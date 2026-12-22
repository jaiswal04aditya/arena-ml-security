"""Budget-aware red-teaming: bandit strategies over (attack, epsilon) arms.

Two uses
--------
1. Live search (`_search`, `UCBBanditSearch`, `run_round_robin_baseline`, `benchmark_bandit`): every
   pull runs the attack on a fresh mini-batch. This is the pre-registered H6 protocol (UCB1 on the
   mean vs a seeded round-robin suite) and what the dashboard and `arena benchmark-bandit` show.
2. Offline replay (`build_replay_table`, `replay_benchmark`): Phase D's max-bandit study.

Formulation
-----------
* An arm is an (attack, epsilon) pair. A pull attacks a batch of initially-correct samples; its
  reward is the batch ML-Severity / 10.
* The goal of red-teaming is the WORST case, i.e. the arm with the highest severity. Averaging rewards
  and recommending the best mean (UCB1, `ucb1_mean`) answers a different question; this is the
  max-K-armed (extreme) bandit problem (Cicirello & Smith 2005; Streeter & Smith 2006). The max
  strategies below track and recommend by the highest severity observed.
* Ground truth (`exhaustive_reference` / the replay table) runs every arm once on the whole pool; the
  worst-case severity is the max over arms.
* Metrics: queries until the recommended arm's TRUE severity reaches, and holds for the rest of the
  run, >= 95% of the exhaustive worst case ("reach-and-hold", H6); the anytime curve of
  true severity of the recommendation / worst case vs queries and its normalised area; win rate;
  censored runs are charged the full budget.

DECISIONS
* Strategies (each seeded, each cited in its docstring): round_robin (fixed suite; recommends by mean,
  exactly as pre-registered for H6), round_robin_max (same allocation, recommends by max: the fair
  fixed-suite baseline for max strategies), random, ucb1_mean (H6 baseline), ucb_max,
  threshold_ascent, successive_halving_max; exhaustive is the reference upper bound.
* Offline replay (Phase D): each arm is run ONCE on the whole pool (this run is also the exhaustive
  reference); a pull then draws `batch_size` pool samples without replacement and its reward is the
  severity of those samples' recorded outcomes, its cost their recorded queries. Every strategy and
  seed therefore faces identical reward distributions, and 7 strategies x 5 seeds cost one sweep.
  This is exact for per-sample-independent attacks; a stochastic attack's randomness is fixed to one
  realisation per sample, and per-sample query costs are the arm's total queries split evenly.
* Replay rewards use I = attack success rate on the batch (all pool samples are initially correct,
  so the relative accuracy drop equals the ASR), S = 10 (0.7 I + 0.3 E), 0 when I = 0.
* Poisoning arms are off by default (`include_poisoning`): they need training-time access (a different
  threat model, Phase C1) and saturate, which would make the search trivially "find the backdoor".
* Budget (D3): replay budgets are expressed as "pulls per arm": budget = k x (cost of one round-robin
  sweep), k = 5 in fast mode, so every arm can be pulled at least 5 times.
* Caveat recorded before running H7: ARENA's ground truth is an arm's severity on the WHOLE pool, an
  expectation over samples, so "find the worst arm" is best-arm identification on means, and a
  max-of-batches estimate is biased upward for high-variance arms (winner's curse). Max strategies
  are the right tool when the objective is the single most damaging pull (extreme bandits); whether
  they also find the worst mean arm faster is an empirical question, which pre-registered H7 tests.
"""

from __future__ import annotations

import json
import math
import os
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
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
    rewards: list[float] = field(default_factory=list)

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

    def record(self, reward: float, queries: int) -> None:
        self.pulls += 1
        self.reward_sum += reward
        self.max_reward = max(self.max_reward, reward)
        self.queries_sum += queries
        self.rewards.append(reward)


# ---------------------------------------------------------------------------------------------
# Strategies: select(arms, t) -> index to pull; recommend(arms) -> index of the reported arm
# ---------------------------------------------------------------------------------------------
class Strategy(ABC):
    """Allocation rule over arms. `order` is a seeded permutation shared with the search loop."""

    name = "strategy"
    recommend_by = "max"

    def __init__(self, seed: int = 0, **params: Any) -> None:
        self.rng = np.random.default_rng(seed + 7919)
        self.params = params

    def reset(self, n_arms: int, order: list[int]) -> None:
        self.n, self.order = n_arms, list(order)

    def _first_unpulled(self, arms: list[BanditArm]) -> int | None:
        return next((j for j in self.order if arms[j].pulls == 0), None)

    def select(self, arms: list[BanditArm], t: int) -> int:
        raise NotImplementedError

    def recommend(self, arms: list[BanditArm]) -> int:
        pulled = [i for i in range(len(arms)) if arms[i].pulls]
        key = (lambda i: arms[i].max_reward) if self.recommend_by == "max" else (lambda i: arms[i].mean_reward)
        return max(pulled, key=key)  # index order on ties, as in the pre-registered H6 code


class RoundRobin(Strategy):
    """Fixed suite: cycle through arms in a seeded order; recommends by MEAN (pre-registered H6 baseline)."""

    name, recommend_by = "round_robin", "mean"

    def select(self, arms: list[BanditArm], t: int) -> int:
        return self.order[t % self.n]


class RoundRobinMax(RoundRobin):
    """Same fixed-suite allocation, recommending the worst arm found (the natural fixed-suite report)."""

    name, recommend_by = "round_robin_max", "max"


class RandomArm(Strategy):
    """Uniformly random allocation; recommends by max."""

    name = "random"

    def select(self, arms: list[BanditArm], t: int) -> int:
        return int(self.rng.integers(self.n))


class UCB1Mean(Strategy):
    """UCB1 (Auer, Cesa-Bianchi & Fischer, 2002) on the mean reward; recommends by mean (H6 baseline)."""

    name, recommend_by = "ucb1_mean", "mean"

    def select(self, arms: list[BanditArm], t: int) -> int:
        j = self._first_unpulled(arms)
        c = float(self.params.get("c", 1.414))
        return j if j is not None else int(np.argmax([a.ucb_score(t, c) for a in arms]))


class UCBMax(Strategy):
    """UCB on the running MAXIMUM reward (a max-bandit heuristic in the spirit of Cicirello & Smith,
    "The max k-armed bandit", AAAI 2005): index = max_i + c sqrt(ln t / n_i); recommends by max."""

    name = "ucb_max"

    def select(self, arms: list[BanditArm], t: int) -> int:
        j = self._first_unpulled(arms)
        if j is not None:
            return j
        c = float(self.params.get("c", 1.414))  # UCB1's sqrt(2); c = 0.5 under-explored rare-spike arms
        return int(np.argmax([a.max_reward + c * math.sqrt(math.log(max(t, 1)) / a.pulls) for a in arms]))


class ThresholdAscent(Strategy):
    """Threshold Ascent (Streeter & Smith, "A simple distribution-free approach to the max k-armed bandit
    problem", CP 2006).

    Keeps a threshold T, raised in steps of `delta_t` while at least `s` observed rewards exceed it;
    pulls the arm maximising U(nu_i, n_i) = (nu_i + alpha + sqrt(2 nu_i alpha + alpha^2)) / n_i, where
    nu_i counts arm i's rewards above T and alpha = ln(2 k t / delta). Recommends by max.
    DECISIONS: anytime variant (t = pulls so far instead of the horizon); s = 10, delta = 0.1 and
    delta_t = 0.01 on rewards in [0, 1] (the paper's s = 100 assumes thousands of pulls).
    """

    name = "threshold_ascent"

    def reset(self, n_arms: int, order: list[int]) -> None:
        super().reset(n_arms, order)
        self.T = 0.0

    def select(self, arms: list[BanditArm], t: int) -> int:
        j = self._first_unpulled(arms)
        if j is not None:
            return j
        s, delta, step = int(self.params.get("s", 10)), float(self.params.get("delta", 0.1)), float(self.params.get("delta_t", 0.01))
        allr = np.concatenate([a.rewards for a in arms])
        while (allr > self.T).sum() >= s:
            self.T += step
        alpha = math.log(2 * self.n * max(t, 1) / delta)
        nu = [float((np.asarray(a.rewards) > self.T).sum()) for a in arms]
        u = [(v + alpha + math.sqrt(2 * v * alpha + alpha**2)) / a.pulls for v, a in zip(nu, arms)]
        best = max(u)
        return next(i for i in self.order if u[i] == best)


class SuccessiveHalvingMax(Strategy):
    """Successive halving (Karnin, Koren & Somekh, ICML 2013; Jamieson & Talwalkar, AISTATS 2016)
    ranking arms by MAX observed severity.

    With a horizon of H pulls (`horizon`), each of ceil(log2 K) rounds spends H / ceil(log2 K) pulls
    split evenly over the surviving arms, then keeps the top half; the last arm takes what remains.
    Without a horizon, round r tops each survivor up to 2^r pulls. Recommends by max.
    """

    name = "successive_halving_max"

    def reset(self, n_arms: int, order: list[int]) -> None:
        super().reset(n_arms, order)
        self.active = list(order)
        h = self.params.get("horizon")
        self.per_round = (float(h) / max(1, math.ceil(math.log2(max(n_arms, 2))))) if h else None
        self.quota = self._step()

    def _step(self) -> int:
        return max(1, int(self.per_round // len(self.active))) if self.per_round else 1

    def select(self, arms: list[BanditArm], t: int) -> int:
        while True:
            short = [i for i in self.active if arms[i].pulls < self.quota]
            if short:
                return short[0]
            if len(self.active) > 1:
                self.active = sorted(self.active, key=lambda i: -arms[i].max_reward)[: max(1, len(self.active) // 2)]
            self.quota = self.quota + self._step() if self.per_round else self.quota * 2


STRATEGIES: dict[str, type[Strategy]] = {c.name: c for c in (RoundRobin, RoundRobinMax, RandomArm, UCB1Mean, UCBMax,
                                                          ThresholdAscent, SuccessiveHalvingMax)}
MAX_STRATEGIES = ("ucb_max", "threshold_ascent", "successive_halving_max")


def make_strategy(name: str, seed: int = 0, **params: Any) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGIES)}")
    return STRATEGIES[name](seed=seed, **params)


# ---------------------------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------------------------
def default_arms_for_modality(modality: str, include_poisoning: bool = False, include_shift: bool = False) -> list[BanditArm]:
    """Standard attack x epsilon arm grid per modality (H6 uses the defaults)."""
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
    if include_shift:
        specs.append(("distribution_shift", [0.0]))
    if include_poisoning:
        specs += [("label_flip", [0.05]), ("backdoor", [0.001, 0.01])]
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


# ---------------------------------------------------------------------------------------------
# Live search (pre-registered H6 protocol, dashboard, CLI)
# ---------------------------------------------------------------------------------------------
def _search(
    strategy: Strategy | str,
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
    if isinstance(strategy, str):
        name = {"ucb_bandit": "ucb1_mean"}.get(strategy, strategy)
        strategy = make_strategy(name, seed=seed, c=ucb_c)
    rng = np.random.default_rng(seed)
    active = _active(arms, target, dataset)
    X, y = _pool(target, dataset, X_eval, y_eval, n_pool, seed)
    if not active or len(y) == 0:
        return {"method": strategy.name, "seed": seed, "query_budget": query_budget, "queries_used": 0,
                "best_severity": 0.0, "best_arm": "none", "history": [], "arms": []}

    order = rng.permutation(len(active)).tolist()
    strategy.reset(len(active), order)
    truth = (reference or {}).get("arm_severity", {})
    history: list[dict[str, Any]] = []
    queries_used, total_pulls, best_sev, best_arm = 0, 0, 0.0, ""
    while queries_used < query_budget:
        arm = active[strategy.select(active, total_pulls)]
        idx = rng.choice(len(y), size=min(batch_size, len(y)), replace=False)
        sev, q = _pull(arm, target, dataset, _take(X, idx), y[idx],
                       queries_per_sample * len(idx), int(rng.integers(1 << 31)), weights)
        queries_used += q
        total_pulls += 1
        arm.record(sev / 10.0, q)
        if sev > best_sev:
            best_sev, best_arm = sev, arm.label
        rec = active[strategy.recommend(active)]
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
        "method": strategy.name, "seed": seed, "query_budget": query_budget, "queries_used": queries_used,
        "best_severity": best_sev, "best_arm": best_arm,
        "recommended_arm": history[-1]["recommended_arm"], "history": history,
        "arms": [{"arm": a.label, "pulls": a.pulls, "mean_severity": round(a.mean_reward * 10, 2),
                  "max_severity": round(a.max_reward * 10, 2), "queries_sum": a.queries_sum}
                 for a in active],
    }


class UCBBanditSearch:
    """UCB1-on-the-mean allocation of a query budget over attack arms (the H6 / dashboard bandit)."""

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
        strategy: str = "ucb1_mean",
    ) -> None:
        self.arms = arms
        self.strategy = strategy
        self.kw = {"query_budget": int(query_budget), "batch_size": batch_size,
                   "queries_per_sample": queries_per_sample, "n_pool": n_pool, "ucb_c": float(ucb_c),
                   "seed": int(seed), "weights": (impact_weight, exploitability_weight)}

    def run(self, target: Target, dataset: DatasetBundle, *, X_eval: Any | None = None,
            y_eval: np.ndarray | None = None, reference: dict[str, Any] | None = None,
            on_step: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        return _search(self.strategy, target, dataset, self.arms, X_eval=X_eval, y_eval=y_eval,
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
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """H6 benchmark on one target (live): exhaustive reference, then UCB1-mean vs round-robin over seeds.

    A method that never reaches-and-holds the threshold is charged the full `query_budget`
    (a conservative, censored value; the `censored` flags are reported alongside).

    `checkpoint`: JSON file rewritten after the reference and after each seed, so an interrupted run
    resumes. Seeds are independent, so a resumed result equals an uninterrupted one. The caller owns
    the file: it must be specific to this configuration, and be deleted once the result is stored.
    """
    arms = arms or default_arms_for_modality(dataset.modality.value)
    X, y = _pool(target, dataset, None, None, n_pool, 0)
    state = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint and checkpoint.exists() else {}

    def _save(rows: list[dict[str, Any]]) -> None:
        if checkpoint:
            tmp = checkpoint.with_name(checkpoint.name + ".tmp")
            tmp.write_text(json.dumps({"reference": ref, "runs": rows}, default=float), encoding="utf-8")
            os.replace(tmp, checkpoint)

    ref = state.get("reference") or exhaustive_reference(target, dataset, arms, X_eval=X, y_eval=y,
                                                         queries_per_sample=queries_per_sample)
    thresh = fraction * ref["worst_severity"]
    rows = state.get("runs", [])
    _save(rows)
    for s in seeds:
        if any(r["seed"] == s for r in rows):
            continue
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
        _save(rows)
    return {"reference": ref, "threshold": thresh, "fraction": fraction, "runs": rows,
            "query_budget": query_budget, "n_pool": int(len(y)), "batch_size": batch_size}


# ---------------------------------------------------------------------------------------------
# Offline replay (Phase D)
# ---------------------------------------------------------------------------------------------
def _per_sample_outcomes(res: Any, target: Target, dataset: DatasetBundle, y: np.ndarray) -> np.ndarray | None:
    if res.status != "ok":
        return None
    if res.per_sample_success is not None and len(res.per_sample_success):
        return np.asarray(res.per_sample_success, float)
    if res.attack_name in ("distribution_shift", "shift"):
        return (target.predict(dataset.X_shift) != np.asarray(dataset.y_shift)).astype(float)
    if res.X_adv is not None and len(res.X_adv) == len(y):
        return (target.predict(res.X_adv) != y).astype(float)
    return None


def build_replay_table(target: Target, dataset: DatasetBundle, arms: list[BanditArm], *, n_pool: int = 200,
                       queries_per_sample: int = 50, seed: int = 0) -> dict[str, Any]:
    """Run each applicable arm once on the pool; keep per-sample outcomes and costs (the reference)."""
    X, y = _pool(target, dataset, None, None, n_pool, seed)
    out: dict[str, Any] = {"arms": [], "n_pool": int(len(y))}
    for arm in _active(arms, target, dataset):
        atk = get_attack(arm.attack_name)
        q0 = target.query_counter.total_queries
        res = atk.run(target, dataset, AttackBudget(epsilon=arm.epsilon, max_queries=queries_per_sample * len(y),
                                                    steps=10, seed=seed, n_samples=len(y)), X_eval=X, y_eval=y)
        succ = _per_sample_outcomes(res, target, dataset, y)
        if succ is None or not len(succ):
            continue
        q = max(1, target.query_counter.total_queries - q0)
        if atk.family == "poisoning":  # training-time access is not counted in queries: charge the cap
            q = queries_per_sample * len(succ)
        e = (atk.k_score + atk.c_score + atk.v_score) / 3.0
        out["arms"].append({"label": arm.label, "attack_name": arm.attack_name, "epsilon": arm.epsilon,
                            "family": atk.family, "exploitability": e, "success": succ.tolist(),
                            "cost_per_sample": q / len(succ), "true_severity": _batch_severity(succ, e)})
    sev = [a["true_severity"] for a in out["arms"]]
    out["worst_severity"] = max(sev, default=0.0)
    out["worst_arm"] = out["arms"][int(np.argmax(sev))]["label"] if sev else "none"
    out["exhaustive_queries"] = float(sum(a["cost_per_sample"] * len(a["success"]) for a in out["arms"]))
    return out


def _batch_severity(success: np.ndarray, exploitability: float, w_i: float = 0.7) -> float:
    i = float(np.mean(success)) if len(success) else 0.0
    return 0.0 if i <= 0 else round(10 * (w_i * i + (1 - w_i) * exploitability), 2)


def replay_run(table: dict[str, Any], strategy: Strategy, *, seed: int, batch_size: int = 32,
               query_budget: float, fraction: float = 0.95) -> dict[str, Any]:
    """One strategy run on a replay table: history of (queries, recommended arm's true severity)."""
    rng = np.random.default_rng(seed)
    specs = table["arms"]
    arms = [BanditArm(a["attack_name"], a["epsilon"]) for a in specs]
    order = rng.permutation(len(arms)).tolist()
    strategy.reset(len(arms), order)
    worst = table["worst_severity"]
    qs, fr = [], []
    used, t = 0.0, 0
    while arms:
        i = strategy.select(arms, t)
        a = specs[i]
        succ = np.asarray(a["success"])
        cost = a["cost_per_sample"] * min(batch_size, len(succ))
        if used + cost > query_budget:  # never overshoot: a pull that does not fit ends the run
            break
        idx = rng.choice(len(succ), size=min(batch_size, len(succ)), replace=False)
        used += cost
        t += 1
        arms[i].record(_batch_severity(succ[idx], a["exploitability"]) / 10.0, int(round(cost)))
        rec = specs[strategy.recommend(arms)]
        qs.append(used)
        fr.append(rec["true_severity"] / worst if worst > 0 else 1.0)
    hit = None
    for q, f in zip(qs, fr):
        if f >= fraction and hit is None:
            hit = q
        elif f < fraction:
            hit = None
    return {"strategy": strategy.name, "seed": seed, "queries": qs, "fraction_found": fr,
            "q_to_target": hit if hit is not None else query_budget, "censored": hit is None,
            "recommended": specs[strategy.recommend(arms)]["label"] if any(a.pulls for a in arms) else "none",
            # what a scan would report: the recommended arm's pooled observed severity (0 if nothing was pulled)
            "rec_mean_severity": arms[strategy.recommend(arms)].mean_reward * 10 if any(a.pulls for a in arms) else 0.0,
            "rec_family": specs[strategy.recommend(arms)]["family"] if any(a.pulls for a in arms) else None,
            "pulls_per_arm": {a.label: a.pulls for a in arms}}


def anytime_auc(queries: list[float], fractions: list[float], budget: float) -> float:
    """Normalised area under the step curve 'fraction of worst case found' over [0, budget]."""
    if not queries:
        return 0.0
    edges = np.r_[queries, budget]
    widths = np.diff(np.clip(edges, 0, budget))
    return float(np.sum(np.asarray(fractions) * widths) / budget)


def replay_benchmark(table: dict[str, Any], strategies: list[str] | None = None, seeds: list[int] = (0, 1, 2, 3, 4),
                     batch_size: int = 32, pulls_per_arm: int = 5, fraction: float = 0.95) -> dict[str, Any]:
    """Phase D: every strategy x seed on one replay table. Budget = `pulls_per_arm` round-robin sweeps."""
    strategies = list(strategies or STRATEGIES)
    sweep = sum(a["cost_per_sample"] * min(batch_size, len(a["success"])) for a in table["arms"])
    budget = pulls_per_arm * sweep
    runs = []
    for name in strategies:
        mean_pull = sweep / max(1, len(table["arms"]))
        for s in seeds:
            st = make_strategy(name, seed=s, horizon=int(budget // mean_pull) if mean_pull else None)
            r = replay_run(table, st, seed=s, batch_size=batch_size, query_budget=budget, fraction=fraction)
            r["auc"] = anytime_auc(r["queries"], r["fraction_found"], budget)
            runs.append(r)
    return {"runs": runs, "query_budget": budget, "batch_size": batch_size, "pulls_per_arm": pulls_per_arm,
            "worst_severity": table["worst_severity"], "worst_arm": table["worst_arm"],
            "exhaustive_queries": table["exhaustive_queries"], "n_arms": len(table["arms"])}
