"""UCB1 multi-armed bandit over (attack, epsilon) arms and round-robin benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from arena.attacks import AttackBudget, AttackResult, get_attack
from arena.core.target import Target
from arena.data.base import DatasetBundle
from arena.scoring.severity import compute_severity


@dataclass
class BanditArm:
    """One (attack_name, epsilon) arm."""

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
    """Build standard attack x epsilon arm grid per modality."""
    mod = modality.lower()
    if mod == "text":
        specs = [
            ("textfooler", [0.10, 0.20, 0.30]),
            ("deepwordbug", [0.10, 0.20, 0.30]),
            ("corruption_suite", [0.15, 0.30]),
        ]
    else:
        specs = [
            ("fgsm", [0.05, 0.12, 0.25]),
            ("pgd", [0.05, 0.12, 0.25]),
            ("square", [0.08, 0.20]),
            ("hopskipjump", [0.10, 0.25]),
            ("transfer", [0.10, 0.20]),
            ("corruption_suite", [0.10, 0.25]),
        ]
    return [BanditArm(name, eps) for name, eps_list in specs for eps in eps_list]


class UCBBanditSearch:
    """Budget-aware UCB1 search over attack arms to locate worst-case severity quickly."""

    def __init__(
        self,
        arms: list[BanditArm],
        query_budget: int = 1200,
        ucb_c: float = 1.414,
        seed: int = 42,
        impact_weight: float = 0.7,
        exploitability_weight: float = 0.3,
    ) -> None:
        self.arms = arms
        self.query_budget = int(query_budget)
        self.ucb_c = float(ucb_c)
        self.seed = int(seed)
        self.impact_weight = float(impact_weight)
        self.exploitability_weight = float(exploitability_weight)

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        *,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run UCB1 search under fixed query budget and record full trajectory."""
        rng = np.random.default_rng(self.seed)
        history: list[dict[str, Any]] = []
        results: list[tuple[AttackResult, float]] = []
        queries_used = 0
        best_sev = 0.0
        best_arm_label = ""
        total_pulls = 0
        per_pull_cap = max(80, self.query_budget // max(len(self.arms), 4))

        # Keep only applicable arms
        active_arms = [
            BanditArm(a.attack_name, a.epsilon)
            for a in self.arms
            if get_attack(a.attack_name).check_applicable(target, dataset)[0]
        ]
        if not active_arms:
            return {
                "best_severity": 0.0,
                "best_arm": "none",
                "queries_used": 0,
                "history": [],
                "arms": [],
            }

        # Shuffle tie-break order reproducibly with seed
        order = rng.permutation(len(active_arms)).tolist()
        step_idx = 0
        while queries_used < self.query_budget and step_idx < len(active_arms) * 3:
            # Pick highest UCB arm
            unpulled = [i for i in order if active_arms[i].pulls == 0]
            if unpulled:
                chosen_i = unpulled[0]
            else:
                scores = [a.ucb_score(total_pulls, self.ucb_c) for a in active_arms]
                chosen_i = int(np.argmax(scores))

            arm = active_arms[chosen_i]
            atk = get_attack(arm.attack_name)
            rem = max(20, self.query_budget - queries_used)
            budget = AttackBudget(
                epsilon=arm.epsilon,
                max_queries=min(per_pull_cap, rem),
                steps=6,
                seed=self.seed + step_idx,
            )
            res = atk.run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)
            sev = compute_severity(
                res,
                impact_weight=self.impact_weight,
                exploitability_weight=self.exploitability_weight,
            )
            q_delta = max(1, int(res.queries_used))
            queries_used += q_delta
            total_pulls += 1
            reward = sev.score / 10.0  # normalize to [0, 1]
            arm.pulls += 1
            arm.reward_sum += reward
            arm.max_reward = max(arm.max_reward, reward)
            arm.queries_sum += q_delta

            if sev.score > best_sev:
                best_sev = sev.score
                best_arm_label = arm.label

            event = {
                "step": step_idx + 1,
                "arm": arm.label,
                "attack_name": arm.attack_name,
                "epsilon": arm.epsilon,
                "severity": sev.score,
                "band": sev.band,
                "queries_delta": q_delta,
                "queries_cumulative": queries_used,
                "best_severity": best_sev,
                "pulls": arm.pulls,
            }
            history.append(event)
            results.append((res, sev.score))
            if on_step is not None:
                on_step(event)
            step_idx += 1

        return {
            "method": "ucb_bandit",
            "seed": self.seed,
            "query_budget": self.query_budget,
            "queries_used": queries_used,
            "best_severity": best_sev,
            "best_arm": best_arm_label,
            "history": history,
            "arms": [
                {
                    "arm": a.label,
                    "pulls": a.pulls,
                    "mean_severity": round(a.mean_reward * 10.0, 2),
                    "max_severity": round(a.max_reward * 10.0, 2),
                    "queries_sum": a.queries_sum,
                }
                for a in active_arms
            ],
        }


def run_round_robin_baseline(
    target: Target,
    dataset: DatasetBundle,
    arms: list[BanditArm],
    query_budget: int = 1200,
    seed: int = 42,
    X_eval: Any | None = None,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fixed round-robin suite over arms for fair comparison against UCB bandit."""
    active_arms = [
        BanditArm(a.attack_name, a.epsilon)
        for a in arms
        if get_attack(a.attack_name).check_applicable(target, dataset)[0]
    ]
    history: list[dict[str, Any]] = []
    queries_used = 0
    best_sev = 0.0
    best_arm = ""
    per_pull_cap = max(80, query_budget // max(len(active_arms), 4))
    step_idx = 0
    while active_arms and queries_used < query_budget and step_idx < len(active_arms) * 3:
        arm = active_arms[step_idx % len(active_arms)]
        atk = get_attack(arm.attack_name)
        rem = max(20, query_budget - queries_used)
        budget = AttackBudget(
            epsilon=arm.epsilon,
            max_queries=min(per_pull_cap, rem),
            steps=6,
            seed=seed + step_idx,
        )
        res = atk.run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)
        sev = compute_severity(res)
        q_delta = max(1, int(res.queries_used))
        queries_used += q_delta
        if sev.score > best_sev:
            best_sev = sev.score
            best_arm = arm.label
        history.append(
            {
                "step": step_idx + 1,
                "arm": arm.label,
                "severity": sev.score,
                "queries_delta": q_delta,
                "queries_cumulative": queries_used,
                "best_severity": best_sev,
            }
        )
        step_idx += 1
    return {
        "method": "round_robin",
        "seed": seed,
        "query_budget": query_budget,
        "queries_used": queries_used,
        "best_severity": best_sev,
        "best_arm": best_arm,
        "history": history,
    }


def queries_to_reach_fraction(history: list[dict[str, Any]], target_value: float) -> int | None:
    """Return cumulative queries needed to reach `target_value`, or None if never reached."""
    for h in history:
        if float(h.get("best_severity", 0.0)) >= target_value:
            return int(h["queries_cumulative"])
    return None
