"""Evolutionary search over composable defence stacks to discover the Pareto front."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from arena.attacks import AttackBudget, get_attack
from arena.core.runner import evaluate_target
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle
from arena.defences import WRAPPER_DEFENCES, compose_defences
from arena.scoring.tradeoff import compute_tradeoff_index


def available_defences_for_modality(modality: Modality) -> list[str]:
    """Return composable defence pool appropriate for a given modality."""
    if modality == Modality.TABULAR:
        return [
            "input_preprocessing",
            "augmentation",
            "adversarial_training",
            "randomized_smoothing",
            "robust_trees",
            "loss_poison_filter",
            "spectral_signatures",
        ]
    if modality == Modality.IMAGE:
        return [
            "input_preprocessing",
            "augmentation",
            "adversarial_training",
            "randomized_smoothing",
            "loss_poison_filter",
            "spectral_signatures",
        ]
    return [
        "input_preprocessing",
        "augmentation",
        "adversarial_training",
        "randomized_smoothing",
        "loss_poison_filter",
        "spectral_signatures",
    ]


def compute_pareto_mask(rows: list[dict[str, Any]]) -> list[bool]:
    """Return True for non-dominated solutions: maximize (clean, robust), minimize latency."""
    n = len(rows)
    is_pareto = [True] * n
    for i in range(n):
        ci, ri, li = rows[i]["clean_accuracy"], rows[i]["robust_accuracy"], rows[i]["latency_ms"]
        for j in range(n):
            if i == j:
                continue
            cj, rj, lj = rows[j]["clean_accuracy"], rows[j]["robust_accuracy"], rows[j]["latency_ms"]
            better_or_eq = (cj >= ci - 1e-6) and (rj >= ri - 1e-6) and (lj <= li + 1e-6)
            strictly_better = (cj > ci + 1e-6) or (rj > ri + 1e-6) or (lj < li - 1e-6)
            if better_or_eq and strictly_better:
                is_pareto[i] = False
                break
    return is_pareto


# Square never stops before its budget is spent, so live and fast runs cap it at the paper's fast
# evasion budget (100 queries per attacked sample). The paper runner keeps the uncapped default.
FAST_SQUARE_QUERIES = 100 * AttackBudget.n_samples


class EvolutionaryDefenceSearch:
    """Evolve combinations of defences over clean accuracy, robust accuracy, and latency."""

    def __init__(
        self,
        population_size: int = 6,
        generations: int = 3,
        seed: int = 42,
        attack_name: str | None = None,
        epsilon: float = 0.15,
        square_queries: int = 10**6,
    ) -> None:
        self.population_size = max(3, int(population_size))
        self.generations = max(1, int(generations))
        self.seed = int(seed)
        self.attack_name = attack_name
        self.epsilon = float(epsilon)
        self.square_queries = int(square_queries)

    def _budget(self, attack_name: str) -> AttackBudget:
        queries = self.square_queries if attack_name == "square" else 10**6
        return AttackBudget(epsilon=self.epsilon, max_queries=queries, steps=10, seed=self.seed)

    def _default_attack(self, target: Target) -> str:
        if self.attack_name:
            return self.attack_name
        if target.modality == Modality.TEXT:
            return "textfooler"
        # Multi-step PGD: single-step FGSM overstates robustness of (FGSM-)adversarially trained models.
        return "pgd" if target.has_gradients else "square"

    def _eval_combo(
        self,
        combo: list[str],
        base_target: Target,
        dataset: DatasetBundle,
        ca_base: float,
        ra_base: float,
        attack_name: str,
        device: str,
    ) -> dict[str, Any]:
        key = "+".join(sorted(set(combo))) if combo else "none"
        defended = compose_defences(sorted(set(combo)), base_target, dataset, seed=self.seed, device=device)

        t0 = time.perf_counter()
        clean_m = evaluate_target(defended, dataset.X_test, dataset.y_test, dataset.primary_metric)
        latency_ms = float((time.perf_counter() - t0) * 1000.0 / max(len(dataset.X_test), 1))

        # Adaptive evaluation (Athalye et al., 2018; Tramer et al., 2020): a defence that hides
        # gradients of a differentiable base model is attacked with BPDA(+EOT), never with a weaker
        # fallback -- otherwise gradient masking wins the search.
        atk_to_run = get_attack(attack_name)
        ok, _ = atk_to_run.check_applicable(defended, dataset)
        base = defended.metadata.get("base_target")
        if not ok and base is not None and getattr(base, "has_gradients", False):
            atk_to_run = get_attack("bpda_adaptive")
        elif not ok:
            atk_to_run = get_attack("square" if defended.modality != Modality.TEXT else "textfooler")
        res = atk_to_run.run(
            defended,
            dataset,
            self._budget(atk_to_run.name),
        )
        ca_def = float(clean_m["primary"])
        ra_def = float(res.robust_metric) if res.status == "ok" else ca_def
        to = compute_tradeoff_index(ca_base, ca_def, ra_base, ra_def)

        return {
            "defence_combo": key,
            "defences": list(sorted(set(combo))) if combo else ["none"],
            "clean_accuracy": round(ca_def, 4),
            "robust_accuracy": round(ra_def, 4),
            "latency_ms": round(latency_ms, 4),
            "tradeoff_index": to.tradeoff_index,
            "tradeoff_details": to.to_dict(),
            "eval_attack": atk_to_run.name,
            "is_pareto": False,
        }

    def run(
        self,
        base_target: Target,
        dataset: DatasetBundle,
        *,
        device: str = "cpu",
        pool: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run evolutionary search and return all evaluated combos + Pareto front + recommendation."""
        rng = np.random.default_rng(self.seed)
        defence_pool = pool or available_defences_for_modality(dataset.modality)
        if base_target.metadata.get("frozen"):  # cannot be retrained: only input/output wrappers apply
            defence_pool = [d for d in defence_pool if d in WRAPPER_DEFENCES] or list(WRAPPER_DEFENCES)
        attack_name = self._default_attack(base_target)

        # Evaluate undefended baseline
        base_clean = evaluate_target(base_target, dataset.X_test, dataset.y_test, dataset.primary_metric)
        ca_base = float(base_clean["primary"])
        atk = get_attack(attack_name)
        base_res = atk.run(
            base_target,
            dataset,
            self._budget(attack_name),
        )
        ra_base = float(base_res.robust_metric) if base_res.status == "ok" else ca_base

        cache: dict[str, dict[str, Any]] = {}

        def _score_and_cache(combo: list[str]) -> dict[str, Any]:
            k = "+".join(sorted(set(combo))) if combo else "none"
            if k not in cache:
                cache[k] = self._eval_combo(combo, base_target, dataset, ca_base, ra_base, attack_name, device)
            return cache[k]

        # Seed initial population with baseline + single-defence candidates
        population: list[list[str]] = [[]]
        for d in defence_pool[: self.population_size - 1]:
            population.append([d])
        while len(population) < self.population_size:
            population.append([str(rng.choice(defence_pool))])

        for _gen in range(self.generations):
            evaluated = [_score_and_cache(ind) for ind in population]
            # Fitness balances robust accuracy (primary) + clean accuracy - tiny latency penalty
            ranked = sorted(
                evaluated,
                key=lambda r: (0.65 * r["robust_accuracy"] + 0.35 * r["clean_accuracy"] - 0.005 * r["latency_ms"]),
                reverse=True,
            )
            elites = [list(r["defences"]) if r["defences"] != ["none"] else [] for r in ranked[: max(2, self.population_size // 2)]]
            next_pop = list(elites)
            while len(next_pop) < self.population_size:
                p1 = elites[int(rng.integers(0, len(elites)))]
                p2 = elites[int(rng.integers(0, len(elites)))]
                # Crossover + mutate (max stack size 2 for practical latency)
                merged = list(dict.fromkeys(p1 + p2))
                if rng.random() < 0.7:
                    cand = str(rng.choice(defence_pool))
                    if cand not in merged:
                        merged.append(cand)
                if len(merged) > 2:
                    merged = [str(x) for x in rng.choice(merged, size=2, replace=False)]
                next_pop.append(merged)
            population = next_pop

        all_rows = list(cache.values())
        pareto_mask = compute_pareto_mask(all_rows)
        for row, flag in zip(all_rows, pareto_mask):
            row["is_pareto"] = bool(flag)

        pareto_rows = [r for r in all_rows if r["is_pareto"]]
        recommended = max(
            pareto_rows,
            key=lambda r: (0.6 * r["robust_accuracy"] + 0.4 * r["clean_accuracy"]),
        )
        return {
            "base_clean": round(ca_base, 4),
            "base_robust": round(ra_base, 4),
            "eval_attack": attack_name,
            "candidates": all_rows,
            "pareto_front": pareto_rows,
            "recommended": recommended,
        }
