"""Self-play Arena: multi-round Red vs Blue with adaptive BPDA re-attacks."""

from __future__ import annotations

from typing import Any

from arena.attacks import AttackBudget, get_attack
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle
from arena.defences import compose_defences
from arena.scoring.severity import compute_severity


def run_selfplay_arena(
    base_target: Target,
    dataset: DatasetBundle,
    *,
    rounds: int = 3,
    epsilon: float = 0.28,
    seed: int = 42,
    device: str = "cpu",
    defence_schedule: list[str] | None = None,
) -> dict[str, Any]:
    """Run N self-play rounds showing how severity evolves under adaptive re-attack.

    Default schedule deliberately showcases:
      Round 1: Undefended baseline vs standard attack
      Round 2: Input preprocessing (weak control) vs naive attack, then ADAPTIVE BPDA
      Round 3: Adversarial training + smoothing (stronger stack) vs adaptive attack
    """
    if defence_schedule is None:
        defence_schedule = ["none", "input_preprocessing", "adversarial_training+randomized_smoothing"]
        if base_target.metadata.get("frozen"):  # adversarial training would need retraining
            defence_schedule[2] = "input_preprocessing+randomized_smoothing"

    queries = 100 * AttackBudget.n_samples  # enough for every step; 300 in total cut the adaptive attack short
    round_records: list[dict[str, Any]] = []
    for r_idx in range(1, max(1, rounds) + 1):
        sched_entry = defence_schedule[min(r_idx - 1, len(defence_schedule) - 1)]
        defence_list = [d.strip() for d in sched_entry.split("+") if d.strip() and d.strip() != "none"]
        cur_target = compose_defences(defence_list, base_target, dataset, seed=seed + r_idx, device=device)

        if dataset.modality == Modality.TEXT:
            # Non-adaptive typo attack vs adaptive semantic synonym attack
            std_atk = get_attack("deepwordbug")
            adp_atk = get_attack("textfooler")
        else:
            std_atk = get_attack("fgsm" if cur_target.has_gradients else "square")
            adp_atk = get_attack("bpda_adaptive")

        budget_std = AttackBudget(epsilon=epsilon, max_queries=queries, steps=6, seed=seed + r_idx, adaptive=False)
        res_std = std_atk.run(cur_target, dataset, budget_std)
        sev_std = compute_severity(res_std)
        round_records.append(
            {
                "round_num": r_idx,
                "defence_name": sched_entry,
                "attack_name": std_atk.name,
                "adaptive": False,
                "clean_metric": round(res_std.clean_metric, 4),
                "robust_metric": round(res_std.robust_metric, 4),
                "severity_score": sev_std.score,
                "severity_band": sev_std.band,
                "queries_used": res_std.queries_used,
            }
        )

        # Adaptive re-attack (for rounds >= 2 or whenever defence is active)
        if defence_list:
            budget_adp = AttackBudget(epsilon=epsilon, max_queries=queries, steps=8, seed=seed + 100 + r_idx, adaptive=True)
            res_adp = adp_atk.run(cur_target, dataset, budget_adp)
            sev_adp = compute_severity(res_adp)
            round_records.append(
                {
                    "round_num": r_idx,
                    "defence_name": sched_entry,
                    "attack_name": adp_atk.name,
                    "adaptive": True,
                    "clean_metric": round(res_adp.clean_metric, 4),
                    "robust_metric": round(res_adp.robust_metric, 4),
                    "severity_score": sev_adp.score,
                    "severity_band": sev_adp.band,
                    "queries_used": res_adp.queries_used,
                }
            )

    return {
        "rounds": rounds,
        "epsilon": epsilon,
        "modality": dataset.modality.value,
        "records": round_records,
    }
