"""Search exports: UCB bandit, evolutionary defence search, and self-play arena."""

from arena.search.bandit import (
    BanditArm,
    UCBBanditSearch,
    benchmark_bandit,
    default_arms_for_modality,
    exhaustive_reference,
    queries_to_reach_fraction,
    run_round_robin_baseline,
)
from arena.search.evolution import EvolutionaryDefenceSearch, compute_pareto_mask
from arena.search.selfplay import run_selfplay_arena

__all__ = [
    "BanditArm",
    "EvolutionaryDefenceSearch",
    "UCBBanditSearch",
    "benchmark_bandit",
    "exhaustive_reference",
    "compute_pareto_mask",
    "default_arms_for_modality",
    "queries_to_reach_fraction",
    "run_round_robin_baseline",
    "run_selfplay_arena",
]
