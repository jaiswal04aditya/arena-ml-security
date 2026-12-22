"""Search exports: UCB bandit, evolutionary defence search, and self-play arena."""

from arena.search.bandit import (
    MAX_STRATEGIES,
    STRATEGIES,
    BanditArm,
    UCBBanditSearch,
    anytime_auc,
    benchmark_bandit,
    build_replay_table,
    default_arms_for_modality,
    exhaustive_reference,
    make_strategy,
    queries_to_reach_fraction,
    replay_benchmark,
    run_round_robin_baseline,
)
from arena.search.evolution import (
    FAST_SQUARE_QUERIES,
    EvolutionaryDefenceSearch,
    compute_pareto_mask,
)
from arena.search.selfplay import run_selfplay_arena

__all__ = [
    "MAX_STRATEGIES",
    "STRATEGIES",
    "anytime_auc",
    "build_replay_table",
    "make_strategy",
    "replay_benchmark",
    "FAST_SQUARE_QUERIES",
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
