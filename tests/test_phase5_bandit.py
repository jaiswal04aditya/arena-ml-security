"""Phase 5 tests: reproducible UCB bandit and round-robin benchmark."""

from __future__ import annotations

from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset
from arena.models import train_model
from arena.search import (
    UCBBanditSearch,
    default_arms_for_modality,
    run_round_robin_baseline,
)


def test_ucb_bandit_reproducible_and_matches_round_robin() -> None:
    ds = load_dataset(
        DataConfig(name="adult", modality="tabular", max_train_samples=300, max_test_samples=100),
        seed=42,
    )
    target = train_model(ds, ModelConfig(name="logreg"), seed=42)
    arms = default_arms_for_modality("tabular")

    r1 = UCBBanditSearch(arms=arms, query_budget=500, seed=7).run(target, ds)
    r2 = UCBBanditSearch(arms=arms, query_budget=500, seed=7).run(target, ds)
    assert r1["best_arm"] == r2["best_arm"]
    assert r1["best_severity"] == r2["best_severity"]
    assert len(r1["history"]) >= 1

    rr = run_round_robin_baseline(target, ds, arms=arms, query_budget=500, seed=7)
    assert r1["best_severity"] >= 0.90 * rr["best_severity"]
