"""Phase 6 tests: composable defences, evolutionary Pareto front, adaptive self-play."""

from __future__ import annotations

from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset
from arena.defences import compose_defences
from arena.models import train_model
from arena.search import EvolutionaryDefenceSearch, compute_pareto_mask, run_selfplay_arena


def test_pareto_mask() -> None:
    rows = [
        {"clean_accuracy": 0.9, "robust_accuracy": 0.8, "latency_ms": 1.0},
        {"clean_accuracy": 0.8, "robust_accuracy": 0.7, "latency_ms": 2.0},  # dominated
        {"clean_accuracy": 0.95, "robust_accuracy": 0.6, "latency_ms": 0.5},
    ]
    assert compute_pareto_mask(rows) == [True, False, True]


def test_evolutionary_defence_and_selfplay() -> None:
    ds = load_dataset(
        DataConfig(name="adult", modality="tabular", max_train_samples=260, max_test_samples=100, source="synthetic"),
        seed=42,
    )
    target = train_model(ds, ModelConfig(name="logreg"), seed=42)

    # Compose two defences cleanly
    wrapped = compose_defences(["input_preprocessing", "randomized_smoothing"], target, ds, seed=42)
    assert wrapped.predict_proba(ds.X_test[:4]).shape == (4, 2)

    evo = EvolutionaryDefenceSearch(population_size=4, generations=2, seed=42).run(
        target, ds, pool=["input_preprocessing", "augmentation", "robust_trees"]
    )
    assert len(evo["pareto_front"]) >= 1
    assert "defence_combo" in evo["recommended"]

    sp = run_selfplay_arena(target, ds, rounds=3, epsilon=0.18, seed=42)
    assert len(sp["records"]) >= 3
    round2_adp = [r for r in sp["records"] if r["round_num"] == 2 and r["adaptive"]]
    assert len(round2_adp) == 1
