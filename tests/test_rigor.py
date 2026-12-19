"""Tests for the rigor pass: statistics, BPDA correctness, poisoning vs defences, data provenance."""

from __future__ import annotations

import numpy as np
import pytest

from arena.attacks import AttackBudget, get_attack
from arena.attacks.base import AttackResult
from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset, select_attack_subset
from arena.defences import compose_defences
from arena.models import train_model
from arena.scoring import compute_severity
from arena.scoring.sensitivity import hierarchical_bootstrap, verdict


def test_hierarchical_bootstrap_detects_effect_and_null() -> None:
    r = np.random.default_rng(0)
    eff = {"a": [r.binomial(1, 0.7, 300) for _ in range(3)], "b": [r.binomial(1, 0.4, 300) for _ in range(3)]}
    ci = hierarchical_bootstrap(eff, lambda m: m["a"] - m["b"], n_boot=400)
    assert ci["unit"] == "seeds>samples" and verdict(ci, 0.0) == "ACCEPT"
    null = {"p": [np.c_[r.binomial(1, 0.5, 200), r.binomial(1, 0.5, 200)] for _ in range(3)]}
    ci0 = hierarchical_bootstrap(null, lambda m: m["p"][0] - m["p"][1], n_boot=400)
    assert verdict(ci0, 0.0) == "INCONCLUSIVE"
    assert verdict({"ci_low": -0.5, "ci_high": -0.1}, 0.0, ">") == "REJECT"
    assert verdict({"ci_low": 0.1, "ci_high": 0.3}, 0.5, "<") == "ACCEPT"


def test_zero_impact_scores_zero() -> None:
    res = AttackResult("fgsm", "evasion", "white-box", "tabular", "ok", clean_metric=0.9, robust_metric=0.9)
    sev = compute_severity(res)
    assert sev.score == 0.0 and sev.band == "none"


@pytest.fixture(scope="module")
def image_setup():
    ds = load_dataset(DataConfig(name="fashion_mnist", modality="image", max_train_samples=400,
                                 max_test_samples=120, source="synthetic"), seed=0)
    return ds, train_model(ds, ModelConfig(name="cnn", epochs=4, learning_rate=3e-3), seed=0)


def test_bpda_defeats_preprocessing_better_than_oblivious(image_setup) -> None:
    ds, target = image_setup
    X, y, _ = select_attack_subset(target, ds.X_test, ds.y_test, max_samples=60, seed=0)
    b = AttackBudget(epsilon=0.1, steps=10, max_queries=10**9, seed=0)
    prep = compose_defences(["input_preprocessing"], target, ds, seed=0)
    assert callable(prep.metadata["preprocess_fn"])
    base_adv = get_attack("pgd").run(target, ds, b, X_eval=X, y_eval=y).X_adv.astype(np.float32)
    oblivious = float(np.mean(prep.predict(base_adv) == y))
    adaptive = get_attack("bpda_adaptive").run(prep, ds, b, X_eval=X, y_eval=y).robust_metric
    assert adaptive <= oblivious + 1e-9


def test_attack_robust_accuracy_monotone_in_epsilon(image_setup) -> None:
    ds, target = image_setup
    X, y, _ = select_attack_subset(target, ds.X_test, ds.y_test, max_samples=60, seed=0)
    ras = [get_attack("pgd").run(target, ds, AttackBudget(epsilon=e, steps=10, max_queries=10**9, seed=0),
                                 X_eval=X, y_eval=y).robust_metric for e in (0.0, 0.05, 0.15)]
    assert ras[0] == 1.0 and ras[0] >= ras[1] >= ras[2]


def test_poisoning_reruns_victim_defence_pipeline(image_setup, monkeypatch) -> None:
    ds, target = image_setup
    defended = compose_defences(["loss_poison_filter"], target, ds, seed=0)
    calls = []
    import arena.defences as d

    orig = d.compose_defences
    monkeypatch.setattr(d, "compose_defences", lambda names, *a, **k: calls.append(names) or orig(names, *a, **k))
    res = get_attack("backdoor").run(defended, ds, AttackBudget(epsilon=0.05, seed=0))
    assert res.status == "ok" and calls == [["loss_poison_filter"]]


def test_frozen_checkpoint_marks_poisoning_not_applicable(image_setup) -> None:
    ds, target = image_setup
    target.metadata["frozen"] = True
    try:
        ok, reason = get_attack("label_flip").check_applicable(target, ds)
        assert not ok and "frozen" in reason
    finally:
        target.metadata.pop("frozen")


def test_dataset_provenance_recorded() -> None:
    ds = load_dataset(DataConfig(name="adult", modality="tabular", source="synthetic",
                                 max_train_samples=100, max_test_samples=50), seed=0)
    assert ds.metadata["source"] == "synthetic"


@pytest.mark.parametrize("name", ["augmentation", "adversarial_training", "input_preprocessing",
                                  "randomized_smoothing", "loss_poison_filter", "spectral_signatures"])
def test_every_defence_applies_to_torch_image_model(image_setup, name) -> None:
    ds, target = image_setup
    d = compose_defences([name], target, ds, seed=0)
    assert d.predict_proba(ds.X_test[:4]).shape == (4, ds.num_classes)


def test_balanced_multiclass_is_not_flagged_imbalanced() -> None:
    from arena.data.base import DatasetBundle
    from arena.core.target import InputConstraints, Modality

    y = np.repeat(np.arange(10), [98, 102, 100, 99, 101, 100, 100, 100, 100, 100])
    b = DatasetBundle("x", Modality.IMAGE, np.zeros((len(y), 1)), y, np.zeros((5, 1)), y[:5], 10, InputConstraints())
    assert b.primary_metric == "accuracy" and not b.is_imbalanced
    y2 = np.r_[np.zeros(950, int), np.ones(50, int)]
    b2 = DatasetBundle("y", Modality.TABULAR, np.zeros((1000, 1)), y2, np.zeros((5, 1)), y2[:5], 2, InputConstraints())
    assert b2.primary_metric == "macro_f1"
