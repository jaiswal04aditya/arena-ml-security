"""Phase 3 tests: all 4 threat families across modalities + constraint validity."""

from __future__ import annotations

import pytest

from arena.attacks import AttackBudget, get_attack
from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset
from arena.models import train_model


def test_tabular_all_families_and_constraints() -> None:
    ds = load_dataset(
        DataConfig(name="adult", modality="tabular", max_train_samples=350, max_test_samples=120, source="synthetic"),
        seed=42,
    )
    target_lr = train_model(ds, ModelConfig(name="logreg"), seed=42)
    target_xgb = train_model(ds, ModelConfig(name="xgboost", n_estimators=25, max_depth=3), seed=42)

    # White-box on LR succeeds and stays 100% constraint-valid
    for atk_name in ("fgsm", "pgd", "square", "hopskipjump", "transfer", "corruption_suite", "distribution_shift", "label_flip", "backdoor"):
        res = get_attack(atk_name).run(
            target_lr, ds, AttackBudget(epsilon=0.12, max_queries=200, steps=5, seed=42)
        )
        assert res.status == "ok", f"{atk_name} failed: {res.reason}"
        assert res.constraint_valid is True, f"{atk_name} violated tabular constraints"

    # White-box on XGBoost cleanly logs not_applicable with reason
    res_na = get_attack("fgsm").run(target_xgb, ds, AttackBudget(epsilon=0.1, seed=42))
    assert res_na.status == "not_applicable"
    assert "gradient" in res_na.reason.lower()

    # Backdoor reports real attack success rate
    res_bd = get_attack("backdoor").run(
        target_lr, ds, AttackBudget(epsilon=0.10, seed=42, extra={"model_config": ModelConfig(name="logreg")})
    )
    assert 0.0 <= res_bd.attack_success_rate <= 1.0


def test_text_all_families_and_edit_constraints() -> None:
    ds = load_dataset(
        DataConfig(name="imdb", modality="text", max_train_samples=220, max_test_samples=80, source="synthetic"),
        seed=42,
    )
    target = train_model(ds, ModelConfig(name="tfidf_logreg"), seed=42)

    # FGSM is not applicable to text
    assert get_attack("fgsm").run(target, ds, AttackBudget(epsilon=0.1, seed=42)).status == "not_applicable"

    for atk_name in ("textfooler", "deepwordbug", "corruption_suite", "distribution_shift", "label_flip", "backdoor"):
        res = get_attack(atk_name).run(
            target, ds, AttackBudget(epsilon=0.20, max_queries=220, steps=5, seed=42)
        )
        assert res.status == "ok", f"{atk_name} failed"
        assert res.constraint_valid is True
    # Verify TextFooler reports similarity + edit ratio metrics
    tf_res = get_attack("textfooler").run(target, ds, AttackBudget(epsilon=0.20, max_queries=220, seed=42))
    assert "mean_similarity" in tf_res.details
    assert tf_res.details["mean_edit_ratio"] <= ds.constraints.text_max_edit_ratio + 1e-6


def test_image_threat_families() -> None:
    pytest.importorskip("torch")
    ds = load_dataset(
        DataConfig(name="fashion_mnist", modality="image", max_train_samples=100, max_test_samples=40, source="synthetic"),
        seed=42,
    )
    target = train_model(ds, ModelConfig(name="cnn", epochs=1, batch_size=32), seed=42)
    for atk_name in ("fgsm", "square", "corruption_suite", "distribution_shift"):
        res = get_attack(atk_name).run(
            target, ds, AttackBudget(epsilon=0.15, max_queries=160, steps=4, seed=42)
        )
        assert res.status == "ok"
        assert res.constraint_valid is True
