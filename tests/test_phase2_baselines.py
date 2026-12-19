"""Phase 2 tests: baselines across tabular, image, and text modalities (3 seeds)."""

from __future__ import annotations

import numpy as np
import pytest

from arena.core.config import DataConfig, ModelConfig
from arena.core.runner import evaluate_target
from arena.data import load_dataset
from arena.models import train_model


def test_tabular_adult_and_imbalanced_fraud_baselines() -> None:
    # Adult (balanced binary)
    d_adult = load_dataset(
        DataConfig(name="adult", modality="tabular", max_train_samples=500, max_test_samples=200, source="synthetic"),
        seed=42,
    )
    assert d_adult.primary_metric == "accuracy"
    t_lr = train_model(d_adult, ModelConfig(name="logreg"), seed=42)
    m_lr = evaluate_target(t_lr, d_adult.X_test, d_adult.y_test, d_adult.primary_metric)
    assert m_lr["accuracy"] >= 0.78

    # Credit fraud (heavily imbalanced -> auto macro-F1)
    d_fraud = load_dataset(
        DataConfig(name="credit_fraud", modality="tabular", max_train_samples=600, max_test_samples=250, imbalanced=True, source="synthetic"),
        seed=42,
    )
    assert d_fraud.is_imbalanced is True
    assert d_fraud.primary_metric == "macro_f1"
    t_xgb = train_model(d_fraud, ModelConfig(name="xgboost", n_estimators=30, max_depth=3), seed=42)
    m_xgb = evaluate_target(t_xgb, d_fraud.X_test, d_fraud.y_test, d_fraud.primary_metric)
    assert m_xgb["macro_f1"] >= 0.50

    # Bank marketing (temporal shift split present)
    d_bank = load_dataset(
        DataConfig(name="bank_marketing", modality="tabular", max_train_samples=400, max_test_samples=160, source="synthetic"),
        seed=42,
    )
    assert d_bank.X_shift is not None and d_bank.y_shift is not None
    assert d_bank.shift_name == "bank_temporal_shift"


def test_image_baselines() -> None:
    pytest.importorskip("torch")
    d_fm = load_dataset(
        DataConfig(name="fashion_mnist", modality="image", max_train_samples=120, max_test_samples=60, source="synthetic"),
        seed=42,
    )
    assert d_fm.X_train.shape[1:] == (1, 28, 28)
    t_cnn = train_model(d_fm, ModelConfig(name="resnet18", epochs=2, batch_size=32), seed=42)
    m = evaluate_target(t_cnn, d_fm.X_test, d_fm.y_test, d_fm.primary_metric)
    assert 0.0 <= m["accuracy"] <= 1.0

    d_c10 = load_dataset(
        DataConfig(name="cifar10", modality="image", max_train_samples=100, max_test_samples=40, source="synthetic"),
        seed=42,
    )
    t_vit = train_model(d_c10, ModelConfig(name="small_vit", epochs=1, batch_size=32), seed=42)
    assert t_vit.predict_proba(d_c10.X_test[:4]).shape == (4, 10)


def test_text_baselines_and_3_seeds() -> None:
    accs = []
    for seed in (42, 43, 44):
        d = load_dataset(
            DataConfig(name="imdb", modality="text", max_train_samples=260, max_test_samples=100, source="synthetic"),
            seed=seed,
        )
        t = train_model(d, ModelConfig(name="tfidf_logreg"), seed=seed)
        m = evaluate_target(t, d.X_test, d.y_test, d.primary_metric)
        accs.append(m["accuracy"])
    assert float(np.mean(accs)) >= 0.78

    d_ag = load_dataset(
        DataConfig(name="ag_news", modality="text", max_train_samples=260, max_test_samples=100, source="synthetic"),
        seed=42,
    )
    assert d_ag.num_classes == 4
    t_ag = train_model(d_ag, ModelConfig(name="tfidf_logreg"), seed=42)
    assert evaluate_target(t_ag, d_ag.X_test, d_ag.y_test, d_ag.primary_metric)["accuracy"] >= 0.70
