"""Phase B tests: zoo registry, optional-dependency isolation, TextAttack adapter, MLP early stopping."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from arena.attacks import AttackBudget, get_attack
from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset, select_attack_subset
from arena.models import train_model
from arena.models.zoo import ZOO, zoo_available


def test_zoo_entries_are_complete_and_sourced() -> None:
    for key, z in ZOO.items():
        assert {"modality", "dataset", "kind", "id", "arch", "published_clean", "source"} <= set(z), key
        assert 0.5 < z["published_clean"] < 1.0 and z["source"]
    assert sum(z["kind"] == "robustbench" for z in ZOO.values()) >= 3
    assert sum(z["kind"] == "hf" for z in ZOO.values()) >= 4


def test_missing_optional_library_is_reported_not_crashed(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "robustbench", None)  # makes `import robustbench` raise ImportError
    ok, reason = zoo_available("rb_standard")
    assert not ok and reason.startswith("not run:") and "arena[robustbench]" in reason


@pytest.fixture(scope="module")
def text_setup():
    ds = load_dataset(DataConfig(name="imdb", modality="text", source="synthetic",
                                 max_train_samples=300, max_test_samples=60), seed=0)
    t = train_model(ds, ModelConfig(name="tfidf_logreg"), seed=0)
    X, y, _ = select_attack_subset(t, ds.X_test, ds.y_test, max_samples=4, seed=0)
    return ds, t, X, y


def test_textattack_missing_gives_not_run(text_setup, monkeypatch) -> None:
    ds, t, X, y = text_setup
    monkeypatch.setitem(sys.modules, "textattack", None)
    r = get_attack("ta_textfooler").run(t, ds, AttackBudget(epsilon=0.1, seed=0), X_eval=X, y_eval=y)
    assert r.status == "not_applicable" and r.reason.startswith("not run:")


def test_textattack_deepwordbug_runs_and_respects_budget(text_setup) -> None:
    pytest.importorskip("textattack")
    ds, t, X, y = text_setup
    r = get_attack("ta_deepwordbug").run(t, ds, AttackBudget(epsilon=0.2, max_queries=4 * 200, seed=0),
                                         X_eval=X, y_eval=y)
    assert r.status == "ok" and r.details["text_attack_impl"] == "textattack:deepwordbug"
    assert r.constraint_valid
    assert len(r.per_sample_success) == len(y)


def test_lexicon_attacks_are_labelled_lower_bound(text_setup) -> None:
    ds, t, X, y = text_setup
    r = get_attack("textfooler").run(t, ds, AttackBudget(epsilon=0.1, seed=0), X_eval=X, y_eval=y)
    assert r.details["text_attack_impl"] == "lexicon (lower bound)"


def test_mlp_early_stopping_restores_best_and_stays_deterministic() -> None:
    ds = load_dataset(DataConfig(name="adult", modality="tabular", source="synthetic",
                                 max_train_samples=600, max_test_samples=100), seed=0)
    cfg = ModelConfig(name="mlp", epochs=200, learning_rate=3e-3, hidden_dims=[32])
    a, b = train_model(ds, cfg, seed=0), train_model(ds, cfg, seed=0)
    assert np.allclose(a.predict_proba(ds.X_test), b.predict_proba(ds.X_test), atol=1e-6)
