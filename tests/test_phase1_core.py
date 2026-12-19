"""Phase 1 unit tests: config, hashing, Target adapters, query counter, results store, runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from arena.core.config import ArenaConfig, compute_config_hash, load_config
from arena.core.results_store import ResultsStore
from arena.core.runner import run_train
from arena.core.target import (
    CallableTarget,
    InputConstraints,
    Modality,
    QueryCounter,
    SklearnTarget,
    XGBoostTarget,
)
from arena.data import load_dataset
from arena.models import train_model


def test_config_hash_is_deterministic() -> None:
    cfg1 = ArenaConfig(experiment_name="a", seeds=[1, 2, 3])
    cfg2 = ArenaConfig(experiment_name="a", seeds=[1, 2, 3])
    cfg3 = ArenaConfig(experiment_name="b", seeds=[1, 2, 3])
    assert cfg1.config_hash() == cfg2.config_hash()
    assert cfg1.config_hash() != cfg3.config_hash()
    assert compute_config_hash({"x": 1, "y": 2}) == compute_config_hash({"y": 2, "x": 1})


def test_query_counter_tracks_predict_and_gradient() -> None:
    qc = QueryCounter()
    qc.record_predict(10)
    qc.record_predict(5)
    qc.record_gradient(4)
    assert qc.predict_queries == 15
    assert qc.predict_batches == 2
    assert qc.gradient_queries == 4
    assert qc.total_queries == 19
    qc.reset()
    assert qc.total_queries == 0


def test_sklearn_target_and_gradient_check() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(int)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    pipe.fit(X, y)

    target = SklearnTarget(pipe, modality=Modality.TABULAR, num_classes=2, name="lr")
    probs = target.predict_proba(X[:5])
    assert probs.shape == (5, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert target.query_counter.predict_queries == 5
    assert target.has_gradients

    grad = target.gradient(X[:3], y[:3])
    assert grad.shape == (3, 4)
    assert target.query_counter.gradient_queries == 3

    # Finite-difference check on cross-entropy loss for sample 0
    eps = 1e-5
    x0 = X[0:1].copy()
    y0 = y[0:1]
    num_grad = np.zeros(4)
    for j in range(4):
        xp = x0.copy()
        xm = x0.copy()
        xp[0, j] += eps
        xm[0, j] -= eps
        lp = -np.log(np.clip(target._predict_proba_impl(xp)[0, y0[0]], 1e-12, 1.0))
        lm = -np.log(np.clip(target._predict_proba_impl(xm)[0, y0[0]], 1e-12, 1.0))
        num_grad[j] = (lp - lm) / (2 * eps)
    assert np.allclose(grad[0], num_grad, atol=1e-4)


def test_xgboost_target_adapter() -> None:
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    clf = xgb.XGBClassifier(n_estimators=10, max_depth=2, eval_metric="logloss", random_state=1)
    clf.fit(X, y)

    target = XGBoostTarget(clf, modality=Modality.TABULAR, num_classes=2)
    probs = target.predict_proba(X[:7])
    assert probs.shape == (7, 2)
    assert not target.has_gradients
    assert target.query_counter.predict_queries == 7


def test_pytorch_target_adapter() -> None:
    torch = pytest.importorskip("torch")
    from arena.core.target import PyTorchTarget

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    target = PyTorchTarget(net, modality=Modality.TABULAR, num_classes=2, device="cpu")
    X = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    y = np.array([0, 1, 0, 1, 0, 1])
    probs = target.predict_proba(X)
    assert probs.shape == (6, 2)
    assert target.has_gradients
    grad = target.gradient(X, y)
    assert grad.shape == (6, 4)
    assert target.query_counter.predict_queries == 6
    assert target.query_counter.gradient_queries == 6


def test_callable_target_and_constraints() -> None:
    constraints = InputConstraints(
        clip_min=np.array([0, 0, 0, 0], dtype=float),
        clip_max=np.array([10, 1, 1, 1], dtype=float),
        immutable_indices=[0],
        integer_indices=[0],
        categorical_groups=[[1, 2, 3]],
    )
    X_orig = np.array([[5.0, 1.0, 0.0, 0.0], [7.0, 0.0, 1.0, 0.0]])
    X_bad = np.array([[99.0, 0.2, 0.9, 0.1], [-5.0, 0.8, 0.3, 0.1]])
    proj = constraints.project_tabular(X_bad, X_orig)
    report = constraints.check_tabular_validity(proj, X_orig)
    assert report["valid"] is True
    assert np.allclose(proj[:, 0], X_orig[:, 0])

    ct = CallableTarget(
        lambda x: np.tile([0.2, 0.8], (len(x), 1)),
        modality=Modality.TABULAR,
        num_classes=2,
        constraints=constraints,
    )
    assert np.all(ct.predict(X_orig) == 1)


def test_results_store_roundtrip(tmp_path: Path) -> None:
    store = ResultsStore(tmp_path / "test.db", tmp_path / "parquet")
    store.log_run(
        run_id="r1",
        config_hash="abc123",
        experiment_name="exp",
        stage="train",
        mode="fast",
        modality="tabular",
        dataset="adult",
        model_name="logreg",
        seed=42,
        primary_metric="accuracy",
        clean_score=0.84,
        clean_accuracy=0.84,
        macro_f1=0.82,
        latency_ms=0.01,
        config_dict={"k": "v"},
        library_versions={"python": "3.11"},
    )
    df = store.read_table("runs", config_hash="abc123")
    assert len(df) == 1
    assert df.iloc[0]["clean_accuracy"] == pytest.approx(0.84)
    assert (tmp_path / "parquet" / "runs.parquet").exists()


def test_phase1_train_adult_e2e(tmp_path: Path) -> None:
    cfg = load_config("configs/tabular_adult.yaml", mode_override="fast")
    cfg.data.source = "synthetic"  # offline unit test; real data is exercised by the paper runner
    cfg.output.db_path = str(tmp_path / "arena.db")
    cfg.output.parquet_dir = str(tmp_path / "parquet")
    cfg.output.models_dir = str(tmp_path / "models")
    cfg.output.use_mlflow = False
    results = run_train(cfg, save_model=True, single_seed=42)
    assert len(results) == 1
    assert results[0]["metrics"]["accuracy"] > 0.75
    assert Path(results[0]["model_path"]).exists()

    # Check preprocessing fit strictly on train and constraints present
    ds = load_dataset(cfg.data, seed=42)
    assert ds.preprocessor is not None
    assert ds.metadata["scaler_fit_on"] == "train_only"
    tgt = train_model(ds, cfg.model, seed=42)
    assert tgt.predict_proba(ds.X_test[:4]).shape == (4, 2)


def test_real_source_never_silently_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real-data request that cannot be served must raise, not return synthetic data."""
    import sklearn.datasets

    from arena.core.config import DataConfig

    def _offline(*_a, **_k):
        raise OSError("offline")

    monkeypatch.setattr(sklearn.datasets, "fetch_openml", _offline)
    with pytest.raises(RuntimeError, match="unavailable"):
        load_dataset(DataConfig(name="adult", modality="tabular", source="real"), seed=0)
