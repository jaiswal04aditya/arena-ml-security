"""Regression tests for bugs found by running every command end to end."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from typer.testing import CliRunner

from arena.attacks import AttackBudget, get_attack
from arena.cli import app
from arena.core.config import DataConfig, ModelConfig, load_config
from arena.core.target import CallableTarget, SklearnTarget
from arena.data import load_dataset
from arena.defences import compose_defences
from arena.models import train_model
from arena.scanner import load_model_and_csv, run_attack_pipeline
from arena.scoring import meets_threshold
from arena.search import EvolutionaryDefenceSearch, run_selfplay_arena

runner = CliRunner()


def _xy(n_classes: int = 2):
    return make_classification(300, 8, n_informative=5, n_classes=n_classes, random_state=0)


def _save(tmp: Path, model, X, y) -> list[str]:
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["target"] = y
    df.to_csv(tmp / "d.csv", index=False)
    joblib.dump(model, tmp / "m.pkl")
    return ["scan", "--model", str(tmp / "m.pkl"), "--data", str(tmp / "d.csv"), "--out", str(tmp / "out")]


def test_unknown_threshold_never_opens_the_gate(tmp_path: Path) -> None:
    X, y = _xy()
    cmd = _save(tmp_path, LogisticRegression().fit(X, y), X, y)
    assert runner.invoke(app, [*cmd, "--fail-on", "hgih"]).exit_code == 2
    assert runner.invoke(app, [*cmd, "--fail-on", "NONE"]).exit_code == 0
    with pytest.raises(ValueError, match="threshold"):
        meets_threshold("critical", "hgih")


@pytest.mark.parametrize("n_classes", [2, 3])
def test_decision_function_models_keep_their_predictions(n_classes: int) -> None:
    X, y = _xy(n_classes)
    m = LinearSVC(random_state=0).fit(X, y)
    assert np.array_equal(SklearnTarget(m).predict(X), m.predict(X))


def test_raw_logits_keep_their_argmax() -> None:
    logits = np.array([[-5.0, -1.0, -3.0], [-2.0, -9.0, -4.0]])
    assert CallableTarget(lambda X: logits, "tabular", 3).predict(np.zeros((2, 1))).tolist() == [1, 0]


def test_missing_training_class_does_not_shift_columns() -> None:
    X, y = _xy(3)
    m = LogisticRegression().fit(X[y != 1], y[y != 1])
    t = SklearnTarget(m, num_classes=3)
    assert np.array_equal(t.predict(X), m.predict(X))
    assert t.gradient(X[:5], np.array([0, 2, 0, 2, 0])).shape == (5, 8)


@pytest.mark.parametrize("labels", [np.array([1, 2]), np.array(["no", "yes"])])
def test_scan_accepts_any_labels_the_model_knows(tmp_path: Path, labels: np.ndarray) -> None:
    X, y = _xy()
    m = LogisticRegression().fit(X, labels[y])
    cmd = _save(tmp_path, m, X, labels[y])
    t, ds = load_model_and_csv(tmp_path / "m.pkl", tmp_path / "d.csv")
    y_all = np.concatenate([ds.y_train, ds.y_test])
    assert np.array_equal(y_all, y)
    assert np.mean(t.predict(X) == y) == m.score(X, labels[y])
    assert runner.invoke(app, [*cmd, "--fail-on", "none"]).exit_code == 0


@pytest.mark.parametrize("case", ["no_model", "bad_column", "nan", "text_feature", "unknown_label"])
def test_bad_scan_input_gives_a_message_not_a_traceback(tmp_path: Path, case: str) -> None:
    X, y = _xy()
    cmd = _save(tmp_path, LogisticRegression().fit(X, y), X, y)
    df = pd.read_csv(tmp_path / "d.csv")
    if case == "no_model":
        (tmp_path / "m.pkl").unlink()
    elif case == "bad_column":
        cmd += ["--target-col", "zzz"]
    elif case == "nan":
        df.loc[3, "f2"] = np.nan
    elif case == "text_feature":
        df["f2"] = "abc"
    else:
        df.loc[3, "target"] = 7
    df.to_csv(tmp_path / "d.csv", index=False)
    res = runner.invoke(app, cmd)
    assert res.exit_code == 2 and "Error:" in res.output


def _adult():
    ds = load_dataset(DataConfig(name="adult", source="synthetic", max_train_samples=300, max_test_samples=100), seed=0)
    return ds, train_model(ds, ModelConfig(name="logreg"), seed=0)


def test_stacked_defences_are_all_applied() -> None:
    ds, t = _adult()
    out = lambda names: compose_defences(names, t, ds, seed=0).predict_proba(ds.X_test)  # noqa: E731
    both = compose_defences(["input_preprocessing", "augmentation"], t, ds, seed=0)
    assert "preprocess_fn" in both.metadata  # retraining after the wrapper used to throw the wrapper away
    stacked = out(["adversarial_training", "augmentation"])
    assert not np.allclose(stacked, out(["augmentation"])) and not np.allclose(stacked, out(["adversarial_training"]))


def test_frozen_models_can_be_defended() -> None:
    ds, t = _adult()
    t.metadata["frozen"] = True
    evo = EvolutionaryDefenceSearch(population_size=4, generations=2, square_queries=500).run(t, ds)
    used = {d for r in evo["candidates"] for d in r["defences"]}
    assert used <= {"none", "input_preprocessing", "randomized_smoothing"}
    sp = run_selfplay_arena(t, ds)
    assert not any("adversarial_training" in r["defence_name"] for r in sp["records"])


def test_config_strengths_are_used_and_stored_report_matches(tmp_path: Path) -> None:
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "seeds": [0], "device": "cpu",
        "data": {"name": "credit_fraud", "source": "synthetic", "max_train_samples": 400, "max_test_samples": 200},
        "model": {"name": "logreg"},
        "attacks": [{"name": "fgsm", "epsilons": [0.07, 0.33]}, {"name": "corruption"}, {"name": "backdoor", "family": "poisoning"},
                    {"name": "ta_bae"}],
        "output": {"db_path": str(tmp_path / "r.db"), "parquet_dir": str(tmp_path / "pq"),
                   "reports_dir": str(tmp_path / "rep"), "use_mlflow": False},
    }), encoding="utf-8")
    cfg = load_config(cfg_path, "fast")
    runs = [run_attack_pipeline(cfg, seed=s) for s in (0, 1)]
    assert [f["epsilon"] for f in runs[1]["findings"] if f["attack_name"] == "fgsm"] == [0.07, 0.33]

    res = runner.invoke(app, ["report", "--config", str(cfg_path), "--fast", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    text = (tmp_path / "out" / "report.json").read_text(encoding="utf-8")
    stored = json.loads(text, parse_constant=lambda c: pytest.fail(f"invalid JSON constant {c}"))
    fresh = json.loads(Path(runs[1]["report"]["json"]).read_text(encoding="utf-8"))
    for key in ("clean_metric", "primary_metric", "max_severity", "n_applicable"):
        assert stored[key] == fresh[key], key
    assert len(stored["findings"]) == len(fresh["findings"])


def test_backdoor_that_erases_a_class_is_not_reported_as_safe() -> None:
    ds = load_dataset(DataConfig(name="credit_fraud", source="synthetic", max_train_samples=400, max_test_samples=200), seed=0)
    t = train_model(ds, ModelConfig(name="logreg"), seed=0)
    res = get_attack("backdoor").run(t, ds, AttackBudget(epsilon=0.10, seed=0))
    assert res.status == "not_applicable" and "relabels every row" in res.reason


def test_show_results_does_not_create_a_database(tmp_path: Path) -> None:
    db = tmp_path / "typo.db"
    assert runner.invoke(app, ["show-results", "--db", str(db)]).exit_code == 2
    assert not db.exists()


def test_h1_text_source_comes_from_the_stored_units():
    from arena.experiments import _h1_text_source

    def unit(block):
        return {"block": block, "collect": [{"key": "h1|text", "seeds": [0], "data": [1.0]}]}

    assert _h1_text_source([unit("atk:ta_textfooler"), {"block": "atk:textfooler"}]) == "TextAttack TextFooler"
    assert _h1_text_source([unit("atk:textfooler")]) == "lexicon TextFooler (lower bound)"


def test_export_only_keeps_the_original_library_versions(tmp_path, monkeypatch):
    import json

    import arena.experiments as ex

    seen = {}
    monkeypatch.setattr(ex, "load_units", lambda out: [])
    monkeypatch.setattr(ex, "export", lambda *a, **k: seen.update(k) or {})
    (tmp_path / "hypotheses.json").write_text(json.dumps({"library_versions": {"textattack": "0.3.11"}}), encoding="utf-8")
    ex.export_only(tmp_path)
    assert seen["libs"] == {"textattack": "0.3.11"}
