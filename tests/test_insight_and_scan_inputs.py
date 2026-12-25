"""Scan input handling, attack budgets, `arena explain`, `arena compare`, badge and dashboard tab."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from typer.testing import CliRunner

from arena.attacks import AttackBudget, get_attack
from arena.cli import app
from arena.data import select_attack_subset
from arena.insight import compare_models, explain_model
from arena.report.badge import severity_badge
from arena.scanner import (
    ScanInputError,
    load_model_and_csv,
    make_ci_demo_artifacts,
    run_ci_scan,
)

runner = CliRunner()


def _frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    X, y = make_classification(n, 6, n_informative=4, random_state=seed)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    return df.assign(target=y)


def _files(tmp: Path, model, df: pd.DataFrame, csv: pd.DataFrame | None = None, named: bool = True) -> tuple[Path, Path]:
    X = df.drop(columns="target")
    joblib.dump(model.fit(X if named else X.to_numpy(), df["target"]), tmp / "m.pkl")
    (df if csv is None else csv).to_csv(tmp / "d.csv", index=False)
    return tmp / "m.pkl", tmp / "d.csv"


def test_reordered_and_extra_columns_are_matched_by_name(tmp_path: Path) -> None:
    df = _frame()
    mixed = df[["f3", "f0", "f5", "f1", "f4", "f2", "target"]].assign(id=range(len(df)))
    m, d = _files(tmp_path, LogisticRegression(), df, mixed)
    t, ds = load_model_and_csv(m, d, target_col="target")
    assert ds.feature_names == [f"f{i}" for i in range(6)]
    acc = np.mean(t.predict(np.vstack([ds.X_train, ds.X_test])) == np.concatenate([ds.y_train, ds.y_test]))
    assert acc == pytest.approx(joblib.load(m).score(df.drop(columns="target"), df["target"]))
    assert any("id" in w for w in ds.metadata["warnings"]) and any("reordered" in w for w in ds.metadata["warnings"])


def test_pipeline_that_selects_columns_by_name_can_be_scanned(tmp_path: Path) -> None:
    pipe = Pipeline([("c", ColumnTransformer([("n", StandardScaler(), ["f0", "f1"])], remainder="passthrough")), ("m", LogisticRegression())])
    m, d = _files(tmp_path, pipe, _frame())
    assert run_ci_scan(model_path=m, data_path=d, out_dir=tmp_path / "o")["n_attacks_run"] > 0


@pytest.mark.parametrize("case", ["missing_column", "wrong_count", "infinite", "one_class", "regressor", "not_a_model", "bad_immutable"])
def test_unusable_input_is_explained(tmp_path: Path, case: str) -> None:
    df = _frame()
    csv = {"missing_column": df.drop(columns="f2"), "wrong_count": df.drop(columns="f2"),
           "infinite": df.assign(f1=np.inf), "one_class": df.assign(target=0)}.get(case, df)
    model = LinearRegression() if case == "regressor" else LogisticRegression()
    m, d = _files(tmp_path, model, df, csv, named=case != "wrong_count")
    if case == "not_a_model":
        joblib.dump({"weights": [1, 2]}, m)
    with pytest.raises(ScanInputError):
        load_model_and_csv(m, d, immutable=["nope"] if case == "bad_immutable" else None)


def test_sorted_file_is_evaluated_on_every_class(tmp_path: Path) -> None:
    df = _frame().sort_values("target")
    _, ds = load_model_and_csv(*_files(tmp_path, LogisticRegression(), df))
    assert set(ds.y_test) == {0, 1} and any("sorted" in w for w in ds.metadata["warnings"])


def test_useless_model_gets_a_warning(tmp_path: Path) -> None:
    m, d = _files(tmp_path, DummyClassifier(), _frame())
    assert any("no better" in w for w in run_ci_scan(model_path=m, data_path=d, out_dir=tmp_path / "o")["warnings"])


def test_choosing_rows_does_not_spend_the_attack_budget(tmp_path: Path) -> None:
    t, ds = load_model_and_csv(*_files(tmp_path, LogisticRegression(), _frame(4000)))
    select_attack_subset(t, ds.X_test, ds.y_test, max_samples=20)
    assert t.query_counter.total_queries == 0
    budget = AttackBudget(epsilon=0.35, max_queries=600, steps=6, n_samples=20)  # test set (1,200) > budget
    fgsm, pgd = (get_attack(a).run(t, ds, budget) for a in ("fgsm", "pgd"))
    assert pgd.attack_success_rate >= fgsm.attack_success_rate  # optimal for a linear model once PGD can finish


def test_black_box_scan_finds_a_weak_network(tmp_path: Path) -> None:
    m, d = _files(tmp_path, MLPClassifier((16,), max_iter=300, random_state=0), _frame())
    res = run_ci_scan(model_path=m, data_path=d, out_dir=tmp_path / "o", attacks=["square"])
    assert res["max_severity"] > 3.5


def test_explain_gives_real_minimal_valid_flips(tmp_path: Path) -> None:
    df = _frame()
    df["f0"] = (df["f0"] * 10).round().astype(int)
    t, ds = load_model_and_csv(*_files(tmp_path, LogisticRegression(max_iter=1000), df), immutable=["f1"])
    res = explain_model(t, ds, epsilon=0.5, n_examples=20)
    assert res["rows_fooled"] > 0
    sd = np.std(ds.X_train, axis=0)
    for ex in res["examples"]:
        x = ds.X_test[ex["test_row"]].copy()
        assert ds.class_names[t.predict(x[None])[0]] == ex["true_label"]
        for c in ex["changes"]:
            j = ds.feature_names.index(c["feature"])
            assert c["feature"] != "f1" and abs(c["to"] - x[j]) <= 0.5 * sd[j] + 1e-3
            assert c["feature"] != "f0" or float(c["to"]).is_integer()
            x[j] = c["to"]
        assert ex["wrong_label"] != ex["true_label"]
    kept = [p["still_correct"] for p in res["robustness_curve"]]
    assert kept[0] == 1.0 and kept == sorted(kept, reverse=True)


def test_compare_ranks_and_gates_against_a_baseline(tmp_path: Path) -> None:
    p = make_ci_demo_artifacts(tmp_path)
    models = [p["weak_model"], p["hardened_model"]]
    res = compare_models(models, p["data"], tmp_path / "a")
    assert [r["model"] for r in res["models"]] == ["hardened_model", "weak_model"] and not res["passed"]
    assert compare_models([p["hardened_model"]], p["data"], tmp_path / "b", baseline=p["weak_model"])["passed"]
    assert not compare_models([p["weak_model"]], p["data"], tmp_path / "c", baseline=p["hardened_model"])["passed"]
    assert "**FAIL**" in (tmp_path / "c" / "compare.md").read_text(encoding="utf-8")
    with pytest.raises(ScanInputError):
        compare_models([p["weak_model"]], p["data"], tmp_path / "d")


def test_commands_and_scan_extras(tmp_path: Path) -> None:
    p = make_ci_demo_artifacts(tmp_path)
    one = ["-m", p["weak_model"], "-d", p["data"]]
    res = runner.invoke(app, ["explain", *one, "-o", str(tmp_path / "e")])
    assert res.exit_code == 0 and "->" in res.output
    assert all((tmp_path / "e" / f).exists() for f in ("explain.json", "explain.html", "robustness.png"))
    assert runner.invoke(app, ["compare", *one, "-m", p["hardened_model"], "-o", str(tmp_path / "c")]).exit_code == 1
    assert runner.invoke(app, ["compare", *one, "-o", str(tmp_path / "c")]).exit_code == 2
    assert runner.invoke(app, ["scan", *one, "-o", str(tmp_path / "s")]).exit_code == 1
    assert "high" in (tmp_path / "s" / "badge.svg").read_text(encoding="utf-8")
    assert "FAIL" in (tmp_path / "s" / "summary.md").read_text(encoding="utf-8")


def test_badge_never_claims_a_result_it_does_not_have() -> None:
    assert "no result" in severity_badge(0.0, "none", 0) and "7.2 high" in severity_badge(7.25, "high", 3)


def test_dashboard_explain_tab_runs_on_the_demo_models() -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(Path(__file__).parents[1] / "arena" / "dashboard" / "app.py"), default_timeout=120).run()
    next(b for b in at.button if b.label == "Explain and compare").click().run()
    assert not at.exception and not at.error
    assert any("rows fooled" in s.value for s in at.subheader)
