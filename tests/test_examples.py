"""The sample projects in examples/ run as written, and text columns work end to end."""

import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from typer.testing import CliRunner

from arena.cli import app
from arena.scanner import ScanInputError, load_model_and_csv, run_ci_scan

EXAMPLES = Path(__file__).parents[1] / "examples"


def _run(name: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    monkeypatch.chdir(tmp)
    spec.loader.exec_module(mod)
    mod.main()


def test_loan_sample_with_text_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run("loan_approval", tmp_path, monkeypatch)
    out = tmp_path / "outputs/examples/loan"
    target, ds = load_model_and_csv(out / "model_v2.joblib", out / "loans.csv")
    raw = pd.read_csv(out / "loans.csv").drop(columns="approved")
    assert np.allclose(target.predict_proba(np.vstack([ds.X_train, ds.X_test])), joblib.load(out / "model_v2.joblib").predict_proba(raw))
    assert {ds.feature_names[i] for i in ds.constraints.immutable_indices} == {"job_type", "home"}
    data = ["--data", str(out / "loans.csv"), "--out", str(tmp_path / "o")]
    v1, v2 = str(out / "model_v1.joblib"), str(out / "model_v2.joblib")
    explain = CliRunner().invoke(app, ["explain", "--model", v2, *data, "--immutable", "age"])
    assert explain.exit_code == 0 and "age " not in explain.output.split("Note")[0]
    assert CliRunner().invoke(app, ["compare", "--model", v2, "--baseline", v1, *data]).exit_code in (0, 1)


def test_fraud_sample_warns_about_the_rare_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run("fraud_detection", tmp_path, monkeypatch)
    out = tmp_path / "outputs/examples/fraud"
    args = {"model_path": out / "model.joblib", "data_path": out / "payments.csv", "out_dir": tmp_path / "o"}
    assert any("rare" in w for w in run_ci_scan(**args)["warnings"])
    assert not any("rare" in w for w in run_ci_scan(**args, n_rows=400)["warnings"])


@pytest.mark.parametrize("name,out", [("spam_text", "spam"), ("digits_image", "digits")])
def test_python_api_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, out: str) -> None:
    _run(name, tmp_path, monkeypatch)
    assert (tmp_path / "outputs/examples" / out / "report.html").exists()


def test_text_columns_need_a_model_that_takes_text(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": np.arange(40.0), "b": ["x", "y"] * 20, "target": [0, 1] * 20})
    df.to_csv(tmp_path / "d.csv", index=False)
    joblib.dump(LogisticRegression().fit(np.column_stack([df.a, df.a]), df.target), tmp_path / "m.pkl")
    with pytest.raises(ScanInputError, match="does not take text"):
        load_model_and_csv(tmp_path / "m.pkl", tmp_path / "d.csv")
