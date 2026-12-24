"""Phase A regression tests: tabular projection, thresholds, data-sufficiency gate, H4 validity, resumable runs."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from arena.attacks import AttackBudget, get_attack
from arena.attacks.evasion.whitebox import _feature_scale
from arena.core.config import DataConfig, ModelConfig
from arena.core.runner import compute_metrics
from arena.data import load_dataset, select_attack_subset
from arena.models import train_model
from arena.scoring.sensitivity import decide


@pytest.fixture(scope="module")
def adult_mlp():
    ds = load_dataset(DataConfig(name="adult", modality="tabular", source="synthetic",
                                 max_train_samples=1500, max_test_samples=400), seed=0)
    t = train_model(ds, ModelConfig(name="mlp", epochs=15, learning_rate=3e-3, hidden_dims=[64, 32]), seed=0)
    X, y, _ = select_attack_subset(t, ds.X_test, ds.y_test, max_samples=150, seed=0)
    return ds, t, X, y


def _run(name, ds, t, X, y, e):
    return get_attack(name).run(t, ds, AttackBudget(epsilon=e, steps=20, max_queries=200 * len(y), seed=0, n_samples=len(y)),
                                X_eval=X, y_eval=y)


def test_pgd_at_least_fgsm_and_monotone_in_eps(adult_mlp) -> None:
    ds, t, X, y = adult_mlp
    eps = [0.05, 0.1, 0.3, 0.5, 1.0]
    pgd = [_run("pgd", ds, t, X, y, e).attack_success_rate for e in eps]
    fgsm = [_run("fgsm", ds, t, X, y, e).attack_success_rate for e in eps]
    assert all(p >= f - 1e-9 for p, f in zip(pgd, fgsm)), (pgd, fgsm)
    assert all(b >= a - 1e-9 for a, b in zip(pgd, pgd[1:])), pgd


@pytest.mark.parametrize("name", ["fgsm", "pgd", "square"])
def test_tabular_attacks_stay_inside_epsilon_ball(adult_mlp, name) -> None:
    ds, t, X, y = adult_mlp
    e = 0.3
    r = _run(name, ds, t, X, y, e)
    scale = _feature_scale(ds, np.asarray(X, float))
    linf = np.abs((np.asarray(r.X_adv, float) - np.asarray(X, float)) / scale).max()
    assert linf <= e + 1e-6 and r.constraint_valid


def test_imbalanced_binary_threshold_beats_majority() -> None:
    ds = load_dataset(DataConfig(name="credit_fraud", modality="tabular", source="synthetic",
                                 max_train_samples=1500, max_test_samples=500), seed=0)
    assert ds.is_imbalanced
    t = train_model(ds, ModelConfig(name="logreg"), seed=0)
    assert 0.0 <= t.metadata["decision_threshold"] <= 1.0
    pred = t.predict(ds.X_test)
    assert np.array_equal(pred, (t.predict_proba(ds.X_test)[:, 1] >= t.metadata["decision_threshold"]).astype(int))
    maj = np.zeros_like(ds.y_test)
    assert compute_metrics(ds.y_test, pred, "macro_f1")["macro_f1"] > compute_metrics(ds.y_test, maj, "macro_f1")["macro_f1"]


def test_fewer_than_three_seeds_is_insufficient_data() -> None:
    ci = {"ci_low": 0.3, "ci_high": 0.3}
    assert decide(ci, 0.0, ">", n_seeds=1) == "INSUFFICIENT DATA"
    assert decide(ci, 0.0, ">", n_seeds=2) == "INSUFFICIENT DATA"
    assert decide(ci, 0.0, ">", n_seeds=3) == "ACCEPT"


def _h4_units(p_at_pgd: float) -> list[dict]:
    # columns: P(AT,bd), P(spec,pgd), P(AT,pgd), P(spec,bd), P(loss,bd)
    return [{"collect": [{"key": "h4|tabular", "seeds": [s],
                          "data": [[0.01, 0.02, p_at_pgd + 0.01 * s, 0.6, 0.5]]}]} for s in range(4)]


def test_h4_invalid_when_a_diagonal_control_fails() -> None:
    from arena.experiments import _Collector, _hypotheses, defence_sanity

    for p, expect_invalid in ((-0.5, True), (0.7, False)):
        col = _Collector(_h4_units(p))
        h4 = next(h for h in _hypotheses(col, defence_sanity(col)) if h["id"] == "H4")
        assert (h4["verdict"] == "INVALID (diagonal control failed)") == expect_invalid, h4
        if not expect_invalid:
            assert h4["verdict"] == "ACCEPT"


def test_only_filter() -> None:
    from arena.experiments import select_specs

    assert {s["modality"] for s in select_specs("fast", ["modality=image"])} == {"image"}
    assert {(s["dataset"], s["model"]) for s in select_specs("fast", ["adult", "model=mlp"])} == {("adult", "mlp")}
    with pytest.raises(ValueError):
        select_specs("fast", ["colour=red"])


def test_run_paper_every_seed_complete_and_resumable(tmp_path, monkeypatch) -> None:
    import arena.experiments as ex

    spec = {"modality": "tabular", "dataset": "adult", "model": "logreg", "n_tr": 400, "n_te": 150,
            "epochs": 5, "lr": 1e-3, "bs": 64}
    seeds = [1, 2, 3]  # seed 0 adds the (slow) bandit block, covered elsewhere
    monkeypatch.setattr("arena.constraint_study.EPSILONS", (0.3,))  # the study has its own tests
    monkeypatch.setattr("arena.constraint_study.QUERY_CAPS", (100,))
    ex.run_paper(out_dir=tmp_path, seeds=seeds, source="synthetic", specs=[spec])
    assert len(pd.read_csv(tmp_path / "tables" / "constraint_study.csv")) > 0
    f = pd.read_csv(tmp_path / "findings.csv")
    for s in seeds:
        fs = f[f.seed == s]
        for a in ex.attacks_for("tabular"):
            rows = fs[fs.attack_name == a]
            applicable = (rows.status == "ok").any()
            assert len(rows) == ex.expected_findings(a, "tabular", applicable), (s, a)
            assert ((rows.status == "ok") | ((rows.status == "not_applicable") & rows.reason.fillna("").str.len().gt(0))).all()
    before = f.to_csv(index=False)

    # Delete one unit; a resumed run recomputes exactly that unit and reproduces the same table.
    victim = sorted((tmp_path / "units").glob("*s2__atk-pgd*.json"))[0]
    victim.unlink()
    calls = []
    orig = ex._run_block
    monkeypatch.setattr(ex, "_run_block", lambda c, b: calls.append((c.seed, b)) or orig(c, b))
    ex.run_paper(out_dir=tmp_path, seeds=seeds, source="synthetic", specs=[spec], resume=True)
    assert calls == [(2, "atk:pgd")]
    assert pd.read_csv(tmp_path / "findings.csv").to_csv(index=False) == before


def test_unit_key_is_a_valid_windows_filename(tmp_path):
    from arena.experiments import UnitStore
    spec = {"modality": "image", "dataset": "cifar10", "model": "zoo:rb_standard"}
    key = UnitStore.key(spec, "fast", 0, "atk:pgd")
    assert ":" not in key and key.startswith("cifar10__zoo-rb_standard__s0__atk-pgd__")
    store = UnitStore(tmp_path)
    store.save(key, {"ok": 1})
    assert store.done(key) and store.load(key) == {"ok": 1}


def test_sklearn_gradient_handles_classes_missing_from_training():
    from sklearn.linear_model import LogisticRegression

    from arena.core.target import Modality, SklearnTarget
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    y = np.repeat([0, 2, 5, 9], 10)  # 4 of 10 classes present
    t = SklearnTarget(LogisticRegression(max_iter=300).fit(X, y), modality=Modality.TABULAR, num_classes=10)
    g = t.gradient(X[:6], y[:6])
    assert g.shape == (6, 5) and np.isfinite(g).all()
    # The loss falls along -gradient for the true class.
    p0 = t.raw_model.predict_proba(X[:1])[0, 0]
    p1 = t.raw_model.predict_proba(X[:1] - 0.05 * g[:1])[0, 0]
    assert p1 > p0


def test_load_units_ignores_superseded_and_rejects_duplicates(tmp_path):
    from arena.experiments import UnitStore, load_units
    spec = {"modality": "tabular", "dataset": "adult", "model": "xgboost"}
    unit = {"spec": spec, "mode": "fast", "seed": 0, "block": "bandit"}
    store, key = UnitStore(tmp_path), UnitStore.key(spec, "fast", 0, "bandit")
    store.save(key, {**unit, "v": "new"})
    store.save(key[:-10] + "0123456789", {**unit, "v": "old protocol"})
    assert [u["v"] for u in load_units(tmp_path)] == ["new"]
    other = {**spec, "n_tr": 5}  # same run under a different spec: both keys are self-consistent
    store.save(UnitStore.key(other, "fast", 0, "bandit"), {**unit, "spec": other})
    with pytest.raises(ValueError, match="Duplicate"):
        load_units(tmp_path)


def test_export_skips_the_notebook_when_nbformat_is_missing(tmp_path, monkeypatch, capsys):
    from arena.experiments import _notebook

    monkeypatch.setitem(sys.modules, "nbformat", None)  # makes `import nbformat` raise ImportError
    _notebook(tmp_path)
    assert "nbformat is not installed" in capsys.readouterr().out and not list(tmp_path.iterdir())
