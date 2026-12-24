"""Constraint study: row-level validity, constraints on/off, ART conditions on the same rows and budget."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arena.constraint_study import (
    caa_unavailable,
    caa_unit,
    constraint_unit,
    paired_differences,
    study_rows,
    study_summary,
    valid_success,
)
from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset, select_attack_subset
from arena.models import train_model


def _setup(model: str = "mlp", n: int = 20):
    ds = load_dataset(DataConfig(name="adult", modality="tabular", source="synthetic", max_train_samples=400, max_test_samples=120), seed=0)
    t = train_model(ds, ModelConfig(name=model, epochs=5, hidden_dims=[16]), seed=0)
    X, y, _ = select_attack_subset(t, ds.X_test, ds.y_test, max_samples=n, seed=0)
    return ds, t, np.asarray(X, float), y


def test_valid_rows_matches_the_batch_check_row_by_row() -> None:
    ds, _, X, _ = _setup()
    rng = np.random.default_rng(0)
    adv = X.copy()
    for i in range(len(X)):  # break a random subset of rows in a random column by a random kind of change
        if i % 2:
            adv[i, rng.integers(X.shape[1])] += rng.choice([0.5, 1.0, -1.0, 1e6])
    want = [ds.constraints.check_tabular_validity(adv[i:i + 1], X[i:i + 1])["valid"] for i in range(len(X))]
    got = ds.constraints.valid_rows(adv, X)
    assert got.tolist() == want and 0 < got.sum() < len(X)


def test_study_uses_same_rows_budget_and_scores_validity_per_row() -> None:
    ds, t, X, y = _setup()
    recs = constraint_unit(t, ds, X, y, seed=0, epsilons=(1.0,), caps=(100,))
    by = {(r["method"], r["attack"]): r for r in recs}
    assert {m for m, _ in by} == {"art_default", "art_filter", "art_project", "arena_off", "arena_on"}
    assert ("art_default", "square") not in by and ("arena_on", "square") in by
    for r in recs:
        assert len(r["flipped"]) == len(r["valid"]) == len(r["in_ball"]) == len(y)
        assert all(r["in_ball"]) and 0 < r["queries_per_row"] <= 100, (r["method"], r["attack"], r["queries_per_row"])
    for atk in ("fgsm", "pgd", "hopskipjump"):
        assert np.array_equal(valid_success(by["art_filter", atk]), valid_success(by["art_default", atk]))
        assert all(by["art_project", atk]["valid"]) and all(by["arena_on", atk]["valid"])
    assert not all(by["art_default", "fgsm"]["valid"])  # the point of the study: unconstrained rows are often impossible
    assert t.constraints is ds.constraints  # switching constraints off must not leak into the model under test


def test_summary_and_paired_differences() -> None:
    spec = {"dataset": "d", "model": "m"}

    def rec(method, vs):
        return {"method": method, "attack": "pgd", "epsilon": 0.3, "cap": 100, "queries_per_row": 10.0, "flipped": vs,
                "valid": [1] * len(vs), "in_ball": [1] * len(vs)}

    units = [{"spec": spec, "seed": s, "block": "constraints",
              "extra": {"records": [rec("arena_on", [1, 1, 1, 0]), rec("art_project", [1, 0, 0, 0])]}} for s in (0, 1)]
    rows = study_rows(units)
    s = study_summary(rows).set_index("method")
    assert s.loc["arena_on", "valid_success"] == 0.75 and s.loc["art_project", "valid_success"] == 0.25
    d = paired_differences(rows, n_boot=200).iloc[0]
    assert (d.left, d.right, d.difference) == ("arena_on", "art_project", 0.5) and 0 <= d.ci_low <= 0.5 <= d.ci_high <= 1


@pytest.mark.skipif(caa_unavailable() != "", reason=caa_unavailable() or "ok")
def test_official_caa_runs_inside_the_cap() -> None:
    ds, t, X, y = _setup(n=6)
    recs = caa_unit(t, ds, X, y, seed=0, epsilons=(1.0,), caps=(100, 1000), full=False)
    assert [r["attack"] for r in recs] == ["capgd", "capgd+moeva"]
    assert all(r["queries_per_row"] <= r["cap"] for r in recs)
    assert all(all(r["valid"]) and all(r["in_ball"]) for r in recs)


def test_partial_run_computes_units_and_leaves_tables_alone(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("arena.constraint_study.EPSILONS", (0.3,))
    monkeypatch.setattr("arena.constraint_study.QUERY_CAPS", (100,))
    from arena.experiments import load_units, run_paper

    spec = {"modality": "tabular", "dataset": "adult", "model": "logreg", "n_tr": 300, "n_te": 100, "epochs": 5, "lr": 1e-3, "bs": 64}
    (tmp_path / "hypotheses.json").write_text("complete results", encoding="utf-8")
    res = run_paper(mode="fast", out_dir=tmp_path, seeds=[0], specs=[spec], source="synthetic", blocks=["constraints"])
    assert res["units"] == 2 and {u["block"] for u in load_units(tmp_path)} == {"train", "constraints"}
    assert (tmp_path / "hypotheses.json").read_text(encoding="utf-8") == "complete results"


def test_paper_takes_constraints_from_the_full_run_and_caa_from_the_laptop_run(tmp_path):
    """The two runs must never be averaged, and CAA is always compared with ARENA on the same (laptop) rows."""
    from arena.paper_assets import _constraint_table

    for run, v in (("fast", 0.1), ("full", 0.9)):
        (tmp_path / run / "tables").mkdir(parents=True)
        pd.DataFrame({"method": ["arena_on", "caa"], "v": v}).to_csv(tmp_path / run / "tables" / "constraint_study.csv")
        pd.DataFrame({"left": ["arena_on", "arena_best"], "v": v}).to_csv(tmp_path / run / "tables" / "constraint_differences.csv")
    fast, full = tmp_path / "fast", tmp_path / "full"
    assert _constraint_table(fast, full, "constraint_study").set_index("method").v.to_dict() == {"arena_on": 0.9, "caa": 0.1}
    assert _constraint_table(fast, full, "constraint_differences").set_index("left").v.to_dict() == {"arena_on": 0.9, "arena_best": 0.1}
    assert set(_constraint_table(fast, None, "constraint_study").v) == {0.1}


def test_h8_interval_over_base_models_is_wider_than_over_seeds():
    """Ten identical seeds per model add no information, so the interval must not shrink as if they did."""
    from arena.fidelity import fidelity_summary
    from arena.paper_assets import tau_interval_over_bases

    ref, scan = [1, 2, 3, 4, 5, 6], [2, 1, 4, 3, 5, 6]
    rows = pd.DataFrame([{"model_id": f"d/m{i}/s{s}", "modality": "tabular", "budget_frac": 0.1, "strategy": "ucb1_mean",
                          "reference_severity": r, "scan_severity": c, "reference_family": "e", "scan_family": "e",
                          "scan_seconds_est": 0.0, "reference_seconds": 0.0}
                         for i, (r, c) in enumerate(zip(ref, scan, strict=True)) for s in range(10)])
    low, high = tau_interval_over_bases(rows, n_boot=300)
    by_run = fidelity_summary(rows, n_boot=300).iloc[0]
    assert high - low > by_run.tau_ci_high - by_run.tau_ci_low
