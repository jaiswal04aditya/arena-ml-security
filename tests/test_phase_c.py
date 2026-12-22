"""Phase C tests: severity guards, per-family views, poisoning resistance, weight sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from arena.attacks.base import AttackResult
from arena.scoring import compute_severity
from arena.scoring.sensitivity import weight_sensitivity
from arena.scoring.severity import severity_by_family
from arena.scoring.tables import family_matrix, poisoning_resistance


def test_zero_clean_metric_is_guarded() -> None:
    sev = compute_severity(AttackResult("fgsm", "evasion", "white-box", "tabular", "ok", clean_metric=0.0, robust_metric=0.0))
    assert sev.score == 0.0 and sev.clean_zero_guarded


def test_zero_impact_floor_is_reported() -> None:
    sev = compute_severity(AttackResult("fgsm", "evasion", "white-box", "tabular", "ok", clean_metric=0.9, robust_metric=0.9))
    assert sev.score == 0.0 and sev.zero_impact_floored and sev.raw_score > 0.0


def test_nan_metrics_never_score() -> None:
    sev = compute_severity(AttackResult("pgd", "evasion", "white-box", "image", "ok", clean_metric=0.9, robust_metric=float("nan")))
    assert sev.score == 0.0 and sev.metric_basis == "nan_guard"


def test_preregistered_formula_unchanged() -> None:
    sev = compute_severity(AttackResult("pgd", "evasion", "white-box", "image", "ok", clean_metric=0.5, robust_metric=0.0))
    assert sev.score == round(10 * (0.7 * 1.0 + 0.3 * (0.3 + 0.8 + 0.85) / 3), 2)


def _findings() -> pd.DataFrame:
    rows = []
    for model, ev in (("a", 8.0), ("b", 5.0), ("c", 2.0)):
        for seed in (0, 1, 2):
            rows += [
                {"modality": "tabular", "dataset": "d", "model": model, "seed": seed, "status": "ok", "family": "evasion",
                 "attack_name": "pgd", "epsilon": 0.1, "severity_score": ev, "impact": ev / 10, "k_score": 0.3,
                 "c_score": 0.8, "v_score": 0.85, "attack_success_rate": ev / 10},
                *[{"modality": "tabular", "dataset": "d", "model": model, "seed": seed, "status": "ok", "family": "poisoning",
                   "attack_name": "backdoor", "epsilon": r, "severity_score": 9.0, "impact": asr, "k_score": 0.5,
                   "c_score": 0.5, "v_score": 0.5, "attack_success_rate": asr}
                  for r, asr in ((0.001, 0.9 if model == "a" else 0.1), (0.01, 0.9 if model != "c" else 0.2))],
            ]
    return pd.DataFrame(rows)


def test_family_views_separate_test_time_from_poisoning() -> None:
    wide = family_matrix(_findings()).set_index("model")
    assert list(wide.loc[["a", "b", "c"], "test_time"]) == [8.0, 5.0, 2.0]
    assert (wide["poisoning"] == 9.0).all()
    fam = severity_by_family(_findings().to_dict("records"))
    assert fam["test_time"]["max_severity"] == 8.0 and fam["overall"]["max_severity"] == 9.0


def test_poisoning_resistance_with_censoring() -> None:
    pr = poisoning_resistance(_findings()).set_index("model")
    assert pr.loc["a", "median_min_rate"] == 0.001 and pr.loc["b", "median_min_rate"] == 0.01
    assert np.isinf(pr.loc["c", "median_min_rate"]) and pr.loc["c", "n_censored"] == 3
    assert pr.loc["c", "display"] == "> 0.01"


def test_weight_sensitivity_reports_tau_and_overlap() -> None:
    sens = weight_sensitivity(_findings(), deltas=(0.1, 0.2))
    assert set(sens.weight) == {"w_I", "w_K", "w_C", "w_V"} and set(sens.delta) == {0.1, -0.1, 0.2, -0.2}
    ev = sens[sens.scope == "evasion"]
    assert (ev.kendall_tau == 1.0).all() and (ev.top3_overlap == 1.0).all()  # one attack: ranking is weight-invariant


def test_trigger_baseline_separates_poisoning_from_the_trigger() -> None:
    f = _findings()
    ctl = pd.DataFrame([{"modality": "tabular", "dataset": "d", "model": m, "seed": s, "trigger_only_asr": b}
                        for m, b in (("a", 0.88), ("b", 0.0), ("c", 0.0)) for s in (0, 1, 2)])
    pr = poisoning_resistance(f, controls=ctl).set_index("model")
    raw = poisoning_resistance(f).set_index("model")
    assert pr.loc["a", "median_min_rate"] == raw.loc["a", "median_min_rate"] == 0.001  # raw column unchanged
    assert np.isinf(pr.loc["a", "median_min_rate_gain"])  # 0.90 vs a 0.88 baseline: the trigger did it
    assert pr.loc["b", "median_min_rate_gain"] == 0.01


def test_triggered_asr_matches_the_stored_backdoor_metric() -> None:
    from arena.attacks import AttackBudget, get_attack
    from arena.attacks.poisoning import poison_backdoor, triggered_asr
    from arena.core.config import DataConfig, ModelConfig
    from arena.data import load_dataset
    from arena.models import train_model

    ds = load_dataset(DataConfig(name="adult", modality="tabular", max_train_samples=300, max_test_samples=100,
                                 source="synthetic"), seed=0)
    cfg = ModelConfig(name="logreg")
    r = get_attack("backdoor").run(train_model(ds, cfg, seed=0), ds, AttackBudget(epsilon=0.05, seed=0, extra={"model_config": cfg}))
    X_p, y_p, _ = poison_backdoor(ds.X_train, ds.y_train, ds.modality, 0.05, 0, 0, ds.constraints)
    assert r.attack_success_rate == triggered_asr(train_model(ds, cfg, seed=0, X_override=X_p, y_override=y_p), ds)
