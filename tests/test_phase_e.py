"""Phase E tests: scan arm caps, scan replay, fidelity summary, AutoAttack adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arena.fidelity import IMG, fidelity_summary, scan_arms, scan_severity


def test_scan_arms_respect_reference_caps() -> None:
    assert max(a.epsilon for a in scan_arms("image", False, True, True) if a.attack_name != "corruption_suite") <= IMG + 1e-12
    assert max(a.epsilon for a in scan_arms("tabular", False, False, True) if a.attack_name != "corruption_suite") <= 0.25
    assert max(a.epsilon for a in scan_arms("text", True, True, True) if a.attack_name != "corruption_suite") <= 0.2
    assert not any(a.attack_name == "transfer" for a in scan_arms("image", True, False, False))


def _table() -> dict:
    arms = []
    for k, p in enumerate((0.2, 0.8)):
        succ = [int(v) for v in (np.random.default_rng(k).random(100) < p)]
        arms.append({"label": f"x@{k}", "attack_name": "x", "epsilon": float(k), "family": "evasion",
                     "exploitability": 0.5, "success": succ, "cost_per_sample": 1.0,
                     "true_severity": round(10 * (0.7 * np.mean(succ) + 0.15), 2)})
    return {"arms": arms, "worst_severity": max(a["true_severity"] for a in arms), "worst_arm": "x@1",
            "exhaustive_queries": 200.0, "n_pool": 100}


def test_scan_below_one_pull_reports_zero_and_large_budget_finds_worst() -> None:
    assert scan_severity(_table(), "round_robin_max", budget=5.0, seed=0, batch_size=32)["severity"] == 0.0
    big = scan_severity(_table(), "threshold_ascent", budget=2000.0, seed=0, batch_size=32)
    assert big["severity"] > 6.0 and big["family"] == "evasion"


def test_fidelity_summary_perfect_and_gate_errors() -> None:
    ref = np.array([1.0, 3.0, 5.0, 7.5, 9.0, 2.0])
    rows = pd.DataFrame({"model_id": range(6), "modality": ["image"] * 3 + ["tabular"] * 3, "budget_frac": 0.1,
                         "strategy": "s", "reference_severity": ref, "scan_severity": ref * 0.5,
                         "reference_family": "evasion", "scan_family": "evasion", "reference_queries": 1000,
                         "reference_seconds": 10.0, "scan_seconds_est": 1.0})
    s = fidelity_summary(rows, n_boot=200).set_index("scope").loc["all"]
    assert s.kendall_tau == pytest.approx(1.0) and s.top1_family_agreement == 1.0
    assert s.false_pass_rate == 1.0 and s.false_fail_rate == 0.0 and s.n_ref_high == 2


def test_autoattack_adapter_runs_within_ball() -> None:
    pytest.importorskip("autoattack")
    from arena.attacks import AttackBudget, get_attack
    from arena.core.config import DataConfig, ModelConfig
    from arena.data import load_dataset, select_attack_subset
    from arena.defences import compose_defences
    from arena.models import train_model

    ds = load_dataset(DataConfig(name="fashion_mnist", modality="image", max_train_samples=300,
                                 max_test_samples=60, source="synthetic"), seed=0)
    t = train_model(ds, ModelConfig(name="cnn", epochs=3, learning_rate=3e-3), seed=0)
    X, y, _ = select_attack_subset(t, ds.X_test, ds.y_test, max_samples=10, seed=0)
    for tgt in (t, compose_defences(["input_preprocessing"], t, ds, seed=0)):
        r = get_attack("autoattack").run(tgt, ds, AttackBudget(epsilon=8 / 255, seed=0), X_eval=X, y_eval=y)
        assert r.status == "ok" and r.constraint_valid and r.queries_used > 0


def test_hopskipjump_not_applicable_on_randomised_targets() -> None:
    from arena.attacks import get_attack
    from arena.core.config import DataConfig, ModelConfig
    from arena.data import load_dataset
    from arena.defences import compose_defences
    from arena.models import train_model

    ds = load_dataset(DataConfig(name="adult", modality="tabular", source="synthetic", max_train_samples=300,
                                 max_test_samples=60), seed=0)
    t = train_model(ds, ModelConfig(name="mlp", epochs=3, hidden_dims=[16]), seed=0)
    smooth = compose_defences(["randomized_smoothing"], t, ds, seed=0)
    ok, reason = get_attack("hopskipjump").check_applicable(smooth, ds)
    assert not ok and "deterministic" in reason
    assert get_attack("hopskipjump").check_applicable(t, ds)[0]


def test_hopskipjump_is_deterministic_for_a_seed() -> None:
    """ART draws its starting points from an unseeded RandomState(); the adapter must seed it."""
    from arena.attacks import AttackBudget, get_attack
    from arena.core.config import DataConfig, ModelConfig
    from arena.data import load_dataset
    from arena.models import train_model

    ds = load_dataset(DataConfig(name="adult", modality="tabular", max_train_samples=300, max_test_samples=100,
                                 source="synthetic"), seed=0)
    t = train_model(ds, ModelConfig(name="logreg"), seed=0)
    real = np.random.RandomState
    runs = [get_attack("hopskipjump").run(t, ds, AttackBudget(epsilon=0.3, max_queries=2000, seed=s, n_samples=10))
            for s in (0, 0, 1)]
    assert np.array_equal(runs[0].X_adv, runs[1].X_adv) and runs[0].queries_used == runs[1].queries_used
    assert not np.array_equal(runs[0].X_adv, runs[2].X_adv)
    assert np.random.RandomState is real  # patch undone
