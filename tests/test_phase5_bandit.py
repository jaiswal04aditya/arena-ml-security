"""Phase 5 tests: reproducible UCB bandit, reach-and-hold metric, UCB vs round-robin allocation."""

from __future__ import annotations

import numpy as np

import arena.search.bandit as bandit
from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset
from arena.models import train_model
from arena.search import (
    BanditArm,
    UCBBanditSearch,
    benchmark_bandit,
    default_arms_for_modality,
    queries_to_reach_fraction,
    run_round_robin_baseline,
)


def _adult():
    ds = load_dataset(
        DataConfig(name="adult", modality="tabular", max_train_samples=300, max_test_samples=100, source="synthetic"),
        seed=42,
    )
    return ds, train_model(ds, ModelConfig(name="logreg"), seed=42)


def test_ucb_bandit_reproducible_on_real_attacks() -> None:
    ds, target = _adult()
    arms = [BanditArm("fgsm", 0.1), BanditArm("pgd", 0.2), BanditArm("corruption_suite", 0.2)]
    r1 = UCBBanditSearch(arms=arms, query_budget=1500, seed=7, queries_per_sample=20).run(target, ds)
    r2 = UCBBanditSearch(arms=arms, query_budget=1500, seed=7, queries_per_sample=20).run(target, ds)
    assert [h["arm"] for h in r1["history"]] == [h["arm"] for h in r2["history"]]
    assert r1["best_severity"] == r2["best_severity"]
    assert len(r1["history"]) > len(arms)  # budget allows exploitation beyond initialisation
    rr = run_round_robin_baseline(target, ds, arms=arms, query_budget=1500, seed=7, queries_per_sample=20)
    assert rr["queries_used"] >= 1500


def test_reach_and_hold_metric() -> None:
    hist = [{"queries_cumulative": q, "v": v} for q, v in [(10, 0.2), (20, 0.96), (30, 0.5), (40, 0.97), (50, 0.99)]]
    assert queries_to_reach_fraction(hist, 0.95, key="v") == 20
    assert queries_to_reach_fraction(hist, 0.95, key="v", hold=True) == 40
    assert queries_to_reach_fraction(hist, 1.5, key="v", hold=True) is None


def test_ucb_identifies_best_arm_faster_than_round_robin(monkeypatch) -> None:
    """Stub pulls: 12 arms, one clearly worst-case. UCB should concentrate on it sooner."""
    means = {f"a{i}@0.10": 0.3 + 0.02 * i for i in range(11)} | {"a11@0.10": 0.9}

    def fake_pull(arm, target, dataset, X, y, n_queries, seed, weights):
        r = np.random.default_rng(seed)
        return float(np.clip(10 * means[arm.label] + r.normal(0, 1.5), 0, 10)), 10

    monkeypatch.setattr(bandit, "_pull", fake_pull)
    monkeypatch.setattr(bandit, "_active", lambda arms, t, d: [BanditArm(a.attack_name, a.epsilon) for a in arms])
    monkeypatch.setattr(bandit, "_pool", lambda *a, **k: (np.zeros((50, 3)), np.zeros(50, dtype=int)))
    monkeypatch.setattr(bandit, "exhaustive_reference", lambda *a, **k: {
        "arm_severity": {k2: 10 * v for k2, v in means.items()}, "worst_severity": 9.0})
    arms = [BanditArm(f"a{i}", 0.1) for i in range(12)]
    out = benchmark_bandit(None, type("D", (), {"modality": type("M", (), {"value": "tabular"})()})(),
                           arms, seeds=list(range(10)), query_budget=3000, queries_per_sample=1)
    ucb = np.mean([r["ucb_queries"] for r in out["runs"]])
    rr = np.mean([r["rr_queries"] for r in out["runs"]])
    assert ucb < rr


def test_default_arm_grid() -> None:
    assert len(default_arms_for_modality("image")) == 14
    assert max(a.epsilon for a in default_arms_for_modality("image") if a.attack_name != "corruption_suite") <= 16 / 255 + 1e-9
    assert {a.attack_name for a in default_arms_for_modality("text")} >= {"textfooler", "deepwordbug"}


def test_benchmark_resumes_from_checkpoint_with_identical_result(tmp_path, monkeypatch) -> None:
    """Real attacks: kill the benchmark mid-way, resume, and compare with an uninterrupted run."""
    ds, t = _adult()
    arms = [BanditArm("square", 0.3), BanditArm("pgd", 0.3), BanditArm("fgsm", 0.1)]
    kw = {"seeds": [0, 1, 2], "query_budget": 1500, "n_pool": 30, "queries_per_sample": 10}
    full = benchmark_bandit(t, ds, arms, **kw)

    ck, real, calls = tmp_path / "u.partial", bandit.run_round_robin_baseline, []

    def dies_in_seed_1(*a, **k):
        calls.append(k["seed"])
        if k["seed"] == 1:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(bandit, "run_round_robin_baseline", dies_in_seed_1)
    try:
        benchmark_bandit(t, ds, arms, checkpoint=ck, **kw)
    except KeyboardInterrupt:
        pass
    assert calls == [0, 1] and ck.exists()

    resumed_seeds = []
    monkeypatch.setattr(bandit, "run_round_robin_baseline",
                        lambda *a, **k: (resumed_seeds.append(k["seed"]), real(*a, **k))[1])
    monkeypatch.setattr(bandit, "exhaustive_reference", None)  # must come from the checkpoint
    assert benchmark_bandit(t, ds, arms, checkpoint=ck, **kw) == full
    assert resumed_seeds == [1, 2]
