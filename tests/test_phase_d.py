"""Phase D tests: max-bandit strategies, replay benchmark, anytime metrics."""

from __future__ import annotations

import numpy as np
import pytest

from arena.search.bandit import (
    MAX_STRATEGIES,
    STRATEGIES,
    BanditArm,
    anytime_auc,
    make_strategy,
    replay_benchmark,
    replay_run,
)


def _simulate(name: str, samplers, n_pulls: int, seed: int) -> tuple[int, list[int]]:
    rng = np.random.default_rng(seed)
    arms = [BanditArm(f"a{i}", 0.0) for i in range(len(samplers))]
    s = make_strategy(name, seed=seed, horizon=n_pulls)
    s.reset(len(arms), rng.permutation(len(arms)).tolist())
    picks = []
    for t in range(n_pulls):
        i = s.select(arms, t)
        picks.append(i)
        arms[i].record(float(samplers[i](rng)), 1)
    return s.recommend(arms), picks


# Arm 0: steady (mean 0.5, max ~0.6). Arm 1: spikes (mean 0.27, max 0.95). Arm 2: dull. Max and mean disagree.
SAMPLERS = [lambda r: r.uniform(0.4, 0.6), lambda r: 0.95 if r.random() < 0.2 else 0.1, lambda r: r.uniform(0.0, 0.2)]


@pytest.mark.parametrize("name", MAX_STRATEGIES)
def test_max_strategies_recommend_true_max_arm_where_mean_disagrees(name) -> None:
    wins = sum(_simulate(name, SAMPLERS, 200, seed)[0] == 1 for seed in range(10))
    assert wins >= 9, (name, wins)


def test_ucb1_mean_recommends_the_mean_arm() -> None:
    assert all(_simulate("ucb1_mean", SAMPLERS, 200, seed)[0] == 0 for seed in range(5))


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategies_are_deterministic_given_seed(name) -> None:
    assert _simulate(name, SAMPLERS, 60, 3) == _simulate(name, SAMPLERS, 60, 3)


def _table() -> dict:
    rng = np.random.default_rng(0)
    arms = []
    for k, p in enumerate((0.1, 0.3, 0.6, 0.2)):
        succ = (rng.random(200) < p).astype(float)
        sev = round(10 * (0.7 * succ.mean() + 0.3 * 0.5), 2)
        arms.append({"label": f"x@{k}", "attack_name": "x", "epsilon": float(k), "family": "evasion",
                     "exploitability": 0.5, "success": succ.tolist(), "cost_per_sample": 10.0, "true_severity": sev})
    sev = [a["true_severity"] for a in arms]
    return {"arms": arms, "worst_severity": max(sev), "worst_arm": arms[int(np.argmax(sev))]["label"],
            "exhaustive_queries": 4 * 200 * 10.0, "n_pool": 200}


def test_replay_budget_allows_five_pulls_per_arm_and_is_deterministic() -> None:
    t = _table()
    bm = replay_benchmark(t, strategies=["round_robin_max", "threshold_ascent"], seeds=[0, 1], batch_size=32, pulls_per_arm=5)
    assert bm["query_budget"] == 5 * 4 * 32 * 10.0
    rr = [r for r in bm["runs"] if r["strategy"] == "round_robin_max"][0]
    assert min(rr["pulls_per_arm"].values()) >= 5
    again = replay_benchmark(t, strategies=["round_robin_max", "threshold_ascent"], seeds=[0, 1], batch_size=32, pulls_per_arm=5)
    assert [r["q_to_target"] for r in bm["runs"]] == [r["q_to_target"] for r in again["runs"]]
    assert all(0.0 <= r["auc"] <= 1.0 for r in bm["runs"])


def test_censored_runs_charged_full_budget() -> None:
    t = _table()
    r = replay_run(t, make_strategy("round_robin", seed=0), seed=0, batch_size=32, query_budget=1.0)
    assert r["censored"] and r["q_to_target"] == 1.0


def test_anytime_auc() -> None:
    assert anytime_auc([50.0], [1.0], 100.0) == pytest.approx(0.5)
    assert anytime_auc([10.0, 60.0], [0.5, 1.0], 100.0) == pytest.approx(0.5 * 0.5 + 0.4)
