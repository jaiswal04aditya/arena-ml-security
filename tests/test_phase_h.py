"""Phase H tests: replay ablations, PGD adversarial training, ablation registry."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from arena.ablations import ABLATIONS, batch_size, eps_dimension, load_config, severity_weights


def _fake_run(tmp_path):
    rng = np.random.default_rng(0)
    arms = []
    for name, eps, p in (("pgd", 0.1, 0.2), ("pgd", 0.3, 0.7), ("square", 0.1, 0.1), ("square", 0.3, 0.3)):
        succ = (rng.random(100) < p).astype(int).tolist()
        arms.append({"label": f"{name}@{eps}", "attack_name": name, "epsilon": eps, "family": "evasion",
                     "exploitability": 0.6, "success": succ, "cost_per_sample": 5.0,
                     "true_severity": round(10 * (0.7 * np.mean(succ) + 0.18), 2)})
    table = {"arms": arms, "worst_severity": max(a["true_severity"] for a in arms), "worst_arm": "pgd@0.3",
             "exhaustive_queries": 2000.0, "n_pool": 100}
    runs = [{"strategy": s, "seed": k, "q_to_target": 100.0, "censored": False, "auc": a, "recommended": "pgd@0.3",
             "queries": [100.0], "fraction_found": [1.0]} for s, a in (("ucb_max", 0.9), ("round_robin", 0.5)) for k in range(2)]
    unit = {"block": "maxbandit", "seed": 0, "spec": {"modality": "tabular", "dataset": "d", "model": "m"},
            "extra": {"replay_table": table, "maxbandit": {"runs": runs, "query_budget": 4 * 32 * 5.0 * 5, "batch_size": 32,
                                                           "worst_arm": "pgd@0.3", "n_arms": 4}}}
    (tmp_path / "units").mkdir()
    (tmp_path / "units" / "d__m__s0__maxbandit__x.json").write_text(json.dumps(unit), encoding="utf-8")
    return tmp_path


def test_every_ablation_has_a_config() -> None:
    for name in ABLATIONS:
        assert load_config(name)["name"] == name


def test_eps_dimension_and_batch_size_replay(tmp_path) -> None:
    run = _fake_run(tmp_path)
    e = eps_dimension({"source_run": str(run), "seeds": [0, 1]})
    assert set(e.arm_set) == {"attack_x_epsilon", "attack_only_max_eps"} and (e.strategy == "ucb_max").all()
    b = batch_size({"source_run": str(run), "batch_sizes": [8, 32], "seeds": [0]})
    assert set(b.batch_size) == {8, 32} and b.mean_auc.between(0, 1).all()


def test_severity_weights_summary(tmp_path) -> None:
    (tmp_path / "tables").mkdir()
    pd.DataFrame({"scope": ["evasion"] * 2, "weight": ["w_I"] * 2, "kendall_tau": [1.0, 0.8], "top3_overlap": [1.0, 0.67],
                  "n_models": [5, 5]}).to_csv(tmp_path / "tables" / "sensitivity_weights.csv", index=False)
    s = severity_weights({"source_run": str(tmp_path)})
    assert s.min_tau.iloc[0] == 0.8 and s.min_top3_overlap.iloc[0] == 0.67


def test_pgd_batch_stays_in_ball() -> None:
    torch = pytest.importorskip("torch")
    from arena.models.tabular import pgd_batch

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(5, 2))
    bx, by = torch.rand(16, 5), torch.randint(0, 2, (16,))
    adv = pgd_batch(model, torch.nn.CrossEntropyLoss(), bx, by, 0.1, 0.0, 1.0, steps=5)
    assert float((adv - bx).abs().max()) <= 0.1 + 1e-6 and float(adv.min()) >= 0.0 and float(adv.max()) <= 1.0
