"""Phase H ablations: `arena ablate <name>` with configs in configs/ablations/<name>.yaml.

  eps_dimension    bandit arms (attack, epsilon) vs attack-only arms (each attack at its largest
                   epsilon), replayed on the Phase D replay tables.
  selfplay_rounds  self-play with 1, 2 and 3 adaptive rounds (arena/search/selfplay.py).
  at_method        FGSM-RS vs multi-step PGD adversarial training (image ResNet-18, tabular MLP): clean
                   accuracy, its drop (the H2 quantity) and PGD robust accuracy.
  batch_size       pull batch size 8 / 32 / 128 for the best max-bandit strategy (replay).
  severity_weights the Phase C4 weight sensitivity, summarised per weight and scope.

Every ablation writes <out>/<name>.csv and .tex (default out: outputs/paper_v2/ablations).

DECISIONS
* Replay-based ablations reuse the stored maxbandit units of `source_run`, so they cost seconds and
  share the ground truth of Phase D. "Best strategy" = highest mean anytime AUC in that run (the same
  rule H8 pre-registers).
* eps_dimension: without the epsilon dimension the attacker cannot choose a budget, so each attack is
  run at the largest epsilon of its grid; the target is still 95% of the FULL grid's worst case, so
  an arm set that cannot reach it is censored at the budget (that is the cost of dropping the dimension).
* at_method: PGD-AT uses 7 steps of 2.5 eps / 7 (Madry et al., 2018) at the same epsilon and schedule as
  FGSM-RS (Wong et al., 2020); evaluation PGD at 8/255 (image) or 0.3 sigma (tabular), 20 steps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from arena.experiments import maxbandit_runs, write_table
from arena.search.bandit import anytime_auc, make_strategy, replay_run

ABLATIONS = ("eps_dimension", "selfplay_rounds", "at_method", "batch_size", "severity_weights")


def load_config(name: str, config_dir: str | Path = "configs/ablations") -> dict[str, Any]:
    p = Path(config_dir) / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"No ablation config {p}; available: {', '.join(ABLATIONS)}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _maxbandit_units(run: Path) -> list[dict[str, Any]]:
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "units").glob("*__maxbandit__*.json"))]
    if not units:
        raise FileNotFoundError(f"No maxbandit units in {run}/units: run `arena reproduce --paper` first.")
    return units


def best_strategy(units: list[dict[str, Any]]) -> str:
    runs = maxbandit_runs(units)
    return str(runs.groupby("strategy").auc.mean().idxmax())


def _replay(table: dict, strategy: str, seed: int, batch: int, budget: float, worst: float) -> dict:
    t = dict(table, worst_severity=worst)
    mean_pull = np.mean([a["cost_per_sample"] * min(batch, len(a["success"])) for a in t["arms"]])
    r = replay_run(t, make_strategy(strategy, seed=seed, horizon=int(budget // mean_pull)), seed=seed,
                   batch_size=batch, query_budget=budget)
    return {"q_frac": r["q_to_target"] / budget, "censored": r["censored"],
            "auc": anytime_auc(r["queries"], r["fraction_found"], budget),
            "final_fraction": r["fraction_found"][-1] if r["fraction_found"] else 0.0}


def eps_dimension(cfg: dict) -> pd.DataFrame:
    units = _maxbandit_units(Path(cfg["source_run"]))
    strat = best_strategy(units) if cfg.get("strategy", "auto") == "auto" else cfg["strategy"]
    rows = []
    for u in units:
        table, bm = u["extra"]["replay_table"], u["extra"]["maxbandit"]
        batch = bm["batch_size"]
        top = {}
        for a in table["arms"]:
            if a["attack_name"] not in top or a["epsilon"] > top[a["attack_name"]]["epsilon"]:
                top[a["attack_name"]] = a
        variants = {"attack_x_epsilon": table, "attack_only_max_eps": dict(table, arms=list(top.values()))}
        for v, t in variants.items():
            for s in cfg.get("seeds", [0, 1, 2, 3, 4]):
                rows.append({"dataset": u["spec"]["dataset"], "model": u["spec"]["model"], "modality": u["spec"]["modality"],
                             "arm_set": v, "n_arms": len(t["arms"]), "strategy": strat, "seed": s,
                             **_replay(t, strat, s, batch, bm["query_budget"], table["worst_severity"])})
    return _summarise(pd.DataFrame(rows), ["modality", "arm_set", "strategy"])


def batch_size(cfg: dict) -> pd.DataFrame:
    units = _maxbandit_units(Path(cfg["source_run"]))
    strat = best_strategy(units) if cfg.get("strategy", "auto") == "auto" else cfg["strategy"]
    rows = []
    for u in units:
        table, bm = u["extra"]["replay_table"], u["extra"]["maxbandit"]
        for b in cfg.get("batch_sizes", [8, 32, 128]):
            for s in cfg.get("seeds", [0, 1, 2, 3, 4]):
                rows.append({"dataset": u["spec"]["dataset"], "model": u["spec"]["model"], "modality": u["spec"]["modality"],
                             "batch_size": b, "strategy": strat, "seed": s,
                             **_replay(table, strat, s, b, bm["query_budget"], table["worst_severity"])})
    return _summarise(pd.DataFrame(rows), ["modality", "batch_size", "strategy"])


def _summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.groupby(keys).agg(n_runs=("seed", "size"), median_q_frac=("q_frac", "median"),
                                censored_frac=("censored", "mean"), mean_auc=("auc", "mean"),
                                mean_final_fraction=("final_fraction", "mean")).reset_index()


def _target(spec: dict, seed: int, mode: str = "fast"):
    from arena.experiments import _Ctx, matrix

    s = next(x for x in matrix(mode) if all(x[k] == spec[k] for k in ("modality", "dataset", "model")))
    return _Ctx(s, seed, mode, 100, "cpu", "real")


def selfplay_rounds(cfg: dict) -> pd.DataFrame:
    from arena.search.selfplay import run_selfplay_arena

    rows = []
    for spec in cfg["targets"]:
        eps = 8 / 255 if spec["modality"] == "image" else 0.3
        for seed in cfg.get("seeds", [0, 1, 2]):
            c = _target(spec, seed)
            for r in cfg.get("rounds", [1, 2, 3]):
                out = run_selfplay_arena(c.target, c.ds, rounds=r, epsilon=eps, seed=seed)
                last = [x for x in out["records"] if x["round_num"] == r]
                adaptive = [x for x in last if x["adaptive"]] or last
                rows.append({"modality": spec["modality"], "dataset": spec["dataset"], "model": spec["model"], "seed": seed,
                             "rounds": r, "final_defence": last[0]["defence_name"],
                             "final_severity": max(x["severity_score"] for x in adaptive),
                             "final_robust_metric": min(x["robust_metric"] for x in adaptive)})
    df = pd.DataFrame(rows)
    return df.groupby(["modality", "dataset", "model", "rounds", "final_defence"]).agg(
        n_seeds=("seed", "nunique"), final_severity=("final_severity", "mean"), severity_std=("final_severity", "std"),
        final_robust_metric=("final_robust_metric", "mean")).reset_index()


def at_method(cfg: dict) -> pd.DataFrame:
    from arena.attacks import AttackBudget, get_attack
    from arena.defences import AdversarialTrainingDefence

    rows = []
    for spec in cfg["targets"]:
        img = spec["modality"] == "image"
        train_eps, eval_eps = (8 / 255, 8 / 255) if img else (0.1, 0.3)
        for seed in cfg.get("seeds", [0, 1, 2]):
            c = _target(spec, seed)
            X, y = c.pool
            base_acc = float((c.target.predict(c.ds.X_test) == c.ds.y_test).mean())
            for method in cfg.get("methods", ["fgsm_rs", "pgd"]):
                at = AdversarialTrainingDefence(epsilon=train_eps, method=method).apply(c.target, c.ds, seed=seed)
                acc = float((at.predict(c.ds.X_test) == c.ds.y_test).mean())
                ra = get_attack("pgd").run(at, c.ds, AttackBudget(epsilon=eval_eps, steps=20, max_queries=10**9, seed=seed,
                                                                 n_samples=len(y)), X_eval=X, y_eval=y).robust_metric
                rows.append({"modality": spec["modality"], "dataset": spec["dataset"], "model": spec["model"], "seed": seed,
                             "method": method, "clean_accuracy": acc, "clean_drop": base_acc - acc, "pgd_robust_accuracy": ra})
    df = pd.DataFrame(rows)
    return df.groupby(["modality", "dataset", "model", "method"]).agg(
        n_seeds=("seed", "nunique"), clean_accuracy=("clean_accuracy", "mean"), clean_drop=("clean_drop", "mean"),
        clean_drop_std=("clean_drop", "std"), pgd_robust_accuracy=("pgd_robust_accuracy", "mean")).reset_index()


def severity_weights(cfg: dict) -> pd.DataFrame:
    p = Path(cfg["source_run"]) / "tables" / "sensitivity_weights.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `arena reproduce --paper` first (Phase C4 writes it).")
    s = pd.read_csv(p)
    return s.groupby(["scope", "weight"]).agg(min_tau=("kendall_tau", "min"), mean_tau=("kendall_tau", "mean"),
                                              min_top3_overlap=("top3_overlap", "min"), n_models=("n_models", "max")).reset_index()


def run_ablation(name: str, out_dir: str | Path = "outputs/paper_v2/ablations", config_dir: str | Path = "configs/ablations") -> pd.DataFrame:
    if name not in ABLATIONS:
        raise ValueError(f"Unknown ablation '{name}'. Available: {', '.join(ABLATIONS)}")
    cfg = load_config(name, config_dir)
    df = globals()[name](cfg)
    write_table(df, Path(out_dir) / name, "%.4f")
    return df
