"""Phase J tests: generated LaTeX macros and the reproducibility comparison."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_reproducible as cr  # noqa: E402

from arena.paper_assets import hypotheses_table, results_macros  # noqa: E402


def _hyp(tmp_path: Path) -> Path:
    hyp = {"n_units": 3, "hypotheses": [
        {"id": "H5a", "verdict": "REJECT", "verdict_holm": "REJECT", "effect": -0.04, "ci_low": -0.08, "ci_high": -0.01,
         "p_value": 0.99, "n_seeds": 5},
        {"id": "H6", "verdict": "REJECT", "effect": -0.05, "ci_low": -0.3, "ci_high": 0.07, "p_value": 0.9, "n_seeds": 5,
         "secondary": {"pooled_reduction": {"estimate": 0.2, "ci_low": 0.1, "ci_high": 0.3}, "win_rate": 0.6,
                       "mean_per_run_ratio_pilot_statistic": -156.0}},
        {"id": "H8", "verdict": "NOT RUN"}]}
    (tmp_path / "hypotheses.json").write_text(json.dumps(hyp), encoding="utf-8")
    return tmp_path


def test_results_macros_are_valid_latex_names(tmp_path) -> None:
    tex = results_macros(_hyp(tmp_path), tmp_path / "m.tex").read_text(encoding="utf-8")
    names = re.findall(r"\\newcommand\{\\([^}]*)\}", tex)
    assert names and all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    assert r"\newcommand{\hypFiveAVerdict}{REJECT}" in tex and r"\newcommand{\hypSixPilot}{-156}" in tex
    assert r"\newcommand{\hypEightEffect}{--}" in tex


def test_hypotheses_table_has_raw_and_holm(tmp_path) -> None:
    t = hypotheses_table(json.loads((_hyp(tmp_path) / "hypotheses.json").read_text(encoding="utf-8")))
    assert {"verdict", "verdict (Holm)", "p (Holm)"} <= set(t.columns) and len(t) == 3


def test_reproducibility_compare(tmp_path) -> None:
    for run in ("a", "b"):
        (tmp_path / run / "tables").mkdir(parents=True)
        (tmp_path / run / "findings.csv").write_text("x\n1\n", encoding="utf-8")
        (tmp_path / run / "tables" / "t.csv").write_text("y\n2\n", encoding="utf-8")
    assert cr.compare(tmp_path / "a", tmp_path / "b") == []
    (tmp_path / "b" / "tables" / "t.csv").write_text("y\n3\n", encoding="utf-8")
    assert cr.compare(tmp_path / "a", tmp_path / "b") == ["tables/t.csv: differs"]


def test_breakdown_macros_report_the_parts_of_pooled_effects(tmp_path) -> None:
    from arena.experiments import UnitStore

    run = _hyp(tmp_path)
    store = UnitStore(run)
    for ds, rob in (("fashion_mnist", [0.1, 0.8, 0.7]), ("gtsrb", [0.0, 0.0, 0.0])):
        spec = {"modality": "image", "dataset": ds, "model": "resnet18"}
        store.save(UnitStore.key(spec, "fast", 0, "h3"), {
            "spec": spec, "mode": "fast", "seed": 0, "block": "h3", "collect": [{"key": "h3", "seeds": [0], "data": [rob, rob]}]})
    tex = results_macros(run, tmp_path / "m.tex").read_text(encoding="utf-8")
    assert r"\newcommand{\hThreeFashionOblivious}{0.8}" in tex and r"\newcommand{\hThreeGtsrbAdaptive}{0}" in tex


def test_macros_cover_h7_strategies_h8_modalities_and_batch_censoring(tmp_path) -> None:
    (tmp_path / "hypotheses.json").write_text(json.dumps({"hypotheses": [
        {"id": "H7", "verdict": "REJECT", "best_strategy": "ucb_max",
         "per_strategy": {"ucb_max": {"pooled_reduction": -0.03}, "successive_halving_max": {"pooled_reduction": -0.01}}}]}),
        encoding="utf-8")
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "fidelity.csv").write_text(
        "scope,budget_frac,strategy,n_models,kendall_tau,tau_ci_low,tau_ci_high,false_pass_rate\n"
        "all,0.1,ucb1_mean,9,0.6,0.4,0.8,0.5\nimage,0.1,ucb1_mean,4,0.41,-0.1,0.9,0.5\n"
        "image,0.1,round_robin,4,0.99,0.9,1.0,0.5\n", encoding="utf-8")
    (tmp_path / "ablations").mkdir()
    (tmp_path / "ablations" / "batch_size.csv").write_text(
        "modality,batch_size,censored_frac,mean_auc\ntabular,8,0.23,0.95\n", encoding="utf-8")
    tex = results_macros(tmp_path, tmp_path / "m.tex").read_text(encoding="utf-8")
    for name, value in (("hypSevenHalving", "-0.01"), ("fidTenImage", "0.41"), ("fidTenImageLow", "-0.1"),
                        ("ablBatchTabularEight", "0.95"), ("ablCensTabularEight", "0.23")):
        assert f"\\newcommand{{\\{name}}}{{{value}}}" in tex, name


def test_generated_tables_escape_latex_specials(tmp_path) -> None:
    import pandas as pd

    from arena.experiments import write_table

    write_table(pd.DataFrame({"n_runs": [1], "strategy": ["ucb1_mean 95%"]}), tmp_path / "t")
    tex = (tmp_path / "t.tex").read_text(encoding="utf-8")
    assert r"n\_runs" in tex and r"ucb1\_mean 95\%" in tex and not re.search(r"(?<!\\)[_%]", tex)
