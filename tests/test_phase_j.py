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
