"""Phase 7 tests: CI scan exit codes (weak fails, hardened passes)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from arena.cli import app
from arena.scanner import make_ci_demo_artifacts, run_ci_scan

runner = CliRunner()


def test_ci_scan_weak_fails_and_hardened_passes(tmp_path: Path) -> None:
    demo = make_ci_demo_artifacts(tmp_path / "ci_demo")

    weak_res = run_ci_scan(
        model_path=demo["weak_model"],
        data_path=demo["data"],
        fail_on="high",
        out_dir=tmp_path / "scan_weak",
        epsilons=[0.35],
        attacks=["fgsm", "pgd"],
    )
    hard_res = run_ci_scan(
        model_path=demo["hardened_model"],
        data_path=demo["data"],
        fail_on="high",
        out_dir=tmp_path / "scan_hard",
        epsilons=[0.15],
        attacks=["square", "corruption_suite"],
    )
    assert weak_res["max_severity"] > hard_res["max_severity"]
    assert Path(weak_res["report"]["sarif"]).exists()
    assert Path(hard_res["report"]["pdf"]).exists()

    # Check CLI exit code: weak fails --fail-on high, hardened passes --fail-on high
    cli_fail = runner.invoke(
        app,
        [
            "scan",
            "--model", demo["weak_model"],
            "--data", demo["data"],
            "--fail-on", "high",
            "--out", str(tmp_path / "cli_weak"),
        ],
    )
    assert cli_fail.exit_code != 0

    cli_pass = runner.invoke(
        app,
        [
            "scan",
            "--model", demo["hardened_model"],
            "--data", demo["data"],
            "--fail-on", "high",
            "--out", str(tmp_path / "cli_hard"),
        ],
    )
    assert cli_pass.exit_code == 0


def test_ci_scan_without_any_runnable_attack_fails_closed(tmp_path: Path) -> None:
    demo = make_ci_demo_artifacts(tmp_path / "ci_demo")
    kw = {"model_path": demo["hardened_model"], "data_path": demo["data"], "attacks": ["fgsm", "pgd"]}  # a forest has no gradients
    res = run_ci_scan(**kw, out_dir=tmp_path / "a", fail_on="high")
    assert res["n_attacks_run"] == 0 and not res["passed"]
    assert run_ci_scan(**kw, out_dir=tmp_path / "b", fail_on="none")["passed"]  # "none" still means report only
