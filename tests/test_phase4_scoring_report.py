"""Phase 4 tests: ML-Severity formula, zero-guard, sensitivity analysis, Trade-Off Index, reports."""

from __future__ import annotations

from pathlib import Path

import pytest

from arena.attacks.base import OWASP_ML01_EVASION, OWASP_ML02_POISONING, AttackResult
from arena.report import generate_full_report
from arena.scoring import (
    bootstrap_ci,
    compute_severity,
    compute_tradeoff_index,
    score_to_band,
    severity_sensitivity_analysis,
)


def test_severity_formula_bands_and_zero_guard() -> None:
    res = AttackResult(
        attack_name="fgsm",
        family="evasion",
        access="white-box",
        modality="tabular",
        status="ok",
        epsilon=0.1,
        owasp_id=OWASP_ML01_EVASION,
        clean_metric=0.80,
        robust_metric=0.20,  # I = 0.75
        attack_success_rate=0.75,
    )
    sev = compute_severity(res, k_score=0.5, c_score=0.5, v_score=0.5)
    # S = 10 * (0.7*0.75 + 0.3*0.5) = 6.75 -> medium
    assert sev.score == pytest.approx(6.75, abs=0.01)
    assert sev.band == "medium"
    assert sev.owasp_id == OWASP_ML01_EVASION

    # Zero clean metric guard
    res_zero = AttackResult(
        attack_name="fgsm",
        family="evasion",
        access="white-box",
        modality="tabular",
        status="ok",
        owasp_id=OWASP_ML01_EVASION,
        clean_metric=0.0,
        robust_metric=0.0,
    )
    sev_z = compute_severity(res_zero)
    assert sev_z.clean_zero_guarded is True
    assert sev_z.impact == 0.0

    # Backdoor uses ASR directly
    res_bd = AttackResult(
        attack_name="backdoor",
        family="poisoning",
        access="data",
        modality="image",
        status="ok",
        owasp_id=OWASP_ML02_POISONING,
        clean_metric=0.90,
        robust_metric=0.10,
        attack_success_rate=0.95,
    )
    sev_bd = compute_severity(res_bd, k_score=0.8, c_score=0.8, v_score=0.8)
    assert sev_bd.metric_basis == "backdoor_asr"
    assert sev_bd.band == "critical"
    assert score_to_band(9.2) == "critical"
    assert score_to_band(7.5) == "high"
    assert score_to_band(4.5) == "medium"
    assert score_to_band(1.5) == "low"


def test_tradeoff_index_and_sensitivity_and_bootstrap() -> None:
    to = compute_tradeoff_index(ca_base=0.90, ca_def=0.898, ra_base=0.40, ra_def=0.70)
    assert to.denominator_floored is True
    assert to.tradeoff_index == pytest.approx(0.30 / 0.005, abs=0.1)

    r1 = compute_severity(AttackResult("a", "evasion", "black-box", "tabular", "ok", clean_metric=0.9, robust_metric=0.2), k_score=0.9, c_score=0.9, v_score=0.9)
    r2 = compute_severity(AttackResult("b", "evasion", "white-box", "tabular", "ok", clean_metric=0.9, robust_metric=0.6), k_score=0.3, c_score=0.3, v_score=0.3)
    r3 = compute_severity(AttackResult("c", "corruption", "environmental", "tabular", "ok", clean_metric=0.9, robust_metric=0.8), k_score=1.0, c_score=1.0, v_score=0.4)
    sens = severity_sensitivity_analysis([r1, r2, r3], labels=["a", "b", "c"], delta=0.1)
    assert -1.0 <= sens["kendall_tau_plus"] <= 1.0
    assert -1.0 <= sens["kendall_tau_minus"] <= 1.0

    ci = bootstrap_ci([0.80, 0.82, 0.84], unit="seeds", n_boot=200)
    assert ci["unit"] == "seeds"
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]


def test_full_report_outputs_all_formats(tmp_path: Path) -> None:
    findings = [
        {
            "attack_name": "fgsm",
            "family": "evasion",
            "access": "white-box",
            "epsilon": 0.15,
            "status": "ok",
            "reason": "",
            "clean_metric": 0.85,
            "robust_metric": 0.30,
            "attack_success_rate": 0.65,
            "queries_used": 100,
            "elapsed_seconds": 0.1,
            "constraint_valid": True,
            "owasp_id": OWASP_ML01_EVASION,
            "severity_score": 7.12,
            "severity_band": "high",
            "impact": 0.647,
            "exploitability": 0.70,
            "k_score": 0.30,
            "c_score": 0.95,
            "v_score": 0.85,
        },
        {
            "attack_name": "textfooler",
            "family": "evasion",
            "access": "black-box",
            "epsilon": None,
            "status": "not_applicable",
            "reason": "text only",
            "owasp_id": OWASP_ML01_EVASION,
            "severity_score": 0.0,
            "severity_band": "none",
        },
    ]
    rep = generate_full_report(
        out_dir=tmp_path / "rep",
        model_name="logreg",
        dataset_name="adult",
        modality="tabular",
        primary_metric="accuracy",
        clean_metric=0.85,
        config_hash="deadbeef",
        findings=findings,
    )
    for key in ("json", "sarif", "html", "pdf"):
        assert Path(rep[key]).exists(), f"Missing {key} report"
        assert Path(rep[key]).stat().st_size > 100
