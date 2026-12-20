"""Phase I tests: user-study kit build and analysis refuse fake data and watermark demos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import user_study_analyse as ua  # noqa: E402
import user_study_build as ub  # noqa: E402


def _run(tmp_path, source="openml-adult"):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        fam = ["evasion", "corruption", "shift", "poisoning"][i % 4]
        sev = float(rng.uniform(0.5, 9.5))
        rows.append({"modality": ["tabular", "image", "text"][i % 3], "dataset": "adult", "model": "mlp", "seed": 0,
                     "status": "ok", "family": fam, "attack_name": "pgd", "access": "white-box", "epsilon": 0.1,
                     "severity_score": sev, "severity_band": "low" if sev < 4 else "medium" if sev < 7 else "high",
                     "impact": 0.5, "k_score": 0.3, "c_score": 0.8, "v_score": 0.85, "clean_metric": 0.9,
                     "robust_metric": 0.4, "attack_success_rate": 0.5})
    pd.DataFrame(rows).to_csv(tmp_path / "findings.csv", index=False)
    pd.DataFrame([{"dataset": "adult", "model": "mlp", "seed": 0, "primary_metric": "accuracy", "source": source}]).to_csv(
        tmp_path / "runs.csv", index=False)
    return tmp_path


def test_build_spans_strata_and_hides_scores(tmp_path) -> None:
    items = ub.build(_run(tmp_path), tmp_path / "kit", n=20, seed=0)
    assert len(items) == 20 and items.family.nunique() == 4 and items.severity_band.nunique() >= 2
    form = (tmp_path / "kit" / "form_items.csv").read_text(encoding="utf-8")
    assert "severity" not in form.lower() or "most severe" in form.lower()
    assert all(f"{x:.2f}" not in form for x in items.severity_score)
    key = json.loads((tmp_path / "kit" / "KEY_hidden.json").read_text(encoding="utf-8"))
    assert len(key["items"]) == 20


def test_build_refuses_synthetic_runs(tmp_path) -> None:
    with pytest.raises(SystemExit):
        ub.build(_run(tmp_path, source="synthetic"), tmp_path / "kit", n=10)


def test_analyse_refuses_placeholder_and_watermarks_demo(tmp_path) -> None:
    ub.build(_run(tmp_path), tmp_path / "kit", n=10, seed=0)
    key_path = tmp_path / "kit" / "KEY_hidden.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    fake = ua.demo_responses(key, n_participants=4)
    fake.to_csv(tmp_path / "resp.csv", index=False)
    with pytest.raises(SystemExit):
        ua.main(["--responses", str(tmp_path / "resp.csv"), "--key", str(key_path), "--out", str(tmp_path / "a")])
    ua.main(["--demo", "--key", str(key_path), "--out", str(tmp_path / "a")])
    res = json.loads((tmp_path / "a" / "demo" / "DEMO_NOT_REAL_user_study_results.json").read_text(encoding="utf-8"))
    assert res["WATERMARK"] == "DEMO - NOT REAL DATA"


def test_kendalls_w_perfect_agreement() -> None:
    w = ua.kendalls_w(np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]))
    assert w["kendalls_w"] == pytest.approx(1.0)
