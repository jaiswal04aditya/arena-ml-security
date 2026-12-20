"""Phase F tests: Holm correction, bootstrap CIs, data sufficiency, H6 secondary statistics."""

from __future__ import annotations

import numpy as np
import pytest

from arena.scoring.sensitivity import (
    bootstrap_p,
    decide,
    h6_secondary,
    hierarchical_bootstrap,
    holm,
)

# Pilot H6 table (outputs/smoke_adult/bandit_benchmark.csv): 3 targets x 5 bandit seeds.
Q_UCB = np.array([36892, 14990, 43340, 6852, 56000, 4486, 4508, 2219, 8028, 20452, 9928, 6890, 56000, 1080, 4852], float)
Q_RR = np.array([37270, 56000, 7896, 8022, 30118, 4554, 7127, 7229, 1829, 3101, 51276, 43750, 24, 46218, 56000], float)
TARGET = np.repeat([0, 1, 2], 5)


def test_holm_known_example() -> None:
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert out["d"]["p_adj"] == pytest.approx(0.02) and out["a"]["p_adj"] == pytest.approx(0.03)
    assert out["c"]["p_adj"] == pytest.approx(0.06) and out["b"]["p_adj"] == pytest.approx(0.06)
    assert [out[k]["reject_null"] for k in "dacb"] == [True, True, False, False]


def test_holm_ignores_nan() -> None:
    out = holm({"a": 0.01, "b": float("nan")})
    assert out["a"]["p_adj"] == pytest.approx(0.01) and not out["b"]["reject_null"]


def test_zero_width_ci_impossible_with_three_varying_seeds() -> None:
    r = np.random.default_rng(1)
    groups = {"x": [r.binomial(1, p, 100) for p in (0.3, 0.5, 0.7)]}
    ci = hierarchical_bootstrap(groups, lambda m: m["x"], n_boot=500)
    assert ci["ci_high"] - ci["ci_low"] > 0


def test_insufficient_data_below_three_seeds() -> None:
    assert decide({"ci_low": 1.0, "ci_high": 2.0}, 0.0, ">", n_seeds=2) == "INSUFFICIENT DATA"


def test_bootstrap_p() -> None:
    assert bootstrap_p(np.array([0.1, 0.2, 0.9, 1.0]), 0.5, ">") == 0.5
    assert bootstrap_p(np.array([0.1, 0.2, 0.9, 1.0]), 0.15, "<") == 0.75


def test_h6_secondary_reproduces_pilot_numbers() -> None:
    sec = h6_secondary(Q_UCB, Q_RR, TARGET)
    assert sec["mean_per_run_ratio_pilot_statistic"] == pytest.approx(-156.0776, abs=1e-3)
    assert sec["pooled_reduction"]["estimate"] == pytest.approx(0.2328, abs=1e-3)
    assert sec["win_rate"] == pytest.approx(10 / 15, abs=1e-4)
    assert sec["label"] == "secondary (post hoc)" and sec["pooled_reduction"]["unit"].startswith("clusters")
