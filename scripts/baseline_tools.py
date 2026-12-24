"""Compare ARENA with existing ML-security tools on the same models (Phase G).

Tools
  * ARENA: the constrained test-time + poisoning portfolio (evaluate_attack_portfolio).
  * ART-only: a plain script with ART's (Adversarial Robustness Toolbox) library DEFAULTS, no search
    and no domain constraints: FastGradientMethod (eps 0.3) and ProjectedGradientDescent (eps 0.3,
    eps_step 0.1, 100 iterations) where a differentiable model exists, SquareAttack (eps 0.3) and
    HopSkipJump (defaults) for every tabular model through a black-box wrapper. ART has no text attacks.
  * Giskard scan (tabular and text) and Microsoft Counterfit: run in an ISOLATED venv
    (.venv-baselines) because Giskard downgrades scipy and Counterfit pins old Flask; if a tool cannot
    be installed or run, its rows say "not run: <reason>".

Compared on the same models: threat families covered, findings, constraint-valid findings (ARENA's
own `check_tabular_validity`, G3), worst ML-Severity, queries, wall-clock seconds, and whether the
output is CI-usable (non-zero exit code on findings and/or SARIF).

The ART rows here are context only, NOT a fair comparison: epsilon, samples and query budgets differ from
ARENA's and a finding counts as valid only if every row is. `arena/constraint_study.py` compares ART and
ARENA row by row on equal terms, and the paper cites that study instead.

DECISIONS
* "ART defaults" is taken literally: eps = 0.3 in raw feature units, clip values = the training
  min/max. That is what a user gets without writing constraint code; the point of G3 is to count how
  many of those adversarial rows are impossible inputs (fractional one-hot columns, non-integer counts,
  changed immutable attributes).
* ART findings are scored with ARENA's severity formula and the matching attack's K/C/V, so the
  "worst severity" column is comparable; Giskard reports its own major/medium/minor levels, which are
  not converted (shown as n/a with the counts).

Usage: python scripts/baseline_tools.py [--out outputs/paper_v2/baselines] [--n 100]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from arena.attacks import AttackResult, get_attack
from arena.core.config import DataConfig, ModelConfig
from arena.data import load_dataset, select_attack_subset
from arena.experiments import attacks_for, epsilons_for, write_table
from arena.models import train_model
from arena.scanner import evaluate_attack_portfolio
from arena.scoring import compute_severity

ISOLATED = Path(".venv-baselines/Scripts/python.exe")
MODELS = [("tabular", "adult", "logreg"), ("tabular", "adult", "xgboost"), ("tabular", "adult", "mlp"),
          ("text", "imdb", "tfidf_logreg")]


def _setup(mod: str, ds_name: str, model: str):
    n_tr = 20000 if mod == "tabular" else 5000
    ds = load_dataset(DataConfig(name=ds_name, modality=mod, source="real", max_train_samples=n_tr,
                                 max_test_samples=1000 if mod == "tabular" else 500), seed=0)
    t = train_model(ds, ModelConfig(name=model, epochs=20, learning_rate=1e-3, batch_size=128, hidden_dims=[128, 64],
                                    n_estimators=200, max_depth=6), seed=0)
    return ds, t


def run_arena(ds, t, n: int) -> dict:
    t0, q0 = time.perf_counter(), t.query_counter.total_queries
    fs = []
    for a in attacks_for(ds.modality.value):
        fs += evaluate_attack_portfolio(t, ds, attacks=[a], epsilons=epsilons_for(a, ds.modality.value, "fast"),
                                        max_queries=100 * n, seed=0, n_samples=n if not a.startswith("ta_") else 20)
    ok = [f for f in fs if f["status"] == "ok"]
    return {"tool": "ARENA", "status": "ok", "families": sorted({f["family"] for f in ok}), "n_findings": len(ok),
            "n_constraint_valid": sum(bool(f.get("constraint_valid", True)) for f in ok),
            "worst_severity": max((f["severity_score"] for f in ok), default=0.0),
            "worst_evasion_severity": max((f["severity_score"] for f in ok if f["family"] == "evasion"), default=0.0),
            "queries": t.query_counter.total_queries - q0, "seconds": round(time.perf_counter() - t0, 1),
            "ci_usable": "yes: exit code (arena scan --fail-on) + SARIF 2.1.0"}


def run_art(ds, t, n: int) -> dict:
    if ds.modality.value != "tabular":
        return {"tool": "ART-only", "status": "not run: ART has no text attacks", "families": []}
    from art.attacks.evasion import (
        FastGradientMethod,
        HopSkipJump,
        ProjectedGradientDescent,
        SquareAttack,
    )
    from art.estimators.classification import BlackBoxClassifierNeuralNetwork, PyTorchClassifier

    X, y, _ = select_attack_subset(t, ds.X_test, ds.y_test, max_samples=n, seed=0)
    X = np.asarray(X, np.float32)
    lo, hi = float(ds.X_train.min()), float(ds.X_train.max())
    t0, q0 = time.perf_counter(), t.query_counter.total_queries
    # ART's SquareAttack needs the neural-network mixin; this is ART's own black-box wrapper for that.
    bb = BlackBoxClassifierNeuralNetwork(lambda x: t.predict_proba(x), input_shape=X.shape[1:], nb_classes=2,
                                         clip_values=(lo, hi))
    attacks = [("square", SquareAttack(bb, verbose=False)), ("hopskipjump", HopSkipJump(bb, verbose=False))]
    if t.metadata.get("family") == "pytorch":  # ART's white-box wrappers need an nn.Module, not our sklearn pipeline
        import torch

        pc = PyTorchClassifier(t.raw_model, loss=torch.nn.CrossEntropyLoss(), input_shape=X.shape[1:], nb_classes=2,
                               clip_values=(lo, hi))
        attacks = [("fgsm", FastGradientMethod(pc)), ("pgd", ProjectedGradientDescent(pc, verbose=False))] + attacks
    found, skipped = [], []
    for name, atk in attacks:
        try:
            X_adv = atk.generate(X).astype(np.float64)
        except Exception as exc:  # noqa: BLE001 - e.g. ART SquareAttack accepts image-shaped input only
            skipped.append(f"{name}: {str(exc)[:120]}")
            continue
        pred = t.predict(X_adv)
        valid = ds.constraints.check_tabular_validity(X_adv, X)
        res = AttackResult(name, "evasion", get_attack(name).access, "tabular", "ok", epsilon=0.3, clean_metric=1.0,
                           robust_metric=float((pred == y).mean()), attack_success_rate=float((pred != y).mean()))
        per_row_valid = [ds.constraints.check_tabular_validity(X_adv[i:i + 1], X[i:i + 1])["valid"] for i in range(len(X))]
        found.append({"attack": name, "severity": compute_severity(res).score, "asr": res.attack_success_rate,
                      "valid_rows": int(np.sum(per_row_valid)), "rows": len(X),
                      "successful_valid_rows": int(np.sum(np.asarray(per_row_valid) & (pred != y))),
                      "violations": valid["violations"]})
    if not found:
        return {"tool": "ART-only", "status": "not run: " + "; ".join(skipped), "families": []}
    return {"tool": "ART-only", "status": "ok" + (f" (not applicable: {'; '.join(skipped)})" if skipped else ""),
            "families": ["evasion"], "n_findings": len(found),
            "n_constraint_valid": sum(f["valid_rows"] == f["rows"] for f in found),
            "worst_severity": max(f["severity"] for f in found),
            "worst_evasion_severity": max(f["severity"] for f in found),
            "worst_valid_success_rate": max(f["successful_valid_rows"] / f["rows"] for f in found),
            "queries": t.query_counter.total_queries - q0,
            "seconds": round(time.perf_counter() - t0, 1), "detail": found,
            "ci_usable": "no: library API (no exit code, no SARIF)"}


def run_isolated(tool: str, ds, t, workdir: Path) -> dict:
    """Giskard/Counterfit run in .venv-baselines through scripts/_baseline_runner.py."""
    if not ISOLATED.exists():
        return {"tool": tool, "status": "not run: isolated venv .venv-baselines missing", "families": []}
    probe = subprocess.run([str(ISOLATED), "-c", "import counterfit.core" if tool == "counterfit" else "import giskard"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        log = workdir.parents[1] / f"install_{tool}.log"
        text = log.read_text(encoding="utf-8", errors="ignore").splitlines() if log.exists() else []
        pins = [ln.strip().replace("Collecting ", "") for ln in text if ln.strip().startswith(("Collecting numpy==", "Collecting h5py=="))]
        cause = [ln.strip().replace("error: ", "") for ln in text if "Visual C++" in ln or "requires-python" in ln.lower()]
        why = ["; ".join(dict.fromkeys(pins + cause))] if (pins or cause) else []
        return {"tool": tool, "families": [],
                "status": f"not installable on Python {sys.version_info.major}.{sys.version_info.minor}: "
                          + (why[-1][:200] if why else (probe.stderr.strip().splitlines() or ["import failed"])[-1][:200])}
    workdir.mkdir(parents=True, exist_ok=True)
    if not hasattr(t, "raw_model") or t.metadata.get("family") == "pytorch":
        return {"tool": tool, "status": "not run: model is a PyTorch module (runner loads sklearn/xgboost pickles)",
                "families": []}
    joblib.dump(t.raw_model, workdir / "model.joblib")
    cols = ds.feature_names or [f"f{i}" for i in range(np.shape(ds.X_test)[1])] if ds.modality.value == "tabular" else ["text"]
    df = pd.DataFrame(ds.X_test, columns=cols) if ds.modality.value == "tabular" else pd.DataFrame({"text": list(ds.X_test)})
    df["label"] = ds.y_test
    df.head(500).to_csv(workdir / "data.csv", index=False)
    t0 = time.perf_counter()
    p = subprocess.run([str(ISOLATED), "scripts/_baseline_runner.py", tool, str(workdir), ds.modality.value],
                       capture_output=True, text=True, timeout=3600)
    try:
        out = json.loads((workdir / "result.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-1:] or ["no output"]
        out = {"status": f"not run: {tail[0][:200]}"}
    out.update(tool=tool, seconds=round(time.perf_counter() - t0, 1))
    out.setdefault("families", [])
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/paper_v2/baselines"))
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args(argv)
    rows = []
    for mod, ds_name, model in MODELS:
        ds, t = _setup(mod, ds_name, model)
        for tool, fn in (("ARENA", lambda: run_arena(ds, t, a.n)), ("ART-only", lambda: run_art(ds, t, a.n)),
                         ("giskard", lambda: run_isolated("giskard", ds, t, a.out / "work" / f"{ds_name}_{model}_giskard")),
                         ("counterfit", lambda: run_isolated("counterfit", ds, t, a.out / "work" / f"{ds_name}_{model}_counterfit"))):
            try:
                r = fn()
            except Exception as exc:  # noqa: BLE001 - a failing tool is a result, not a crash
                r = {"tool": tool, "status": f"not run: {type(exc).__name__}: {str(exc)[:200]}", "families": []}
            r.update(modality=mod, dataset=ds_name, model=model)
            rows.append(r)
            print(f"[{r['tool']}] {ds_name}/{model}: {r['status']}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "baselines_raw.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    df = pd.DataFrame(rows)
    df["families"] = df.families.apply(lambda f: ", ".join(f) if isinstance(f, list) else f)
    cols = [c for c in ("tool", "dataset", "model", "status", "families", "n_findings", "n_constraint_valid",
                        "worst_severity", "worst_evasion_severity", "worst_valid_success_rate", "queries", "seconds",
                        "ci_usable") if c in df]
    write_table(df[cols], a.out / "tool_comparison", "%.2f")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
