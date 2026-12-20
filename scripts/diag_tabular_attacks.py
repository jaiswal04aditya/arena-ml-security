"""Diagnose tabular evasion under constraint projection (Phase A1, problem P6c).

For adult/logreg and adult/mlp, per attack and epsilon, prints: mutable features, features the
attack actually changed, mean L-inf (sigma units) and L2 after projection, the fraction of
samples whose perturbation the projection fully undid, and success before vs after projection.

The final (non-relaxed) call to `_project` is intercepted, so "before" is the attack's raw
iterate and "after" is what the model is scored on. Output: CSV + text report in
outputs/paper_v2/diagnostics/.

Usage: python scripts/diag_tabular_attacks.py [--out DIR] [--n 100] [--seed 0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from arena.attacks import AttackBudget, get_attack
from arena.attacks.evasion import blackbox, whitebox
from arena.core.config import DataConfig, ModelConfig, set_global_seed
from arena.data import load_dataset, select_attack_subset
from arena.models import train_model

EPS = [0.05, 0.1, 0.3, 0.5, 1.0]
ATTACKS = ["fgsm", "pgd", "square"]


def _hook():
    """Record (raw, projected) for every final projection call."""
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    orig = whitebox._project

    def wrapped(target, X_adv, X_orig, relaxed=False):
        out = orig(target, X_adv, X_orig, relaxed=relaxed)
        if not relaxed:
            calls.append((np.asarray(X_adv, float).copy(), np.asarray(out[0], float).copy()))
        return out

    whitebox._project = wrapped
    blackbox._project = wrapped
    return calls


def diagnose(n: int = 100, seed: int = 0) -> pd.DataFrame:
    ds = load_dataset(DataConfig(name="adult", modality="tabular", source="real",
                                 max_train_samples=4000, max_test_samples=1000), seed=seed)
    c = ds.constraints
    sigma = np.where(ds.preprocessor.scale_ < 1e-8, 1.0, ds.preprocessor.scale_)
    n_feat = ds.X_train.shape[1]
    onehot = {i for g in c.categorical_groups for i in g}
    mutable = [i for i in range(n_feat) if i not in set(c.immutable_indices)]
    calls = _hook()
    rows = []
    for m in ("logreg", "mlp"):
        set_global_seed(seed)
        t = train_model(ds, ModelConfig(name=m, epochs=20, learning_rate=1e-3, batch_size=128,
                                        hidden_dims=[128, 64]), seed=seed)
        X, y, _ = select_attack_subset(t, ds.X_test, ds.y_test, max_samples=n, seed=seed)
        for a in ATTACKS:
            for e in EPS:
                calls.clear()
                r = get_attack(a).run(t, ds, AttackBudget(epsilon=e, steps=20, max_queries=200 * len(y),
                                                          seed=seed, n_samples=len(y)), X_eval=X, y_eval=y)
                raw, proj = calls[-1]
                d_raw, d_proj = (raw - X) / sigma, (proj - X) / sigma
                changed = np.abs(proj - X) > 1e-9
                undone = (np.abs(raw - X).max(1) > 1e-9) & ~changed.any(1)
                rows.append({
                    "model": m, "attack": a, "eps_sigma": e, "n_samples": len(y),
                    "n_features": n_feat, "n_mutable": len(mutable),
                    "n_mutable_numeric": len([i for i in mutable if i not in onehot]),
                    "n_features_changed": int(changed.any(0).sum()),
                    "n_onehot_changed": int(changed[:, sorted(onehot)].any(0).sum()),
                    "linf_raw_sigma": float(np.abs(d_raw).max(1).mean()),
                    "linf_proj_sigma": float(np.abs(d_proj).max(1).mean()),
                    "l2_proj_sigma": float(np.linalg.norm(d_proj, axis=1).mean()),
                    "frac_undone_by_projection": float(undone.mean()),
                    "success_before_proj": float((t.predict(raw) != y).mean()),
                    "success_after_proj": float((t.predict(proj) != y).mean()),
                    "attack_success_rate": r.attack_success_rate, "robust_metric": r.robust_metric,
                })
                print(f"{m:6s} {a:6s} eps={e:<4} changed={rows[-1]['n_features_changed']:>2} "
                      f"undone={rows[-1]['frac_undone_by_projection']:.2f} "
                      f"succ raw={rows[-1]['success_before_proj']:.2f} proj={rows[-1]['success_after_proj']:.2f}",
                      flush=True)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="outputs/paper_v2/diagnostics")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = diagnose(a.n, a.seed)
    df.to_csv(out / "tabular_attacks.csv", index=False)
    (out / "tabular_attacks.txt").write_text(df.round(4).to_string(index=False), encoding="utf-8")
    print(f"wrote {out / 'tabular_attacks.csv'}")


if __name__ == "__main__":
    sys.exit(main())
