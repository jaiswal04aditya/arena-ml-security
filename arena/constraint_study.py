"""Constraint study: what do domain constraints change, and does ARENA beat a constrained ART?

The first tool comparison ran ART with its literal defaults (epsilon 0.3 in RAW feature units), its own
query counts and an all-rows-must-be-valid rule, so it could not separate "ART is weaker" from "ART was
used without constraints". This study replaces it. On one set of initially-correct rows per model, at one
epsilon and one query cap, it compares

  art_default   ART's attack without constraints;
  art_filter    the same outputs, invalid rows discarded (a discarded row is a failed attack);
  art_project   the same outputs projected onto the valid domain, then re-scored;
  arena_off     ARENA's attack with constraints switched off;
  arena_on      ARENA's attack as shipped;
  caa           the official Constrained Adaptive Attack (Simonetto et al., NeurIPS 2024), MLP only.

Every output is scored per ROW by the same three tests: is the label flipped, does the row satisfy the
domain constraints (`InputConstraints.valid_rows`), and is it inside the epsilon ball. `valid_success`
requires all three and is the only number that is comparable between methods.

DECISIONS
* Secondary (post hoc) analysis: added after the registered runs, because the first comparison was unfair.
* Epsilon is L-inf in units of each feature's training standard deviation, for every method: ART runs in
  standardised space. ART defaults are kept except that PGD's step keeps ART's default ratio to epsilon
  (0.1 / 0.3) and iterations are limited by the query cap. HopSkipJump minimises the distance and has no
  epsilon, so its output is clipped into the ball. Its literal default needs > 100,000 queries per row; both
  tools get the same reduced setting. ARENA's HopSkipJump IS ART's plus projection, so art_project and
  arena_on differ there only by the attack's random draws.
* ART's Square Attack accepts images only, so Square appears as ARENA on/off without an ART counterpart.
* `queries_per_row` is measured, not assumed: a gradient call and a prediction each count as one. The
  final scoring call is not charged to any method.
* art_filter's valid success equals art_default's by definition: filtering cannot create a success. Both
  are listed because their RAW success rates differ, which is what an unfiltered report would claim.
* CAA is built for differentiable tabular models, so it is not run on the tree ensembles or on logistic
  regression. It runs unmodified in .venv-caa. One-hot groups are immutable there, as in ARENA: a category
  switch costs >= 2 sigma and is illegal at every epsilon used here. Its MOEVA stage needs 203 queries for
  the initial population, so at a cap of 100 only its CAPGD stage runs. `caa_full` uses the authors' default
  search (about 10,000 queries per row) and is an over-budget reference, not a like-for-like row.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arena.attacks import AttackBudget, get_attack
from arena.attacks.evasion.whitebox import _feature_scale
from arena.core.target import InputConstraints

EPSILONS = (0.1, 0.3, 1.0)
QUERY_CAPS = (100, 1000)
CAA_HOME = Path(os.environ.get("ARENA_CAA_HOME", ".venv-caa"))
METHODS = ("art_default", "art_filter", "art_project", "arena_off", "arena_on", "caa", "caa_full")


def without_constraints(target: Any) -> Any:
    """The same model and query counter with no domain constraints ('constraints off')."""
    t = copy.copy(target)
    t.constraints = InputConstraints()
    return t


def score_rows(target: Any, cons: InputConstraints, X: np.ndarray, y: np.ndarray, X_adv: np.ndarray,
               eps_vec: np.ndarray) -> dict[str, list[int]]:
    """Per-row outcome of an attack: flipped, valid, inside the ball."""
    X_adv = np.asarray(X_adv, dtype=np.float64)
    return {"flipped": (target.predict(X_adv) != y).astype(int).tolist(),
            "valid": cons.valid_rows(X_adv, X).astype(int).tolist(),
            "in_ball": np.all(np.abs(X_adv - X) <= eps_vec * (1 + 1e-6) + 1e-9, axis=1).astype(int).tolist()}


def _art_estimator(target: Any, mu: np.ndarray, scale: np.ndarray, clip: tuple[float, float]) -> Any:
    """ART white-box estimator over standardised inputs that charges the target's query counter."""
    import torch
    from art.estimators.classification import PyTorchClassifier

    counter = target.query_counter

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
            self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
            if target.metadata.get("family") == "pytorch":
                self.f = target.raw_model
            else:  # logistic regression behind an optional StandardScaler
                steps = getattr(target.raw_model, "steps", None)
                lr = steps[-1][1] if steps else target.raw_model
                m, s = (steps[0][1].mean_, steps[0][1].scale_) if steps and len(steps) == 2 else (0.0, 1.0)
                w = lr.coef_[0] / s
                self.f = torch.nn.Linear(len(w), 2)
                with torch.no_grad():
                    self.f.weight.copy_(torch.tensor(np.stack([0 * w, w]), dtype=torch.float32))
                    self.f.bias.copy_(torch.tensor([0.0, float(lr.intercept_[0] - np.sum(w * m))], dtype=torch.float32))

        def forward(self, z: Any) -> Any:
            return self.f(z * self.scale + self.mu)

    class Counted(PyTorchClassifier):
        def predict(self, x: Any, *a: Any, **k: Any) -> Any:
            counter.record_predict(len(x))
            return super().predict(x, *a, **k)

        def loss_gradient(self, x: Any, *a: Any, **k: Any) -> Any:
            counter.record_gradient(len(x))
            return super().loss_gradient(x, *a, **k)

    dev = "gpu" if str(getattr(target, "device", "cpu")).startswith("cuda") else "cpu"
    return Counted(Net(), loss=torch.nn.CrossEntropyLoss(), input_shape=(mu.shape[1],), nb_classes=target.num_classes,
                   clip_values=clip, device_type=dev)


def art_outputs(target: Any, ds: Any, X: np.ndarray, y: np.ndarray, eps: float, cap: int, seed: int) -> dict[str, tuple[np.ndarray, float]]:
    """{attack: (unconstrained adversarial rows clipped into the ball, queries per row)} from ART."""
    from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent

    scale = _feature_scale(ds, X)
    mu = np.mean(ds.X_train, axis=0, keepdims=True)
    Z = ((X - mu) / scale).astype(np.float32)
    lo, hi = float(Z.min()), float(Z.max())
    if ds.constraints.clip_min is not None:
        lo = min(lo, float(np.min((np.asarray(ds.constraints.clip_min) - mu) / scale)))
        hi = max(hi, float(np.max((np.asarray(ds.constraints.clip_max) - mu) / scale)))
    out: dict[str, tuple[np.ndarray, float]] = {}
    if target.has_gradients:
        clf = _art_estimator(target, mu, scale, (lo, hi))
        # true labels are passed: ART otherwise attacks its own argmax, which ignores a tuned decision threshold
        for name, atk in (("fgsm", FastGradientMethod(clf, eps=eps, eps_step=eps / 3)),
                          ("pgd", ProjectedGradientDescent(clf, eps=eps, eps_step=eps / 3, max_iter=min(100, cap - 2), verbose=False))):
            np.random.seed(seed)
            q0 = target.query_counter.total_queries
            Z_adv = atk.generate(Z.copy(), y=np.eye(target.num_classes, dtype=np.float32)[y])
            q = (target.query_counter.total_queries - q0) / len(X)
            # add the change to the original row, so untouched features keep their exact value
            d = (Z_adv.astype(np.float64) - Z.astype(np.float64)) * scale
            out[name] = (X + np.clip(d, -eps * scale, eps * scale), q)
    return out


def constraint_unit(target: Any, ds: Any, X: np.ndarray, y: np.ndarray, seed: int,
                    epsilons: tuple[float, ...] = EPSILONS, caps: tuple[int, ...] = QUERY_CAPS) -> list[dict[str, Any]]:
    """All ART and ARENA conditions on one model; one record per (method, attack, epsilon, cap)."""
    X, cons = np.asarray(X, dtype=np.float64), target.constraints
    scale, free = _feature_scale(ds, X), without_constraints(target)
    recs: list[dict[str, Any]] = []

    def add(method: str, attack: str, eps: float, cap: int, X_adv: np.ndarray, q: float, **extra: Any) -> dict[str, Any]:
        r = {"method": method, "attack": attack, "epsilon": eps, "cap": cap, "queries_per_row": round(float(q), 2),
             **score_rows(target, cons, X, y, X_adv, eps * scale), **extra}
        recs.append(r)
        return r

    for eps in epsilons:
        for cap in caps:
            art = art_outputs(target, ds, X, y, eps, cap, seed)
            for atk in ("fgsm", "pgd", "square", "hopskipjump"):
                a = get_attack(atk)
                if not a.check_applicable(target, ds)[0]:
                    continue
                # the adapters spend 2 predictions on scoring, which no method is charged for
                budget = AttackBudget(epsilon=eps, max_queries=(cap - 2) * len(y), steps=min(100, cap - 2), seed=seed, n_samples=len(y))
                res = {m: a.run(t, ds, budget, X_eval=X, y_eval=y) for m, t in (("arena_off", free), ("arena_on", target))}
                for m, r in res.items():
                    add(m, atk, eps, cap, r.X_adv, r.queries_used / len(y) - 2)
                if atk == "hopskipjump":  # ARENA's unconstrained HopSkipJump is ART's class, untouched
                    art[atk] = (res["arena_off"].X_adv, res["arena_off"].queries_used / len(y) - 2)
            for atk, (X_adv, q) in art.items():
                r = add("art_default", atk, eps, cap, X_adv, q)
                f = dict(r, method="art_filter", flipped=[a * b for a, b in zip(r["flipped"], r["valid"])], valid=[1] * len(y),
                         discarded=len(y) - sum(r["valid"]))
                recs.append(f)
                add("art_project", atk, eps, cap, cons.project_tabular(X_adv, X), q)
    return recs


def caa_unavailable() -> str:
    """'' if the isolated CAA environment is usable, else the reason."""
    if not _caa_python().exists():
        return f"not run: {CAA_HOME} missing (see scripts/_caa_runner.py)"
    if not (CAA_HOME / "tabularbench" / "tabularbench").exists():
        return f"not run: {CAA_HOME}/tabularbench missing (see scripts/_caa_runner.py)"
    return ""


def _caa_python() -> Path:
    win = CAA_HOME / "Scripts" / "python.exe"
    return win if win.exists() else CAA_HOME / "bin" / "python"


def caa_unit(target: Any, ds: Any, X: np.ndarray, y: np.ndarray, seed: int, epsilons: tuple[float, ...] = EPSILONS,
             caps: tuple[int, ...] = QUERY_CAPS, full: bool = True) -> list[dict[str, Any]]:
    """Official CAA on a PyTorch MLP at the same rows, epsilons and caps (plus its own default budget)."""
    import torch

    reason = caa_unavailable()
    if reason:
        raise RuntimeError(reason)
    X, cons = np.asarray(X, dtype=np.float64), target.constraints
    scale, mu = _feature_scale(ds, X), np.mean(ds.X_train, axis=0, keepdims=True)
    lo, hi = cons.box(X)
    frozen = sorted(set(cons.immutable_indices) | {i for g in cons.categorical_groups for i in g})
    kind = np.array(["real"] * X.shape[1], dtype="<U4")
    kind[cons.integer_indices] = "int"
    recs = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # CAA decides success by argmax; shift the logit so that argmax equals the model's tuned threshold
        t = float(target.metadata.get("decision_threshold") or 0.5)
        model = torch.nn.Sequential(copy.deepcopy(target.raw_model).cpu(), torch.nn.Linear(2, 2)).eval()
        with torch.no_grad():
            model[1].weight.copy_(torch.eye(2))
            model[1].bias.copy_(torch.tensor([0.0, float(np.log((1 - t) / t))]))
        torch.jit.trace(model, torch.zeros(2, X.shape[1])).save(str(work / "model.pt"))
        # shortcut: CAA takes one box per feature, so it gets the union of the rows' boxes; rows that leave their own box score invalid.
        np.savez(work / "in.npz", X=X, y=y, mu=mu, scale=scale, lo=lo.min(axis=0), hi=hi.max(axis=0), kind=kind,
                 mutable=~np.isin(np.arange(X.shape[1]), frozen))
        runs = [{"method": "caa", "epsilon": e, "cap": c} for e in epsilons for c in caps]
        runs += [{"method": "caa_full", "epsilon": e, "cap": 0} for e in epsilons] if full else []
        (work / "runs.json").write_text(json.dumps({"seed": seed, "runs": runs}), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str((CAA_HOME / "tabularbench").resolve()), "PYTHONUTF8": "1"}
        script = Path(__file__).resolve().parents[1] / "scripts" / "_caa_runner.py"
        t0 = time.perf_counter()
        p = subprocess.run([str(_caa_python().resolve()), "-W", "ignore", str(script), str(work)], env=env, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("CAA failed: " + "\n".join((p.stderr or p.stdout).strip().splitlines()[-4:]))
        info = json.loads((work / "out.json").read_text(encoding="utf-8"))
        with np.load(work / "out.npz") as z:  # closed before the folder is removed (Windows)
            out = {k: z[k] for k in z.files}
        for i, (run, meta) in enumerate(zip(runs, info)):
            recs.append({**run, "attack": meta["stages"], "queries_per_row": meta["queries_per_row"], "seconds": meta["seconds"],
                         **score_rows(target, cons, X, y, out[f"adv{i}"], run["epsilon"] * scale)})
        recs[0]["subprocess_seconds"] = round(time.perf_counter() - t0, 1)
    return recs


# ---- Analysis -------------------------------------------------------------------------------------
def valid_success(r: dict[str, Any]) -> np.ndarray:
    return np.asarray(r["flipped"], float) * np.asarray(r["valid"], float) * np.asarray(r["in_ball"], float)


def study_rows(units: list[dict[str, Any]]) -> pd.DataFrame:
    """One line per (dataset, model, seed, method, attack, epsilon, cap) with the row-level rates."""
    out = []
    for u in units:
        for r in u["extra"]["records"]:
            vs = valid_success(r)
            out.append({"dataset": u["spec"]["dataset"], "model": u["spec"]["model"], "seed": u["seed"],
                        **{k: r[k] for k in ("method", "attack", "epsilon", "cap", "queries_per_row")}, "rows": len(vs),
                        "raw_success": float(np.mean(r["flipped"])), "valid_rows": float(np.mean(r["valid"])),
                        "valid_success": float(vs.mean()), "_vs": vs})
    return pd.DataFrame(out)


def study_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Rates averaged over seeds, then over models (every model weighs the same)."""
    if rows.empty:
        return rows
    key = ["attack", "method", "epsilon", "cap"]
    per_model = rows.groupby(["dataset", "model", *key])[["raw_success", "valid_rows", "valid_success", "queries_per_row"]].mean().reset_index()
    out = per_model.groupby(key).agg(raw_success=("raw_success", "mean"), valid_rows=("valid_rows", "mean"),
                                     valid_success=("valid_success", "mean"), queries_per_row=("queries_per_row", "mean"),
                                     n_models=("model", "size")).reset_index()
    out["method"] = pd.Categorical(out.method, METHODS, ordered=True)
    return out.sort_values(["cap", "epsilon", "attack", "method"]).reset_index(drop=True)


PAIRS = (("arena_on", "art_default"), ("arena_on", "art_project"), ("arena_on", "arena_off"), ("arena_best", "caa"),
         ("arena_best", "caa_full"))


def paired_differences(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Difference in valid success on identical rows, with a hierarchical bootstrap CI.

    Resamples models, then seeds within a model, then rows. `arena_best` is a row that ANY ARENA attack
    breaks, compared with CAA, which is itself an ensemble; per cap the ensemble may use up to one cap per
    member, so `queries` reports the real cost of both sides.
    """
    rng, out = np.random.default_rng(seed), []
    if rows.empty:
        return pd.DataFrame()
    ident = ["dataset", "model", "seed", "epsilon"]
    best = []
    for k, g in rows[rows.method == "arena_on"].groupby([*ident, "cap"]):
        best.append({**dict(zip([*ident, "cap"], k)), "method": "arena_best", "attack": "ensemble",
                     "_vs": np.max(np.stack(list(g._vs)), axis=0), "queries_per_row": g.queries_per_row.sum()})
    ens = pd.DataFrame(best)
    for a, b in PAIRS:
        L = (ens if a == "arena_best" else rows[rows.method == a]).copy()
        R = rows[rows.method == b].copy()
        if L.empty or R.empty:
            continue
        on = [*ident, "cap", "attack"]
        if a == "arena_best":
            L["attack"] = R["attack"] = "ensemble"
            if b == "caa_full":  # over budget by design: compare with ARENA's largest cap
                L = L[L.cap == L.cap.max()].copy()
                R["cap"] = L.cap.max()
        m = L.merge(R, on=on, suffixes=("_l", "_r"))
        for (atk, eps, cap), g in m.groupby(["attack", "epsilon", "cap"]):
            models = [[x - z for x, z in zip(h._vs_l, h._vs_r)] for _, h in g.groupby(["dataset", "model"])]
            boots = []
            for _ in range(n_boot):
                pick = [models[i] for i in rng.integers(0, len(models), len(models))]
                boots.append(np.mean([np.mean([d[rng.integers(0, len(d), len(d))].mean()
                                               for d in (s[j] for j in rng.integers(0, len(s), len(s)))]) for s in pick]))
            lo, hi = np.quantile(boots, [0.025, 0.975])
            out.append({"left": a, "right": b, "attack": atk, "epsilon": eps, "cap": cap,
                        "difference": float(np.mean([np.mean([d.mean() for d in s]) for s in models])), "ci_low": float(lo),
                        "ci_high": float(hi), "valid_left": float(np.mean([v.mean() for v in g._vs_l])),
                        "valid_right": float(np.mean([v.mean() for v in g._vs_r])), "n_models": len(models), "n_runs": len(g),
                        "queries_left": float(g.queries_per_row_l.mean()), "queries_right": float(g.queries_per_row_r.mean())})
    return pd.DataFrame(out)
