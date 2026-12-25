"""Show how a tabular model breaks (`arena explain`) and rank models against each other (`arena compare`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from arena.attacks import AttackBudget, get_attack
from arena.core.config import set_global_seed
from arena.core.target import Target
from arena.data import DatasetBundle, select_attack_subset
from arena.scanner import SCAN_QUERIES_PER_ROW, ScanInputError, load_model_and_csv, run_ci_scan

CURVE_EPSILONS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)


def _attack(target: Target, dataset: DatasetBundle, X: np.ndarray, y: np.ndarray, eps: float, seed: int) -> np.ndarray:
    """Attacked copy of X: gradient attacks where possible, and Square on the rows they leave standing."""
    out = np.asarray(X, dtype=np.float64).copy()
    for name in ("fgsm", "pgd", "square"):
        left = np.where(target.predict(out) == y)[0]
        if not len(left):
            break
        budget = AttackBudget(epsilon=eps, max_queries=SCAN_QUERIES_PER_ROW * len(left), seed=seed, n_samples=len(left))
        res = get_attack(name).run(target, dataset, budget, X_eval=X[left], y_eval=y[left])
        if res.status == "ok":
            out[left] = res.X_adv
    return out


def _smallest_change(target: Target, x: np.ndarray, adv: np.ndarray, label: int, sd: np.ndarray) -> np.ndarray:
    """Undo changes one feature at a time, smallest first, keeping only those the wrong answer needs."""
    cur = adv.copy()
    changed = np.where(np.abs(adv - x) > 1e-9)[0]
    for j in changed[np.argsort(np.abs(adv - x)[changed] / sd[changed])]:
        trial = cur.copy()
        trial[j] = x[j]
        if target.predict(trial[None])[0] != label:
            cur = trial
    return cur


def explain_model(target: Target, dataset: DatasetBundle, *, epsilon: float = 0.35, n_examples: int = 5,
                  n_rows: int = 60, seed: int = 42) -> dict[str, Any]:
    """Concrete fooled rows, the features they rely on, and accuracy against attack strength.

    Works on rows the model gets right. `epsilon` is in standard deviations of each feature. Attacks are
    heuristic: a row that was not fooled is not proven safe.
    """
    X, y, idx = select_attack_subset(target, dataset.X_test, dataset.y_test, max_samples=n_rows, seed=seed)
    if not len(y):
        raise ScanInputError("The model gets every evaluated row wrong already, so there is nothing to attack.")
    X = np.asarray(X, dtype=np.float64)
    sd = np.std(dataset.X_train, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    names, labels = dataset.feature_names, dataset.class_names

    fooled = np.zeros(len(y), dtype=bool)
    curve = [{"epsilon": 0.0, "still_correct": 1.0}]
    adv_at_eps = X
    for eps in sorted({*CURVE_EPSILONS, float(epsilon)}):
        adv = _attack(target, dataset, X, y, eps, seed)
        fooled |= target.predict(adv) != y  # a change allowed at a small strength is allowed at every larger one
        curve.append({"epsilon": eps, "still_correct": round(float(1 - fooled.mean()), 4)})
        if eps == float(epsilon):
            adv_at_eps = adv

    examples = []
    uses = np.zeros(X.shape[1], dtype=int)
    for i in np.where(target.predict(adv_at_eps) != y)[0]:
        small = _smallest_change(target, X[i], adv_at_eps[i], int(y[i]), sd)
        moved = np.where(np.abs(small - X[i]) > 1e-9)[0]
        uses[moved] += 1
        before, after = target.predict_proba(X[i][None])[0], target.predict_proba(small[None])[0]
        new = int(target.predict(small[None])[0])
        examples.append({
            "test_row": int(idx[i]), "true_label": labels[int(y[i])], "wrong_label": labels[new],
            "confidence_before": round(float(before[int(y[i])]), 4), "confidence_after": round(float(after[new]), 4),
            "changes": [{"feature": names[j], "from": round(float(X[i][j]), 4), "to": round(float(small[j]), 4),
                         "size_sd": round(float(abs(small[j] - X[i][j]) / sd[j]), 3)} for j in moved]})
    n_fooled = len(examples)
    examples.sort(key=lambda e: (len(e["changes"]), sum(c["size_sd"] for c in e["changes"])))
    order = [j for j in np.argsort(-uses, kind="stable") if uses[j]]
    return {
        "model": target.name, "dataset": dataset.name, "epsilon": float(epsilon), "seed": seed,
        "rows_attacked": int(len(y)), "rows_fooled": n_fooled, "examples": examples[:n_examples],
        "weak_features": [{"feature": names[j], "fooled_rows_using_it": round(float(uses[j] / n_fooled), 4)} for j in order[:10]],
        "robustness_curve": curve, "warnings": list(dataset.metadata.get("warnings", [])),
    }


def explain_text(example: dict[str, Any]) -> str:
    moves = ", ".join(f"{c['feature']} {c['from']:g} -> {c['to']:g}" for c in example["changes"])
    return f"{moves}: \"{example['true_label']}\" becomes \"{example['wrong_label']}\""


def run_explain(model_path: str | Path, data_path: str | Path, out_dir: str | Path, *, target_col: str | None = None,
                immutable: list[str] | None = None, **kw: Any) -> dict[str, Any]:
    """`arena explain`: write explain.json, robustness.png and explain.html."""
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    from arena.report.generator import TEMPLATE_DIR
    from arena.report.plots import plot_robustness_curves

    set_global_seed(kw.get("seed", 42))
    target, dataset = load_model_and_csv(model_path, data_path, target_col=target_col, immutable=immutable)
    res = explain_model(target, dataset, **kw)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "explain.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_robustness_curves({res["model"]: res["robustness_curve"]}, out / "robustness.png")
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=select_autoescape(["html"]))
    (out / "explain.html").write_text(env.get_template("explain.html").render(**res), encoding="utf-8")
    return {**res, "html": str(out / "explain.html")}


def compare_models(model_paths: list[str | Path], data_path: str | Path, out_dir: str | Path, *,
                   baseline: str | Path | None = None, max_increase: float = 0.5, fail_on: str = "high",
                   target_col: str | None = None, immutable: list[str] | None = None, seed: int = 42) -> dict[str, Any]:
    """Scan every model on the same rows with the same seed, rank them, and gate against a baseline.

    With `baseline`, a model fails when its maximum severity is more than `max_increase` above the
    baseline's. Without one, it fails on the `fail_on` band, exactly like `arena scan`.
    """
    paths = [Path(p) for p in ([baseline] if baseline else []) + list(model_paths)]
    paths = list({p.resolve(): p for p in paths}.values())
    if len(paths) < 2:
        raise ScanInputError("Give at least two different models to compare.")
    stems = [p.stem for p in paths]
    names = [s if stems.count(s) == 1 else f"{p.parent.name}_{s}" for p, s in zip(paths, stems)]
    names = [n if names.count(n) == 1 else f"{n}_{i + 1}" for i, n in enumerate(names)]
    out = Path(out_dir)
    rows = []
    for path, name in zip(paths, names):
        r = run_ci_scan(model_path=path, data_path=data_path, fail_on=fail_on, out_dir=out / name, target_col=target_col,
                        immutable=immutable, seed=seed)
        top = max((f for f in r["findings"] if f["status"] == "ok"), key=lambda f: f["severity_score"], default=None)
        rows.append({"model": name, "clean": round(float(r["clean_metric"]), 4), "max_severity": round(float(r["max_severity"]), 2),
                     "band": r["max_band"], "worst_attack": top["attack_name"] if top else None, "passed": r["passed"],
                     "attacks_run": r["n_attacks_run"], "is_baseline": bool(baseline) and path.resolve() == Path(baseline).resolve(),
                     "report": r["report"]["html"], "warnings": r["warnings"]})
    if baseline:
        base = next(r for r in rows if r["is_baseline"])
        for r in rows:
            r["change"] = round(r["max_severity"] - base["max_severity"], 2)
            r["passed"] = r["is_baseline"] or (r["attacks_run"] > 0 and r["change"] <= max_increase)
    rows.sort(key=lambda r: (r["attacks_run"] == 0, r["max_severity"], -r["clean"]))
    result = {"dataset": Path(data_path).stem, "seed": seed, "rule": (f"at most +{max_increase:g} severity over the baseline" if baseline
              else f"no finding at {fail_on} or above"), "passed": all(r["passed"] for r in rows), "models": rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "compare.md").write_text(compare_markdown(result), encoding="utf-8")
    return result


def compare_markdown(result: dict[str, Any]) -> str:
    delta = "change" in result["models"][0]
    lines = [f"### ARENA model comparison: {'PASS' if result['passed'] else 'FAIL'}", "",
             f"Data: `{result['dataset']}`. Rule: {result['rule']}. Least severe first.", "",
             "| | Model | Clean | Max severity | Band | Worst attack |" + (" vs baseline |" if delta else "") + " Result |",
             "|---|---|---|---|---|---|" + ("---|" if delta else "") + "---|"]
    for i, r in enumerate(result["models"], 1):
        tag = " (baseline)" if r["is_baseline"] else ""
        lines.append(f"| {i} | {r['model']}{tag} | {r['clean']:.4f} | {r['max_severity']:.2f} | {r['band']} | {r['worst_attack'] or '–'} |"
                     + (f" {r['change']:+.2f} |" if delta else "") + (" PASS |" if r["passed"] else " **FAIL** |"))
    return "\n".join([*lines, "", "A pass means these attacks found nothing worse. It is not proof of safety.", ""])
