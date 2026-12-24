"""High-level orchestration helpers for attack, defend, arena, and CI scan commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from arena.attacks import AttackBudget, default_attacks_for_modality, get_attack
from arena.core.config import (
    ArenaConfig,
    collect_library_versions,
    detect_device,
    set_global_seed,
)
from arena.core.results_store import ResultsStore, new_run_id
from arena.core.runner import evaluate_target
from arena.core.target import InputConstraints, Modality, SklearnTarget, Target, XGBoostTarget
from arena.data import DatasetBundle, load_dataset
from arena.defences import compose_defences
from arena.models import train_model
from arena.report import generate_full_report
from arena.scoring import compute_severity, meets_threshold, normalize_threshold
from arena.search import FAST_SQUARE_QUERIES, EvolutionaryDefenceSearch, run_selfplay_arena


class ScanInputError(ValueError):
    """The model or CSV given to a scan cannot be used; the message says what to change."""


def config_epsilons(cfg: ArenaConfig) -> dict[str, list[float]]:
    """Strengths the config sets per attack; attacks that set none keep the portfolio defaults."""
    return {a.name: a.epsilons for a in cfg.attacks if "epsilons" in a.model_fields_set and a.epsilons}


def search_epsilon(cfg: ArenaConfig) -> float:
    """Defence-search and self-play budget: the config's, else the modality standard."""
    if cfg.search.epsilon is not None:
        return cfg.search.epsilon
    return {"image": 8 / 255, "tabular": 0.3, "text": 0.2}[cfg.data.modality]


def evaluate_attack_portfolio(
    target: Target,
    dataset: DatasetBundle,
    *,
    attacks: list[str] | None = None,
    epsilons: list[float] | dict[str, list[float]] | None = None,
    max_queries: int = 350,
    seed: int = 42,
    device: str = "cpu",
    impact_weight: float = 0.7,
    exploitability_weight: float = 0.3,
    model_config: Any = None,
    n_samples: int = 60,
) -> list[dict[str, Any]]:
    """Run all configured threats and return standardized finding dicts with severity scores.

    `epsilons` is one list for every attack, or a dict of lists by attack name (others use defaults).
    """
    names = attacks or default_attacks_for_modality(dataset.modality.value)
    findings: list[dict[str, Any]] = []

    for name in names:
        atk = get_attack(name)
        eps_cfg = epsilons.get(name) if isinstance(epsilons, dict) else epsilons
        if eps_cfg is not None:
            eps_list = eps_cfg
        elif atk.family == "poisoning":
            eps_list = [0.01, 0.05, 0.10]
        elif atk.family == "shift":
            eps_list = [0.0]
        elif atk.family == "corruption":
            eps_list = [0.10, 0.25]
        else:
            eps_list = [0.08, 0.20]

        ok, reason = atk.check_applicable(target, dataset)
        if not ok:
            res = atk.not_applicable(target, AttackBudget(epsilon=eps_list[0], seed=seed), reason)
            sev = compute_severity(res, impact_weight=impact_weight, exploitability_weight=exploitability_weight)
            findings.append(
                {
                    "attack_name": res.attack_name,
                    "family": res.family,
                    "access": res.access,
                    "epsilon": None,
                    "status": res.status,
                    "reason": res.reason,
                    "clean_metric": None,
                    "robust_metric": None,
                    "attack_success_rate": None,
                    "queries_used": 0,
                    "elapsed_seconds": 0.0,
                    "constraint_valid": None,
                    "owasp_id": sev.owasp_id,
                    "severity_score": 0.0,
                    "severity_band": "none",
                    "impact": 0.0,
                    "exploitability": sev.exploitability,
                    "k_score": sev.k_score,
                    "c_score": sev.c_score,
                    "v_score": sev.v_score,
                    "details": {},
                }
            )
            continue

        for eps in eps_list:
            budget = AttackBudget(
                epsilon=float(eps),
                max_queries=max_queries,
                steps=6,
                seed=seed,
                n_samples=n_samples,
                extra={"device": device, "model_config": model_config} if model_config is not None else {"device": device},
            )
            res = atk.run(target, dataset, budget)
            sev = compute_severity(res, impact_weight=impact_weight, exploitability_weight=exploitability_weight)
            findings.append(
                {
                    "attack_name": res.attack_name,
                    "family": res.family,
                    "access": res.access,
                    "epsilon": res.epsilon,
                    "status": res.status,
                    "reason": res.reason,
                    "clean_metric": round(res.clean_metric, 4),
                    "robust_metric": round(res.robust_metric, 4),
                    "attack_success_rate": round(res.attack_success_rate, 4),
                    "queries_used": res.queries_used,
                    "elapsed_seconds": res.elapsed_seconds,
                    "constraint_valid": res.constraint_valid,
                    "owasp_id": sev.owasp_id,
                    "severity_score": sev.score,
                    "raw_score": sev.raw_score,
                    "zero_impact_floored": sev.zero_impact_floored,
                    "severity_band": sev.band,
                    "impact": sev.impact,
                    "exploitability": sev.exploitability,
                    "k_score": sev.k_score,
                    "c_score": sev.c_score,
                    "v_score": sev.v_score,
                    "details": res.details,
                    "per_sample_success": None if res.per_sample_success is None
                    else res.per_sample_success.tolist(),
                }
            )
    return findings


def persist_findings(
    store: ResultsStore,
    *,
    run_id: str,
    config_hash: str,
    modality: str,
    dataset_name: str,
    model_name: str,
    seed: int,
    findings: list[dict[str, Any]],
    lib_versions: dict[str, str],
) -> None:
    for f in findings:
        store.log_attack_result(
            run_id=run_id,
            config_hash=config_hash,
            modality=modality,
            dataset=dataset_name,
            model_name=model_name,
            seed=seed,
            attack_name=f["attack_name"],
            family=f["family"],
            access=f["access"],
            epsilon=f.get("epsilon"),
            status=f["status"],
            reason=f.get("reason", ""),
            clean_metric=f.get("clean_metric"),
            robust_metric=f.get("robust_metric"),
            attack_success_rate=f.get("attack_success_rate"),
            queries_used=int(f.get("queries_used", 0)),
            elapsed_seconds=float(f.get("elapsed_seconds", 0.0)),
            constraint_valid=f.get("constraint_valid"),
            owasp_id=f.get("owasp_id", ""),
            severity_score=f.get("severity_score"),
            severity_band=f.get("severity_band", ""),
            impact=f.get("impact"),
            exploitability=f.get("exploitability"),
            k_score=f.get("k_score"),
            c_score=f.get("c_score"),
            v_score=f.get("v_score"),
            details=f.get("details"),
            library_versions=lib_versions,
            sync_parquet=False,
        )
    store.sync_all_parquet()


def run_attack_pipeline(cfg: ArenaConfig, seed: int | None = None, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Train target (per config), run full threat portfolio, persist, and write report."""
    device = detect_device(cfg.device)
    s = cfg.seeds[0] if seed is None else seed
    set_global_seed(s)
    dataset = load_dataset(cfg.data, seed=s)
    target = train_model(dataset, cfg.model, seed=s, device=device)
    clean_m = evaluate_target(target, dataset.X_test, dataset.y_test, dataset.primary_metric)

    attack_names = [a.name for a in cfg.attacks] if cfg.attacks else None
    findings = evaluate_attack_portfolio(
        target,
        dataset,
        attacks=attack_names,
        epsilons=config_epsilons(cfg),
        n_samples=cfg.data.max_attack_samples,
        max_queries=min(cfg.search.query_budget, 400),
        seed=s,
        device=device,
        impact_weight=cfg.scoring.impact_weight,
        exploitability_weight=cfg.scoring.exploitability_weight,
        model_config=cfg.model,
    )

    for f in findings:  # lets `arena report` rebuild this report from the stored rows alone
        f["details"] = {**f["details"], "report_metric": dataset.primary_metric, "report_clean": clean_m["primary"]}

    store = ResultsStore(cfg.output.db_path, cfg.output.parquet_dir)
    lib_versions = collect_library_versions()
    run_id = new_run_id(f"atk_{cfg.data.name}_{cfg.model.name}_s{s}")
    persist_findings(
        store,
        run_id=run_id,
        config_hash=cfg.config_hash(),
        modality=dataset.modality.value,
        dataset_name=dataset.name,
        model_name=cfg.model.name,
        seed=s,
        findings=findings,
        lib_versions=lib_versions,
    )

    report_dir = Path(out_dir) if out_dir else Path(cfg.output.reports_dir) / f"{cfg.data.name}_{cfg.model.name}_s{s}"
    report = generate_full_report(
        out_dir=report_dir,
        model_name=cfg.model.name,
        dataset_name=dataset.name,
        modality=dataset.modality.value,
        primary_metric=dataset.primary_metric,
        clean_metric=clean_m["primary"],
        config_hash=cfg.config_hash(),
        findings=findings,
        library_versions=lib_versions,
        impact_weight=cfg.scoring.impact_weight,
        sensitivity_delta=cfg.scoring.sensitivity_delta,
    )
    return {
        "run_id": run_id,
        "clean_metric": clean_m["primary"],
        "findings": findings,
        "report": report,
    }


def run_defend_and_arena(cfg: ArenaConfig, seed: int | None = None) -> dict[str, Any]:
    """Run evolutionary defence search + 3-round self-play arena + unified report."""
    device = detect_device(cfg.device)
    s = cfg.seeds[0] if seed is None else seed
    set_global_seed(s)
    dataset = load_dataset(cfg.data, seed=s)
    base_target = train_model(dataset, cfg.model, seed=s, device=device)
    eps = search_epsilon(cfg)

    evo = EvolutionaryDefenceSearch(
        population_size=cfg.search.evo_population,
        generations=cfg.search.evo_generations,
        seed=s,
        epsilon=eps,
        square_queries=FAST_SQUARE_QUERIES if cfg.mode == "fast" else 10**6,
    ).run(base_target, dataset, device=device)

    sp = run_selfplay_arena(
        base_target,
        dataset,
        rounds=cfg.search.selfplay_rounds,
        epsilon=eps,
        seed=s,
        device=device,
    )

    store = ResultsStore(cfg.output.db_path, cfg.output.parquet_dir)
    lib_versions = collect_library_versions()
    run_id = new_run_id(f"arena_{cfg.data.name}_{cfg.model.name}_s{s}")
    cfg_hash = cfg.config_hash()

    for row in evo["candidates"]:
        store.log_defence_result(
            run_id=run_id,
            config_hash=cfg_hash,
            modality=dataset.modality.value,
            dataset=dataset.name,
            model_name=cfg.model.name,
            seed=s,
            defence_combo=row["defence_combo"],
            clean_accuracy=row["clean_accuracy"],
            robust_accuracy=row["robust_accuracy"],
            tradeoff_index=row["tradeoff_index"],
            latency_ms=row["latency_ms"],
            is_pareto=row["is_pareto"],
            details=row,
            library_versions=lib_versions,
            sync_parquet=False,
        )

    for rec in sp["records"]:
        store.log_selfplay_round(
            run_id=run_id,
            config_hash=cfg_hash,
            modality=dataset.modality.value,
            dataset=dataset.name,
            model_name=cfg.model.name,
            seed=s,
            round_num=rec["round_num"],
            defence_name=rec["defence_name"],
            attack_name=rec["attack_name"],
            adaptive=rec["adaptive"],
            clean_metric=rec["clean_metric"],
            robust_metric=rec["robust_metric"],
            severity_score=rec["severity_score"],
            severity_band=rec["severity_band"],
            queries_used=rec["queries_used"],
            sync_parquet=False,
        )
    store.sync_all_parquet()

    # Also evaluate threat portfolio on baseline for the report
    findings = evaluate_attack_portfolio(
        base_target,
        dataset,
        attacks=[a.name for a in cfg.attacks] if cfg.attacks else None,
        epsilons=config_epsilons(cfg),
        n_samples=cfg.data.max_attack_samples,
        max_queries=min(cfg.search.query_budget, 300),
        seed=s,
        device=device,
        impact_weight=cfg.scoring.impact_weight,
        exploitability_weight=cfg.scoring.exploitability_weight,
        model_config=cfg.model,
    )
    report_dir = Path(cfg.output.reports_dir) / f"arena_{cfg.data.name}_{cfg.model.name}_s{s}"
    report = generate_full_report(
        out_dir=report_dir,
        model_name=cfg.model.name,
        dataset_name=dataset.name,
        modality=dataset.modality.value,
        primary_metric=dataset.primary_metric,
        clean_metric=evo["base_clean"],
        config_hash=cfg_hash,
        findings=findings,
        library_versions=lib_versions,
        defence_rows=evo["candidates"],
        selfplay_rows=sp["records"],
        impact_weight=cfg.scoring.impact_weight,
        sensitivity_delta=cfg.scoring.sensitivity_delta,
    )
    return {"run_id": run_id, "evolution": evo, "selfplay": sp, "report": report}


def _encode_labels(labels: pd.Series, model: Any) -> tuple[np.ndarray, int]:
    """Map CSV labels to the model's output columns; return (y, number of classes)."""
    if isinstance(model, Target):
        classes: list[Any] = list(range(model.num_classes))
    else:
        known = getattr(model, "classes_", None)
        classes = list(known) if known is not None else []
    if not classes:  # the model does not say; labels must already be column numbers
        if not pd.api.types.is_numeric_dtype(labels) or (labels < 0).any() or (labels % 1 != 0).any():
            raise ScanInputError("This model does not list its classes, so the labels must be whole numbers from 0.")
        return labels.to_numpy(dtype=int), int(max(2, labels.max() + 1))
    index = {c: i for i, c in enumerate(classes)}
    if not all(v in index for v in labels.unique()):  # e.g. the CSV reads 1 where the model has "1"
        index = {str(c): i for i, c in enumerate(classes)}
        labels = labels.astype(str)
    unknown = sorted({str(v) for v in labels.unique() if v not in index})
    if unknown:
        raise ScanInputError(f"Label(s) {', '.join(unknown[:10])} are not among the model's classes "
                             f"({', '.join(map(str, classes[:10]))}).")
    return labels.map(index).to_numpy(dtype=int), max(2, len(classes))


def load_model_and_csv(
    model_path: str | Path,
    data_path: str | Path,
    target_col: str | None = None,
) -> tuple[Target, DatasetBundle]:
    """Load a pickled/joblib classifier and CSV dataset for CI scanning.

    Labels may be any values the model was trained on (0/1, 1/2, "yes"/"no"): they are mapped to the
    position in the model's `classes_`. Raises `ScanInputError` when the inputs cannot be used.
    """
    for what, p in (("Model", model_path), ("Data", data_path)):
        if not Path(p).is_file():
            raise ScanInputError(f"{what} file not found: {p}")
    try:
        df = pd.read_csv(data_path)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ScanInputError(f"Cannot read {data_path} as CSV: {exc}") from exc
    if len(df) < 2 or df.shape[1] < 2:
        raise ScanInputError(f"{data_path} needs at least 2 rows, one feature column and a label column.")
    if target_col is None:
        target_col = "target" if "target" in df.columns else ("label" if "label" in df.columns else df.columns[-1])
    if target_col not in df.columns:
        raise ScanInputError(f"Label column '{target_col}' is not in {data_path}. Columns: {', '.join(map(str, df.columns))}")
    empty = [str(c) for c in df.columns if df[c].isna().any()]
    if empty:
        raise ScanInputError(f"Missing values in column(s) {', '.join(empty)}: fill or drop them before scanning.")
    feat_df = df.drop(columns=[target_col])
    text_cols = [str(c) for c in feat_df.columns if not pd.api.types.is_numeric_dtype(feat_df[c])]
    if text_cols:
        raise ScanInputError(f"Non-numeric feature column(s) {', '.join(text_cols)}: encode them as numbers before scanning.")
    X = feat_df.to_numpy(dtype=np.float64)
    try:
        obj = joblib.load(model_path)
    except Exception as exc:  # noqa: BLE001 - unpickling can raise anything
        raise ScanInputError(f"Cannot load model {model_path}: {type(exc).__name__}: {exc}") from exc
    y, n_classes = _encode_labels(df[target_col], obj)
    cmin = np.min(X, axis=0)
    cmax = np.max(X, axis=0)
    constraints = InputConstraints(clip_min=cmin, clip_max=cmax, feature_names=list(feat_df.columns))

    split = max(1, int(len(X) * 0.7))
    dataset = DatasetBundle(
        name=Path(data_path).stem,
        modality=Modality.TABULAR,
        X_train=X[:split],
        y_train=y[:split],
        X_test=X[split:] if split < len(X) else X,
        y_test=y[split:] if split < len(X) else y,
        num_classes=n_classes,
        constraints=constraints,
        feature_names=list(feat_df.columns),
        metadata={"source": str(data_path)},
    )

    if isinstance(obj, Target):
        target = obj
        target.constraints = constraints
    else:
        cls_name = type(obj).__module__.lower()
        if "xgboost" in cls_name:
            target = XGBoostTarget(obj, modality=Modality.TABULAR, num_classes=n_classes, constraints=constraints, name=Path(model_path).stem)
        else:
            target = SklearnTarget(obj, modality=Modality.TABULAR, num_classes=n_classes, constraints=constraints, name=Path(model_path).stem)
        target.metadata["frozen"] = True  # its training recipe is unknown, so ARENA cannot retrain it
    return target, dataset


def run_ci_scan(
    *,
    model_path: str | Path,
    data_path: str | Path,
    fail_on: str = "high",
    out_dir: str | Path = "outputs/scan",
    target_col: str | None = None,
    epsilons: list[float] | None = None,
    attacks: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run CI security scan on a model+CSV and decide pass/fail exit status."""
    fail_on = normalize_threshold(fail_on)
    set_global_seed(seed)
    target, dataset = load_model_and_csv(model_path, data_path, target_col=target_col)
    clean_m = evaluate_target(target, dataset.X_test, dataset.y_test, dataset.primary_metric)
    scan_attacks = attacks or ["fgsm", "pgd", "square", "corruption_suite"]
    scan_eps = epsilons or [0.35]
    findings = evaluate_attack_portfolio(
        target,
        dataset,
        attacks=scan_attacks,
        epsilons=scan_eps,
        max_queries=220,
        seed=seed,
    )
    report = generate_full_report(
        out_dir=out_dir,
        model_name=target.name,
        dataset_name=dataset.name,
        modality=dataset.modality.value,
        primary_metric=dataset.primary_metric,
        clean_metric=clean_m["primary"],
        config_hash=f"scan_{Path(model_path).stem}",
        findings=findings,
        library_versions=collect_library_versions(),
    )
    failing = [
        f
        for f in findings
        if f.get("status") == "ok" and meets_threshold(str(f.get("severity_band", "none")), fail_on)
    ]
    # Fail closed: a scan in which no attack ran has shown nothing, so it must not release the model.
    ran = [f for f in findings if f.get("status") == "ok"]
    return {
        "passed": fail_on == "none" or (bool(ran) and not failing),
        "n_attacks_run": len(ran),
        "fail_on": fail_on,
        "failing_findings": failing,
        "max_severity": report["max_severity"],
        "max_band": report["max_band"],
        "clean_metric": clean_m["primary"],
        "findings": findings,
        "report": report,
    }


def make_ci_demo_artifacts(out_dir: str | Path = "outputs/ci_demo") -> dict[str, str]:
    """Create a tiny dataset, a deliberately weak model, and a hardened model for CI demo."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 220
    # 10 correlated features -> classic high-dimensional linear fragility (Goodfellow et al.)
    X = rng.normal(0.0, 1.0, size=(n, 10))
    w = np.array([1.1, -1.0, 0.9, 0.85, -0.8, 0.75, -0.7, 0.65, -0.6, 0.55])
    logits = X @ w
    y = (logits > 0).astype(int)

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
    df["target"] = y
    csv_path = out / "demo_data.csv"
    df.to_csv(csv_path, index=False)

    # Weak model: sharp high-C logistic regression (very sensitive to FGSM/PGD)
    weak = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=50.0, max_iter=500))])
    weak.fit(X[:150], y[:150])
    weak_path = out / "weak_model.pkl"
    joblib.dump(weak, weak_path)

    # Hardened model: noise-augmented shallow RandomForest ensemble
    X_aug = np.vstack([X[:150], X[:150] + rng.normal(0.0, 0.30, size=(150, 10))])
    y_aug = np.concatenate([y[:150], y[:150]])
    from sklearn.ensemble import RandomForestClassifier

    hard = RandomForestClassifier(n_estimators=80, max_depth=4, random_state=7)
    hard.fit(X_aug, y_aug)
    hard_path = out / "hardened_model.pkl"
    joblib.dump(hard, hard_path)

    return {
        "data": str(csv_path),
        "weak_model": str(weak_path),
        "hardened_model": str(hard_path),
    }


def build_hardened_target_wrapper(base_target: Target, dataset: DatasetBundle, seed: int = 42) -> Target:
    """Convenience helper wrapping a base model with adversarial training + smoothing."""
    return compose_defences(["adversarial_training", "randomized_smoothing"], base_target, dataset, seed=seed)
