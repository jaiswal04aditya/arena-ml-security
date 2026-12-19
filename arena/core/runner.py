"""Execution runner for training, metrics, persistence, and MLflow logging."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from arena.core.config import (
    ArenaConfig,
    collect_library_versions,
    detect_device,
    set_global_seed,
)
from arena.core.results_store import ResultsStore, new_run_id
from arena.core.target import Target
from arena.data import DatasetBundle, load_dataset
from arena.models import train_model


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    primary_metric: str = "accuracy",
) -> dict[str, float]:
    """Compute clean/robust classification metrics including macro-F1."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if len(yt) == 0:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "primary": 0.0}
    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    wf1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
    primary = mf1 if primary_metric == "macro_f1" else acc
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "primary": primary,
    }


def evaluate_target(
    target: Target,
    X: Any,
    y: np.ndarray,
    primary_metric: str = "accuracy",
    n_timing_passes: int = 1,
) -> dict[str, float]:
    """Evaluate a target on `(X, y)` and measure per-sample latency (ms)."""
    n = len(X)
    t0 = time.perf_counter()
    preds = None
    for _ in range(max(1, n_timing_passes)):
        preds = target.predict(X)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_timing_passes)
    metrics = compute_metrics(y, preds, primary_metric=primary_metric)
    metrics["latency_ms_per_sample"] = float(elapsed_ms / max(n, 1))
    metrics["latency_ms_total"] = float(elapsed_ms)
    return metrics


def save_target_artifact(target: Target, path: str | Path) -> Path:
    """Persist a trained model artifact cleanly."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if target.metadata.get("family") == "pytorch":
        import torch

        torch.save(
            {
                "state_dict": target.raw_model.state_dict(),
                "model_name": target.name,
                "modality": target.modality.value,
                "num_classes": target.num_classes,
                "metadata": target.metadata,
            },
            out,
        )
    else:
        joblib.dump(target.raw_model, out)
    return out


def _log_mlflow_run(
    cfg: ArenaConfig,
    run_id: str,
    seed: int,
    metrics: dict[str, float],
    lib_versions: dict[str, str],
) -> None:
    """Best-effort local file-store MLflow logging (never fails core pipeline)."""
    if not cfg.output.use_mlflow:
        return
    try:
        import mlflow

        tracking_dir = Path(cfg.output.mlflow_dir).resolve()
        tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_dir.as_uri())
        mlflow.set_experiment(cfg.experiment_name)
        with mlflow.start_run(run_name=run_id):
            mlflow.log_params(
                {
                    "config_hash": cfg.config_hash(),
                    "mode": cfg.mode,
                    "modality": cfg.data.modality,
                    "dataset": cfg.data.name,
                    "model": cfg.model.name,
                    "seed": seed,
                    "python": lib_versions.get("python", "unknown"),
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
    except Exception:
        pass


def run_train(
    cfg: ArenaConfig,
    save_model: bool = True,
    single_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Train baseline model(s) across configured seeds and store results."""
    device = detect_device(cfg.device)
    store = ResultsStore(cfg.output.db_path, cfg.output.parquet_dir)
    lib_versions = collect_library_versions()
    cfg_hash = cfg.config_hash()
    seeds = [single_seed] if single_seed is not None else list(cfg.seeds)
    results: list[dict[str, Any]] = []

    for seed in seeds:
        set_global_seed(seed)
        dataset: DatasetBundle = load_dataset(cfg.data, seed=seed)
        target = train_model(dataset, cfg.model, seed=seed, device=device)
        target.reset_queries()
        metrics = evaluate_target(
            target, dataset.X_test, dataset.y_test, primary_metric=dataset.primary_metric
        )
        run_id = new_run_id(f"train_{cfg.data.name}_{cfg.model.name}_s{seed}")
        ext = ".pt" if target.metadata.get("family") == "pytorch" else ".joblib"
        model_path = ""
        if save_model:
            artifact = Path(cfg.output.models_dir) / f"{cfg.data.name}_{cfg.model.name}_s{seed}{ext}"
            model_path = str(save_target_artifact(target, artifact))

        store.log_run(
            run_id=run_id,
            config_hash=cfg_hash,
            experiment_name=cfg.experiment_name,
            stage="train",
            mode=cfg.mode,
            modality=dataset.modality.value,
            dataset=dataset.name,
            model_name=cfg.model.name,
            seed=seed,
            primary_metric=dataset.primary_metric,
            clean_score=metrics["primary"],
            clean_accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            latency_ms=metrics["latency_ms_per_sample"],
            config_dict=cfg.canonical_dict(),
            library_versions=lib_versions,
            metadata={
                "device": device,
                "model_path": model_path,
                "data_source": dataset.metadata.get("source", "unknown"),
                "is_imbalanced": dataset.is_imbalanced,
            },
        )
        _log_mlflow_run(cfg, run_id, seed, metrics, lib_versions)
        results.append(
            {
                "run_id": run_id,
                "config_hash": cfg_hash,
                "seed": seed,
                "dataset": dataset.name,
                "modality": dataset.modality.value,
                "model": cfg.model.name,
                "primary_metric": dataset.primary_metric,
                "metrics": metrics,
                "model_path": model_path,
                "device": device,
            }
        )
    return results
