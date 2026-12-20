"""Model trainer dispatch across tabular, image, and text modalities."""

from __future__ import annotations

from typing import Any

from arena.core.config import ModelConfig
from arena.core.target import Target
from arena.data.base import DatasetBundle
from arena.models.tabular import train_tabular_model


def train_model(
    dataset: DatasetBundle,
    config: ModelConfig,
    seed: int = 42,
    device: str = "cpu",
    X_override: Any | None = None,
    y_override: Any | None = None,
) -> Target:
    """Train a classifier matching `dataset.modality` and return a wrapped Target.

    The exact `ModelConfig` is stored in `target.metadata["model_config"]` so defences retrain
    with the baseline's schedule (otherwise clean-accuracy costs are confounded with it).

    DECISIONS (Phase A2, P6a): on imbalanced binary tabular tasks the model is fit on a stratified
    80% of the training data and its decision threshold is chosen to maximise macro-F1 on the
    other 20% (`metadata["decision_threshold"]`, used by `Target.predict` and so by every attack's
    success check). Tuning on the fitting data would be optimistic (random forests memorise it);
    argmax at 0.5 left bank_marketing models near the majority-class baseline. Poisoned
    retraining goes through the same path, so the victim also tunes on its (poisoned) data.
    """
    from arena.core.config import set_global_seed

    set_global_seed(seed)  # training is a function of `seed` alone, whoever calls it (defences, poisoning)
    if dataset.modality.value == "tabular" and dataset.is_imbalanced and dataset.num_classes == 2:
        return _train_thresholded(dataset, config, seed, device, X_override, y_override)
    target = _dispatch(dataset, config, seed, device, X_override, y_override)
    target.metadata["model_config"] = config.model_dump()
    return target


def _train_thresholded(dataset, config, seed, device, X_override, y_override) -> Target:  # noqa: ANN001
    import numpy as np
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    X = np.asarray(dataset.X_train if X_override is None else X_override)
    y = np.asarray(dataset.y_train if y_override is None else y_override, dtype=int)
    fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    target = _dispatch(dataset, config, seed, device, X[fit_idx], y[fit_idx])
    p = target.predict_proba(X[val_idx])[:, 1]
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    scores = [f1_score(y[val_idx], (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    t_best = float(grid[int(np.argmax(scores))]) if len(grid) else 0.5
    target.reset_queries()
    target.metadata.update(model_config=config.model_dump(), decision_threshold=t_best,
                           threshold_val_macro_f1=float(max(scores, default=0.0)), threshold_val_n=int(len(val_idx)))
    return target


def _dispatch(dataset, config, seed, device, X_override, y_override) -> Target:  # noqa: ANN001
    if config.name.startswith("zoo:"):
        if X_override is not None or y_override is not None:
            raise ValueError("Zoo checkpoints are frozen published models and cannot be retrained here.")
        from arena.models.zoo import load_zoo_target

        return load_zoo_target(config.name[4:], dataset, device=device)
    if dataset.modality.value == "tabular":
        return train_tabular_model(
            dataset, config, seed=seed, device=device, X_override=X_override, y_override=y_override
        )
    if dataset.modality.value == "image":
        from arena.models.image import train_image_model

        return train_image_model(
            dataset, config, seed=seed, device=device, X_override=X_override, y_override=y_override
        )
    if dataset.modality.value == "text":
        from arena.models.text import train_text_model

        return train_text_model(
            dataset, config, seed=seed, device=device, X_override=X_override, y_override=y_override
        )
    raise ValueError(f"Unsupported modality: {dataset.modality}")


__all__ = ["train_model"]
