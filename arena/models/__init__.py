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
    """
    target = _dispatch(dataset, config, seed, device, X_override, y_override)
    target.metadata["model_config"] = config.model_dump()
    return target


def _dispatch(dataset, config, seed, device, X_override, y_override) -> Target:  # noqa: ANN001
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
