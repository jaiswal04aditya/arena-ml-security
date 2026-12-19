"""Dataset loader dispatch across tabular, image, and text modalities."""

from __future__ import annotations

from arena.core.config import DataConfig
from arena.data.base import DatasetBundle, select_attack_subset
from arena.data.tabular import load_tabular_dataset


def load_dataset(config: DataConfig, seed: int = 42) -> DatasetBundle:
    """Dispatch dataset loading based on `config.modality`."""
    if config.modality == "tabular":
        return load_tabular_dataset(config, seed=seed)
    if config.modality == "image":
        from arena.data.image import load_image_dataset

        return load_image_dataset(config, seed=seed)
    if config.modality == "text":
        from arena.data.text import load_text_dataset

        return load_text_dataset(config, seed=seed)
    raise ValueError(f"Unsupported modality: {config.modality}")


__all__ = ["DatasetBundle", "load_dataset", "select_attack_subset"]
