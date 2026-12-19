"""Text model trainers: TF-IDF + LogisticRegression and optional HuggingFace transformers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from arena.core.config import ModelConfig
from arena.core.target import HuggingFaceTextTarget, SklearnTarget, Target
from arena.data.base import DatasetBundle


def train_text_model(
    dataset: DatasetBundle,
    config: ModelConfig,
    seed: int = 42,
    device: str = "cpu",
    X_override: Sequence[str] | None = None,
    y_override: np.ndarray | None = None,
) -> Target:
    """Train a text classifier (`tfidf_logreg`, `distilbert`, `bert_base`)."""
    X_train = list(dataset.X_train if X_override is None else X_override)
    y_train = np.asarray(dataset.y_train if y_override is None else y_override, dtype=int)
    name = config.name.lower()

    if name in ("distilbert", "bert", "bert_base"):
        if config.params.get("allow_download", False):
            try:
                model_id = "distilbert-base-uncased" if "distil" in name else "bert-base-uncased"
                target = HuggingFaceTextTarget(
                    model_id,
                    num_classes=dataset.num_classes,
                    device=device,
                    constraints=dataset.constraints,
                    name=f"{dataset.name}_{name}",
                    metadata={"family": "huggingface", "model_name": name, "hf_id": model_id},
                )
                return target
            except Exception:
                pass
        # Offline-first fallback: TF-IDF + LogReg marked clearly in metadata
        fallback_note = "hf-offline-fallback-to-tfidf-logreg"
    else:
        fallback_note = ""

    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=int(config.params.get("max_features", 3000)),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    C=float(config.params.get("C", 3.0)),
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    meta = {"family": "sklearn", "model_name": name}
    if fallback_note:
        meta["note"] = fallback_note
    return SklearnTarget(
        pipe,
        modality=dataset.modality,
        num_classes=dataset.num_classes,
        constraints=dataset.constraints,
        name=f"{dataset.name}_{name}",
        metadata=meta,
    )
