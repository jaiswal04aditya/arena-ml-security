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

# DECISION: transformers are NOT fine-tuned on CPU here. We evaluate published fine-tuned
# checkpoints (TextAttack model zoo, Morris et al. 2020; HF SST-2 DistilBERT), the standard
# targets in adversarial-NLP papers. They are frozen, so poisoning (which needs retraining)
# is reported "not applicable" for them and measured on TF-IDF+LR instead.
_FINETUNED = {
    ("distilbert", "imdb"): "textattack/distilbert-base-uncased-imdb",
    ("bert", "imdb"): "textattack/bert-base-uncased-imdb",
    ("distilbert", "ag_news"): "textattack/distilbert-base-uncased-ag-news",
    ("bert", "ag_news"): "textattack/bert-base-uncased-ag-news",
    ("distilbert", "sst2"): "distilbert-base-uncased-finetuned-sst-2-english",
    ("bert", "sst2"): "textattack/bert-base-uncased-SST-2",
}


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
        arch = "distilbert" if "distil" in name else "bert"
        model_id = config.params.get("hf_id") or _FINETUNED.get((arch, dataset.name))
        if model_id is None:
            raise ValueError(f"No fine-tuned {arch} checkpoint registered for '{dataset.name}'; pass params.hf_id.")
        if X_override is not None or y_override is not None:
            raise ValueError("Transformer targets are frozen published checkpoints and cannot be retrained here.")
        return HuggingFaceTextTarget(
            model_id,
            num_classes=dataset.num_classes,
            max_length=int(config.params.get("max_length", 128)),
            device=device,
            constraints=dataset.constraints,
            name=f"{dataset.name}_{name}",
            metadata={"family": "huggingface", "model_name": name, "hf_id": model_id, "frozen": True},
        )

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
    return SklearnTarget(
        pipe,
        modality=dataset.modality,
        num_classes=dataset.num_classes,
        constraints=dataset.constraints,
        name=f"{dataset.name}_{name}",
        metadata=meta,
    )
