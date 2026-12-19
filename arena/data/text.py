"""Text dataset loaders (IMDb, SST-2, AG News) with deterministic offline corpora.

Includes natural cross-domain shift (IMDb -> SST-2 style shorter reviews) and
token/similarity constraints for adversarial text evaluation.
"""

from __future__ import annotations

import numpy as np

from arena.core.config import DataConfig
from arena.core.target import InputConstraints, Modality
from arena.data.base import DatasetBundle

POS_WORDS = [
    "excellent", "wonderful", "brilliant", "superb", "engaging", "charming",
    "delightful", "compelling", "uplifting", "masterful", "vivid", "refreshing",
    "touching", "remarkable", "entertaining", "impressive", "authentic", "polished",
]
NEG_WORDS = [
    "terrible", "awful", "boring", "dreadful", "tedious", "clumsy",
    "disappointing", "forgettable", "weak", "painful", "confusing", "flat",
    "shallow", "annoying", "mediocre", "lifeless", "uninspired", "predictable",
]
NEUTRAL_CONTEXT = [
    "the", "movie", "film", "story", "director", "cast", "pacing", "dialogue",
    "ending", "scene", "script", "performance", "soundtrack", "visuals", "felt",
    "remained", "overall", "while", "with", "this", "that", "from", "about",
]

TOPIC_VOCAB = {
    0: ["market", "stocks", "earnings", "investors", "bank", "revenue", "growth", "trade", "economy", "shares", "quarter", "profit"],
    1: ["team", "coach", "season", "match", "victory", "goal", "league", "player", "championship", "score", "tournament", "defense"],
    2: ["software", "chip", "network", "research", "model", "device", "launch", "server", "battery", "security", "cloud", "processor"],
    3: ["treaty", "summit", "minister", "border", "election", "diplomat", "policy", "council", "sanctions", "aid", "alliance", "region"],
}
TOPIC_NAMES = ["business", "sports", "sci_tech", "world"]


def _generate_sentiment(
    n_samples: int, seed: int, min_len: int = 8, max_len: int = 18, noise_prob: float = 0.14
) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    labels = rng.integers(0, 2, size=n_samples)
    for y in labels:
        length = int(rng.integers(min_len, max_len + 1))
        sentiment_pool = POS_WORDS if y == 1 else NEG_WORDS
        opposite_pool = NEG_WORDS if y == 1 else POS_WORDS
        n_signal = max(2, length // 3)
        tokens: list[str] = []
        for _ in range(n_signal):
            pool = opposite_pool if rng.random() < noise_prob else sentiment_pool
            tokens.append(str(rng.choice(pool)))
        for _ in range(length - n_signal):
            tokens.append(str(rng.choice(NEUTRAL_CONTEXT)))
        rng.shuffle(tokens)
        texts.append(" ".join(tokens))
    return texts, labels


def _generate_ag_news(n_samples: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    labels = rng.integers(0, 4, size=n_samples)
    for y in labels:
        length = int(rng.integers(9, 17))
        pool = TOPIC_VOCAB[int(y)]
        n_signal = max(3, length // 2)
        tokens = [str(rng.choice(pool)) for _ in range(n_signal)]
        for _ in range(length - n_signal):
            other_cls = int(rng.integers(0, 4))
            if rng.random() < 0.35:
                tokens.append(str(rng.choice(TOPIC_VOCAB[other_cls])))
            else:
                tokens.append(str(rng.choice(NEUTRAL_CONTEXT[:10] + ["report", "announced", "today", "global"])))
        rng.shuffle(tokens)
        texts.append(" ".join(tokens))
    return texts, labels


def _try_hf_text(
    name: str, n_train: int, n_test: int, seed: int
) -> tuple[list[str], np.ndarray, list[str], np.ndarray, int, list[str]] | None:
    try:
        from datasets import load_dataset as hf_load
    except ImportError:
        return None
    try:
        rng = np.random.default_rng(seed)
        if name == "imdb":
            ds = hf_load("imdb")
            tr_field, te_split = "text", "test"
            n_cls, cls_names = 2, ["negative", "positive"]
        elif name == "sst2":
            ds = hf_load("glue", "sst2")
            tr_field, te_split = "sentence", "validation"
            n_cls, cls_names = 2, ["negative", "positive"]
        elif name == "ag_news":
            ds = hf_load("ag_news")
            tr_field, te_split = "text", "test"
            n_cls, cls_names = 4, TOPIC_NAMES
        else:
            return None

        tr_idx = rng.choice(len(ds["train"]), size=min(n_train, len(ds["train"])), replace=False)
        te_idx = rng.choice(len(ds[te_split]), size=min(n_test, len(ds[te_split])), replace=False)
        X_train = [str(ds["train"][int(i)][tr_field]) for i in tr_idx]
        y_train = np.array([int(ds["train"][int(i)]["label"]) for i in tr_idx], dtype=int)
        X_test = [str(ds[te_split][int(i)][tr_field]) for i in te_idx]
        y_test = np.array([int(ds[te_split][int(i)]["label"]) for i in te_idx], dtype=int)
        return X_train, y_train, X_test, y_test, n_cls, cls_names
    except Exception:
        return None


def load_text_dataset(config: DataConfig, seed: int = 42) -> DatasetBundle:
    """Load IMDb, SST-2, or AG News with shift split and edit constraints."""
    name = config.name.lower()
    n_train = int(config.max_train_samples or 400)
    n_test = int(config.max_test_samples or 150)

    source = "synthetic-offline"
    loaded = _try_hf_text(name, n_train, n_test, seed) if config.allow_download else None

    if loaded is not None:
        X_train, y_train, X_test, y_test, num_classes, class_names = loaded
        source = f"huggingface-{name}"
    else:
        if name == "imdb":
            X_train, y_train = _generate_sentiment(n_train, seed, min_len=12, max_len=24, noise_prob=0.14)
            X_test, y_test = _generate_sentiment(n_test, seed + 100, min_len=12, max_len=24, noise_prob=0.14)
            num_classes, class_names = 2, ["negative", "positive"]
        elif name == "sst2":
            X_train, y_train = _generate_sentiment(n_train, seed, min_len=6, max_len=12, noise_prob=0.16)
            X_test, y_test = _generate_sentiment(n_test, seed + 100, min_len=6, max_len=12, noise_prob=0.16)
            num_classes, class_names = 2, ["negative", "positive"]
        elif name == "ag_news":
            X_train, y_train = _generate_ag_news(n_train, seed)
            X_test, y_test = _generate_ag_news(n_test, seed + 100)
            num_classes, class_names = 4, TOPIC_NAMES
        else:
            raise ValueError(f"Unsupported text dataset: {config.name}")

    # Natural cross-domain shift: IMDb <-> SST-2 style, AG News noisy topic shift
    if name in ("imdb", "sst2"):
        X_shift, y_shift = _generate_sentiment(
            n_test, seed + 300, min_len=5, max_len=10, noise_prob=0.25
        )
        shift_name = "imdb_to_sst2_shift" if name == "imdb" else "sst2_noise_shift"
    else:
        X_shift, y_shift = _generate_ag_news(n_test, seed + 300)
        X_shift = [t + " breaking update" for t in X_shift]
        shift_name = "ag_news_domain_shift"

    constraints = InputConstraints(
        text_min_similarity=float(config.params.get("text_min_similarity", 0.65)),
        text_max_edit_ratio=float(config.params.get("text_max_edit_ratio", 0.30)),
    )
    return DatasetBundle(
        name=name,
        modality=Modality.TEXT,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=num_classes,
        constraints=constraints,
        X_shift=X_shift,
        y_shift=y_shift,
        shift_name=shift_name,
        class_names=class_names,
        is_imbalanced=False,
        primary_metric="accuracy",
        metadata={"source": source, "seed": seed},
    )
