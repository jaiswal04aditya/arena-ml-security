"""Common DatasetBundle container and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from arena.core.target import InputConstraints, Modality


@dataclass
class DatasetBundle:
    """Self-contained train/val/test split plus constraints and shift sets.

    Preprocessing is strictly fit on `X_train` only.
    """

    name: str
    modality: Modality
    X_train: Any
    y_train: np.ndarray
    X_test: Any
    y_test: np.ndarray
    num_classes: int
    constraints: InputConstraints
    X_val: Any | None = None
    y_val: np.ndarray | None = None
    X_shift: Any | None = None
    y_shift: np.ndarray | None = None
    shift_name: str | None = None
    feature_names: list[str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    is_imbalanced: bool = False
    primary_metric: str = "accuracy"
    preprocessor: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.y_train = np.asarray(self.y_train, dtype=int)
        self.y_test = np.asarray(self.y_test, dtype=int)
        if self.y_val is not None:
            self.y_val = np.asarray(self.y_val, dtype=int)
        if self.y_shift is not None:
            self.y_shift = np.asarray(self.y_shift, dtype=int)
        if not self.class_names:
            self.class_names = [f"class_{i}" for i in range(self.num_classes)]
        # Auto-detect severe class imbalance: largest/smallest class ratio > 5. (A "minority share
        # < 10%" rule wrongly flags balanced 10-class data such as CIFAR-10, where every class is ~10%.)
        if len(self.y_train) > 0:
            _, counts = np.unique(self.y_train, return_counts=True)
            if len(counts) > 1 and float(np.max(counts) / np.min(counts)) > 5.0:
                self.is_imbalanced = True
                self.primary_metric = "macro_f1"


def select_attack_subset(
    target: Any,
    X: Any,
    y: np.ndarray,
    max_samples: int = 100,
    seed: int = 42,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Select up to `max_samples` initially-correct test samples for attack eval.

    Returns `(X_sub, y_sub, orig_indices)`. Finding the correct samples is set-up, not attacking, so it is
    not charged to the target's query counter: a test set larger than the budget used to stop PGD after
    one step and Square before its first.
    """
    counter = getattr(target, "query_counter", None)
    before = vars(counter).copy() if counter is not None else {}
    preds = target.predict(X)
    if counter is not None:
        vars(counter).update(before)
    correct_idx = np.where(preds == np.asarray(y, dtype=int))[0]
    if len(correct_idx) == 0:
        empty_idx = np.array([], dtype=int)
        if isinstance(X, np.ndarray):
            return X[:0], y[:0], empty_idx
        return [], y[:0], empty_idx

    rng = np.random.default_rng(seed)
    if len(correct_idx) > max_samples:
        chosen = np.sort(rng.choice(correct_idx, size=max_samples, replace=False))
    else:
        chosen = correct_idx

    if isinstance(X, np.ndarray):
        return X[chosen], y[chosen], chosen
    return [X[int(i)] for i in chosen], y[chosen], chosen
