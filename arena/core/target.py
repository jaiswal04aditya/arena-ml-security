"""Model-agnostic Target interface and framework adapters.

Every classifier under test is wrapped as a `Target` exposing:
- `predict_proba(X)` returning (n, num_classes) probabilities
- optional `gradient(X, y)` for white-box attacks (`has_gradients`)
- `modality` tag (image / tabular / text)
- `constraints` (`InputConstraints`) describing valid input domain
- thread-safe `query_counter` tracking prediction and gradient queries
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Modality(str, Enum):
    """Supported data modalities."""

    IMAGE = "image"
    TABULAR = "tabular"
    TEXT = "text"


@dataclass
class InputConstraints:
    """Domain validity constraints for adversarial perturbations.

    Attributes:
        clip_min: Per-feature or scalar lower bound (tabular/image).
        clip_max: Per-feature or scalar upper bound (tabular/image).
        immutable_indices: Feature indices that attacks must never modify.
        integer_indices: Feature indices that must remain integral.
        categorical_domains: Mapping from feature index -> list of valid values.
        categorical_groups: One-hot column index groups (exactly one 1 per group).
        feature_names: Optional ordered feature names.
        text_min_similarity: Minimum embedding/lexical cosine similarity for text edits.
        text_max_edit_ratio: Maximum fraction of tokens an attacker may modify.
    """

    clip_min: float | np.ndarray | None = None
    clip_max: float | np.ndarray | None = None
    immutable_indices: list[int] = field(default_factory=list)
    integer_indices: list[int] = field(default_factory=list)
    categorical_domains: dict[int, list[float]] = field(default_factory=dict)
    categorical_groups: list[list[int]] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    text_min_similarity: float = 0.7
    text_max_edit_ratio: float = 0.25

    def box(self, X_orig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-sample valid box: the declared range widened to contain the original point.

        DECISIONS (Phase A1): the range comes from the TRAINING split, so a test row can lie
        outside it; clipping such a row would move it arbitrarily far (synthetic adult: 1.37 sigma
        at eps 0.3). The box never forces a move away from the original value.
        """
        orig = np.asarray(X_orig, dtype=np.float64)
        cmin = -np.inf if self.clip_min is None else np.asarray(self.clip_min, dtype=np.float64)
        cmax = np.inf if self.clip_max is None else np.asarray(self.clip_max, dtype=np.float64)
        return np.minimum(cmin, orig), np.maximum(cmax, orig)

    def project_tabular(self, X_adv: np.ndarray, X_orig: np.ndarray) -> np.ndarray:
        """Project perturbed tabular samples back into the valid domain."""
        out = np.array(X_adv, dtype=np.float64, copy=True)
        orig = np.asarray(X_orig, dtype=np.float64)

        if self.clip_min is not None or self.clip_max is not None:
            out = np.clip(out, *self.box(orig))

        # DECISIONS (Phase A1): integer features round TOWARD the original value (truncate the
        # change), never to nearest. Nearest rounding turned a 0.77-unit step into 1 unit and broke
        # the L-inf budget (adult: realised 0.39 sigma at eps 0.3, 1.17 sigma at eps 1.0).
        # Truncation never grows |delta|, so the epsilon ball and the box are both preserved.
        for idx in self.integer_indices:
            if 0 <= idx < out.shape[1]:
                o = orig[:, idx]
                out[:, idx] = np.where(np.isclose(o, np.rint(o)), o + np.trunc(out[:, idx] - o + 1e-9 * np.sign(out[:, idx] - o)),
                                       np.rint(out[:, idx]))

        for idx, allowed in self.categorical_domains.items():
            if 0 <= idx < out.shape[1] and len(allowed) > 0:
                allowed_arr = np.asarray(allowed, dtype=np.float64)
                diffs = np.abs(out[:, idx : idx + 1] - allowed_arr[None, :])
                nearest = np.argmin(diffs, axis=1)
                out[:, idx] = allowed_arr[nearest]

        for group in self.categorical_groups:
            valid_g = [g for g in group if 0 <= g < out.shape[1]]
            if not valid_g:
                continue
            sub = out[:, valid_g]
            winners = np.argmax(sub, axis=1)
            projected = np.zeros_like(sub)
            projected[np.arange(len(sub)), winners] = 1.0
            out[:, valid_g] = projected

        for idx in self.immutable_indices:
            if 0 <= idx < out.shape[1]:
                out[:, idx] = orig[:, idx]

        return out

    def check_tabular_validity(
        self, X_adv: np.ndarray, X_orig: np.ndarray, tol: float = 1e-6
    ) -> dict[str, Any]:
        """Verify that every perturbed tabular row respects all constraints."""
        adv = np.asarray(X_adv, dtype=np.float64)
        orig = np.asarray(X_orig, dtype=np.float64)
        violations: dict[str, int] = {
            "range": 0,
            "immutable": 0,
            "integer": 0,
            "categorical": 0,
            "one_hot": 0,
        }

        cmin, cmax = self.box(orig)
        violations["range"] += int(np.sum(adv < cmin - tol)) + int(np.sum(adv > cmax + tol))

        for idx in self.immutable_indices:
            if 0 <= idx < adv.shape[1]:
                violations["immutable"] += int(np.sum(np.abs(adv[:, idx] - orig[:, idx]) > tol))

        for idx in self.integer_indices:
            if 0 <= idx < adv.shape[1]:
                violations["integer"] += int(np.sum(np.abs(adv[:, idx] - np.rint(adv[:, idx])) > tol))

        for idx, allowed in self.categorical_domains.items():
            if 0 <= idx < adv.shape[1] and allowed:
                allowed_arr = np.asarray(allowed, dtype=np.float64)
                min_dist = np.min(np.abs(adv[:, idx : idx + 1] - allowed_arr[None, :]), axis=1)
                violations["categorical"] += int(np.sum(min_dist > tol))

        for group in self.categorical_groups:
            valid_g = [g for g in group if 0 <= g < adv.shape[1]]
            if not valid_g:
                continue
            sub = adv[:, valid_g]
            row_sums = np.sum(sub, axis=1)
            binary_ok = np.all((np.abs(sub) <= tol) | (np.abs(sub - 1.0) <= tol), axis=1)
            sum_ok = np.abs(row_sums - 1.0) <= tol
            violations["one_hot"] += int(np.sum(~(binary_ok & sum_ok)))

        total = sum(violations.values())
        return {"valid": total == 0, "total_violations": total, "violations": violations}


    def valid_rows(self, X_adv: np.ndarray, X_orig: np.ndarray, tol: float = 1e-6) -> np.ndarray:
        """Boolean mask of the rows that satisfy every constraint (row-level `check_tabular_validity`)."""
        adv, orig = np.asarray(X_adv, dtype=np.float64), np.asarray(X_orig, dtype=np.float64)
        d = adv.shape[1]
        cmin, cmax = self.box(orig)
        ok = np.all((adv >= cmin - tol) & (adv <= cmax + tol), axis=1)
        imm = [i for i in self.immutable_indices if 0 <= i < d]
        ok &= np.all(np.abs(adv[:, imm] - orig[:, imm]) <= tol, axis=1)
        ints = adv[:, [i for i in self.integer_indices if 0 <= i < d]]
        ok &= np.all(np.abs(ints - np.rint(ints)) <= tol, axis=1)
        for idx, allowed in self.categorical_domains.items():
            if 0 <= idx < d and allowed:
                ok &= np.min(np.abs(adv[:, idx : idx + 1] - np.asarray(allowed, dtype=np.float64)[None, :]), axis=1) <= tol
        for group in self.categorical_groups:
            sub = adv[:, [g for g in group if 0 <= g < d]]
            if sub.shape[1]:
                ok &= np.all((np.abs(sub) <= tol) | (np.abs(sub - 1.0) <= tol), axis=1) & (np.abs(sub.sum(axis=1) - 1.0) <= tol)
        return ok


class QueryCounter:
    """Thread-safe query counter tracking black-box and white-box calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.predict_queries: int = 0
        self.predict_batches: int = 0
        self.gradient_queries: int = 0
        self.start_time: float = time.perf_counter()

    def record_predict(self, n_samples: int) -> None:
        with self._lock:
            self.predict_queries += int(n_samples)
            self.predict_batches += 1

    def record_gradient(self, n_samples: int) -> None:
        with self._lock:
            self.gradient_queries += int(n_samples)

    @property
    def total_queries(self) -> int:
        with self._lock:
            return self.predict_queries + self.gradient_queries

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.start_time

    def reset(self) -> None:
        with self._lock:
            self.predict_queries = 0
            self.predict_batches = 0
            self.gradient_queries = 0
            self.start_time = time.perf_counter()

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "predict_queries": self.predict_queries,
                "predict_batches": self.predict_batches,
                "gradient_queries": self.gradient_queries,
                "total_queries": self.predict_queries + self.gradient_queries,
                "elapsed_seconds": round(time.perf_counter() - self.start_time, 6),
            }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -500.0, 500.0)))


def _ensure_proba(probs: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    """Normalize arbitrary probability/logit outputs to valid 2D probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        if np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):  # raw binary scores: the boundary is 0
            arr = _sigmoid(arr)
        arr = np.stack([1.0 - arr, arr], axis=1)
    is_proba = np.all(arr >= -1e-6) and np.all(arr <= 1.0 + 1e-6) and np.allclose(arr.sum(axis=1), 1.0, atol=1e-2)
    if is_proba:
        arr = np.clip(arr, 1e-12, None)
    if not is_proba:
        # Numerically stable softmax on the raw scores/logits. Clipping them first would erase every
        # negative score and so change the predicted class.
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        exps = np.exp(shifted)
        arr = exps / np.sum(exps, axis=1, keepdims=True)
    else:
        arr = arr / np.sum(arr, axis=1, keepdims=True)
    if num_classes is not None and arr.shape[1] < num_classes:
        padded = np.zeros((arr.shape[0], num_classes), dtype=np.float64)
        padded[:, : arr.shape[1]] = arr
        arr = padded
    return arr


class Target(ABC):
    """Model-agnostic classifier wrapper for red/blue evaluation."""

    def __init__(
        self,
        modality: Modality | str,
        num_classes: int,
        constraints: InputConstraints | None = None,
        name: str = "target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.modality = Modality(modality)
        self.num_classes = int(num_classes)
        self.constraints = constraints or InputConstraints()
        self.name = name
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.query_counter = QueryCounter()
        self.raw_model: Any = None

    @abstractmethod
    def _predict_proba_impl(self, X: Any) -> np.ndarray:
        """Subclasses implement probability inference without touching counter."""

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return (n_samples, num_classes) class probabilities and count queries."""
        n = len(X)
        self.query_counter.record_predict(n)
        if n == 0:
            return np.empty((0, self.num_classes), dtype=np.float64)
        probs = self._predict_proba_impl(X)
        return _ensure_proba(probs, self.num_classes)

    def predict(self, X: Any) -> np.ndarray:
        """Return predicted labels: argmax, or P(class 1) >= metadata["decision_threshold"] for
        binary targets whose threshold was tuned on validation data (imbalanced tasks)."""
        p = self.predict_proba(X)
        t = self.metadata.get("decision_threshold")
        if t is not None and self.num_classes == 2:
            return (p[:, 1] >= float(t)).astype(int)
        return np.argmax(p, axis=1)

    @property
    def has_gradients(self) -> bool:
        """Whether this target provides exact input gradients (white-box)."""
        return False

    def gradient(self, X: Any, y: np.ndarray) -> np.ndarray:
        """Return d(CrossEntropyLoss(model(X), y)) / dX for white-box attacks."""
        raise NotImplementedError(f"Target '{self.name}' does not expose gradients.")

    def reset_queries(self) -> None:
        self.query_counter.reset()

    def get_query_stats(self) -> dict[str, int | float]:
        return self.query_counter.snapshot()


class SklearnTarget(Target):
    """Adapter for scikit-learn classifiers and Pipelines."""

    def __init__(
        self,
        model: Any,
        modality: Modality | str = Modality.TABULAR,
        num_classes: int | None = None,
        constraints: InputConstraints | None = None,
        name: str = "sklearn_target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        classes = getattr(model, "classes_", None)
        if num_classes is None:
            num_classes = len(classes) if classes is not None else 2
        super().__init__(modality, num_classes, constraints, name, metadata)
        self.raw_model = model
        self._has_linear_grad = self._detect_linear_model(model)

    @staticmethod
    def _detect_linear_model(model: Any) -> bool:
        """Check if sklearn model is logistic regression (optionally behind StandardScaler)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        if isinstance(model, LogisticRegression):
            return True
        if isinstance(model, Pipeline) and isinstance(model.steps[-1][1], LogisticRegression):
            if len(model.steps) == 1:
                return True
            if len(model.steps) == 2 and hasattr(model.steps[0][1], "scale_"):
                return True
        return False

    def _class_columns(self, classes: Any, n_cols: int) -> np.ndarray:
        """Output column of each model class. A model that saw fewer classes than `num_classes` keeps
        its integer labels as columns (classes 0 and 2 of 3); otherwise columns follow `classes_`."""
        if classes is not None and len(classes) == n_cols < self.num_classes:
            arr = np.asarray(classes)
            if arr.dtype.kind in "iub" and arr.min() >= 0 and arr.max() < self.num_classes:
                return arr.astype(int)
        return np.arange(n_cols)

    def _align(self, probs: np.ndarray, classes: Any) -> np.ndarray:
        cols = self._class_columns(classes, probs.shape[1])
        if probs.shape[1] >= self.num_classes:
            return probs
        out = np.zeros((len(probs), self.num_classes), dtype=np.float64)
        out[:, cols] = probs
        return out

    def _named(self, X: Any) -> Any:
        """Give a model trained on a DataFrame its column names back; some pipelines select columns by name.

        `metadata["categories"]` maps text columns, held as codes in X, to their values.
        """
        names = getattr(self.raw_model, "feature_names_in_", None)
        if names is None or not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[1] != len(names):
            return X
        import pandas as pd

        df = pd.DataFrame(X, columns=names)
        for col, values in self.metadata.get("categories", {}).items():
            df[col] = np.asarray(values, dtype=object)[df[col].to_numpy().round().astype(int)]
        return df

    def _predict_proba_impl(self, X: Any) -> np.ndarray:
        X = self._named(X)
        classes = getattr(self.raw_model, "classes_", None)
        if hasattr(self.raw_model, "predict_proba"):
            return self._align(np.asarray(self.raw_model.predict_proba(X)), classes)
        if hasattr(self.raw_model, "decision_function"):
            scores = np.asarray(self.raw_model.decision_function(X), dtype=np.float64)
            # A binary decision function is one signed score per row with its boundary at 0.
            return self._align(_ensure_proba(_sigmoid(scores) if scores.ndim == 1 else scores), classes)
        preds = np.asarray(self.raw_model.predict(X))
        if classes is not None:
            preds = np.searchsorted(classes, preds)
            preds = self._class_columns(classes, len(classes))[preds]
        onehot = np.zeros((len(preds), self.num_classes), dtype=np.float64)
        onehot[np.arange(len(preds)), preds.astype(int)] = 1.0
        return onehot

    @property
    def has_gradients(self) -> bool:
        return self._has_linear_grad and self.modality != Modality.TEXT

    def gradient(self, X: Any, y: np.ndarray) -> np.ndarray:
        if not self.has_gradients:
            raise NotImplementedError(f"SklearnTarget '{self.name}' has no analytical gradient.")
        from sklearn.pipeline import Pipeline

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        self.query_counter.record_gradient(len(X_arr))

        if isinstance(self.raw_model, Pipeline):
            scaler = self.raw_model.steps[0][1] if len(self.raw_model.steps) == 2 else None
            clf = self.raw_model.steps[-1][1]
        else:
            scaler = None
            clf = self.raw_model

        X_scaled = np.asarray(scaler.transform(self._named(X_arr))) if scaler is not None else self._named(X_arr)
        classes = getattr(clf, "classes_", None)
        raw = np.asarray(clf.predict_proba(X_scaled))
        probs = _ensure_proba(self._align(raw, classes), self.num_classes)
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(y_arr)), y_arr] = 1.0
        diff = probs - onehot  # dL/dz

        coef = np.asarray(clf.coef_, dtype=np.float64)
        # coef rows follow clf.classes_, which can miss classes absent from a tiny training set.
        cls = self._class_columns(classes, raw.shape[1])
        if coef.shape[0] == 1:
            # Binary logistic: z = w.x + b, dL/dx = (p_pos - y_pos) * w
            grad_scaled = diff[:, cls[-1:]] * coef
        else:
            grad_scaled = diff[:, cls] @ coef

        if scaler is not None and hasattr(scaler, "scale_") and scaler.scale_ is not None:
            scale = np.where(np.abs(scaler.scale_) < 1e-12, 1.0, scaler.scale_)
            return grad_scaled / scale
        return grad_scaled


class XGBoostTarget(Target):
    """Adapter for XGBoost classifiers."""

    def __init__(
        self,
        model: Any,
        modality: Modality | str = Modality.TABULAR,
        num_classes: int | None = None,
        constraints: InputConstraints | None = None,
        name: str = "xgboost_target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if num_classes is None:
            n_cls = getattr(model, "n_classes_", None)
            num_classes = int(n_cls) if n_cls is not None else 2
        super().__init__(modality, num_classes, constraints, name, metadata)
        self.raw_model = model

    def _predict_proba_impl(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        return np.asarray(self.raw_model.predict_proba(X_arr), dtype=np.float64)


class PyTorchTarget(Target):
    """Adapter for PyTorch nn.Module classifiers with exact cross-entropy gradients."""

    def __init__(
        self,
        model: Any,
        modality: Modality | str,
        num_classes: int,
        constraints: InputConstraints | None = None,
        device: str = "cpu",
        batch_size: int = 128,
        name: str = "pytorch_target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(modality, num_classes, constraints, name, metadata)
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.raw_model = model.to(self.device)
        self.raw_model.eval()

    def _predict_proba_impl(self, X: Any) -> np.ndarray:
        torch = self.torch
        X_arr = np.asarray(X, dtype=np.float32)
        outputs: list[np.ndarray] = []
        self.raw_model.eval()
        with torch.no_grad():
            for i in range(0, len(X_arr), self.batch_size):
                batch = torch.from_numpy(X_arr[i : i + self.batch_size]).to(self.device)
                logits = self.raw_model(batch)
                probs = torch.softmax(logits, dim=-1)
                outputs.append(probs.cpu().numpy())
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0, self.num_classes))

    @property
    def has_gradients(self) -> bool:
        return True

    def gradient(self, X: Any, y: np.ndarray) -> np.ndarray:
        torch = self.torch
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.query_counter.record_gradient(len(X_arr))
        grads: list[np.ndarray] = []
        self.raw_model.eval()
        for i in range(0, len(X_arr), self.batch_size):
            bx = torch.from_numpy(X_arr[i : i + self.batch_size]).to(self.device)
            bx.requires_grad_(True)
            by = torch.from_numpy(y_arr[i : i + self.batch_size]).to(self.device)
            logits = self.raw_model(bx)
            loss = torch.nn.functional.cross_entropy(logits, by, reduction="sum")
            self.raw_model.zero_grad(set_to_none=True)
            loss.backward()
            if bx.grad is None:
                grads.append(np.zeros_like(X_arr[i : i + self.batch_size], dtype=np.float64))
            else:
                grads.append(bx.grad.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(grads, axis=0) if grads else np.empty_like(X_arr, dtype=np.float64)


class ONNXTarget(Target):
    """Thin adapter for ONNX Runtime inference sessions."""

    def __init__(
        self,
        model_path_or_session: Any,
        modality: Modality | str = Modality.TABULAR,
        num_classes: int = 2,
        constraints: InputConstraints | None = None,
        name: str = "onnx_target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(modality, num_classes, constraints, name, metadata)
        import onnxruntime as ort

        if isinstance(model_path_or_session, (str, bytes)) or hasattr(model_path_or_session, "__fspath__"):
            self.raw_model = ort.InferenceSession(
                str(model_path_or_session), providers=["CPUExecutionProvider"]
            )
        else:
            self.raw_model = model_path_or_session
        self.input_name = self.raw_model.get_inputs()[0].name

    def _predict_proba_impl(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        outputs = self.raw_model.run(None, {self.input_name: X_arr})
        # skl2onnx returns [labels, list_of_dicts] or [labels, proba_array]
        for out in outputs:
            if isinstance(out, list) and out and isinstance(out[0], dict):
                keys = sorted(out[0].keys())
                return np.array([[row[k] for k in keys] for row in out], dtype=np.float64)
            arr = np.asarray(out)
            if arr.ndim == 2:
                return arr.astype(np.float64)
        return np.asarray(outputs[0], dtype=np.float64)


class HuggingFaceTextTarget(Target):
    """Thin lazy adapter for HuggingFace sequence-classification models."""

    def __init__(
        self,
        model_name_or_path: str | Any,
        tokenizer: Any | None = None,
        num_classes: int = 2,
        max_length: int = 128,
        device: str = "cpu",
        batch_size: int = 16,
        constraints: InputConstraints | None = None,
        name: str = "hf_text_target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(Modality.TEXT, num_classes, constraints, name, metadata)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        if isinstance(model_name_or_path, str):
            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name_or_path)
            self.raw_model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path, num_labels=num_classes
            ).to(self.device)
        else:
            if tokenizer is None:
                raise ValueError("tokenizer is required when passing an instantiated HF model.")
            self.tokenizer = tokenizer
            self.raw_model = model_name_or_path.to(self.device)
        self.raw_model.eval()

    def _predict_proba_impl(self, X: Sequence[str]) -> np.ndarray:
        torch = self.torch
        texts = list(X)
        outputs: list[np.ndarray] = []
        self.raw_model.eval()
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(
                    texts[i : i + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.raw_model(**enc).logits
                probs = torch.softmax(logits, dim=-1)
                outputs.append(probs.cpu().numpy())
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0, self.num_classes))


class CallableTarget(Target):
    """Wrap any predict_proba callable (and optional gradient callable) as a Target.

    Used for wrapping defended pipelines (preprocessing, smoothing, BPDA, ensembles)
    and fast deterministic unit test doubles.
    """

    def __init__(
        self,
        predict_proba_fn: Callable[[Any], np.ndarray],
        modality: Modality | str,
        num_classes: int,
        constraints: InputConstraints | None = None,
        gradient_fn: Callable[[Any, np.ndarray], np.ndarray] | None = None,
        name: str = "callable_target",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(modality, num_classes, constraints, name, metadata)
        self._predict_proba_fn = predict_proba_fn
        self._gradient_fn = gradient_fn
        self.raw_model = predict_proba_fn

    def _predict_proba_impl(self, X: Any) -> np.ndarray:
        return self._predict_proba_fn(X)

    @property
    def has_gradients(self) -> bool:
        return self._gradient_fn is not None

    def gradient(self, X: Any, y: np.ndarray) -> np.ndarray:
        if self._gradient_fn is None:
            raise NotImplementedError(f"CallableTarget '{self.name}' has no gradient function.")
        self.query_counter.record_gradient(len(X))
        return self._gradient_fn(X, y)
