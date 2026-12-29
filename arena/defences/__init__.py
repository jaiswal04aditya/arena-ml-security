"""Composable Blue Team defences implementing `apply(target, dataset) -> Target`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from arena.core.config import ModelConfig
from arena.core.target import CallableTarget, Modality, Target
from arena.data.base import DatasetBundle
from arena.models import train_model


def _infer_cfg(target: Target, **overrides: Any) -> ModelConfig:
    if "model_config" in target.metadata:
        cfg = dict(target.metadata["model_config"])
        cfg["params"] = {**cfg.get("params", {}), **overrides.pop("params", {})}
        return ModelConfig(**{**cfg, **overrides})
    mname = str(target.metadata.get("model_name", "")).lower()
    if not mname:
        mname = "logreg" if target.modality == Modality.TABULAR else ("cnn" if target.modality == Modality.IMAGE else "tfidf_logreg")
    params: dict[str, Any] = {
        "name": mname,
        "epochs": 5 if target.modality == Modality.IMAGE else 3,
        "batch_size": 24,
        "learning_rate": 0.005,
        "n_estimators": 40,
        "max_depth": 4,
    }
    params.update(overrides)
    return ModelConfig(**params)


@dataclass
class Defence(ABC):
    """Base interface for composable ML defences."""

    name: str = "base_defence"
    category: str = "evasion"  # evasion | poisoning | preprocessing | robustness

    @abstractmethod
    def apply(
        self,
        target: Target,
        dataset: DatasetBundle,
        *,
        seed: int = 42,
        device: str = "cpu",
        X_train_override: Any | None = None,
        y_train_override: np.ndarray | None = None,
    ) -> Target:
        """Return a defended Target (wrapper or retrained model)."""


class IdentityDefence(Defence):
    name = "none"
    category = "baseline"

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        return target


class InputPreprocessingDefence(Defence):
    """Deliberate weak control: bit-depth/feature quantization (breaks naive gradients, falls to BPDA)."""

    name = "input_preprocessing"
    category = "preprocessing"

    def __init__(self, levels: int = 8) -> None:
        self.levels = levels

    def _preprocess(self, X: Any, modality: Modality, preprocessor: Any = None) -> Any:
        if modality == Modality.IMAGE:
            arr = np.asarray(X, dtype=np.float32)
            q = np.round(arr * self.levels) / self.levels
            # Slight box smoothing across spatial dims
            pad = np.pad(q, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
            smooth = (
                pad[:, :, :-2, 1:-1] + pad[:, :, 2:, 1:-1]
                + pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:]
                + 2.0 * q
            ) / 6.0
            return np.clip(smooth, 0.0, 1.0).astype(np.float32)
        if modality == Modality.TABULAR:
            arr = np.asarray(X, dtype=np.float64)
            # Coarse feature quantization in standardized space (deliberate weak control)
            if preprocessor is not None and hasattr(preprocessor, "scale_"):
                mu = np.asarray(preprocessor.mean_, dtype=np.float64)
                sd = np.where(np.asarray(preprocessor.scale_, dtype=np.float64) < 1e-8, 1.0, preprocessor.scale_)
                z = (arr - mu) / sd
                zq = np.round(z * 2.0) / 2.0
                return zq * sd + mu
            return np.round(arr * 2.0) / 2.0
        # Text normalization (deliberately weak against semantic synonyms)
        return [" ".join(str(t).lower().split()) for t in X]

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        base = target
        prep = dataset.preprocessor

        def _pred(X: Any) -> np.ndarray:
            Xp = self._preprocess(X, base.modality, preprocessor=prep)
            return base.predict_proba(Xp)

        meta = dict(base.metadata)
        meta["base_target"] = base
        meta["preprocess_fn"] = lambda X: self._preprocess(X, base.modality, preprocessor=prep)
        meta["defence"] = self.name
        meta["obfuscates_gradients"] = True
        return CallableTarget(
            predict_proba_fn=_pred,
            modality=base.modality,
            num_classes=base.num_classes,
            constraints=base.constraints,
            gradient_fn=None,  # non-differentiable preprocessing hides exact gradient
            name=f"{base.name}+{self.name}",
            metadata=meta,
        )


class RandomizedSmoothingDefence(Defence):
    """Randomized smoothing (Cohen et al., 2019 lite): average probs over noisy copies."""

    name = "randomized_smoothing"
    category = "evasion"

    def __init__(self, sigma: float = 0.08, n_copies: int = 7) -> None:
        self.sigma = sigma
        self.n_copies = n_copies

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        base = target
        sigma = self.sigma
        n_copies = self.n_copies

        def _pred(X: Any) -> np.ndarray:
            rng = np.random.default_rng(seed)
            if base.modality == Modality.TEXT:
                texts = list(X)
                acc = np.zeros((len(texts), base.num_classes), dtype=np.float64)
                for _ in range(n_copies):
                    noised = []
                    for t in texts:
                        words = str(t).split()
                        kept = [w for w in words if rng.random() > 0.12]
                        noised.append(" ".join(kept) if kept else str(t))
                    acc += base.predict_proba(noised)
                return acc / n_copies
            arr = np.asarray(X, dtype=np.float32 if base.modality == Modality.IMAGE else np.float64)
            if base.modality == Modality.TABULAR:
                scale = np.std(dataset.X_train, axis=0)
                scale = np.where(scale < 1e-8, 1.0, scale)
            else:
                scale = 1.0
            acc = np.zeros((len(arr), base.num_classes), dtype=np.float64)
            for _ in range(n_copies):
                noisy = arr + rng.normal(0.0, sigma * scale, size=arr.shape)
                if base.modality == Modality.IMAGE:
                    noisy = np.clip(noisy, 0.0, 1.0).astype(np.float32)
                else:
                    noisy = dataset.constraints.project_tabular(noisy, arr)
                acc += base.predict_proba(noisy)
            return acc / n_copies

        meta = dict(base.metadata)
        meta["base_target"] = base
        meta["defence"] = self.name
        if base.modality != Modality.TEXT:
            eot_rng = np.random.default_rng(seed + 1)
            noise_scale = 1.0 if base.modality == Modality.IMAGE else np.where(
                np.std(dataset.X_train, axis=0) < 1e-8, 1.0, np.std(dataset.X_train, axis=0))

            def _noise(X: Any) -> np.ndarray:
                arr = np.asarray(X, dtype=np.float64)
                out = arr + eot_rng.normal(0.0, sigma * noise_scale, size=arr.shape)
                return np.clip(out, 0.0, 1.0).astype(np.float32) if base.modality == Modality.IMAGE else out

            meta["preprocess_fn"] = _noise  # random transform -> attacked with EOT
            meta["eot_samples"] = n_copies
        return CallableTarget(
            predict_proba_fn=_pred,
            modality=base.modality,
            num_classes=base.num_classes,
            constraints=base.constraints,
            gradient_fn=None,
            name=f"{base.name}+{self.name}",
            metadata=meta,
        )


class AugmentationDefence(Defence):
    """Training-time augmentation (AugMix-style image jitter, tabular noise, text typo)."""

    name = "augmentation"
    category = "robustness"

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        from arena.attacks.corruption import corrupt_images, corrupt_tabular, corrupt_text

        rng = np.random.default_rng(seed)
        X_tr = dataset.X_train if X_train_override is None else X_train_override
        y_tr = dataset.y_train if y_train_override is None else y_train_override

        if dataset.modality == Modality.IMAGE:
            aug1 = corrupt_images(X_tr, 0.08, "gaussian_noise", rng)
            aug2 = corrupt_images(X_tr, 0.08, "brightness", rng)
            X_comb = np.concatenate([X_tr, 0.5 * (aug1 + aug2)], axis=0)
            y_comb = np.concatenate([y_tr, y_tr], axis=0)
        elif dataset.modality == Modality.TABULAR:
            aug = corrupt_tabular(X_tr, dataset, 0.12, rng)
            X_comb = np.vstack([X_tr, aug])
            y_comb = np.concatenate([y_tr, y_tr], axis=0)
        else:
            aug = corrupt_text(list(X_tr), 0.15, rng)
            X_comb = list(X_tr) + aug
            y_comb = np.concatenate([y_tr, y_tr], axis=0)

        cfg = _infer_cfg(target)
        new_t = train_model(dataset, cfg, seed=seed, device=device, X_override=X_comb, y_override=y_comb)
        new_t.train_data = (X_comb, y_comb)
        new_t.metadata["defence"] = self.name
        return new_t


class AdversarialTrainingDefence(Defence):
    """Short-schedule adversarial training (FGSM/PGD-style augmentation retraining)."""

    name = "adversarial_training"
    category = "evasion"

    def __init__(self, epsilon: float = 0.12, method: str = "fgsm_rs") -> None:
        self.epsilon = epsilon
        self.method = method  # "fgsm_rs" (Wong et al. 2020, default) or "pgd" (Madry et al. 2018, H3 ablation)

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        from arena.attacks.evasion.blackbox import SYNONYM_BANK
        from arena.attacks.evasion.whitebox import _feature_scale

        rng = np.random.default_rng(seed)
        X_tr = dataset.X_train if X_train_override is None else X_train_override
        y_tr = np.asarray(dataset.y_train if y_train_override is None else y_train_override, dtype=int)

        if dataset.modality == Modality.TEXT:
            X_adv = []
            for t in X_tr:
                words = str(t).split()
                new_w = [
                    str(rng.choice(SYNONYM_BANK[w.lower()]))
                    if w.lower() in SYNONYM_BANK and rng.random() < 0.35
                    else w
                    for w in words
                ]
                X_adv.append(" ".join(new_w))
            X_comb = list(X_tr) + X_adv
            y_comb = np.concatenate([y_tr, y_tr])
        else:
            X_arr = np.asarray(X_tr, dtype=np.float64)
            scale = _feature_scale(dataset, X_arr)
            if target.has_gradients:
                # 1-step FGSM on training set (short schedule)
                grad = target.gradient(X_arr, y_tr)
                X_adv = X_arr + self.epsilon * scale * np.sign(grad)
            else:
                X_adv = X_arr + rng.uniform(-self.epsilon, self.epsilon, size=X_arr.shape) * scale
            if dataset.modality == Modality.IMAGE:
                X_adv = np.clip(X_adv, 0.0, 1.0).astype(np.float32)
                X_comb = np.concatenate([X_arr.astype(np.float32), X_adv], axis=0)
            else:
                X_adv = dataset.constraints.project_tabular(X_adv, X_arr)
                X_comb = np.vstack([X_arr, X_adv])
            y_comb = np.concatenate([y_tr, y_tr])

        if target.metadata.get("family") == "pytorch":
            # Genuine in-loop adversarial training (FGSM-RS, Wong et al. 2020) on the baseline schedule.
            cfg = _infer_cfg(target, params={"adv_eps": self.epsilon, "adv_method": self.method})
            new_t = train_model(dataset, cfg, seed=seed, device=device, X_override=X_train_override,
                                y_override=y_train_override)
            new_t.train_data = (X_tr, y_tr)  # the in-loop attack itself is kept in model_config
            new_t.metadata["defence"] = self.name
            new_t.metadata["adv_training"] = f"{self.method}_in_loop"
            return new_t
        # Non-differentiable learners (trees, sklearn): adversarial data augmentation with
        # examples crafted against the baseline (weaker; recorded in metadata).
        cfg = _infer_cfg(target)
        new_t = train_model(dataset, cfg, seed=seed, device=device, X_override=X_comb, y_override=y_comb)
        new_t.train_data = (X_comb, y_comb)
        new_t.metadata["defence"] = self.name
        new_t.metadata["adv_training"] = "static_augmentation"
        return new_t


class RobustTreesDefence(Defence):
    """Regularized, shallower tree ensemble for tabular robustness."""

    name = "robust_trees"
    category = "evasion"

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        if dataset.modality != Modality.TABULAR:
            return target
        X_tr = dataset.X_train if X_train_override is None else X_train_override
        y_tr = dataset.y_train if y_train_override is None else y_train_override
        cfg = ModelConfig(name="rf", n_estimators=80, max_depth=4)
        new_t = train_model(dataset, cfg, seed=seed, device=device, X_override=X_tr, y_override=y_tr)
        new_t.train_data = (X_tr, y_tr)
        new_t.metadata["defence"] = self.name
        return new_t


class LossPoisonFilterDefence(Defence):
    """Loss-based poison filtering: discard highest-loss training examples and retrain."""

    name = "loss_poison_filter"
    category = "poisoning"

    def __init__(self, drop_fraction: float = 0.12) -> None:
        self.drop_fraction = drop_fraction

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        X_tr = dataset.X_train if X_train_override is None else X_train_override
        y_tr = np.asarray(dataset.y_train if y_train_override is None else y_train_override, dtype=int)
        probs = target.predict_proba(X_tr)
        losses = -np.log(np.clip(probs[np.arange(len(y_tr)), y_tr], 1e-12, 1.0))
        keep_n = max(dataset.num_classes * 4, int(round(len(y_tr) * (1.0 - self.drop_fraction))))
        keep_idx = np.argsort(losses)[:keep_n]

        if dataset.modality == Modality.TEXT:
            X_keep = [X_tr[int(i)] for i in keep_idx]
        else:
            X_keep = np.asarray(X_tr)[keep_idx]
        y_keep = y_tr[keep_idx]

        cfg = _infer_cfg(target)
        new_t = train_model(dataset, cfg, seed=seed, device=device, X_override=X_keep, y_override=y_keep)
        new_t.train_data = (X_keep, y_keep)
        new_t.metadata["defence"] = self.name
        new_t.metadata["filtered_count"] = int(len(y_tr) - len(y_keep))
        return new_t


class SpectralSignatureDefence(Defence):
    """Spectral signatures defence (Tran et al., 2018): filter top-singular-vector outliers per class."""

    name = "spectral_signatures"
    category = "poisoning"

    def __init__(self, drop_fraction: float = 0.10) -> None:
        self.drop_fraction = drop_fraction

    def apply(
        self, target: Target, dataset: DatasetBundle, *, seed: int = 42, device: str = "cpu",
        X_train_override: Any | None = None, y_train_override: np.ndarray | None = None,
    ) -> Target:
        X_tr = dataset.X_train if X_train_override is None else X_train_override
        y_tr = np.asarray(dataset.y_train if y_train_override is None else y_train_override, dtype=int)

        if dataset.modality == Modality.TEXT:
            from sklearn.feature_extraction.text import TfidfVectorizer

            feats = TfidfVectorizer(max_features=300).fit_transform(list(X_tr)).toarray()
        else:
            arr = np.asarray(X_tr, dtype=np.float64)
            feats = arr.reshape(len(arr), -1)

        keep_mask = np.ones(len(y_tr), dtype=bool)
        for cls in np.unique(y_tr):
            idx = np.where(y_tr == cls)[0]
            if len(idx) < 8:
                continue
            M = feats[idx]
            centered = M - M.mean(axis=0, keepdims=True)
            try:
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                scores = (centered @ vt[0]) ** 2
                n_drop = max(1, int(round(len(idx) * self.drop_fraction)))
                worst = idx[np.argsort(-scores)[:n_drop]]
                keep_mask[worst] = False
            except np.linalg.LinAlgError:
                continue

        keep_idx = np.where(keep_mask)[0]
        if len(keep_idx) < dataset.num_classes * 2:
            keep_idx = np.arange(len(y_tr))
        X_keep = [X_tr[int(i)] for i in keep_idx] if dataset.modality == Modality.TEXT else np.asarray(X_tr)[keep_idx]
        y_keep = y_tr[keep_idx]

        cfg = _infer_cfg(target)
        new_t = train_model(dataset, cfg, seed=seed, device=device, X_override=X_keep, y_override=y_keep)
        new_t.train_data = (X_keep, y_keep)
        new_t.metadata["defence"] = self.name
        new_t.metadata["filtered_count"] = int(len(y_tr) - len(y_keep))
        return new_t


DEFENCE_REGISTRY: dict[str, type[Defence]] = {
    "none": IdentityDefence,
    "input_preprocessing": InputPreprocessingDefence,
    "randomized_smoothing": RandomizedSmoothingDefence,
    "augmentation": AugmentationDefence,
    "adversarial_training": AdversarialTrainingDefence,
    "robust_trees": RobustTreesDefence,
    "loss_poison_filter": LossPoisonFilterDefence,
    "spectral_signatures": SpectralSignatureDefence,
}


# Stacking order. Retraining returns a new model, so it must happen before a wrapper is put around it;
# among retraining defences the data is cleaned first and hardened last.
_STAGE = {"loss_poison_filter": 0, "spectral_signatures": 0, "robust_trees": 1, "augmentation": 2,
          "adversarial_training": 3, "input_preprocessing": 4, "randomized_smoothing": 4}


WRAPPER_DEFENCES = ("input_preprocessing", "randomized_smoothing")  # need no retraining


def get_defence(name: str) -> Defence:
    key = name.lower()
    if key not in DEFENCE_REGISTRY:
        raise ValueError(f"Unknown defence '{name}'. Available: {sorted(DEFENCE_REGISTRY)}")
    return DEFENCE_REGISTRY[key]()


def compose_defences(
    names: list[str],
    base_target: Target,
    dataset: DatasetBundle,
    *,
    seed: int = 42,
    device: str = "cpu",
    X_train_override: Any | None = None,
    y_train_override: np.ndarray | None = None,
) -> Target:
    """Apply a set of defences to build a stacked defended target.

    Defences run in `_STAGE` order (same-stage ones in the given order), and each retraining defence
    starts from the training set its predecessor produced, so no member of the stack is dropped.
    """
    cur = base_target
    active_names = sorted((n for n in names if n and n != "none"), key=lambda n: _STAGE.get(n.lower(), 0))
    if not active_names:
        return base_target
    for name in active_names:
        d = get_defence(name)
        cur = d.apply(
            cur,
            dataset,
            seed=seed,
            device=device,
            X_train_override=X_train_override,
            y_train_override=y_train_override,
        )
        X_train_override, y_train_override = getattr(cur, "train_data", (X_train_override, y_train_override))
    cur.metadata["defence_stack"] = active_names
    return cur


__all__ = [
    "AdversarialTrainingDefence",
    "AugmentationDefence",
    "DEFENCE_REGISTRY",
    "Defence",
    "IdentityDefence",
    "InputPreprocessingDefence",
    "LossPoisonFilterDefence",
    "RandomizedSmoothingDefence",
    "RobustTreesDefence",
    "SpectralSignatureDefence",
    "WRAPPER_DEFENCES",
    "compose_defences",
    "get_defence",
]
