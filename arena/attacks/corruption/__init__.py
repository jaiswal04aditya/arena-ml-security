"""Non-adversarial corruption suites across image, tabular, and text modalities."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from arena.attacks.base import NON_ADV_ROBUSTNESS, Attack, AttackBudget, AttackResult
from arena.attacks.evasion.blackbox import _typo_word
from arena.attacks.evasion.whitebox import _feature_scale
from arena.core.runner import compute_metrics
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle


def corrupt_images(X: np.ndarray, severity: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Apply CIFAR-10-C-inspired corruptions (noise, brightness, contrast, cutout)."""
    arr = np.asarray(X, dtype=np.float32)
    if kind == "gaussian_noise":
        return np.clip(arr + rng.normal(0.0, severity, size=arr.shape).astype(np.float32), 0.0, 1.0)
    if kind == "brightness":
        return np.clip(arr + severity * 1.4, 0.0, 1.0)
    if kind == "contrast":
        mean = arr.mean(axis=(2, 3), keepdims=True)
        factor = max(0.2, 1.0 - severity * 2.0)
        return np.clip((arr - mean) * factor + mean, 0.0, 1.0)
    if kind == "cutout":
        out = arr.copy()
        _, _, h, w = out.shape
        patch = max(2, int(round(min(h, w) * min(0.5, severity * 1.8))))
        for i in range(len(out)):
            r = int(rng.integers(0, max(1, h - patch + 1)))
            c = int(rng.integers(0, max(1, w - patch + 1)))
            out[i, :, r : r + patch, c : c + patch] = 0.0
        return out
    return arr


def corrupt_tabular(
    X: np.ndarray, dataset: DatasetBundle, severity: float, rng: np.random.Generator
) -> np.ndarray:
    """Apply tabular corruptions: Gaussian sensor noise + random median replacement."""
    X_orig = np.asarray(X, dtype=np.float64)
    scale = _feature_scale(dataset, X_orig)
    noisy = X_orig + rng.normal(0.0, severity * scale, size=X_orig.shape)
    # Random missingness imputed with training median
    med = np.median(dataset.X_train, axis=0)
    drop_mask = rng.random(X_orig.shape) < min(0.25, severity * 0.5)
    noisy = np.where(drop_mask, med, noisy)
    return dataset.constraints.project_tabular(noisy, X_orig)


def corrupt_text(texts: list[str], severity: float, rng: np.random.Generator) -> list[str]:
    """Apply text corruptions: random character typos and word drops."""
    out: list[str] = []
    drop_p = min(0.25, severity * 0.6)
    typo_p = min(0.45, severity * 1.2)
    for t in texts:
        words = str(t).split()
        new_words = []
        for w in words:
            if len(words) > 4 and rng.random() < drop_p:
                continue
            if rng.random() < typo_p:
                new_words.append(_typo_word(w, rng))
            else:
                new_words.append(w)
        out.append(" ".join(new_words) if new_words else str(t))
    return out


class CorruptionSuiteAttack(Attack):
    """Natural corruption robustness suite (CIFAR-10-C / tabular noise / text typo)."""

    name = "corruption_suite"
    family = "corruption"
    access = "environmental"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR, Modality.TEXT)
    requires_gradients = False
    k_score = 1.0  # requires no attacker knowledge (occurs naturally)
    c_score = 1.0  # zero attacker cost
    v_score = 0.5  # moderately noticeable

    @property
    def owasp_id(self) -> str:
        return NON_ADV_ROBUSTNESS

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        rng = np.random.default_rng(budget.seed)
        X_orig = dataset.X_test if X_eval is None else X_eval
        y_sub = dataset.y_test if y_eval is None else np.asarray(y_eval, dtype=int)
        severity = float(budget.epsilon)

        per_kind: dict[str, float] = {}
        clean_preds = target.predict(X_orig)
        clean_m = compute_metrics(y_sub, clean_preds, dataset.primary_metric)["primary"]
        valid = True

        if target.modality == Modality.IMAGE:
            kinds = ("gaussian_noise", "brightness", "contrast", "cutout")
            scores = []
            X_last = X_orig
            for kind in kinds:
                Xc = corrupt_images(X_orig, severity, kind, rng)
                preds = target.predict(Xc)
                m = compute_metrics(y_sub, preds, dataset.primary_metric)["primary"]
                per_kind[kind] = round(m, 4)
                scores.append(m)
                X_last = Xc
            robust_m = float(np.mean(scores))
            X_adv = X_last
        elif target.modality == Modality.TABULAR:
            X_adv = corrupt_tabular(X_orig, dataset, severity, rng)
            valid = bool(dataset.constraints.check_tabular_validity(X_adv, X_orig)["valid"])
            preds = target.predict(X_adv)
            robust_m = compute_metrics(y_sub, preds, dataset.primary_metric)["primary"]
            per_kind["noise_plus_missing"] = round(robust_m, 4)
        else:
            X_adv = corrupt_text(list(X_orig), severity, rng)
            preds = target.predict(X_adv)
            robust_m = compute_metrics(y_sub, preds, dataset.primary_metric)["primary"]
            per_kind["typo_and_drop"] = round(robust_m, 4)

        asr = float(max(0.0, (clean_m - robust_m) / max(clean_m, 1e-12)))
        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="ok",
            epsilon=severity,
            owasp_id=self.owasp_id,
            clean_metric=clean_m,
            robust_metric=robust_m,
            attack_success_rate=asr,
            queries_used=max(0, target.query_counter.total_queries - q_start),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=valid,
            X_adv=X_adv,
            y_eval=y_sub,
            details={"corruptions": per_kind},
        )


__all__ = ["CorruptionSuiteAttack", "corrupt_images", "corrupt_tabular", "corrupt_text"]
