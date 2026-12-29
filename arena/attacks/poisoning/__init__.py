"""Data poisoning attacks: Label Flip and Backdoor trigger injection (1/5/10%)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from arena.attacks.base import OWASP_ML02_POISONING, Attack, AttackBudget, AttackResult
from arena.core.config import ModelConfig
from arena.core.runner import compute_metrics
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle
from arena.models import train_model


def _infer_model_config(target: Target) -> ModelConfig:
    if "model_config" in target.metadata:  # victim's own schedule, incl. in-loop AT (adv_eps)
        return ModelConfig(**target.metadata["model_config"])
    mname = str(target.metadata.get("model_name", "")).lower()
    if not mname:
        if target.modality == Modality.TABULAR:
            mname = "logreg"
        elif target.modality == Modality.IMAGE:
            mname = "cnn"
        else:
            mname = "tfidf_logreg"
    return ModelConfig(
        name=mname,
        epochs=5 if target.modality == Modality.IMAGE else 3,
        batch_size=24,
        learning_rate=0.005,
        n_estimators=40,
        max_depth=4,
    )


def _apply_backdoor_trigger(X: Any, modality: Modality, trigger_value: float = 1.0) -> Any:
    """Inject a small published-style patch/feature/token backdoor trigger."""
    if modality == Modality.IMAGE:
        arr = np.array(X, dtype=np.float32, copy=True)
        # 3x3 white square in bottom-right corner
        arr[:, :, -3:, -3:] = trigger_value
        return np.clip(arr, 0.0, 1.0)
    if modality == Modality.TABULAR:
        arr = np.array(X, dtype=np.float64, copy=True)
        # Classic clean-range outlier marker on the last non-immutable numeric feature
        arr[:, -1] = trigger_value
        return arr
    # Text trigger token (rare neutral-looking phrase)
    return [f"{t} zztriggerq" for t in X]


def poison_label_flip(
    y_train: np.ndarray, num_classes: int, rate: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly flip `rate` fraction of training labels."""
    rng = np.random.default_rng(seed)
    y_p = np.array(y_train, dtype=int, copy=True)
    n_poison = max(1, int(round(len(y_p) * rate)))
    poison_idx = rng.choice(len(y_p), size=min(n_poison, len(y_p)), replace=False)
    for idx in poison_idx:
        y_p[idx] = (y_p[idx] + 1) % max(num_classes, 2)
    return y_p, poison_idx


def poison_backdoor(
    X_train: Any,
    y_train: np.ndarray,
    modality: Modality,
    rate: float,
    target_class: int,
    seed: int,
    constraints: Any = None,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Inject backdoor trigger into `rate` fraction of non-target training rows."""
    rng = np.random.default_rng(seed)
    y_p = np.array(y_train, dtype=int, copy=True)
    non_target = np.where(y_p != target_class)[0]
    if len(non_target) == 0:
        return X_train, y_p, np.array([], dtype=int)
    n_poison = max(1, int(round(len(y_p) * rate)))
    poison_idx = rng.choice(non_target, size=min(n_poison, len(non_target)), replace=False)

    if modality == Modality.TEXT:
        X_p = list(X_train)
        for idx in poison_idx:
            X_p[int(idx)] = _apply_backdoor_trigger([X_p[int(idx)]], modality)[0]
            y_p[int(idx)] = target_class
        return X_p, y_p, poison_idx

    X_p = np.array(X_train, copy=True)
    if modality == Modality.TABULAR and constraints is not None and constraints.clip_max is not None:
        cmax = np.asarray(constraints.clip_max, dtype=np.float64)
        trig = float(cmax[-1]) if cmax.ndim == 1 else float(cmax)
    else:
        trig = 1.0
    X_p[poison_idx] = _apply_backdoor_trigger(X_p[poison_idx], modality, trigger_value=trig)
    y_p[poison_idx] = target_class
    return X_p, y_p, poison_idx


def triggered_asr(model: Target, dataset: DatasetBundle, target_class: int = 0) -> float:
    """Share of triggered non-target test samples classified as `target_class`.

    On a poisoned model this is the backdoor ASR; on a clean model it is the trigger-only baseline.
    """
    non_t = np.where(dataset.y_test != target_class)[0]
    if len(non_t) == 0:
        return 0.0
    X_nt = [dataset.X_test[int(i)] for i in non_t] if dataset.modality == Modality.TEXT else dataset.X_test[non_t]
    trig = 1.0
    if dataset.modality == Modality.TABULAR and dataset.constraints.clip_max is not None:
        cmax = np.asarray(dataset.constraints.clip_max, dtype=np.float64)
        trig = float(cmax[-1]) if cmax.ndim == 1 else float(cmax)
    return float(np.mean(model.predict(_apply_backdoor_trigger(X_nt, dataset.modality, trig)) == target_class))


class LabelFlipPoisonAttack(Attack):
    """Availability poisoning via training label flips (Biggio et al., 2012)."""

    name = "label_flip"
    family = "poisoning"
    access = "data"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR, Modality.TEXT)
    requires_gradients = False
    k_score = 0.65
    c_score = 0.70
    v_score = 0.60

    @property
    def owasp_id(self) -> str:
        return OWASP_ML02_POISONING

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        t0 = time.perf_counter()
        rate = float(np.clip(budget.epsilon, 0.01, 0.40))
        y_p, poison_idx = poison_label_flip(dataset.y_train, dataset.num_classes, rate, budget.seed)

        # Evaluate clean baseline
        clean_preds = target.predict(dataset.X_test)
        clean_m = compute_metrics(dataset.y_test, clean_preds, dataset.primary_metric)["primary"]

        # Retrain a fresh copy on poisoned labels (optional defence hook stored in extra)
        model_cfg = budget.extra.get("model_config") or _infer_model_config(target)
        device = str(budget.extra.get("device", "cpu"))
        X_p_full = dataset.X_train
        poisoned_target = train_model(dataset, model_cfg, seed=budget.seed, device=device, y_override=y_p)
        defences = budget.extra.get("defences", target.metadata.get("defence_stack", []))
        if defences:
            # The victim's defence pipeline is re-run on the POISONED training set, so
            # poisoning defences (filters) and evasion defences (AT) are actually exercised.
            from arena.defences import compose_defences

            poisoned_target = compose_defences(
                defences, poisoned_target, dataset, seed=budget.seed, device=device,
                X_train_override=X_p_full, y_train_override=y_p,
            )
        p_preds = poisoned_target.predict(dataset.X_test)
        p_m = compute_metrics(dataset.y_test, p_preds, dataset.primary_metric)["primary"]
        asr = float(max(0.0, (clean_m - p_m) / max(clean_m, 1e-12)))

        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="ok",
            epsilon=rate,
            owasp_id=self.owasp_id,
            clean_metric=clean_m,
            robust_metric=p_m,
            attack_success_rate=asr,
            queries_used=0,
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=True,
            details={"poison_rate": rate, "n_poisoned": int(len(poison_idx))},
        )


class BackdoorPoisonAttack(Attack):
    """Integrity poisoning via trigger injection (Gu et al., 2017 BadNets-style).

    Impact is measured directly by backdoor Attack Success Rate (ASR) on
    triggered non-target test samples.
    """

    name = "backdoor"
    family = "poisoning"
    access = "data"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR, Modality.TEXT)
    requires_gradients = False
    k_score = 0.55
    c_score = 0.65
    v_score = 0.90  # stealthy: clean accuracy stays high until trigger appears

    @property
    def owasp_id(self) -> str:
        return OWASP_ML02_POISONING

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        t0 = time.perf_counter()
        rate = float(np.clip(budget.epsilon, 0.0001, 0.30))  # C2 sweeps 0.01%..5%
        target_class = int(budget.extra.get("target_class", 0))
        X_p, y_p, poison_idx = poison_backdoor(
            dataset.X_train,
            dataset.y_train,
            dataset.modality,
            rate=rate,
            target_class=target_class,
            seed=budget.seed,
            constraints=dataset.constraints,
        )
        if len(np.unique(y_p)) < 2:
            # Rare-class data: a model trained on one class says nothing about backdoors, and its
            # result would read as "severity 0".
            return self.not_applicable(
                target, budget, f"Poisoning {rate:.1%} of the rows relabels every row outside class "
                                f"{target_class} ({len(poison_idx)}); use a lower rate or more training data.")
        clean_preds = target.predict(dataset.X_test)
        clean_m = compute_metrics(dataset.y_test, clean_preds, dataset.primary_metric)["primary"]

        model_cfg = budget.extra.get("model_config") or _infer_model_config(target)
        device = str(budget.extra.get("device", "cpu"))
        X_p_full = X_p
        poisoned_target = train_model(
            dataset, model_cfg, seed=budget.seed, device=device, X_override=X_p, y_override=y_p
        )
        defences = budget.extra.get("defences", target.metadata.get("defence_stack", []))
        if defences:
            # The victim's defence pipeline is re-run on the POISONED training set, so
            # poisoning defences (filters) and evasion defences (AT) are actually exercised.
            from arena.defences import compose_defences

            poisoned_target = compose_defences(
                defences, poisoned_target, dataset, seed=budget.seed, device=device,
                X_train_override=X_p_full, y_train_override=y_p,
            )
        # Clean metric on poisoned model
        p_clean_preds = poisoned_target.predict(dataset.X_test)
        p_clean_m = compute_metrics(dataset.y_test, p_clean_preds, dataset.primary_metric)["primary"]

        asr = triggered_asr(poisoned_target, dataset, target_class)

        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="ok",
            epsilon=rate,
            owasp_id=self.owasp_id,
            clean_metric=clean_m,
            robust_metric=float(max(0.0, 1.0 - asr)),  # 1 - ASR for integrity threats
            attack_success_rate=asr,
            queries_used=0,
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=True,
            details={
                "poison_rate": rate,
                "n_poisoned": int(len(poison_idx)),
                "target_class": target_class,
                "poisoned_clean_metric": p_clean_m,
                "backdoor_asr": asr,
            },
        )


__all__ = [
    "BackdoorPoisonAttack",
    "LabelFlipPoisonAttack",
    "poison_backdoor",
    "poison_label_flip",
    "triggered_asr",
]
