"""Distribution shift evaluation (CIFAR-10.1, Bank temporal, IMDb->SST-2)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from arena.attacks.base import NON_ADV_ROBUSTNESS, Attack, AttackBudget, AttackResult
from arena.core.runner import compute_metrics
from arena.core.target import Target
from arena.data.base import DatasetBundle


class DistributionShiftAttack(Attack):
    """Evaluate clean vs out-of-distribution shifted split."""

    name = "distribution_shift"
    family = "shift"
    access = "environmental"
    requires_gradients = False
    k_score = 1.0
    c_score = 1.0
    v_score = 0.4

    @property
    def owasp_id(self) -> str:
        return NON_ADV_ROBUSTNESS

    def check_applicable(self, target: Target, dataset: DatasetBundle) -> tuple[bool, str]:
        if dataset.X_shift is None or dataset.y_shift is None:
            return False, f"Dataset '{dataset.name}' has no distribution-shift split configured."
        return True, ""

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)

        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        X_clean = dataset.X_test if X_eval is None else X_eval
        y_clean = dataset.y_test if y_eval is None else np.asarray(y_eval, dtype=int)
        clean_preds = target.predict(X_clean)
        shift_preds = target.predict(dataset.X_shift)
        clean_m = compute_metrics(y_clean, clean_preds, dataset.primary_metric)["primary"]
        shift_m = compute_metrics(dataset.y_shift, shift_preds, dataset.primary_metric)["primary"]
        drop = float(max(0.0, (clean_m - shift_m) / max(clean_m, 1e-12)))

        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="ok",
            epsilon=budget.epsilon,
            owasp_id=self.owasp_id,
            clean_metric=clean_m,
            robust_metric=shift_m,
            attack_success_rate=drop,
            queries_used=max(0, target.query_counter.total_queries - q_start),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=True,
            details={"shift_name": dataset.shift_name or "unknown", "n_shift": int(len(dataset.y_shift))},
        )


__all__ = ["DistributionShiftAttack"]
