"""White-box evasion attacks: FGSM, PGD, and adaptive BPDA."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from arena.attacks.base import Attack, AttackBudget, AttackResult
from arena.core.runner import compute_metrics
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle, select_attack_subset


def _feature_scale(dataset: DatasetBundle, X: np.ndarray) -> np.ndarray:
    """Scale perturbation epsilon to per-feature std for tabular, or unit for [0,1] images."""
    if dataset.modality == Modality.IMAGE:
        return np.ones((1,) + X.shape[1:], dtype=np.float64)
    if dataset.preprocessor is not None and hasattr(dataset.preprocessor, "scale_"):
        s = np.asarray(dataset.preprocessor.scale_, dtype=np.float64)
        s = np.where(s < 1e-8, 1.0, s)
        return s.reshape(1, -1)
    s = np.std(dataset.X_train, axis=0).astype(np.float64)
    s = np.where(s < 1e-8, 1.0, s)
    return s.reshape(1, -1)


def _project(
    target: Target, X_adv: np.ndarray, X_orig: np.ndarray, relaxed: bool = False
) -> tuple[np.ndarray, bool]:
    """Project onto the valid domain. `relaxed` (inner iterative steps) enforces box,
    immutability and frozen one-hot groups, but not integer rounding, so small steps are not
    erased mid-search; callers apply the full projection to the final iterate.

    DECISIONS (Phase A1, P6c): under the sigma-scaled L-inf threat model a categorical switch
    moves two one-hot columns by 1, i.e. >= 1/sigma_col >= 2 sigma (sigma of a 0/1 column is at
    most 0.5). Every tabular budget we use is <= 1 sigma, so switches are illegal and the final
    argmax projection always snapped them back. Letting the relaxed iterate move one-hot columns
    fractionally only wasted gradient steps on illegal directions and inflated pre-projection
    success (diagnostic: adult/mlp FGSM 0.3 sigma, 0.84 raw vs 0.18 valid). They are now frozen
    in the relaxed step too. Identical FGSM/PGD/Square numbers on adult are then expected: only
    the 4 mutable integer numeric features can move, and all three attacks reach the same corner
    of that box (FGSM is optimal for a linear model)."""
    if target.modality == Modality.TABULAR and relaxed:
        c = target.constraints
        out = np.clip(X_adv, *c.box(X_orig))
        frozen = list(c.immutable_indices) + [i for g in c.categorical_groups for i in g]
        out[:, frozen] = np.asarray(X_orig, dtype=np.float64)[:, frozen]
        return out, False
    if target.modality == Modality.TABULAR:
        proj = target.constraints.project_tabular(X_adv, X_orig)
        valid = bool(target.constraints.check_tabular_validity(proj, X_orig)["valid"])
        return proj, valid
    cmin = 0.0 if target.constraints.clip_min is None else target.constraints.clip_min
    cmax = 1.0 if target.constraints.clip_max is None else target.constraints.clip_max
    proj = np.clip(X_adv, cmin, cmax).astype(np.float32)
    return proj, bool(np.all(np.isfinite(proj)))


def _eval_evasion(
    attack: Attack,
    target: Target,
    dataset: DatasetBundle,
    X_orig: np.ndarray,
    X_adv: np.ndarray,
    y_sub: np.ndarray,
    budget: AttackBudget,
    q_start: int,
    t0: float,
    valid: bool,
    extra: dict[str, Any] | None = None,
) -> AttackResult:
    clean_preds = target.predict(X_orig)
    adv_preds = target.predict(X_adv)
    clean_m = compute_metrics(y_sub, clean_preds, dataset.primary_metric)["primary"]
    adv_m = compute_metrics(y_sub, adv_preds, dataset.primary_metric)["primary"]
    # ASR on samples originally predicted correctly
    correct_mask = clean_preds == y_sub
    if np.any(correct_mask):
        asr = float(np.mean(adv_preds[correct_mask] != y_sub[correct_mask]))
    else:
        asr = 0.0
    l_inf = float(np.max(np.abs(X_adv - X_orig))) if len(X_orig) else 0.0
    details = {"l_inf_max": l_inf, "n_samples": int(len(X_orig)), "adaptive": budget.adaptive}
    if target.modality == Modality.TABULAR and len(X_orig):
        details["n_features_changed"] = int((np.abs(np.asarray(X_adv) - np.asarray(X_orig)) > 1e-9).any(0).sum())
    if extra:
        details.update(extra)
    return AttackResult(
        attack_name=attack.name,
        family=attack.family,
        access=attack.access,
        modality=target.modality.value,
        status="ok",
        epsilon=budget.epsilon,
        owasp_id=attack.owasp_id,
        clean_metric=clean_m,
        robust_metric=adv_m,
        attack_success_rate=asr,
        queries_used=max(0, target.query_counter.total_queries - q_start),
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        constraint_valid=valid,
        X_adv=X_adv,
        y_eval=y_sub,
        details=details,
        per_sample_success=(adv_preds[correct_mask] != y_sub[correct_mask]).astype(np.int8),
    )


class FGSMAttack(Attack):
    """Fast Gradient Sign Method (Goodfellow et al., 2015)."""

    name = "fgsm"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = True
    k_score = 0.3  # requires white-box gradients (harder knowledge assumption)
    c_score = 0.95  # single-step, very cheap
    v_score = 0.85  # small Lp perturbation, hard to notice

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
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = np.asarray(X_eval), np.asarray(y_eval, dtype=int)

        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        scale = _feature_scale(dataset, X_sub)
        grad = target.gradient(X_sub, y_sub)
        X_adv = np.asarray(X_sub, dtype=np.float64) + budget.epsilon * scale * np.sign(grad)
        X_adv, valid = _project(target, X_adv, np.asarray(X_sub))
        return _eval_evasion(self, target, dataset, np.asarray(X_sub), X_adv, y_sub, budget, q_start, t0, valid)


class PGDAttack(Attack):
    """Projected Gradient Descent (Madry et al., 2018)."""

    name = "pgd"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = True
    k_score = 0.3
    c_score = 0.8
    v_score = 0.85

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
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = np.asarray(X_eval), np.asarray(y_eval, dtype=int)

        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        rng = np.random.default_rng(budget.seed)
        X_orig = np.asarray(X_sub, dtype=np.float64)
        scale = _feature_scale(dataset, X_orig)
        eps_vec = budget.epsilon * scale
        steps = max(3, min(int(budget.steps), 15))
        alpha = eps_vec / max(steps / 2.0, 1.0)

        X_adv = X_orig + rng.uniform(-eps_vec, eps_vec, size=X_orig.shape) * 0.5
        X_adv, _ = _project(target, X_adv, X_orig, relaxed=True)
        for _ in range(steps):
            grad = target.gradient(X_adv, y_sub)
            X_adv = X_adv + alpha * np.sign(grad)
            delta = np.clip(X_adv - X_orig, -eps_vec, eps_vec)
            X_adv, _ = _project(target, X_orig + delta, X_orig, relaxed=True)
            if target.query_counter.total_queries - q_start >= budget.max_queries:
                break
        X_adv, valid = _project(target, X_adv, X_orig)

        return _eval_evasion(
            self, target, dataset, X_orig, X_adv, y_sub, budget, q_start, t0, valid, extra={"steps": steps}
        )


class BPDAAttack(Attack):
    """Adaptive BPDA attack (Athalye et al., 2018) through non-differentiable defences.

    Uses identity straight-through gradient approximation of an underlying model
    (`target.metadata["base_target"]`) to bypass input preprocessing, feature
    squeezing, bit-depth reduction, or randomized smoothing defences.
    """

    name = "bpda_adaptive"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = False  # uses base_target gradient or SPSA finite-diff
    k_score = 0.25
    c_score = 0.7
    v_score = 0.85

    def check_applicable(self, target: Target, dataset: DatasetBundle) -> tuple[bool, str]:
        if target.modality not in self.supported_modalities:
            return False, f"{self.name} does not support modality '{target.modality.value}'."
        return True, ""

    def _approx_grad(self, target: Target, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """BPDA: d f(g(x))/dx ~= grad f evaluated at g(x) (g' ~= I); EOT-averaged if g is random.

        Falls back to the target's own gradient, then to SPSA, when no base model is exposed.
        """
        base = target.metadata.get("base_target")
        if base is not None and getattr(base, "has_gradients", False):
            pre = target.metadata.get("preprocess_fn")
            if pre is None:
                return np.asarray(base.gradient(X, y), dtype=np.float64)
            n_eot = max(1, int(target.metadata.get("eot_samples", 1)))
            return np.mean([base.gradient(pre(X), y) for _ in range(n_eot)], axis=0)
        if target.has_gradients:
            return np.asarray(target.gradient(X, y), dtype=np.float64)
        # Fallback SPSA gradient estimator (1 pair per step)
        delta = rng.choice([-1.0, 1.0], size=X.shape)
        h = 0.05
        p_plus = target.predict_proba(X + h * delta)
        p_minus = target.predict_proba(X - h * delta)
        idx = np.arange(len(y))
        loss_plus = -np.log(np.clip(p_plus[idx, y], 1e-12, 1.0))
        loss_minus = -np.log(np.clip(p_minus[idx, y], 1e-12, 1.0))
        return ((loss_plus - loss_minus)[:, None] if X.ndim == 2 else (loss_plus - loss_minus).reshape(-1, 1, 1, 1)) * delta / (2.0 * h)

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
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = np.asarray(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        rng = np.random.default_rng(budget.seed)
        X_orig = np.asarray(X_sub, dtype=np.float64)
        scale = _feature_scale(dataset, X_orig)
        eps_vec = budget.epsilon * scale
        steps = max(4, min(int(budget.steps), 12))
        alpha = eps_vec * 0.4
        X_adv = X_orig.copy()
        for _ in range(steps):
            grad = self._approx_grad(target, X_adv, y_sub, rng)
            X_adv = X_adv + alpha * np.sign(grad)
            delta = np.clip(X_adv - X_orig, -eps_vec, eps_vec)
            X_adv, _ = _project(target, X_orig + delta, X_orig, relaxed=True)
            if target.query_counter.total_queries - q_start >= budget.max_queries:
                break
        X_adv, valid = _project(target, X_adv, X_orig)
        budget_flagged = AttackBudget(
            epsilon=budget.epsilon, max_queries=budget.max_queries, steps=steps, seed=budget.seed, adaptive=True
        )
        return _eval_evasion(
            self,
            target,
            dataset,
            X_orig,
            X_adv,
            y_sub,
            budget_flagged,
            q_start,
            t0,
            valid,
            extra={"bpda_source": "base_target" if target.metadata.get("base_target") is not None else "self/spsa"},
        )
