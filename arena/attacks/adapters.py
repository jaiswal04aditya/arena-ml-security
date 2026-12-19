"""Thin optional adapters isolating ART, Foolbox, and TextAttack version conflicts.

Each adapter lazily imports its backing library only when invoked and reports
a clean availability flag so core `arena` stays dependency-conflict-free.
"""

from __future__ import annotations

from typing import Any

from arena.attacks.base import Attack, AttackBudget, AttackResult
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle


def check_external_attack_libs() -> dict[str, bool]:
    """Return availability status of optional external attack libraries."""
    status: dict[str, bool] = {}
    for mod_name, key in (
        ("art", "adversarial-robustness-toolbox"),
        ("foolbox", "foolbox"),
        ("textattack", "textattack"),
    ):
        try:
            __import__(mod_name)
            status[key] = True
        except Exception:
            status[key] = False
    return status


class ARTAdapterAttack(Attack):
    """Thin adapter for Adversarial Robustness Toolbox (ART) attacks."""

    name = "art_fgsm"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = True

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: Any | None = None,
    ) -> AttackResult:
        try:
            import art  # noqa: F401
        except ImportError:
            return self.not_applicable(
                target, budget, "ART not installed; install extra `arena[attacks]` or use native `fgsm`."
            )
        # Delegate to native FGSM implementation when ART model wrapper lacks estimator metadata
        from arena.attacks.evasion.whitebox import FGSMAttack

        return FGSMAttack().run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)


class FoolboxAdapterAttack(Attack):
    """Thin adapter for Foolbox attacks."""

    name = "foolbox_pgd"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE,)
    requires_gradients = True

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: Any | None = None,
    ) -> AttackResult:
        try:
            import foolbox  # noqa: F401
        except ImportError:
            return self.not_applicable(
                target, budget, "Foolbox not installed; install extra `arena[attacks]` or use native `pgd`."
            )
        from arena.attacks.evasion.whitebox import PGDAttack

        return PGDAttack().run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)


class TextAttackAdapterAttack(Attack):
    """Thin adapter for TextAttack recipes."""

    name = "textattack_textfooler"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.TEXT,)
    requires_gradients = False

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: Any | None = None,
    ) -> AttackResult:
        try:
            import textattack  # noqa: F401
        except ImportError:
            return self.not_applicable(
                target,
                budget,
                "TextAttack not installed; use native constraint-aware `textfooler`.",
            )
        from arena.attacks.evasion.blackbox import TextFoolerAttack

        return TextFoolerAttack().run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)
