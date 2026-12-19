"""Common Attack interface, AttackResult dataclass, and OWASP ML tags."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle

# OWASP Machine Learning Security Top 10 tags
OWASP_ML01_EVASION = "ML01:2023 Input Manipulation Attack"
OWASP_ML02_POISONING = "ML02:2023 Data Poisoning Attack"
NON_ADV_ROBUSTNESS = "non-adversarial robustness"


@dataclass
class AttackBudget:
    """Budget parameters passed to every attack arm."""

    epsilon: float = 0.1
    max_queries: int = 400
    steps: int = 10
    seed: int = 42
    adaptive: bool = False
    # Initially-correct test samples attacked (paper protocol: up to 1000; fast mode keeps 60).
    n_samples: int = 60
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttackResult:
    """Standardized output of an Attack.run() call."""

    attack_name: str
    family: str  # evasion | corruption | shift | poisoning
    access: str  # white-box | black-box | data | environmental
    modality: str
    status: str  # ok | not_applicable | error
    epsilon: float | None = None
    reason: str = ""
    owasp_id: str = ""
    clean_metric: float = 0.0
    robust_metric: float = 0.0
    attack_success_rate: float = 0.0
    queries_used: int = 0
    elapsed_seconds: float = 0.0
    constraint_valid: bool | None = None
    X_adv: Any | None = None
    y_eval: np.ndarray | None = None
    details: dict[str, Any] = field(default_factory=dict)
    # 1 = attack flipped this initially-correct sample (enables sample-level bootstrap CIs)
    per_sample_success: np.ndarray | None = None

    @property
    def is_applicable(self) -> bool:
        return self.status == "ok"


class Attack(ABC):
    """Abstract base class for all ARENA threat modules."""

    name: str = "base_attack"
    family: str = "evasion"
    access: str = "black-box"
    supported_modalities: tuple[Modality, ...] = (Modality.IMAGE, Modality.TABULAR, Modality.TEXT)
    requires_gradients: bool = False
    # Default exploitability priors in [0, 1] (K=knowledge, C=cost, V=visibility)
    k_score: float = 0.5
    c_score: float = 0.5
    v_score: float = 0.5

    @property
    def owasp_id(self) -> str:
        if self.family == "evasion":
            return OWASP_ML01_EVASION
        if self.family == "poisoning":
            return OWASP_ML02_POISONING
        return NON_ADV_ROBUSTNESS

    def check_applicable(self, target: Target, dataset: DatasetBundle) -> tuple[bool, str]:
        """Return `(ok, reason)` indicating if this attack applies to target/dataset."""
        if target.modality not in self.supported_modalities:
            return False, f"{self.name} does not support modality '{target.modality.value}'."
        if self.requires_gradients and not target.has_gradients:
            return False, f"{self.name} requires white-box gradients, but target '{target.name}' exposes none."
        if self.family == "poisoning" and target.metadata.get("frozen"):
            return False, f"{self.name} needs retraining, but '{target.name}' is a frozen published checkpoint."
        return True, ""

    def not_applicable(self, target: Target, budget: AttackBudget, reason: str) -> AttackResult:
        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="not_applicable",
            epsilon=budget.epsilon,
            reason=reason,
            owasp_id=self.owasp_id,
        )

    @abstractmethod
    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        """Execute the attack and return a populated AttackResult."""
