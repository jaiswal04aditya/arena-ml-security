"""Attack registry and thin external library adapters (ART, Foolbox, TextAttack)."""

from __future__ import annotations

from arena.attacks.adapters import (
    AutoAttackAdapter,
    TextAttackAdapterAttack,
    TextAttackBAE,
    TextAttackDeepWordBug,
    check_external_attack_libs,
)
from arena.attacks.base import (
    NON_ADV_ROBUSTNESS,
    OWASP_ML01_EVASION,
    OWASP_ML02_POISONING,
    Attack,
    AttackBudget,
    AttackResult,
)
from arena.attacks.corruption import CorruptionSuiteAttack
from arena.attacks.evasion import (
    BPDAAttack,
    DeepWordBugAttack,
    FGSMAttack,
    HopSkipJumpAttack,
    PGDAttack,
    SquareAttack,
    TextFoolerAttack,
    TransferAttack,
)
from arena.attacks.poisoning import BackdoorPoisonAttack, LabelFlipPoisonAttack
from arena.attacks.shift import DistributionShiftAttack

ATTACK_REGISTRY: dict[str, type[Attack]] = {
    "fgsm": FGSMAttack,
    "pgd": PGDAttack,
    "bpda_adaptive": BPDAAttack,
    "square": SquareAttack,
    "hopskipjump": HopSkipJumpAttack,
    "transfer": TransferAttack,
    "textfooler": TextFoolerAttack,
    "deepwordbug": DeepWordBugAttack,
    "corruption": CorruptionSuiteAttack,
    "corruption_suite": CorruptionSuiteAttack,
    "shift": DistributionShiftAttack,
    "distribution_shift": DistributionShiftAttack,
    "label_flip": LabelFlipPoisonAttack,
    "backdoor": BackdoorPoisonAttack,
    "autoattack": AutoAttackAdapter,
    "ta_textfooler": TextAttackAdapterAttack,
    "ta_bae": TextAttackBAE,
    "ta_deepwordbug": TextAttackDeepWordBug,
}


def get_attack(name: str) -> Attack:
    """Instantiate an attack by registry name."""
    key = name.lower()
    if key not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack '{name}'. Available: {sorted(ATTACK_REGISTRY)}")
    return ATTACK_REGISTRY[key]()


def default_attacks_for_modality(modality: str) -> list[str]:
    """Return the complete threat portfolio covering all 4 families."""
    mod = modality.lower()
    if mod == "text":
        return ["textfooler", "deepwordbug", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]
    return ["fgsm", "pgd", "square", "hopskipjump", "transfer", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]


__all__ = [
    "ATTACK_REGISTRY",
    "AutoAttackAdapter",
    "TextAttackAdapterAttack",
    "TextAttackBAE",
    "TextAttackDeepWordBug",
    "check_external_attack_libs",
    "Attack",
    "AttackBudget",
    "AttackResult",
    "BackdoorPoisonAttack",
    "BPDAAttack",
    "CorruptionSuiteAttack",
    "DeepWordBugAttack",
    "DistributionShiftAttack",
    "FGSMAttack",
    "HopSkipJumpAttack",
    "LabelFlipPoisonAttack",
    "NON_ADV_ROBUSTNESS",
    "OWASP_ML01_EVASION",
    "OWASP_ML02_POISONING",
    "PGDAttack",
    "SquareAttack",
    "TextFoolerAttack",
    "TransferAttack",
    "default_attacks_for_modality",
    "get_attack",
]
