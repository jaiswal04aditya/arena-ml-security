"""Evasion attack modules (white-box and black-box)."""

from arena.attacks.evasion.blackbox import (
    DeepWordBugAttack,
    HopSkipJumpAttack,
    SquareAttack,
    TextFoolerAttack,
    TransferAttack,
)
from arena.attacks.evasion.whitebox import BPDAAttack, FGSMAttack, PGDAttack

__all__ = [
    "BPDAAttack",
    "DeepWordBugAttack",
    "FGSMAttack",
    "HopSkipJumpAttack",
    "PGDAttack",
    "SquareAttack",
    "TextFoolerAttack",
    "TransferAttack",
]
