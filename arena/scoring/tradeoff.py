"""Trade-off index calculation comparing defences against clean baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FLOOR_CLEAN_DROP = 0.005  # 0.5 percentage points


@dataclass
class TradeoffResult:
    """Trade-Off Index always paired with raw clean and robust values."""

    tradeoff_index: float
    ca_base: float
    ca_def: float
    ra_base: float
    ra_def: float
    clean_delta: float
    robust_gain: float
    denominator_floored: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_tradeoff_index(
    ca_base: float,
    ca_def: float,
    ra_base: float,
    ra_def: float,
    floor: float = FLOOR_CLEAN_DROP,
) -> TradeoffResult:
    """Compute T = (RA_def - RA_base) / max(CA_base - CA_def, 0.005)."""
    clean_drop = float(ca_base - ca_def)
    robust_gain = float(ra_def - ra_base)
    denom = max(clean_drop, float(floor))
    floored = clean_drop < floor
    return TradeoffResult(
        tradeoff_index=round(float(robust_gain / denom), 4),
        ca_base=round(float(ca_base), 4),
        ca_def=round(float(ca_def), 4),
        ra_base=round(float(ra_base), 4),
        ra_def=round(float(ra_def), 4),
        clean_delta=round(float(ca_def - ca_base), 4),
        robust_gain=round(robust_gain, 4),
        denominator_floored=floored,
    )
