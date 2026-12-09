"""Minimal event / reliability containers used by the human-study pipeline."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Optional

LabelChoice = Literal["i", "j", "tie", "unsure"]
OrderShown = Literal["ij", "ji"]

# label_numeric convention: i preferred = 1.0, j preferred = 0.0, tie/unsure = 0.5
LABEL_NUMERIC = {"i": 1.0, "j": 0.0, "tie": 0.5, "unsure": 0.5}


@dataclass
class ReliabilityVector:
    repeat_inconsistency: float = 0.0
    anchor_error: float = 0.0
    cycle_violation: float = 0.0
    position_bias: float = 0.0
    tie_miscalibration: float = 0.0
    fatigue_score: float = 0.0
    effective_weight: float = 1.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class LabelEvent:
    """One pairwise response. ``label_numeric``: i preferred=1, j preferred=0, tie/unsure=.5."""
    event_id: str
    annotator_id: str
    pair_id: str
    item_i: str
    item_j: str
    order_shown: OrderShown
    label: LabelChoice
    label_numeric: float
    response_time_ms: Optional[int] = None
    timestamp: str = ""
