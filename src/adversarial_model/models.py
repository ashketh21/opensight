"""Data models for Global Situation Escalation Modeling.

Defines 4 universal open-source intelligence escalation states, belief
probability distributions, observable indicators, and verification guidance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, List


class SituationState(str, Enum):
    """Discrete worldwide OSINT situation escalation states."""
    STATE_0_BASELINE_ACTIVITY = "BASELINE_ACTIVITY"
    STATE_1_EMERGING_SIGNAL = "EMERGING_SIGNAL"
    STATE_2_ELEVATED_DISRUPTION = "ELEVATED_DISRUPTION"
    STATE_3_CRITICAL_INCIDENT = "CRITICAL_INCIDENT"


# Backward-compatible enum alias
AdversarialState = SituationState


@dataclass
class IndicatorTrigger:
    """Observable intelligence trigger contributing to state estimation."""
    indicator_id: str
    name: str
    weight: float
    confidence: float
    description: str


@dataclass
class SituationAssessment:
    """Structured assessment of an event cluster's escalation state and trajectory."""
    cluster_id: str
    current_state: SituationState
    state_belief_vector: Dict[str, float]  # Probability distribution across all 4 states
    escalation_trajectory: str  # "ESCALATING", "WATCH", "STABLE"
    confidence_score: float
    primary_adversary: str  # Key actor / entity / domain group
    targeted_infrastructure_or_area: str
    active_indicators: List[str]
    recommended_ccir: str  # Recommended OSINT verification step
    tactical_bluf: str  # Executive brief (Bottom Line Up Front)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["current_state"] = self.current_state.value
        return d


# Backward-compatible class alias
AdversaryStateAssessment = SituationAssessment
