"""Global Situation Escalation State Machine for OpenSight OSINT Browser.

Models open-source event severity progression across 4 universal states
(Baseline Activity -> Emerging Signal -> Elevated Disruption -> Critical Incident),
computing Softmax belief distributions, executive briefs, and verification steps.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Tuple

from src.adversarial_model.models import SituationAssessment, SituationState
from src.ml_engine.models import ClusterAnomalyResult, EventCluster, ThreatEvaluation

logger = logging.getLogger(__name__)


class SituationEscalationModel:
    """Evaluates multi-source OSINT clusters to classify escalation state and trajectory."""

    def __init__(self, temperature: float = 1.2):
        self.temperature = temperature

    def evaluate_cluster(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
    ) -> SituationAssessment:
        indicators = self._extract_indicators(cluster, threat, anomaly)
        logits = self._compute_state_logits(cluster, threat, anomaly, indicators)
        state_probs = self._softmax_belief_vector(logits)
        best_state = max(state_probs, key=state_probs.get)

        key_entity, target_area = self._identify_entity_and_target(cluster)

        high_prob = (
            state_probs[SituationState.STATE_2_ELEVATED_DISRUPTION.value]
            + state_probs[SituationState.STATE_3_CRITICAL_INCIDENT.value]
        )
        if state_probs[SituationState.STATE_0_BASELINE_ACTIVITY.value] >= 0.50 or threat.threat_index < 28.0:
            trajectory = "STABLE"
        elif high_prob >= 0.45 or (anomaly.baseline_z_score >= 2.5 and threat.threat_index >= 45.0):
            trajectory = "ESCALATING"
        else:
            trajectory = "WATCH"

        exec_brief = self._generate_executive_brief(cluster, best_state, key_entity, target_area)
        verification_step = self._generate_verification_step(best_state, cluster, target_area)

        return SituationAssessment(
            cluster_id=cluster.cluster_id,
            current_state=SituationState(best_state),
            state_belief_vector={k: round(v, 3) for k, v in state_probs.items()},
            escalation_trajectory=trajectory,
            confidence_score=round(float(state_probs[best_state]), 3),
            primary_adversary=key_entity,
            targeted_infrastructure_or_area=target_area,
            active_indicators=indicators,
            recommended_ccir=verification_step,
            tactical_bluf=exec_brief,
        )

    def evaluate_batch(
        self,
        clusters: List[EventCluster],
        threats: Dict[str, ThreatEvaluation],
        anomalies: Dict[str, ClusterAnomalyResult],
    ) -> Dict[str, SituationAssessment]:
        results: Dict[str, SituationAssessment] = {}
        for c in clusters:
            th = threats.get(c.cluster_id)
            anom = anomalies.get(c.cluster_id)
            if th and anom:
                results[c.cluster_id] = self.evaluate_cluster(c, th, anom)
        return results

    def _extract_indicators(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
    ) -> List[str]:
        indicators: List[str] = []
        text = f"{cluster.representative_title} {' '.join(e.title for e in cluster.member_events)}".lower()

        if len(cluster.source_domains) >= 3:
            indicators.append(
                f"MULTI_SOURCE_CORROBORATION: Confirmed across {len(cluster.source_domains)} independent outlets"
            )
        elif len(cluster.source_domains) == 1:
            indicators.append(
                "SINGLE_SOURCE_SIGNAL: Reported by only 1 outlet — high epistemic uncertainty"
            )

        if cluster.correlated_vessel_tracks:
            nearest = cluster.correlated_vessel_tracks[0]
            indicators.append(
                f"INFRASTRUCTURE_PROXIMITY: Within {nearest.spatial_distance_km:.0f} km of {nearest.vessel_name}"
            )

        if any(w in text for w in ("ransomware", "cyber", "breach", "scada", "cisa", "malware")):
            indicators.append("CYBER_EXPLOITATION: Active digital intrusion or critical utility advisory")

        if any(w in text for w in ("cable", "subsea", "fiber", "pipeline", "blackout")):
            indicators.append("INFRASTRUCTURE_DISRUPTION: Critical subsea telecom or energy corridor impacted")

        if any(w in text for w in ("missile", "drone", "airstrike", "strike", "clash", "shelling")):
            indicators.append("KINETIC_ACTIVITY: Armed strike, drone incident, or active security escalation")

        if any(w in text for w in ("reroute", "blockade", "war-risk", "draft", "queue", "closure")):
            indicators.append("SUPPLY_CHAIN_FRICTION: Commercial maritime or logistics rerouting reported")

        if any(w in text for w in ("earthquake", "tsunami", "drought", "hurricane", "flood", "wildfire")):
            indicators.append("ENVIRONMENTAL_HAZARD: Natural disaster or climate-driven operational impact")

        if anomaly.baseline_z_score >= 2.0:
            indicators.append(
                f"VELOCITY_SURGE: Reporting rate {anomaly.baseline_z_score:.1f} sigma above regional baseline"
            )

        if not indicators:
            indicators.append("NOMINAL_BASELINE: Activity aligns with expected regional reporting volume")

        return indicators

    def _compute_state_logits(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
        indicators: List[str],
    ) -> Dict[str, float]:
        score = threat.threat_index
        ind_str = " ".join(indicators)
        has_kinetic = "KINETIC_ACTIVITY" in ind_str or "CYBER_EXPLOITATION" in ind_str
        has_infra = "INFRASTRUCTURE_DISRUPTION" in ind_str or "SUPPLY_CHAIN_FRICTION" in ind_str
        is_corroborated = len(cluster.source_domains) >= 2

        logits = {
            SituationState.STATE_0_BASELINE_ACTIVITY.value: 2.2 - (score / 26.0),
            SituationState.STATE_1_EMERGING_SIGNAL.value: 1.4 - abs(score - 38.0) / 28.0,
            SituationState.STATE_2_ELEVATED_DISRUPTION.value: -0.4 + (score / 32.0) + (0.9 if has_infra else 0.0),
            SituationState.STATE_3_CRITICAL_INCIDENT.value: (
                -2.0
                + (score / 24.0)
                + (1.2 if has_kinetic and is_corroborated else 0.0)
                + (0.5 if anomaly.is_anomaly else 0.0)
            ),
        }
        return logits

    def _softmax_belief_vector(self, logits: Dict[str, float]) -> Dict[str, float]:
        max_l = max(logits.values())
        exps = {k: math.exp((v - max_l) / self.temperature) for k, v in logits.items()}
        total = sum(exps.values()) or 1.0
        return {k: v / total for k, v in exps.items()}

    def _identify_entity_and_target(self, cluster: EventCluster) -> Tuple[str, str]:
        domain_labels = {
            "MARITIME": "Global Maritime & Shipping Sector",
            "CYBER": "Cyber Threat / Critical Digital Sector",
            "INFRASTRUCTURE": "Energy & Subsea Telecom Infrastructure",
            "CONFLICT": "Regional Security & Military Actors",
            "DISASTER": "Environmental & Civil Response Agencies",
            "GEOPOLITICS": "Diplomatic & State Policy Actors",
        }
        entity = domain_labels.get(getattr(cluster, "domain_category", "GEOPOLITICS"), "Global Stakeholders")

        if cluster.correlated_vessel_tracks:
            target = f"{cluster.correlated_vessel_tracks[0].vessel_name} ({cluster.location_name})"
        else:
            target = f"{cluster.location_name} ({cluster.sector.replace('_', ' ').title()})"
        return entity, target

    def _generate_executive_brief(
        self,
        cluster: EventCluster,
        state: str,
        key_entity: str,
        target_area: str,
    ) -> str:
        n_src = len(cluster.source_domains)
        src_phrase = (
            f"Corroborated across {n_src} independent outlets"
            if n_src >= 2
            else "Single-source report (awaiting independent confirmation)"
        )
        return (
            f"{cluster.representative_title}. {src_phrase} affecting {target_area}; "
            f"classified as {state.replace('_', ' ').title()} within {key_entity}."
        )

    def _generate_verification_step(
        self,
        state: str,
        cluster: EventCluster,
        target_area: str,
    ) -> str:
        if len(cluster.source_domains) == 1:
            return (
                f"Cross-check this single-source report against independent wire services, "
                f"official advisories, and local telemetry near {target_area} before escalating."
            )
        if state in (SituationState.STATE_2_ELEVATED_DISRUPTION.value, SituationState.STATE_3_CRITICAL_INCIDENT.value):
            return (
                f"Monitor primary advisories, official agency notices, and live transport/network "
                f"status dashboards around {target_area} for follow-on operational impacts."
            )
        return (
            f"Continue periodic OSINT monitoring in {target_area} for changes in reporting velocity "
            f"or additional corroborating sources."
        )


# Backward-compatibility alias
AdversarialStateMachine = SituationEscalationModel
