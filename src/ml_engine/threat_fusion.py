"""Evidential Severity Scoring and Uncertainty Quantification Engine.

Applies Dempster-Shafer evidential discounting to combine multi-source indicators
into a calibrated 0-100 Threat Index with explicit Epistemic Uncertainty estimation.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional

from src.config import settings, ThreatScoringWeights
from src.ml_engine.models import ClusterAnomalyResult, EventCluster, ThreatEvaluation

logger = logging.getLogger(__name__)


class EvidentialThreatFuser:
    """Fuses anomaly scores, conflict metrics, and track telemetry with evidential discounting."""

    def __init__(self, weights: Optional[ThreatScoringWeights] = None):
        self.weights = weights or settings.threat_weights

    def evaluate_threat(
        self, cluster: EventCluster, anomaly: ClusterAnomalyResult
    ) -> ThreatEvaluation:
        """Compute the evidential threat score and epistemic uncertainty for a cluster.

        Formulations:
            r_c = 1 - exp(- N_domains / tau)
            Uncertainty U = 1 - r_c
            Threat = 100 * [ r_c * (w1 * V_anom + w2 * |G|/10 + w3 * K_adversary) ]
        """
        # 1. Source Reliability Discounting Factor
        n_domains = max(1, len(cluster.source_domains))
        r_c = 1.0 - math.exp(-float(n_domains) / self.weights.tau_discounting)
        epistemic_uncertainty = 1.0 - r_c

        # 2. Adversary Tactical Severity Score (K_adversary in [0, 1])
        k_adversary = self._compute_tactical_severity(cluster)

        # 3. Component Scores
        v_anom = min(1.0, max(0.0, anomaly.anomaly_score))
        g_intensity = min(1.0, max(0.0, abs(cluster.avg_goldstein) / 10.0))

        # Raw Threat Mass before discounting
        raw_threat_mass = (
            self.weights.w1_anomaly * v_anom
            + self.weights.w2_goldstein * g_intensity
            + self.weights.w3_adversary_keyword * k_adversary
        )

        # Discounted Calibrated Threat Index with OSINT relevance dampening for GENERAL noise
        calibrated_threat = 100.0 * (r_c * raw_threat_mass)
        if getattr(cluster, "domain_category", "GEOPOLITICS") == "GENERAL" and not cluster.correlated_vessel_tracks:
            calibrated_threat *= 0.30
        threat_index = round(min(100.0, max(0.0, calibrated_threat)), 1)

        # 4. Confidence Tier
        if epistemic_uncertainty <= 0.25:
            confidence_tier = "HIGH"
        elif epistemic_uncertainty <= 0.55:
            confidence_tier = "MODERATE"
        else:
            confidence_tier = "LOW"

        # 5. Escalation Tier
        if threat_index >= 70.0:
            escalation_tier = "CRITICAL"
        elif threat_index >= 50.0:
            escalation_tier = "ELEVATED"
        elif threat_index >= 30.0:
            escalation_tier = "GUARDED"
        else:
            escalation_tier = "ROUTINE"

        # 6. Primary Threat Driver
        primary_driver = self._determine_primary_driver(
            v_anom, g_intensity, k_adversary, cluster
        )

        # 7. Summary Brief
        summary = (
            f"[{escalation_tier}] Threat Index: {threat_index}/100 | Confidence: {confidence_tier} "
            f"(Uncertainty: {epistemic_uncertainty:.2f}, {n_domains} independent source domains). "
            f"Primary Driver: {primary_driver}."
        )

        return ThreatEvaluation(
            cluster_id=cluster.cluster_id,
            threat_index=threat_index,
            epistemic_uncertainty=round(epistemic_uncertainty, 3),
            source_reliability_discount=round(r_c, 3),
            confidence_tier=confidence_tier,
            escalation_tier=escalation_tier,
            primary_threat_driver=primary_driver,
            summary_brief=summary,
        )

    def evaluate_batch(
        self,
        clusters: List[EventCluster],
        anomalies: Dict[str, ClusterAnomalyResult],
    ) -> Dict[str, ThreatEvaluation]:
        """Batch evaluate threat indices across all clusters."""
        evaluations: Dict[str, ThreatEvaluation] = {}
        for c in clusters:
            anom = anomalies.get(
                c.cluster_id,
                ClusterAnomalyResult(
                    cluster_id=c.cluster_id,
                    anomaly_score=0.5,
                    is_anomaly=False,
                    baseline_z_score=0.0,
                    feature_contributions={},
                    explanation="Default anomaly baseline.",
                ),
            )
            evaluations[c.cluster_id] = self.evaluate_threat(c, anom)

        logger.info(
            f"Threat evaluation complete: Assessed {len(clusters)} clusters ({sum(1 for e in evaluations.values() if e.escalation_tier in ['CRITICAL', 'ELEVATED'])} high-threat tiers)."
        )
        return evaluations

    def _compute_tactical_severity(self, cluster: EventCluster) -> float:
        """Compute multi-domain OSINT severity and infrastructure proximity score in [0, 1]."""
        score = 0.12
        title_lower = cluster.representative_title.lower()

        # Check correlated strategic chokepoints or subsea fiber corridors
        if cluster.correlated_vessel_tracks:
            score += 0.25
        if any(t.is_dark_vessel for t in cluster.correlated_vessel_tracks):
            score += 0.20

        # Multi-domain high-severity OSINT signals
        high_signals = [
            ("ransomware", 0.30), ("cyber", 0.20), ("breach", 0.22), ("scada", 0.25),
            ("cable", 0.28), ("subsea", 0.25), ("pipeline", 0.25), ("blackout", 0.25),
            ("missile", 0.30), ("drone", 0.25), ("airstrike", 0.30), ("strike", 0.22),
            ("blockade", 0.25), ("reroute", 0.20), ("war-risk", 0.22), ("drought", 0.18),
            ("earthquake", 0.24), ("tsunami", 0.28), ("sanctions", 0.18), ("drills", 0.18),
        ]
        for term, weight in high_signals:
            if term in title_lower:
                score += weight

        return min(1.0, score)

    def _determine_primary_driver(
        self,
        v_anom: float,
        g_intensity: float,
        k_adversary: float,
        cluster: EventCluster,
    ) -> str:
        """Identify the leading mathematical contributor to the severity score."""
        drivers = [
            ("Critical Infrastructure Proximity & Domain Signal", k_adversary),
            ("Narrative Velocity Surge Above Regional Baseline", v_anom),
            ("High Event Intensity & Negative Sentiment Polarity", g_intensity),
        ]
        drivers.sort(key=lambda d: d[1], reverse=True)
        return drivers[0][0]
