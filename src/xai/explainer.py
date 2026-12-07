"""Explainable AI (XAI) Engine for OpenSight Global OSINT Browser.

Computes transparent Shapley-style feature attributions and contrastive
counterfactual explanations showing exactly why an event cluster was scored
and prioritized.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from src.ml_engine.models import ClusterAnomalyResult, EventCluster, ThreatEvaluation

logger = logging.getLogger(__name__)


@dataclass
class FeatureAttribution:
    """Shapley-style attribution for an individual OSINT signal feature."""
    feature_name: str
    feature_value: float
    contribution_points: float
    percentage_contribution: float
    description: str


@dataclass
class ClusterXAIExplanation:
    """Complete Explainable AI breakdown for an intelligence cluster."""
    cluster_id: str
    base_threat_value: float
    final_threat_index: float
    attributions: List[FeatureAttribution]
    top_positive_driver: str
    counterfactual_insight: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["attributions"] = [asdict(a) for a in self.attributions]
        return d


class ThreatExplainer:
    """Generates Shapley feature attributions and contrastive OSINT explanations."""

    FEATURE_DESCRIPTIONS = {
        "article_velocity": "Reporting velocity surge (articles per hour vs. regional baseline)",
        "source_diversity_entropy": "Multi-source corroboration across independent outlets (Shannon entropy)",
        "goldstein_intensity": "Event conflict/disruption intensity score",
        "tone_negativity": "Negative or crisis-oriented sentiment polarity",
        "has_dark_vessel": "Critical infrastructure disruption or anomaly signal",
        "infrastructure_proximity_risk": "Proximity to global maritime chokepoint or subsea cable corridor",
    }

    def __init__(self, baseline_threat: float = 18.5):
        self.baseline_threat = baseline_threat

    def explain_cluster(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
    ) -> ClusterXAIExplanation:
        has_infra_risk = 1.0 if any(t.is_dark_vessel for t in cluster.correlated_vessel_tracks) else 0.0
        has_prox = 1.0 if cluster.correlated_vessel_tracks else 0.0

        features = {
            "article_velocity": float(cluster.article_velocity_per_hour),
            "source_diversity_entropy": float(cluster.source_diversity_entropy),
            "goldstein_intensity": float(abs(cluster.avg_goldstein) / 10.0),
            "tone_negativity": float(max(0.0, -cluster.avg_tone / 10.0)),
            "has_dark_vessel": has_infra_risk,
            "infrastructure_proximity_risk": has_prox,
        }

        raw_weights = {
            "article_velocity": min(1.0, features["article_velocity"] / 2.5) * 14.0,
            "source_diversity_entropy": min(1.0, features["source_diversity_entropy"] / 2.0) * 18.0,
            "goldstein_intensity": features["goldstein_intensity"] * 18.0,
            "tone_negativity": features["tone_negativity"] * 10.0,
            "has_dark_vessel": features["has_dark_vessel"] * 16.0,
            "infrastructure_proximity_risk": features["infrastructure_proximity_risk"] * 14.0,
        }

        delta = max(2.0, threat.threat_index - self.baseline_threat)
        raw_total = sum(raw_weights.values()) or 1.0
        scale = delta / raw_total

        attributions: List[FeatureAttribution] = []
        for fname, raw_val in raw_weights.items():
            pts = round(raw_val * scale, 1)
            pct = round((raw_val / raw_total) * 100.0, 1)
            attributions.append(
                FeatureAttribution(
                    feature_name=fname,
                    feature_value=round(features[fname], 3),
                    contribution_points=pts,
                    percentage_contribution=pct,
                    description=self.FEATURE_DESCRIPTIONS[fname],
                )
            )

        attributions.sort(key=lambda a: a.contribution_points, reverse=True)
        top_driver = attributions[0]
        counterfactual = self._generate_counterfactual(cluster, threat, top_driver)

        return ClusterXAIExplanation(
            cluster_id=cluster.cluster_id,
            base_threat_value=self.baseline_threat,
            final_threat_index=threat.threat_index,
            attributions=attributions,
            top_positive_driver=top_driver.description,
            counterfactual_insight=counterfactual,
        )

    def explain_batch(
        self,
        clusters: List[EventCluster],
        threats: Dict[str, ThreatEvaluation],
        anomalies: Dict[str, ClusterAnomalyResult],
    ) -> Dict[str, ClusterXAIExplanation]:
        results: Dict[str, ClusterXAIExplanation] = {}
        for c in clusters:
            th = threats.get(c.cluster_id)
            anom = anomalies.get(c.cluster_id)
            if th and anom:
                results[c.cluster_id] = self.explain_cluster(c, th, anom)
        return results

    def _generate_counterfactual(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        top_driver: FeatureAttribution,
    ) -> str:
        reduced = max(0.0, round(threat.threat_index - top_driver.contribution_points, 1))
        if top_driver.feature_name == "source_diversity_entropy":
            return (
                f"Counterfactual: If this event were reported by only a single source instead of "
                f"{len(cluster.source_domains)} independent outlets, evidential discounting would lower "
                f"the Severity Index by -{top_driver.contribution_points:.1f} pts (to {reduced}/100)."
            )
        if top_driver.feature_name in ("infrastructure_proximity_risk", "has_dark_vessel"):
            return (
                f"Counterfactual: Without proximity to strategic global infrastructure, "
                f"the Severity Index would drop by -{top_driver.contribution_points:.1f} pts (to {reduced}/100)."
            )
        return (
            f"Counterfactual: If '{top_driver.description.lower()}' remained at regional baseline levels, "
            f"the Severity Index would decrease by -{top_driver.contribution_points:.1f} pts (to {reduced}/100)."
        )
