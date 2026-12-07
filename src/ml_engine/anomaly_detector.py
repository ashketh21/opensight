"""Multivariate Anomaly Detection Engine for Narrative Velocity and Operational Activity.

Implements IsolationForest scoring and sector running baselines to flag
statistically significant narrative surges and adversarial deviations.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional
import numpy as np
from sklearn.ensemble import IsolationForest

from src.ml_engine.models import ClusterAnomalyResult, EventCluster

logger = logging.getLogger(__name__)

# Global regional baseline nominal article velocities (articles per hour)
NOMINAL_SECTOR_VELOCITIES: Dict[str, float] = {
    "GLOBAL": 0.15,
    "NORTH_AMERICA": 0.14,
    "SOUTH_AMERICA": 0.08,
    "EUROPE": 0.16,
    "MIDDLE_EAST": 0.18,
    "AFRICA": 0.09,
    "ASIA_PACIFIC": 0.15,
    "ARCTIC_POLAR": 0.08,
}

NOMINAL_SECTOR_STD: Dict[str, float] = {
    "GLOBAL": 0.08,
    "NORTH_AMERICA": 0.07,
    "SOUTH_AMERICA": 0.05,
    "EUROPE": 0.08,
    "MIDDLE_EAST": 0.09,
    "AFRICA": 0.05,
    "ASIA_PACIFIC": 0.08,
    "ARCTIC_POLAR": 0.05,
}


class NarrativeVelocityAnomalyDetector:
    """Detects multi-attribute anomalies across narrative velocity and multi-sensor correlations."""

    def __init__(self, contamination: float = 0.15, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.feature_names = [
            "article_velocity",
            "source_diversity_entropy",
            "goldstein_intensity",
            "tone_negativity",
            "has_dark_vessel",
            "infrastructure_proximity_risk",
        ]
        self._model: Optional[IsolationForest] = None

    def _extract_feature_vector(self, cluster: EventCluster) -> np.ndarray:
        """Extract normalized numerical feature vector from an EventCluster."""
        has_dark = 1.0 if any(t.is_dark_vessel for t in cluster.correlated_vessel_tracks) else 0.0
        near_cable = 0.0
        for t in cluster.correlated_vessel_tracks:
            if t.correlation_type == "TACTICAL_ANOMALY" or (
                hasattr(t, "proximity_to_cable_km") and t.proximity_to_cable_km and t.proximity_to_cable_km < 10.0
            ):
                near_cable = 1.0
                break

        # If keyword in title mentions cable or jamming, elevate proximity risk
        title_lower = cluster.representative_title.lower()
        if "cable" in title_lower or "jamming" in title_lower or "blackout" in title_lower:
            near_cable = 1.0

        features = [
            float(cluster.article_velocity_per_hour),
            float(cluster.source_diversity_entropy),
            float(abs(cluster.avg_goldstein) / 10.0),
            float(max(0.0, -cluster.avg_tone / 10.0)),
            has_dark,
            near_cable,
        ]
        return np.array(features, dtype=np.float32)

    def fit_and_score(self, clusters: List[EventCluster]) -> Dict[str, ClusterAnomalyResult]:
        """Fit IsolationForest on incoming cluster set and compute anomaly assessments.

        Returns:
            Dictionary mapping cluster_id -> ClusterAnomalyResult.
        """
        if not clusters:
            return {}

        feature_matrix = np.array([self._extract_feature_vector(c) for c in clusters])

        # Train IsolationForest model
        n_samples = len(clusters)
        adjusted_contamination = min(self.contamination, 0.45) if n_samples >= 4 else 0.25
        self._model = IsolationForest(
            n_estimators=100,
            contamination=adjusted_contamination,
            random_state=self.random_state,
        )
        self._model.fit(feature_matrix)

        # Invert decision function: lower decision score means more anomalous
        # Map decision function roughly to [0, 1] range
        raw_scores = -self._model.score_samples(feature_matrix)  # higher = more anomalous
        min_s, max_s = float(np.min(raw_scores)), float(np.max(raw_scores))
        score_range = max(1e-4, max_s - min_s)
        normalized_scores = (raw_scores - min_s) / score_range

        results: Dict[str, ClusterAnomalyResult] = {}
        for idx, cluster in enumerate(clusters):
            anomaly_score = float(normalized_scores[idx])

            # Sector baseline statistical Z-score
            nominal_mu = NOMINAL_SECTOR_VELOCITIES.get(cluster.sector, 0.10)
            nominal_sigma = NOMINAL_SECTOR_STD.get(cluster.sector, 0.05)
            z_score = (cluster.article_velocity_per_hour - nominal_mu) / nominal_sigma

            # Tactical anomaly elevation: dark vessel or cable risk elevates anomaly
            feat_vec = feature_matrix[idx]
            has_dark_vessel = bool(feat_vec[4] > 0.5)
            near_cable_risk = bool(feat_vec[5] > 0.5)
            if has_dark_vessel and near_cable_risk:
                anomaly_score = max(anomaly_score, 0.85)
            elif has_dark_vessel or near_cable_risk:
                anomaly_score = max(anomaly_score, 0.72)

            is_anom = bool(anomaly_score >= 0.65 or z_score >= 2.5)

            # Feature contributions dictionary
            contributions = {
                name: float(round(val, 3))
                for name, val in zip(self.feature_names, feat_vec)
            }

            # Generate natural language explanation
            explanation = self._generate_explanation(cluster, anomaly_score, z_score, contributions)

            results[cluster.cluster_id] = ClusterAnomalyResult(
                cluster_id=cluster.cluster_id,
                anomaly_score=round(anomaly_score, 3),
                is_anomaly=is_anom,
                baseline_z_score=round(z_score, 2),
                feature_contributions=contributions,
                explanation=explanation,
            )

        logger.info(
            f"Anomaly detection complete: Scored {len(clusters)} clusters ({sum(1 for r in results.values() if r.is_anomaly)} flagged as high-priority anomalies)."
        )
        return results

    def _generate_explanation(
        self,
        cluster: EventCluster,
        anomaly_score: float,
        z_score: float,
        contributions: Dict[str, float],
    ) -> str:
        """Construct a concise military intelligence rationale for why the anomaly was flagged."""
        reasons = []
        if contributions.get("has_dark_vessel", 0.0) > 0.5:
            reasons.append("Active AIS transponder blackout detected on correlated vessel")
        if contributions.get("infrastructure_proximity_risk", 0.0) > 0.5:
            reasons.append("Activity in close proximity to critical Arctic subsea cable / defense installation")
        if z_score >= 2.0:
            reasons.append(f"Narrative velocity {z_score:.1f} sigma above historical sector baseline")
        if contributions.get("goldstein_intensity", 0.0) >= 0.6:
            reasons.append(f"Severe conflict intensity (Goldstein {cluster.avg_goldstein:.1f})")
        if contributions.get("source_diversity_entropy", 0.0) >= 1.5:
            reasons.append(f"Corroborated across {len(cluster.source_domains)} independent international news domains")

        if not reasons:
            return "Nominal peacetime activity within expected statistical operating boundaries."

        return "; ".join(reasons) + "."
