"""Data models for ML Clustering, Anomaly Detection, and Threat Fusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from src.ingestion.models import CorrelatedEventTrack, EnrichedOSINTEvent


@dataclass
class EventCluster:
    """Consolidated intelligence cluster formed by spatio-temporal-semantic clustering."""
    cluster_id: str
    member_event_ids: List[str]
    representative_title: str
    centroid_lat: float
    centroid_lon: float
    sector: str
    earliest_timestamp_utc: str
    latest_timestamp_utc: str
    time_window_hours: float
    article_count: int
    source_domains: List[str]
    source_diversity_entropy: float  # Shannon entropy H(S)
    source_diversity_ratio: float  # H(S) / log2(K)
    avg_goldstein: float
    avg_tone: float
    article_velocity_per_hour: float
    correlated_vessel_tracks: List[CorrelatedEventTrack] = field(default_factory=list)
    member_events: List[EnrichedOSINTEvent] = field(default_factory=list)
    domain_category: str = "GEOPOLITICS"
    location_name: str = "Global"
    raw_urls: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Avoid circular / heavy serialization of full member event objects in high-level summaries
        d["member_events"] = [e.to_dict() for e in self.member_events]
        d["correlated_vessel_tracks"] = [t.to_dict() for t in self.correlated_vessel_tracks]
        return d


@dataclass
class ClusterAnomalyResult:
    """Anomaly detection assessment for an event cluster."""
    cluster_id: str
    anomaly_score: float  # 0.0 (nominal) to 1.0 (extreme anomaly)
    is_anomaly: bool  # True if score exceeds threshold or velocity exceeds baseline
    baseline_z_score: float  # Number of standard deviations above sector baseline
    feature_contributions: Dict[str, float]  # Numerical contribution of each feature
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ThreatEvaluation:
    """Evidential severity score and epistemic uncertainty assessment."""
    cluster_id: str
    threat_index: float  # 0.0 to 100.0
    epistemic_uncertainty: float  # 0.0 (fully corroborated) to 1.0 (unverified / high uncertainty)
    source_reliability_discount: float  # r_c factor in [0, 1]
    confidence_tier: str  # "HIGH", "MODERATE", "LOW"
    escalation_tier: str  # "CRITICAL", "ELEVATED", "GUARDED", "ROUTINE"
    primary_threat_driver: str
    summary_brief: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
