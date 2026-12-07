"""Data models for worldwide OSINT ingestion and strategic infrastructure correlation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class RawOSINTArticle:
    """Raw article record ingested from GDELT or external news feeds."""
    url: str
    title: str
    seendate: str  # GDELT timestamp format YYYYMMDDTHHMMSSZ or ISO-8601
    domain: str
    language: str = "English"
    sourcecountry: Optional[str] = None
    goldstein_scale: float = 0.0
    tone: float = 0.0
    latitude: Optional[float] = None
    longitude: Optional[float] = None


@dataclass
class EnrichedOSINTEvent:
    """Normalized, geolocated, and sector-classified intelligence event."""
    event_id: str
    title: str
    url: str
    domain: str
    timestamp_utc: str  # ISO-8601 UTC string
    latitude: float
    longitude: float
    sector: str  # e.g. "CANADIAN_ARCTIC_ARCHIPELAGO", "BARENTS_SVALBARD"
    goldstein_scale: float  # -10.0 (extreme conflict) to +10.0 (peace/cooperation)
    tone_polarity: float  # Sentiment score from -100 to +100 (typically -10 to +10)
    tone_variance: float = 1.0
    keywords_matched: List[str] = field(default_factory=list)
    raw_snippet: Optional[str] = None
    domain_category: str = "GEOPOLITICS"
    location_name: str = "Global"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AISTrackRecord:
    """Automatic Identification System (AIS) vessel telemetry record."""
    mmsi: str  # Maritime Mobile Service Identity (9-digit identifier)
    vessel_name: str
    vessel_type: str  # "Naval Auxiliary", "Research/Survey", "Icebreaker", "Cargo"
    flag_country: str
    latitude: float
    longitude: float
    speed_knots: float
    course_degrees: float
    timestamp_utc: str
    is_dark_vessel: bool = False  # True if AIS transponder was intentionally disabled or spoofed
    proximity_to_cable_km: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorrelatedEventTrack:
    """Entity linking an OSINT event to nearby strategic infrastructure."""
    correlation_id: str
    event_id: str
    mmsi: str
    vessel_name: str
    correlation_type: str  # "DIRECT_NAME_MATCH", "SPATIAL_PROXIMITY", "TACTICAL_ANOMALY"
    confidence_score: float  # 0.0 to 1.0
    spatial_distance_km: float
    temporal_delta_hours: float
    summary: str
    is_dark_vessel: bool = False
    vessel_type: str = "Unknown"
    flag_country: str = "Unknown"
    speed_knots: float = 0.0
    course_degrees: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
