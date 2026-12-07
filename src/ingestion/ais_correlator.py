"""Global Strategic Infrastructure & Chokepoint Proximity Correlator.

Associates worldwide OSINT events with nearby maritime chokepoints and
transoceanic subsea fiber cable corridors from data/global_infrastructure.geojson
using Haversine geodesic distance.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import settings
from src.ingestion.models import AISTrackRecord, CorrelatedEventTrack, EnrichedOSINTEvent

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle surface distance between two points on Earth in kilometers."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def compute_temporal_delta_hours(ts1_iso: str, ts2_iso: str) -> float:
    """Compute absolute temporal delta between two ISO-8601 UTC timestamps in hours."""
    from datetime import datetime
    try:
        t1 = datetime.fromisoformat(ts1_iso.replace("Z", "+00:00"))
        t2 = datetime.fromisoformat(ts2_iso.replace("Z", "+00:00"))
        return abs((t1 - t2).total_seconds()) / 3600.0
    except (ValueError, TypeError):
        return 999.0


class GlobalInfrastructureCorrelator:
    """Correlates worldwide OSINT events against global chokepoints and subsea cable corridors."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or settings.data_dir
        self.infra_file = self.data_dir / "global_infrastructure.geojson"
        self._features: List[Dict[str, Any]] = []
        self.load_infrastructure_layers()

    def load_infrastructure_layers(self) -> List[Dict[str, Any]]:
        """Load global strategic chokepoints and subsea cable corridors from GeoJSON."""
        if not self.infra_file.exists():
            logger.warning(f"Global infrastructure GeoJSON not found at {self.infra_file}")
            self._features = []
            return []

        with open(self.infra_file, "r", encoding="utf-8") as f:
            geojson = json.load(f)

        self._features = geojson.get("features", [])
        return self._features

    def _distance_to_feature_km(self, lat: float, lon: float, feature: Dict[str, Any]) -> float:
        geom = feature.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])

        if gtype == "Point" and len(coords) >= 2:
            return haversine_distance_km(lat, lon, float(coords[1]), float(coords[0]))

        if gtype == "LineString" and coords:
            return min(
                haversine_distance_km(lat, lon, float(pt[1]), float(pt[0]))
                for pt in coords
                if len(pt) >= 2
            )
        return 99999.0

    def correlate_event(
        self,
        event: EnrichedOSINTEvent,
        max_distance_km: float = 450.0,
    ) -> List[CorrelatedEventTrack]:
        """Find strategic global chokepoints or subsea corridors near an OSINT event."""
        matches: List[CorrelatedEventTrack] = []
        title_lower = event.title.lower()

        for feat in self._features:
            props = feat.get("properties", {})
            asset_id = props.get("id", "INFRA")
            asset_name = props.get("name", "Strategic Asset")
            asset_type = props.get("type", "Strategic Infrastructure")
            region = props.get("region", "GLOBAL")

            dist_km = self._distance_to_feature_km(event.latitude, event.longitude, feat)
            name_mentioned = asset_name.split("(")[0].strip().lower() in title_lower

            if name_mentioned or dist_km <= max_distance_km:
                is_cable_risk = (
                    "cable" in asset_type.lower() or "cable" in title_lower or "fiber" in title_lower
                ) and dist_km <= 350.0
                corr_type = (
                    "DIRECT_INFRA_MATCH"
                    if name_mentioned
                    else ("INFRASTRUCTURE_PROXIMITY" if is_cable_risk else "CHOKEPOINT_PROXIMITY")
                )
                confidence = 0.94 if name_mentioned else round(max(0.55, 0.90 - (dist_km / max_distance_km) * 0.35), 2)
                summary = (
                    f"{asset_name} ({asset_type}) located {dist_km:.1f} km from reported event. "
                    f"{props.get('strategic_relevance', '')}"
                ).strip()

                matches.append(
                    CorrelatedEventTrack(
                        correlation_id=f"INFRA_{event.event_id}_{asset_id}",
                        event_id=event.event_id,
                        mmsi=asset_id,
                        vessel_name=asset_name,
                        correlation_type=corr_type,
                        confidence_score=confidence,
                        spatial_distance_km=round(dist_km, 1),
                        temporal_delta_hours=0.0,
                        summary=summary,
                        is_dark_vessel=is_cable_risk,  # Signals critical infra disruption risk
                        vessel_type=asset_type,
                        flag_country=region,
                        speed_knots=0.0,
                        course_degrees=0.0,
                    )
                )

        # Keep top 2 closest infrastructure correlations per event
        matches.sort(key=lambda m: m.spatial_distance_km)
        return matches[:2]

    def correlate_event_batch(
        self, events: List[EnrichedOSINTEvent]
    ) -> Dict[str, List[CorrelatedEventTrack]]:
        """Batch correlate a list of worldwide OSINT events against global infrastructure."""
        correlations: Dict[str, List[CorrelatedEventTrack]] = {}
        for ev in events:
            m = self.correlate_event(ev)
            if m:
                correlations[ev.event_id] = m
        return correlations


# Backward-compatibility alias
AISTrackCorrelator = GlobalInfrastructureCorrelator
