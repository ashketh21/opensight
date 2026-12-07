"""Built-in Global Gazetteer for Forward & Reverse Geocoding (Zero API Keys).

Maps ~100 major countries, capitals, seas, and strategic hotspots to
(latitude, longitude, global_region, display_name) for accurate worldwide
plotting of OSINT articles and click-to-investigate map lookups.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

EARTH_RADIUS_KM = 6371.0

# Mapping: lowercase keyword -> (lat, lon, region_code, display_name)
GLOBAL_GAZETTEER: Dict[str, Tuple[float, float, str, str]] = {
    # Middle East & Red Sea
    "red sea": (20.2, 38.5, "MIDDLE_EAST", "Red Sea"),
    "bab el-mandeb": (12.6, 43.3, "MIDDLE_EAST", "Bab el-Mandeb Strait"),
    "suez canal": (30.45, 32.35, "MIDDLE_EAST", "Suez Canal"),
    "suez": (30.45, 32.35, "MIDDLE_EAST", "Suez Canal"),
    "strait of hormuz": (26.56, 56.25, "MIDDLE_EAST", "Strait of Hormuz"),
    "hormuz": (26.56, 56.25, "MIDDLE_EAST", "Strait of Hormuz"),
    "persian gulf": (26.8, 51.6, "MIDDLE_EAST", "Persian Gulf"),
    "gulf of aden": (12.8, 47.0, "MIDDLE_EAST", "Gulf of Aden"),
    "israel": (31.5, 34.8, "MIDDLE_EAST", "Israel"),
    "gaza": (31.5, 34.46, "MIDDLE_EAST", "Gaza"),
    "lebanon": (33.89, 35.5, "MIDDLE_EAST", "Lebanon"),
    "beirut": (33.89, 35.5, "MIDDLE_EAST", "Beirut"),
    "syria": (35.0, 38.5, "MIDDLE_EAST", "Syria"),
    "iran": (32.4, 53.7, "MIDDLE_EAST", "Iran"),
    "tehran": (35.69, 51.39, "MIDDLE_EAST", "Tehran"),
    "iraq": (33.2, 43.7, "MIDDLE_EAST", "Iraq"),
    "yemen": (15.5, 48.5, "MIDDLE_EAST", "Yemen"),
    "houthi": (14.8, 43.3, "MIDDLE_EAST", "Yemen / Red Sea"),
    "saudi arabia": (24.7, 46.7, "MIDDLE_EAST", "Saudi Arabia"),
    "uae": (24.45, 54.37, "MIDDLE_EAST", "United Arab Emirates"),
    "dubai": (25.2, 55.27, "MIDDLE_EAST", "Dubai"),
    "qatar": (25.3, 51.2, "MIDDLE_EAST", "Qatar"),
    "turkey": (39.9, 32.85, "MIDDLE_EAST", "Turkey"),
    "bosporus": (41.12, 29.08, "EUROPE", "Bosporus Strait"),
    "egypt": (30.04, 31.23, "MIDDLE_EAST", "Egypt"),

    # Europe & Black Sea
    "ukraine": (48.38, 31.16, "EUROPE", "Ukraine"),
    "kyiv": (50.45, 30.52, "EUROPE", "Kyiv"),
    "odesa": (46.48, 30.72, "EUROPE", "Odesa"),
    "black sea": (43.4, 34.0, "EUROPE", "Black Sea"),
    "crimea": (45.3, 34.1, "EUROPE", "Crimea"),
    "baltic sea": (58.0, 20.0, "EUROPE", "Baltic Sea"),
    "baltic": (58.0, 20.0, "EUROPE", "Baltic Sea"),
    "north sea": (56.0, 3.0, "EUROPE", "North Sea"),
    "russia": (61.52, 105.32, "EUROPE", "Russia"),
    "moscow": (55.75, 37.62, "EUROPE", "Moscow"),
    "poland": (52.23, 21.01, "EUROPE", "Poland"),
    "germany": (52.52, 13.4, "EUROPE", "Germany"),
    "berlin": (52.52, 13.4, "EUROPE", "Berlin"),
    "france": (48.85, 2.35, "EUROPE", "France"),
    "paris": (48.85, 2.35, "EUROPE", "Paris"),
    "united kingdom": (51.5, -0.12, "EUROPE", "United Kingdom"),
    "britain": (51.5, -0.12, "EUROPE", "United Kingdom"),
    "london": (51.5, -0.12, "EUROPE", "London"),
    "spain": (40.42, -3.7, "EUROPE", "Spain"),
    "gibraltar": (36.14, -5.35, "EUROPE", "Strait of Gibraltar"),
    "italy": (41.9, 12.5, "EUROPE", "Italy"),
    "mediterranean": (35.5, 18.0, "EUROPE", "Mediterranean Sea"),
    "greece": (37.98, 23.72, "EUROPE", "Greece"),
    "norway": (60.47, 8.47, "EUROPE", "Norway"),
    "sweden": (59.33, 18.06, "EUROPE", "Sweden"),
    "finland": (60.17, 24.94, "EUROPE", "Finland"),
    "netherlands": (52.37, 4.9, "EUROPE", "Netherlands"),
    "rotterdam": (51.92, 4.48, "EUROPE", "Port of Rotterdam"),
    "brussels": (50.85, 4.35, "EUROPE", "Brussels / EU"),
    "european union": (50.85, 4.35, "EUROPE", "European Union"),
    "nato": (50.88, 4.42, "EUROPE", "NATO HQ / Europe"),

    # Indo-Pacific & East Asia
    "taiwan strait": (24.5, 119.5, "ASIA_PACIFIC", "Taiwan Strait"),
    "taiwan": (23.7, 121.0, "ASIA_PACIFIC", "Taiwan"),
    "south china sea": (14.5, 114.5, "ASIA_PACIFIC", "South China Sea"),
    "strait of malacca": (2.5, 101.2, "ASIA_PACIFIC", "Strait of Malacca"),
    "malacca": (2.5, 101.2, "ASIA_PACIFIC", "Strait of Malacca"),
    "china": (35.86, 104.19, "ASIA_PACIFIC", "China"),
    "beijing": (39.9, 116.4, "ASIA_PACIFIC", "Beijing"),
    "shanghai": (31.23, 121.47, "ASIA_PACIFIC", "Shanghai"),
    "hong kong": (22.32, 114.17, "ASIA_PACIFIC", "Hong Kong"),
    "japan": (35.68, 139.69, "ASIA_PACIFIC", "Japan"),
    "tokyo": (35.68, 139.69, "ASIA_PACIFIC", "Tokyo"),
    "south korea": (37.56, 126.97, "ASIA_PACIFIC", "South Korea"),
    "seoul": (37.56, 126.97, "ASIA_PACIFIC", "Seoul"),
    "north korea": (39.03, 125.75, "ASIA_PACIFIC", "North Korea"),
    "pyongyang": (39.03, 125.75, "ASIA_PACIFIC", "Pyongyang"),
    "philippines": (14.6, 121.0, "ASIA_PACIFIC", "Philippines"),
    "vietnam": (21.03, 105.85, "ASIA_PACIFIC", "Vietnam"),
    "singapore": (1.35, 103.82, "ASIA_PACIFIC", "Singapore"),
    "indonesia": (-6.2, 106.85, "ASIA_PACIFIC", "Indonesia"),
    "india": (28.61, 77.21, "ASIA_PACIFIC", "India"),
    "mumbai": (19.07, 72.88, "ASIA_PACIFIC", "Mumbai"),
    "pakistan": (33.68, 73.05, "ASIA_PACIFIC", "Pakistan"),
    "myanmar": (19.76, 96.07, "ASIA_PACIFIC", "Myanmar"),
    "australia": (-33.87, 151.21, "ASIA_PACIFIC", "Australia"),
    "new zealand": (-41.29, 174.78, "ASIA_PACIFIC", "New Zealand"),
    "indian ocean": (-10.0, 75.0, "ASIA_PACIFIC", "Indian Ocean"),
    "pacific": (15.0, 150.0, "ASIA_PACIFIC", "Pacific Ocean"),

    # North America
    "united states": (39.83, -98.58, "NORTH_AMERICA", "United States"),
    "washington": (38.9, -77.04, "NORTH_AMERICA", "Washington, D.C."),
    "pentagon": (38.87, -77.05, "NORTH_AMERICA", "Washington, D.C."),
    "new york": (40.71, -74.01, "NORTH_AMERICA", "New York"),
    "california": (36.77, -119.42, "NORTH_AMERICA", "California"),
    "texas": (31.0, -99.0, "NORTH_AMERICA", "Texas"),
    "florida": (27.99, -81.76, "NORTH_AMERICA", "Florida"),
    "alaska": (64.2, -149.49, "NORTH_AMERICA", "Alaska"),
    "hawaii": (21.31, -157.86, "NORTH_AMERICA", "Hawaii"),
    "canada": (56.13, -106.35, "NORTH_AMERICA", "Canada"),
    "ottawa": (45.42, -75.7, "NORTH_AMERICA", "Ottawa"),
    "ontario": (44.0, -79.5, "NORTH_AMERICA", "Ontario, Canada"),
    "toronto": (43.65, -79.38, "NORTH_AMERICA", "Toronto"),
    "quebec": (46.81, -71.21, "NORTH_AMERICA", "Quebec, Canada"),
    "montreal": (45.5, -73.57, "NORTH_AMERICA", "Montreal"),
    "alberta": (53.54, -113.49, "NORTH_AMERICA", "Alberta, Canada"),
    "calgary": (51.05, -114.07, "NORTH_AMERICA", "Calgary"),
    "british columbia": (49.28, -123.12, "NORTH_AMERICA", "British Columbia"),
    "vancouver": (49.28, -123.12, "NORTH_AMERICA", "Vancouver"),
    "winnipeg": (49.89, -97.14, "NORTH_AMERICA", "Winnipeg"),
    "halifax": (44.65, -63.57, "NORTH_AMERICA", "Halifax"),
    "mexico": (19.43, -99.13, "NORTH_AMERICA", "Mexico"),

    # Latin America & Caribbean
    "panama canal": (9.08, -79.68, "SOUTH_AMERICA", "Panama Canal"),
    "panama": (9.0, -79.5, "SOUTH_AMERICA", "Panama"),
    "brazil": (-15.79, -47.88, "SOUTH_AMERICA", "Brazil"),
    "argentina": (-34.6, -58.38, "SOUTH_AMERICA", "Argentina"),
    "chile": (-33.45, -70.66, "SOUTH_AMERICA", "Chile"),
    "colombia": (4.71, -74.07, "SOUTH_AMERICA", "Colombia"),
    "venezuela": (10.48, -66.9, "SOUTH_AMERICA", "Venezuela"),
    "peru": (-12.05, -77.04, "SOUTH_AMERICA", "Peru"),
    "ecuador": (-0.18, -78.47, "SOUTH_AMERICA", "Ecuador"),
    "caribbean": (18.2, -72.5, "SOUTH_AMERICA", "Caribbean"),
    "haiti": (18.54, -72.34, "SOUTH_AMERICA", "Haiti"),

    # Africa & Horn of Africa
    "sudan": (15.5, 32.56, "AFRICA", "Sudan"),
    "ethiopia": (9.03, 38.74, "AFRICA", "Ethiopia"),
    "somalia": (2.05, 45.32, "AFRICA", "Somalia"),
    "djibouti": (11.58, 43.15, "AFRICA", "Djibouti"),
    "kenya": (-1.29, 36.82, "AFRICA", "Kenya"),
    "nigeria": (9.06, 7.49, "AFRICA", "Nigeria"),
    "south africa": (-25.75, 28.23, "AFRICA", "South Africa"),
    "cape of good hope": (-34.36, 18.47, "AFRICA", "Cape of Good Hope"),
    "sahel": (14.5, 2.0, "AFRICA", "Sahel Region"),
    "mali": (12.64, -8.0, "AFRICA", "Mali"),
    "niger": (13.51, 2.13, "AFRICA", "Niger"),
    "libya": (32.89, 13.19, "AFRICA", "Libya"),
    "morocco": (34.02, -6.84, "AFRICA", "Morocco"),
    "congo": (-4.32, 15.31, "AFRICA", "DR Congo"),
    "mozambique": (-25.97, 32.57, "AFRICA", "Mozambique"),
    "west africa": (7.5, -2.0, "AFRICA", "West Africa"),

    # Arctic & Polar
    "arctic": (74.0, -40.0, "ARCTIC_POLAR", "Arctic Circle"),
    "svalbard": (78.22, 15.63, "ARCTIC_POLAR", "Svalbard"),
    "barents": (74.5, 32.0, "ARCTIC_POLAR", "Barents Sea"),
    "greenland": (71.7, -42.6, "ARCTIC_POLAR", "Greenland"),
    "iceland": (64.96, -19.02, "ARCTIC_POLAR", "Iceland"),
    "northwest passage": (74.2, -80.5, "ARCTIC_POLAR", "Northwest Passage"),
    "giuk": (64.0, -25.0, "ARCTIC_POLAR", "GIUK Gap"),
    "bering strait": (65.9, -168.5, "ARCTIC_POLAR", "Bering Strait"),
}

# Pre-sorted by key length descending so multi-word locations match before single words
_SORTED_KEYS: List[str] = sorted(GLOBAL_GAZETTEER.keys(), key=len, reverse=True)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def geocode_text(
    text: str,
    fallback_region: Optional[str] = None,
    query_hint: str = "",
) -> Tuple[float, float, str, str]:
    """Extract (lat, lon, region_code, location_name) from headline first, then optional query hint."""
    text_lower = (text or "").lower()
    for key in _SORTED_KEYS:
        if re.search(rf"\b{re.escape(key)}\b", text_lower):
            return GLOBAL_GAZETTEER[key]

    if query_hint:
        q_lower = query_hint.lower()
        for key in _SORTED_KEYS:
            if re.search(rf"\b{re.escape(key)}\b", q_lower):
                return GLOBAL_GAZETTEER[key]

    # Deterministic regional fallback if caller passed a region hint
    region_defaults = {
        "NORTH_AMERICA": (39.5, -98.35, "NORTH_AMERICA", "North America"),
        "SOUTH_AMERICA": (-14.2, -51.9, "SOUTH_AMERICA", "Latin America"),
        "EUROPE": (50.1, 14.4, "EUROPE", "Europe"),
        "MIDDLE_EAST": (26.5, 44.0, "MIDDLE_EAST", "Middle East"),
        "AFRICA": (5.0, 20.0, "AFRICA", "Africa"),
        "ASIA_PACIFIC": (22.0, 114.0, "ASIA_PACIFIC", "Indo-Pacific"),
        "ARCTIC_POLAR": (74.0, -35.0, "ARCTIC_POLAR", "Arctic Region"),
    }
    if fallback_region and fallback_region in region_defaults:
        return region_defaults[fallback_region]

    # Spread unlocated global stories deterministically across major international hubs
    hubs = [
        (50.85, 4.35, "EUROPE", "Global / Europe"),
        (38.9, -77.04, "NORTH_AMERICA", "Global / North America"),
        (1.35, 103.82, "ASIA_PACIFIC", "Global / Indo-Pacific"),
        (25.2, 55.27, "MIDDLE_EAST", "Global / Middle East"),
    ]
    idx = sum(ord(ch) for ch in text_lower[:24]) % len(hubs)
    return hubs[idx]


def nearest_location(lat: float, lon: float) -> Dict[str, object]:
    """Reverse-lookup nearest known country/hotspot for click-to-investigate map exploration."""
    best_entry: Optional[Tuple[float, float, str, str]] = None
    best_dist = float("inf")

    seen_names = set()
    for lat2, lon2, region, name in GLOBAL_GAZETTEER.values():
        if name in seen_names:
            continue
        seen_names.add(name)
        d = _haversine_km(lat, lon, lat2, lon2)
        if d < best_dist:
            best_dist = d
            best_entry = (lat2, lon2, region, name)

    if not best_entry:
        return {
            "location_name": "Global",
            "region": "GLOBAL",
            "lat": round(lat, 3),
            "lon": round(lon, 3),
            "distance_km": 0.0,
            "suggested_query": "global security OR maritime OR cyber",
        }

    loc_lat, loc_lon, region, name = best_entry
    return {
        "location_name": name,
        "region": region,
        "lat": round(lat, 3),
        "lon": round(lon, 3),
        "anchor_lat": loc_lat,
        "anchor_lon": loc_lon,
        "distance_km": round(best_dist, 1),
        "suggested_query": name,
    }
