"""Configuration management for OpenSight — Global OSINT Browser.

Handles environment variables, global geographic regions, intelligence domain
taxonomies, mathematical fusion weights, and pluggable LLM provider defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _load_env_file(env_path: Path) -> None:
    """Zero-dependency .env reader into os.environ."""
    if not env_path.exists():
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip("'\"")
                if k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass


_load_env_file(PROJECT_ROOT / ".env")


@dataclass
class FusionWeights:
    """Hyperparameters for composite distance metric: D = alpha*Sem + beta*Spat + gamma*Temp."""
    alpha_semantic: float = 0.55
    beta_spatial: float = 0.30
    gamma_temporal: float = 0.15

    def validate(self) -> None:
        total = self.alpha_semantic + self.beta_spatial + self.gamma_temporal
        if not abs(total - 1.0) < 1e-4:
            raise ValueError(f"Fusion weights must sum to 1.0 (current sum: {total:.4f})")


@dataclass
class ThreatScoringWeights:
    """Weights for evidential severity index calculation."""
    w1_anomaly: float = 0.40
    w2_goldstein: float = 0.35
    w3_adversary_keyword: float = 0.25
    tau_discounting: float = 2.5  # Saturation constant for source domain discounting


@dataclass
class GeographicRegion:
    """Defines a global monitoring region with map viewport defaults."""
    name: str
    bounding_box: Tuple[float, float, float, float]  # (min_lat, min_lon, max_lat, max_lon)
    center: Tuple[float, float]  # (lat, lon)
    default_zoom: int = 3
    strategic_priority: str = "High"


# Alias for backward compatibility
GeographicSector = GeographicRegion


GLOBAL_REGIONS: Dict[str, GeographicRegion] = {
    "GLOBAL": GeographicRegion(
        name="Global (Worldwide)",
        bounding_box=(-85.0, -180.0, 85.0, 180.0),
        center=(24.0, 15.0),
        default_zoom=2,
        strategic_priority="Critical",
    ),
    "NORTH_AMERICA": GeographicRegion(
        name="North America",
        bounding_box=(15.0, -168.0, 72.0, -52.0),
        center=(42.0, -98.0),
        default_zoom=4,
        strategic_priority="High",
    ),
    "SOUTH_AMERICA": GeographicRegion(
        name="Latin America & Caribbean",
        bounding_box=(-56.0, -118.0, 24.0, -34.0),
        center=(-14.0, -60.0),
        default_zoom=3,
        strategic_priority="Standard",
    ),
    "EUROPE": GeographicRegion(
        name="Europe & Black Sea",
        bounding_box=(35.0, -12.0, 71.0, 45.0),
        center=(51.0, 14.0),
        default_zoom=4,
        strategic_priority="Critical",
    ),
    "MIDDLE_EAST": GeographicRegion(
        name="Middle East & Red Sea",
        bounding_box=(10.0, 25.0, 42.0, 64.0),
        center=(26.0, 44.0),
        default_zoom=4,
        strategic_priority="Critical",
    ),
    "AFRICA": GeographicRegion(
        name="Africa & Horn of Africa",
        bounding_box=(-36.0, -20.0, 37.0, 52.0),
        center=(4.0, 20.0),
        default_zoom=3,
        strategic_priority="High",
    ),
    "ASIA_PACIFIC": GeographicRegion(
        name="Indo-Pacific & East Asia",
        bounding_box=(-45.0, 65.0, 55.0, 180.0),
        center=(22.0, 114.0),
        default_zoom=3,
        strategic_priority="Critical",
    ),
    "ARCTIC_POLAR": GeographicRegion(
        name="Arctic & High North",
        bounding_box=(60.0, -180.0, 85.0, 180.0),
        center=(73.0, -15.0),
        default_zoom=3,
        strategic_priority="High",
    ),
}


@dataclass
class IntelligenceDomain:
    """Intelligence domain category with keyword signals and display color."""
    id: str
    label: str
    color: str
    keywords: List[str] = field(default_factory=list)


INTELLIGENCE_DOMAINS: Dict[str, IntelligenceDomain] = {
    "GEOPOLITICS": IntelligenceDomain(
        id="GEOPOLITICS",
        label="Geopolitics & Diplomacy",
        color="#38bdf8",
        keywords=[
            "sanctions", "summit", "treaty", "diplomatic", "embassy", "tariff", "tariffs",
            "trade war", "trade", "election", "nato", "un security", "sovereignty", "border",
            "alliance", "foreign minister", "geopolitical", "export controls", "arms exports",
        ],
    ),
    "MARITIME": IntelligenceDomain(
        id="MARITIME",
        label="Maritime & Trade",
        color="#00f0ff",
        keywords=[
            "shipping", "vessel", "tanker", "cargo", "strait", "canal", "port",
            "maritime", "navy", "naval", "coast guard", "ais", "dark vessel",
            "red sea", "suez", "hormuz", "malacca", "panama canal", "blockade",
            "piracy", "submarine", "fleet", "icebreaker", "seafarers",
        ],
    ),
    "CYBER": IntelligenceDomain(
        id="CYBER",
        label="Cyber & Digital",
        color="#a855f7",
        keywords=[
            "cyber", "cyberattack", "cyber-attack", "cybersecurity", "ransomware",
            "malware", "hack", "hacker", "breach", "data breach", "security incident",
            "zero-day", "phishing", "ddos", "espionage", "apt", "cisa",
            "vulnerability", "exploit", "botnet", "outage", "outages", "gps jamming",
            "spoofing", "electronic warfare", "telecom",
        ],
    ),
    "INFRASTRUCTURE": IntelligenceDomain(
        id="INFRASTRUCTURE",
        label="Energy & Infrastructure",
        color="#f59e0b",
        keywords=[
            "cable", "undersea", "subsea", "pipeline", "power grid", "blackout",
            "refinery", "lng", "oil", "gas", "semiconductor", "supply chain",
            "rail", "airport", "dam", "nuclear plant", "energy", "fiber",
        ],
    ),
    "CONFLICT": IntelligenceDomain(
        id="CONFLICT",
        label="Conflict & Security",
        color="#ff3366",
        keywords=[
            "missile", "drone", "airstrike", "military", "troops", "artillery",
            "ceasefire", "insurgent", "militia", "clash", "shelling", "intercept",
            "live-fire", "exercise", "mobilization", "combat", "airspace", "attack",
        ],
    ),
    "DISASTER": IntelligenceDomain(
        id="DISASTER",
        label="Climate & Disasters",
        color="#10b981",
        keywords=[
            "earthquake", "tsunami", "wildfire", "flood", "hurricane", "typhoon",
            "cyclone", "volcano", "drought", "evacuation", "humanitarian", "famine",
            "storm", "landslide", "heatwave",
        ],
    ),
}


@dataclass
class Settings:
    """Global system configuration for OpenSight."""
    app_name: str = "OpenSight"
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "True").lower() == "true")
    # Default to Live Web Mode (False) with 10-min TTL server cache & offline fallback
    offline_demo_mode: bool = field(
        default_factory=lambda: os.getenv("OFFLINE_DEMO_MODE", "False").lower() == "true"
    )
    cache_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("CACHE_TTL_SECONDS", "600"))
    )

    # API
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))

    # Paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR

    # Pluggable AI Analyst defaults (overridden per-request by user headers in hosted mode)
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").lower()
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "mistral"))
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "mistral")
    )
    ollama_timeout: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    custom_llm_base_url: str = field(default_factory=lambda: os.getenv("CUSTOM_LLM_BASE_URL", ""))
    custom_llm_api_key: str = field(default_factory=lambda: os.getenv("CUSTOM_LLM_API_KEY", ""))

    # Fusion & Severity Weights
    fusion_weights: FusionWeights = field(default_factory=FusionWeights)
    threat_weights: ThreatScoringWeights = field(default_factory=ThreatScoringWeights)
    regions: Dict[str, GeographicRegion] = field(default_factory=lambda: GLOBAL_REGIONS)
    sectors: Dict[str, GeographicRegion] = field(default_factory=lambda: GLOBAL_REGIONS)
    domains: Dict[str, IntelligenceDomain] = field(default_factory=lambda: INTELLIGENCE_DOMAINS)


# Singleton instance
settings = Settings()
