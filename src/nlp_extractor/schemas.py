"""Structured schemas for OpenSight OSINT Entity Extraction & Executive Briefs.

Supports Pydantic v2 when installed, with a lightweight standard-library fallback.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

try:
    from pydantic import BaseModel, Field
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False

    class BaseModel:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

        def model_dump(self) -> Dict[str, Any]:
            res = {}
            for k, v in self.__dict__.items():
                if hasattr(v, "model_dump"):
                    res[k] = v.model_dump()
                elif isinstance(v, list):
                    res[k] = [item.model_dump() if hasattr(item, "model_dump") else item for item in v]
                else:
                    res[k] = v
            return res

        def dict(self) -> Dict[str, Any]:
            return self.model_dump()

        def model_dump_json(self, indent: int = 2) -> str:
            return json.dumps(self.model_dump(), indent=indent)

    def Field(default=None, default_factory=None, description="", **kwargs):
        if default_factory is not None:
            return default_factory()
        return default


class MilitaryActor(BaseModel):
    """Identified organization, state actor, agency, or asset mentioned in an OSINT cluster."""
    name: str = Field(description="Name of the organization, country, agency, or entity")
    affiliation: str = Field(description="Category: Government, Commercial, Maritime, Cyber, International Org, Unknown")
    vessel_or_asset_name: Optional[str] = Field(None, description="Specific infrastructure, vessel, platform, or null")
    role: str = Field(default="Primary Actor", description="Role in the reported event")


class TacticalBLUF(BaseModel):
    """Concise Bottom-Line-Up-Front (BLUF) OSINT executive brief."""
    bluf: str = Field(description="Two-sentence objective executive brief")
    primary_domain: str = Field(default="Geopolitics", description="Domain: Geopolitics, Maritime, Cyber, Infrastructure, Conflict, Disaster")
    operational_impact: str = Field(description="Key regional, economic, supply-chain, or safety implications")
    confidence_assessment: str = Field(default="Moderate", description="Corroboration confidence: High, Moderate, Low")


class EventClusterExtraction(BaseModel):
    """Structured intelligence synthesis record for an OSINT event cluster."""
    cluster_id: str = Field(description="Identifier of the source intelligence cluster")
    actors: List[MilitaryActor] = Field(default_factory=list, description="Key actors or affected assets")
    tactical_summary: TacticalBLUF = Field(description="Executive brief and implications")
    suspected_intent: str = Field(default="Emerging Situation", description="Primary event classification")
    recommended_ccir: str = Field(description="Recommended OSINT verification or follow-up monitoring step")
    indicators_of_escalation: List[str] = Field(default_factory=list, description="Key observable signals")
