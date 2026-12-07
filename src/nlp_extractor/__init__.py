"""Air-gapped local SLM extraction and Pydantic schema validation."""

from src.nlp_extractor.schemas import (
    EventClusterExtraction,
    MilitaryActor,
    TacticalBLUF,
)
from src.nlp_extractor.ollama_client import OllamaExtractor
from src.nlp_extractor.prompt_templates import (
    SYSTEM_PROMPT_MILITARY_INTELLIGENCE,
    build_extraction_prompt,
)

__all__ = [
    "EventClusterExtraction",
    "MilitaryActor",
    "TacticalBLUF",
    "OllamaExtractor",
    "SYSTEM_PROMPT_MILITARY_INTELLIGENCE",
    "build_extraction_prompt",
]
