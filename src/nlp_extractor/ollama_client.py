"""AI Analyst Extractor & Interactive Q&A Engine for OpenSight.

Delegates live inference to the stateless multi-provider `LLMProviderClient`
(Local Ollama, OpenAI, Google Gemini, Anthropic Claude, or OpenAI-compatible),
with an instant deterministic rule-based fallback for zero-latency browsing.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

from src.adversarial_model.models import SituationAssessment
from src.config import settings
from src.ml_engine.models import ClusterAnomalyResult, EventCluster, ThreatEvaluation
from src.nlp_extractor.llm_client import LLMConfig, LLMProviderClient
from src.nlp_extractor.prompt_templates import (
    SYSTEM_PROMPT_OSINT_ANALYST,
    SYSTEM_PROMPT_OSINT_QA,
    build_analyst_qa_prompt,
    build_extraction_prompt,
)
from src.nlp_extractor.schemas import (
    EventClusterExtraction,
    MilitaryActor,
    TacticalBLUF,
)

logger = logging.getLogger(__name__)


class OllamaExtractor:
    """Manages structured OSINT synthesis and Q&A across local or cloud LLM providers."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout: Optional[int] = None,
    ):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model_name = model_name or settings.ollama_model
        self.timeout = timeout or settings.ollama_timeout
        self.client = LLMProviderClient()
        self._cached_availability: Optional[bool] = None

    def _default_config(self) -> LLMConfig:
        return LLMConfig(
            provider=settings.llm_provider,
            model=self.model_name or settings.llm_model,
            base_url=self.base_url if settings.llm_provider == "ollama" else "",
            timeout=self.timeout,
        ).normalized()

    def is_available(self, llm_config: Optional[LLMConfig] = None) -> bool:
        """Check if the requested (or default) AI provider is ready."""
        if llm_config is not None:
            return self.client.is_configured(llm_config)

        if self._cached_availability is not None:
            return self._cached_availability

        self._cached_availability = self.client.is_configured(self._default_config())
        return self._cached_availability

    def extract_cluster_intelligence(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
        assessment: SituationAssessment,
        llm_config: Optional[LLMConfig] = None,
    ) -> EventClusterExtraction:
        """Extract structured entities and executive brief via active LLM or deterministic fallback."""
        cfg = llm_config.normalized() if llm_config else self._default_config()
        if self.client.is_configured(cfg):
            try:
                return self._extract_via_llm(cluster, threat, anomaly, assessment, cfg)
            except Exception as exc:
                logger.warning(f"LLM extraction via {cfg.provider}/{cfg.model} failed ({exc}); using fallback.")

        return self._extract_deterministic(cluster, threat, anomaly, assessment)

    def answer_analyst_question(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        assessment: SituationAssessment,
        question: str,
        llm_config: Optional[LLMConfig] = None,
    ) -> Dict[str, str]:
        """Answer a follow-up analyst question grounded strictly in cluster sources."""
        cfg = llm_config.normalized() if llm_config else self._default_config()
        if self.client.is_configured(cfg):
            try:
                prompt = build_analyst_qa_prompt(cluster, threat, assessment, question)
                answer = self.client.generate_text(
                    prompt=prompt,
                    system_prompt=SYSTEM_PROMPT_OSINT_QA,
                    config=cfg,
                    max_tokens=450,
                )
                return {
                    "answer": answer.strip(),
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "mode": "live_llm",
                }
            except Exception as exc:
                logger.warning(f"AI Analyst Q&A failed ({exc}); returning deterministic summary.")
                return {
                    "answer": (
                        f"AI provider ({cfg.provider}/{cfg.model}) returned an error: {exc}. "
                        f"Based on deterministic analysis of {cluster.article_count} source(s) in "
                        f"{getattr(cluster, 'location_name', 'this region')}: {assessment.tactical_bluf}"
                    ),
                    "provider": "deterministic",
                    "model": "rule-based-fallback",
                    "mode": "fallback",
                }

        return {
            "answer": (
                f"No active AI provider is configured (start local Ollama or enter an OpenAI/Gemini/Claude "
                f"API key in AI Settings). Deterministic summary for '{cluster.representative_title}': "
                f"{assessment.tactical_bluf} Recommended check: {assessment.recommended_ccir}"
            ),
            "provider": "deterministic",
            "model": "rule-based-fallback",
            "mode": "fallback",
        }

    def extract_batch(
        self,
        clusters: List[EventCluster],
        threats: Dict[str, ThreatEvaluation],
        anomalies: Dict[str, ClusterAnomalyResult],
        assessments: Dict[str, SituationAssessment],
        min_threat_threshold: float = 20.0,
        use_ollama: bool = False,
        llm_config: Optional[LLMConfig] = None,
    ) -> Dict[str, EventClusterExtraction]:
        """Batch synthesize structured dossiers across clusters (fast deterministic by default)."""
        results: Dict[str, EventClusterExtraction] = {}
        for c in clusters:
            th = threats.get(c.cluster_id)
            anom = anomalies.get(c.cluster_id)
            assess = assessments.get(c.cluster_id)
            if th and anom and assess:
                if use_ollama and (th.threat_index >= min_threat_threshold or anom.is_anomaly):
                    results[c.cluster_id] = self.extract_cluster_intelligence(
                        c, th, anom, assess, llm_config=llm_config
                    )
                else:
                    results[c.cluster_id] = self._extract_deterministic(c, th, anom, assess)
        return results

    def _extract_via_llm(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
        assessment: SituationAssessment,
        cfg: LLMConfig,
    ) -> EventClusterExtraction:
        prompt = build_extraction_prompt(cluster, threat, anomaly, assessment)
        parsed = self.client.generate_json(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT_OSINT_ANALYST,
            config=cfg,
        )

        actors = [
            MilitaryActor(
                name=a.get("name", "Identified Entity"),
                affiliation=a.get("affiliation", "Unknown"),
                vessel_or_asset_name=a.get("vessel_or_asset_name"),
                role=a.get("role", "Primary Actor"),
            )
            for a in parsed.get("actors", [])
            if isinstance(a, dict)
        ]

        bluf_raw = parsed.get("tactical_summary", {})
        if not isinstance(bluf_raw, dict):
            bluf_raw = {}

        tactical_summary = TacticalBLUF(
            bluf=bluf_raw.get("bluf", assessment.tactical_bluf),
            primary_domain=bluf_raw.get("primary_domain", getattr(cluster, "domain_category", "Geopolitics").title()),
            operational_impact=bluf_raw.get("operational_impact", assessment.targeted_infrastructure_or_area),
            confidence_assessment=bluf_raw.get("confidence_assessment", threat.confidence_tier),
        )

        return EventClusterExtraction(
            cluster_id=cluster.cluster_id,
            actors=actors,
            tactical_summary=tactical_summary,
            suspected_intent=parsed.get("suspected_intent", "Emerging Situation"),
            recommended_ccir=parsed.get("recommended_ccir", assessment.recommended_ccir),
            indicators_of_escalation=parsed.get(
                "indicators_of_escalation", assessment.active_indicators[:3]
            ),
        )

    def _extract_deterministic(
        self,
        cluster: EventCluster,
        threat: ThreatEvaluation,
        anomaly: ClusterAnomalyResult,
        assessment: SituationAssessment,
    ) -> EventClusterExtraction:
        """Instant zero-cost deterministic OSINT dossier extractor."""
        actors: List[MilitaryActor] = []

        for trk in cluster.correlated_vessel_tracks:
            actors.append(
                MilitaryActor(
                    name=trk.vessel_name,
                    affiliation=trk.flag_country,
                    vessel_or_asset_name=trk.vessel_name,
                    role=trk.vessel_type,
                )
            )

        if not actors:
            actors.append(
                MilitaryActor(
                    name=assessment.primary_adversary,
                    affiliation=getattr(cluster, "domain_category", "GEOPOLITICS").title(),
                    vessel_or_asset_name=getattr(cluster, "location_name", None),
                    role="Primary Sector",
                )
            )

        dom_cat = getattr(cluster, "domain_category", "GEOPOLITICS")
        intent_map = {
            "MARITIME": "Supply Chain Disruption",
            "CYBER": "Cyber Exploitation",
            "INFRASTRUCTURE": "Infrastructure Disruption",
            "CONFLICT": "Security Escalation",
            "DISASTER": "Environmental Hazard",
            "GEOPOLITICS": "Geopolitical Development",
        }

        tactical_summary = TacticalBLUF(
            bluf=assessment.tactical_bluf,
            primary_domain=dom_cat.title(),
            operational_impact=f"Primary area of impact: {assessment.targeted_infrastructure_or_area}.",
            confidence_assessment=threat.confidence_tier,
        )

        return EventClusterExtraction(
            cluster_id=cluster.cluster_id,
            actors=actors,
            tactical_summary=tactical_summary,
            suspected_intent=intent_map.get(dom_cat, "Emerging Situation"),
            recommended_ccir=assessment.recommended_ccir,
            indicators_of_escalation=assessment.active_indicators[:3],
        )


# Clean global alias
AIAnalystExtractor = OllamaExtractor
