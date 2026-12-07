"""Unified intelligence pipeline coordinator and TTL-cached data service for OpenSight."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.adversarial_model.models import SituationAssessment
from src.adversarial_model.state_machine import SituationEscalationModel
from src.config import GLOBAL_REGIONS, INTELLIGENCE_DOMAINS, settings
from src.ingestion.ais_correlator import GlobalInfrastructureCorrelator
from src.ingestion.global_gazetteer import nearest_location
from src.ingestion.global_harvester import GlobalOSINTHarvester
from src.ml_engine.anomaly_detector import NarrativeVelocityAnomalyDetector
from src.ml_engine.clusterer import SpatioTemporalClusterer
from src.ml_engine.models import ClusterAnomalyResult, EventCluster, ThreatEvaluation
from src.ml_engine.threat_fusion import EvidentialThreatFuser
from src.nlp_extractor.llm_client import (
    DEFAULT_BASE_URLS,
    DEFAULT_MODELS,
    LLMConfig,
    LLMProviderClient,
)
from src.nlp_extractor.ollama_client import AIAnalystExtractor
from src.nlp_extractor.schemas import EventClusterExtraction
from src.xai.explainer import ClusterXAIExplanation, ThreatExplainer

logger = logging.getLogger(__name__)


class OpenSightService:
    """Coordinates global OSINT harvesting, ML fusion, TTL caching, and stateless AI synthesis."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or settings.data_dir
        self.harvester = GlobalOSINTHarvester(data_dir=self.data_dir)
        self.correlator = GlobalInfrastructureCorrelator(data_dir=self.data_dir)
        self.clusterer = SpatioTemporalClusterer()
        self.anomaly_detector = NarrativeVelocityAnomalyDetector()
        self.threat_fuser = EvidentialThreatFuser()
        self.state_machine = SituationEscalationModel()
        self.extractor = AIAnalystExtractor()
        self.llm_client = LLMProviderClient()
        self.explainer = ThreatExplainer()

        # Server-side TTL query cache: (query_norm, is_online, hours_back) -> cache_bundle
        self._query_cache: Dict[Tuple[str, bool, int], Dict[str, Any]] = {}
        # Active latest bundle pointers
        self._active_key: Optional[Tuple[str, bool, int]] = None
        # Global lookup index across cached queries so pinned leads remain inspectable
        self._cluster_index: Dict[str, Dict[str, Any]] = {}

    def _run_pipeline(
        self,
        query: str = "",
        is_online: bool = True,
        hours_back: int = 72,
        max_records: int = 40,
        force_refresh: bool = False,
        strict_osint: bool = True,
    ) -> Dict[str, Any]:
        """Run or retrieve TTL-cached end-to-end global OSINT pipeline results."""
        q_norm = (query or "").strip().lower()
        cache_key = (q_norm, bool(is_online), int(hours_back), bool(strict_osint))
        now = time.time()

        if not force_refresh and cache_key in self._query_cache:
            entry = self._query_cache[cache_key]
            if (now - entry["created_at"]) < settings.cache_ttl_seconds:
                self._active_key = cache_key
                return entry

        logger.info(f"Running OpenSight pipeline (q='{q_norm}', online={is_online}, hours={hours_back}, strict={strict_osint})...")
        self.harvester.offline_demo_mode = not is_online
        events, feed_source = self.harvester.fetch_global_events(
            query=query,
            hours_back=hours_back,
            max_records=max_records,
            strict_osint=strict_osint,
        )
        infra_map = self.correlator.correlate_event_batch(events)

        clusters = self.clusterer.cluster_events(events, infra_map)
        # Prefix cluster IDs with a short deterministic query hash if query is non-empty so pinned leads don't collide
        if q_norm:
            tag = f"{abs(hash(q_norm)) % 1000:03d}"
            for c in clusters:
                c.cluster_id = f"INTEL_{tag}_{c.cluster_id.split('_')[-1]}"

        anomalies = self.anomaly_detector.fit_and_score(clusters)
        threats = self.threat_fuser.evaluate_batch(clusters, anomalies)
        assessments = self.state_machine.evaluate_batch(clusters, threats, anomalies)
        extractions = self.extractor.extract_batch(
            clusters, threats, anomalies, assessments, use_ollama=False
        )
        explanations = self.explainer.explain_batch(clusters, threats, anomalies)

        bundle = {
            "created_at": now,
            "last_refresh_utc": datetime.now(timezone.utc).isoformat(),
            "query": query or "",
            "is_online": is_online,
            "hours_back": hours_back,
            "feed_source": feed_source,
            "clusters": clusters,
            "anomalies": anomalies,
            "threats": threats,
            "assessments": assessments,
            "extractions": extractions,
            "explanations": explanations,
        }

        # Evict oldest cache entries if cache grows beyond 24 distinct queries
        if len(self._query_cache) >= 24:
            oldest_key = min(self._query_cache, key=lambda k: self._query_cache[k]["created_at"])
            self._query_cache.pop(oldest_key, None)

        self._query_cache[cache_key] = bundle
        self._active_key = cache_key

        # Update cross-query cluster lookup index
        for c in clusters:
            cid = c.cluster_id
            self._cluster_index[cid] = {
                "cluster": c,
                "anomaly": anomalies.get(cid),
                "threat": threats.get(cid),
                "assessment": assessments.get(cid),
                "extraction": extractions.get(cid),
                "xai": explanations.get(cid),
            }

        return bundle

    # Backward-compatible helper
    def refresh_pipeline(self, is_online: bool = False, max_records: int = 35) -> None:
        self._run_pipeline(query="", is_online=is_online, hours_back=72, max_records=max_records, force_refresh=True)

    def get_intel(
        self,
        query: str = "",
        is_online: bool = True,
        region: Optional[str] = None,
        domain: Optional[str] = None,
        hours_back: int = 72,
        min_severity: float = 0.0,
        force_refresh: bool = False,
        strict_osint: bool = True,
    ) -> Dict[str, Any]:
        """Return filtered global intelligence clusters and metadata."""
        bundle = self._run_pipeline(
            query=query,
            is_online=is_online,
            hours_back=hours_back,
            force_refresh=force_refresh,
            strict_osint=strict_osint,
        )

        items: List[Dict[str, Any]] = []
        for c in bundle["clusters"]:
            th: Optional[ThreatEvaluation] = bundle["threats"].get(c.cluster_id)
            assess: Optional[SituationAssessment] = bundle["assessments"].get(c.cluster_id)
            anom: Optional[ClusterAnomalyResult] = bundle["anomalies"].get(c.cluster_id)
            if not th or not assess or not anom:
                continue

            if th.threat_index < min_severity:
                continue
            if region and region not in ("ALL", "GLOBAL") and c.sector != region:
                continue
            if domain and domain != "ALL" and getattr(c, "domain_category", "GEOPOLITICS") != domain:
                continue

            dom_id = getattr(c, "domain_category", "GEOPOLITICS")
            dom_cfg = INTELLIGENCE_DOMAINS.get(dom_id)

            items.append(
                {
                    "cluster_id": c.cluster_id,
                    "representative_title": c.representative_title,
                    "centroid_lat": c.centroid_lat,
                    "centroid_lon": c.centroid_lon,
                    "sector": c.sector,
                    "region": c.sector,
                    "location_name": getattr(c, "location_name", "Global"),
                    "domain_category": dom_id,
                    "domain_label": dom_cfg.label if dom_cfg else dom_id.title(),
                    "domain_color": dom_cfg.color if dom_cfg else "#38bdf8",
                    "article_count": c.article_count,
                    "article_velocity_per_hour": c.article_velocity_per_hour,
                    "source_domains_count": len(c.source_domains),
                    "source_diversity_entropy": c.source_diversity_entropy,
                    "avg_goldstein": c.avg_goldstein,
                    "avg_tone": c.avg_tone,
                    "threat_index": th.threat_index,
                    "severity_index": th.threat_index,
                    "escalation_tier": th.escalation_tier,
                    "confidence_tier": th.confidence_tier,
                    "epistemic_uncertainty": th.epistemic_uncertainty,
                    "primary_threat_driver": th.primary_threat_driver,
                    "current_adversarial_state": assess.current_state.value,
                    "state_belief_vector": assess.state_belief_vector,
                    "escalation_trajectory": assess.escalation_trajectory,
                    "primary_adversary": assess.primary_adversary,
                    "targeted_infrastructure": assess.targeted_infrastructure_or_area,
                    "tactical_bluf": assess.tactical_bluf,
                    "recommended_ccir": assess.recommended_ccir,
                    "correlated_tracks_count": len(c.correlated_vessel_tracks),
                    "has_dark_vessel": any(t.is_dark_vessel for t in c.correlated_vessel_tracks),
                    "latest_timestamp_utc": c.latest_timestamp_utc,
                }
            )

        # Sort by severity descending
        items.sort(key=lambda x: x["threat_index"], reverse=True)

        return {
            "query": query or "",
            "feed_source": bundle["feed_source"],
            "is_online": bundle["is_online"],
            "hours_back": bundle["hours_back"],
            "last_refresh_utc": bundle["last_refresh_utc"],
            "count": len(items),
            "clusters": items,
        }

    # Backward-compatible list return for /api/threats
    def get_threats(
        self,
        is_online: bool = False,
        min_threat: float = 0.0,
        sector: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        res = self.get_intel(is_online=is_online, region=sector, min_severity=min_threat)
        return res["clusters"]

    def get_threat_detail(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        """Return instant deterministic intelligence dossier (zero AI token cost on click)."""
        entry = self._cluster_index.get(cluster_id)
        if not entry:
            return None

        c: EventCluster = entry["cluster"]
        th: Optional[ThreatEvaluation] = entry["threat"]
        assess: Optional[SituationAssessment] = entry["assessment"]
        anom: Optional[ClusterAnomalyResult] = entry["anomaly"]
        ext: Optional[EventClusterExtraction] = entry["extraction"]
        xai: Optional[ClusterXAIExplanation] = entry["xai"]

        return {
            "cluster": c.to_dict(),
            "threat": th.to_dict() if th else None,
            "adversarial_assessment": assess.to_dict() if assess else None,
            "anomaly": anom.to_dict() if anom else None,
            "extraction": ext.model_dump() if ext and hasattr(ext, "model_dump") else (ext.dict() if ext else None),
            "xai": xai.to_dict() if xai else None,
            "ai_enhanced": False,
        }

    def synthesize_cluster_with_ai(
        self,
        cluster_id: str,
        llm_config: LLMConfig,
    ) -> Optional[Dict[str, Any]]:
        """Explicitly run AI dossier enhancement using the caller's stateless LLMConfig."""
        entry = self._cluster_index.get(cluster_id)
        if not entry:
            return None

        c = entry["cluster"]
        th = entry["threat"]
        anom = entry["anomaly"]
        assess = entry["assessment"]
        cfg = llm_config.normalized()

        if not self.llm_client.is_configured(cfg):
            return {
                "ok": False,
                "provider": cfg.provider,
                "model": cfg.model,
                "error": (
                    f"AI provider '{cfg.provider}' is not ready. Start local Ollama or provide "
                    f"a valid API key in AI Settings."
                ),
            }

        ext = self.extractor.extract_cluster_intelligence(c, th, anom, assess, llm_config=cfg)
        return {
            "ok": True,
            "provider": cfg.provider,
            "model": cfg.model,
            "ai_enhanced": True,
            "extraction": ext.model_dump() if hasattr(ext, "model_dump") else ext.dict(),
        }

    def ask_cluster_analyst(
        self,
        cluster_id: str,
        question: str,
        llm_config: LLMConfig,
    ) -> Optional[Dict[str, Any]]:
        """Answer a follow-up question about a cluster using the caller's stateless LLMConfig."""
        entry = self._cluster_index.get(cluster_id)
        if not entry:
            return None

        if not (question or "").strip():
            return {"answer": "Please enter a question for the AI Analyst.", "mode": "error"}

        return self.extractor.answer_analyst_question(
            cluster=entry["cluster"],
            threat=entry["threat"],
            assessment=entry["assessment"],
            question=question,
            llm_config=llm_config,
        )

    def get_threat_xai(self, cluster_id: str) -> Optional[Dict[str, Any]]:
        entry = self._cluster_index.get(cluster_id)
        if not entry or not entry.get("xai"):
            return None
        return entry["xai"].to_dict()

    def get_infrastructure_layers(self) -> Dict[str, Any]:
        """Return global maritime chokepoints and transoceanic subsea cable corridors GeoJSON."""
        infra_file = self.data_dir / "global_infrastructure.geojson"
        if not infra_file.exists():
            return {"type": "FeatureCollection", "features": []}
        with open(infra_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def reverse_geocode(self, lat: float, lon: float) -> Dict[str, Any]:
        """Reverse-lookup nearest known country/hotspot for click-to-investigate map popups."""
        return nearest_location(lat, lon)

    def get_ai_settings_info(self) -> Dict[str, Any]:
        """Return server default AI provider metadata & installed Ollama models (never leaks keys)."""
        ollama_models = self.llm_client.list_ollama_models(settings.ollama_base_url)
        return {
            "default_provider": settings.llm_provider,
            "default_model": settings.llm_model,
            "ollama_available": len(ollama_models) > 0,
            "ollama_models": ollama_models,
            "server_has_keys": {
                "openai": bool(settings.openai_api_key),
                "gemini": bool(settings.gemini_api_key),
                "claude": bool(settings.anthropic_api_key),
                "openai_compatible": bool(settings.custom_llm_api_key),
            },
            "providers": {
                "ollama": {
                    "label": "Local Ollama (Air-Gapped)",
                    "default_model": ollama_models[0] if ollama_models else DEFAULT_MODELS["ollama"],
                    "default_base_url": settings.ollama_base_url,
                    "requires_api_key": False,
                },
                "openai": {
                    "label": "OpenAI (GPT-4o / o3-mini)",
                    "default_model": DEFAULT_MODELS["openai"],
                    "default_base_url": DEFAULT_BASE_URLS["openai"],
                    "requires_api_key": True,
                },
                "gemini": {
                    "label": "Google Gemini (2.5 Flash / Pro)",
                    "default_model": DEFAULT_MODELS["gemini"],
                    "default_base_url": DEFAULT_BASE_URLS["gemini"],
                    "requires_api_key": True,
                },
                "claude": {
                    "label": "Anthropic Claude (3.5 Haiku / Sonnet)",
                    "default_model": DEFAULT_MODELS["claude"],
                    "default_base_url": DEFAULT_BASE_URLS["claude"],
                    "requires_api_key": True,
                },
                "openai_compatible": {
                    "label": "OpenAI-Compatible (OpenRouter / Groq / Custom)",
                    "default_model": DEFAULT_MODELS["openai_compatible"],
                    "default_base_url": DEFAULT_BASE_URLS["openai_compatible"],
                    "requires_api_key": True,
                },
            },
        }

    def get_analytics(self) -> Dict[str, Any]:
        """Return summary analytics for the active global query bundle."""
        if not self._active_key or self._active_key not in self._query_cache:
            self._run_pipeline(query="", is_online=not settings.offline_demo_mode)

        bundle = self._query_cache[self._active_key]
        clusters = bundle["clusters"]
        threats = bundle["threats"]
        assessments = bundle["assessments"]

        total_articles = sum(c.article_count for c in clusters)
        tier_counts = {"CRITICAL": 0, "ELEVATED": 0, "GUARDED": 0, "ROUTINE": 0}
        domain_counts = {d: 0 for d in INTELLIGENCE_DOMAINS}
        state_counts = {
            "BASELINE_ACTIVITY": 0,
            "EMERGING_SIGNAL": 0,
            "ELEVATED_DISRUPTION": 0,
            "CRITICAL_INCIDENT": 0,
        }

        for th in threats.values():
            tier_counts[th.escalation_tier] = tier_counts.get(th.escalation_tier, 0) + 1
        for c in clusters:
            dcat = getattr(c, "domain_category", "GEOPOLITICS")
            domain_counts[dcat] = domain_counts.get(dcat, 0) + 1
        for assess in assessments.values():
            st = assess.current_state.value
            state_counts[st] = state_counts.get(st, 0) + 1

        avg_threat = (
            float(sum(th.threat_index for th in threats.values())) / len(threats)
            if threats
            else 0.0
        )
        avg_uncertainty = (
            float(sum(th.epistemic_uncertainty for th in threats.values())) / len(threats)
            if threats
            else 0.0
        )

        return {
            "last_refresh_utc": bundle["last_refresh_utc"],
            "is_online_mode": bool(bundle["is_online"]),
            "feed_source": bundle["feed_source"],
            "active_query": bundle["query"],
            "total_events_ingested": total_articles,
            "consolidated_clusters_count": len(clusters),
            "average_threat_index": round(avg_threat, 1),
            "average_epistemic_uncertainty": round(avg_uncertainty, 3),
            "tier_distribution": tier_counts,
            "domain_distribution": domain_counts,
            "adversarial_state_distribution": state_counts,
        }

    def export_intsum(
        self,
        top_n: int = 5,
        cluster_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Generate a clean Markdown Global OSINT Intelligence Digest."""
        if not self._active_key or self._active_key not in self._query_cache:
            self._run_pipeline(query="", is_online=not settings.offline_demo_mode)

        selected_entries: List[Dict[str, Any]] = []
        if cluster_ids:
            for cid in cluster_ids:
                if cid in self._cluster_index:
                    selected_entries.append(self._cluster_index[cid])
            scope_label = f"Pinned Investigation Leads ({len(selected_entries)} items)"
        else:
            bundle = self._query_cache[self._active_key]
            sorted_clusters = sorted(
                bundle["clusters"],
                key=lambda c: bundle["threats"][c.cluster_id].threat_index if c.cluster_id in bundle["threats"] else 0.0,
                reverse=True,
            )[:top_n]
            for c in sorted_clusters:
                if c.cluster_id in self._cluster_index:
                    selected_entries.append(self._cluster_index[c.cluster_id])
            q_txt = bundle["query"] or "Global Breaking OSINT"
            scope_label = f"Top {len(selected_entries)} Clusters — Query: {q_txt}"

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        lines = [
            "# OpenSight — Global OSINT Intelligence Digest",
            f"**Generated:** {now_utc}",
            f"**Scope:** {scope_label}",
            "",
            "---",
            "",
        ]

        for idx, entry in enumerate(selected_entries, 1):
            c: EventCluster = entry["cluster"]
            th: ThreatEvaluation = entry["threat"]
            assess: SituationAssessment = entry["assessment"]

            lines.append(f"## {idx}. {c.representative_title}")
            lines.append(
                f"- **Cluster ID:** `{c.cluster_id}` | **Domain:** {getattr(c, 'domain_category', 'GEOPOLITICS')} | "
                f"**Location:** {getattr(c, 'location_name', 'Global')} ({c.centroid_lat:.2f}, {c.centroid_lon:.2f})"
            )
            lines.append(
                f"- **Severity Score:** {th.threat_index:.1f}/100 (`{th.escalation_tier}`) | "
                f"**Corroboration:** {th.confidence_tier} ({len(c.source_domains)} independent outlets, "
                f"Uncertainty: {th.epistemic_uncertainty:.2f})"
            )
            lines.append(
                f"- **Escalation State:** `{assess.current_state.value}` (Trajectory: {assess.escalation_trajectory})"
            )
            lines.append(f"- **Executive Brief:** {assess.tactical_bluf}")
            lines.append(f"- **Recommended Verification:** {assess.recommended_ccir}")

            if c.correlated_vessel_tracks:
                infra_list = ", ".join(
                    f"{t.vessel_name} ({t.spatial_distance_km:.0f} km)" for t in c.correlated_vessel_tracks
                )
                lines.append(f"- **Nearby Strategic Infrastructure:** {infra_list}")

            if c.member_events:
                lines.append("- **Source Provenance:**")
                for ev in c.member_events[:5]:
                    lines.append(f"  - [{ev.domain}] {ev.title} ({ev.url})")
            lines.append("")

        lines.extend([
            "---",
            "*Generated by OpenSight Global OSINT Browser — Multi-Source Clustering, Evidential Credibility Scoring & XAI.*",
        ])

        return {
            "dtg": now_utc,
            "cluster_count": len(selected_entries),
            "markdown_content": "\n".join(lines),
        }
