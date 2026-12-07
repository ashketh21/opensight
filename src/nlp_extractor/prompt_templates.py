"""Global OSINT Research Analyst prompt templates for OpenSight."""

from __future__ import annotations

from src.adversarial_model.models import SituationAssessment
from src.ml_engine.models import ClusterAnomalyResult, EventCluster, ThreatEvaluation

SYSTEM_PROMPT_OSINT_ANALYST = """You are a Senior Open-Source Intelligence (OSINT) Research Analyst.
Your mandate is to review fused multi-source global news clusters and nearby strategic infrastructure
context to produce concise, objective, evidence-grounded intelligence briefs.

Operating Rules:
1. Write clear, factual, Bottom-Line-Up-Front (BLUF) summaries in neutral journalistic/analytical tone.
2. NEVER hallucinate actors, locations, statistics, or motives not directly supported by the provided headlines and metadata.
3. Explicitly note corroboration level (multiple independent outlets vs. single-source unverified report).
4. Output MUST be valid JSON adhering strictly to the requested schema when JSON is requested.
"""

SYSTEM_PROMPT_OSINT_QA = """You are the OpenSight AI Analyst answering a researcher's follow-up question
about a specific OSINT event cluster. Base your answer strictly on the provided source headlines,
metadata, and infrastructure context. Keep answers concise (3–5 sentences), highlight uncertainty
if a detail is not in the sources, and never fabricate facts.
"""

# Backward-compatibility alias
SYSTEM_PROMPT_MILITARY_INTELLIGENCE = SYSTEM_PROMPT_OSINT_ANALYST


def build_extraction_prompt(
    cluster: EventCluster,
    threat: ThreatEvaluation,
    anomaly: ClusterAnomalyResult,
    assessment: SituationAssessment,
) -> str:
    """Construct a structured OSINT synthesis prompt for the active LLM provider."""
    headlines_text = "\n".join(
        f"  - {e.title} (Source: {e.domain})" for e in cluster.member_events[:10]
    )

    infra_text = "None within proximity threshold."
    if cluster.correlated_vessel_tracks:
        infra_text = "\n".join(
            f"  - {t.vessel_name} ({t.vessel_type}) | Distance: {t.spatial_distance_km:.1f} km | {t.summary}"
            for t in cluster.correlated_vessel_tracks
        )

    indicators_text = "\n".join(f"  - {ind}" for ind in assessment.active_indicators)

    return f"""GLOBAL OSINT EVENT CLUSTER FOR SYNTHESIS:

[CLUSTER ID]: {cluster.cluster_id}
[LOCATION & REGION]: {getattr(cluster, "location_name", "Global")} ({cluster.sector})
[COORDINATES]: {cluster.centroid_lat:.2f}, {cluster.centroid_lon:.2f}
[DOMAIN]: {getattr(cluster, "domain_category", "GEOPOLITICS")}
[ESCALATION STATE]: {assessment.current_state.value} (Trajectory: {assessment.escalation_trajectory})
[SEVERITY SCORE]: {threat.threat_index:.1f}/100 [Tier: {threat.escalation_tier}]
[CORROBORATION]: {len(cluster.source_domains)} independent outlets (Uncertainty: {threat.epistemic_uncertainty:.2f})

NEARBY GLOBAL INFRASTRUCTURE / CHOKEPOINTS:
{infra_text}

SOURCE HEADLINES:
{headlines_text}

OBSERVED SIGNALS:
{indicators_text}

REQUIRED OUTPUT (strict JSON):
{{
  "cluster_id": "{cluster.cluster_id}",
  "actors": [
    {{
      "name": "<Key organization, country, agency, or sector mentioned>",
      "affiliation": "<Government | Commercial | Maritime | Cyber | International Org | Unknown>",
      "vessel_or_asset_name": "<Specific infrastructure, vessel, platform, or null>",
      "role": "<Primary Actor | Affected Infrastructure | Regulatory/Response | Commercial>"
    }}
  ],
  "tactical_summary": {{
    "bluf": "<2-sentence factual executive brief summarizing what happened and why it matters>",
    "primary_domain": "<Geopolitics | Maritime | Cyber | Infrastructure | Conflict | Disaster>",
    "operational_impact": "<Key regional, economic, supply-chain, or public-safety implications>",
    "confidence_assessment": "<High | Moderate | Low>"
  }},
  "suspected_intent": "<Supply Chain Disruption | Cyber Exploitation | Geopolitical Escalation | Infrastructure Fault | Environmental Hazard | Routine Development>",
  "recommended_ccir": "<1 concrete OSINT verification or follow-up monitoring step>",
  "indicators_of_escalation": [
    "<Key observable signal 1>",
    "<Key observable signal 2>"
  ]
}}
"""


def build_analyst_qa_prompt(
    cluster: EventCluster,
    threat: ThreatEvaluation,
    assessment: SituationAssessment,
    question: str,
) -> str:
    """Construct a grounded Q&A prompt for interactive interrogation of a cluster dossier."""
    headlines_text = "\n".join(
        f"  - [{e.domain}] {e.title}" for e in cluster.member_events[:12]
    )
    infra_text = (
        "; ".join(f"{t.vessel_name} ({t.spatial_distance_km:.0f} km)" for t in cluster.correlated_vessel_tracks)
        or "None"
    )
    return f"""CONTEXT — OSINT CLUSTER {cluster.cluster_id}:
Title: {cluster.representative_title}
Location: {getattr(cluster, "location_name", "Global")} ({cluster.sector})
Domain: {getattr(cluster, "domain_category", "GEOPOLITICS")}
Severity: {threat.threat_index:.1f}/100 ({threat.escalation_tier}) | Corroboration: {len(cluster.source_domains)} independent sources (Uncertainty: {threat.epistemic_uncertainty:.2f})
Escalation State: {assessment.current_state.value} ({assessment.escalation_trajectory})
Nearby Infrastructure: {infra_text}

Collected Headlines:
{headlines_text}

USER QUESTION:
{question.strip()}

Answer concisely and objectively based on the collected OSINT above. If the sources do not contain enough information to answer part of the question, explicitly state that gap."""
