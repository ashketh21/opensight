"""Unit tests for OSINT extraction schemas and deterministic/AI fallback."""

import unittest

from src.adversarial_model.state_machine import SituationEscalationModel
from src.config import settings
from src.ingestion.ais_correlator import GlobalInfrastructureCorrelator
from src.ingestion.global_harvester import GlobalOSINTHarvester
from src.ml_engine.anomaly_detector import NarrativeVelocityAnomalyDetector
from src.ml_engine.clusterer import SpatioTemporalClusterer
from src.ml_engine.threat_fusion import EvidentialThreatFuser
from src.nlp_extractor.llm_client import LLMConfig
from src.nlp_extractor.ollama_client import AIAnalystExtractor
from src.nlp_extractor.schemas import EventClusterExtraction, MilitaryActor, TacticalBLUF


class TestNLPSchemasAndExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harvester = GlobalOSINTHarvester(offline_demo_mode=True, data_dir=settings.data_dir)
        correlator = GlobalInfrastructureCorrelator(data_dir=settings.data_dir)
        events, _ = harvester.fetch_global_events()
        infra_map = correlator.correlate_event_batch(events)
        cls.clusters = SpatioTemporalClusterer().cluster_events(events, infra_map)
        cls.anomalies = NarrativeVelocityAnomalyDetector().fit_and_score(cls.clusters)
        cls.threats = EvidentialThreatFuser().evaluate_batch(cls.clusters, cls.anomalies)
        cls.assessments = SituationEscalationModel().evaluate_batch(
            cls.clusters, cls.threats, cls.anomalies
        )
        cls.extractor = AIAnalystExtractor()

    def test_schema_serialization(self):
        rec = EventClusterExtraction(
            cluster_id="INTEL_001",
            actors=[MilitaryActor(name="Maritime Carriers", affiliation="Commercial", role="Shipping")],
            tactical_summary=TacticalBLUF(
                bluf="Carriers rerouting around Cape of Good Hope.",
                primary_domain="Maritime",
                operational_impact="Extended transit times between Europe and Asia.",
                confidence_assessment="High",
            ),
            suspected_intent="Supply Chain Disruption",
            recommended_ccir="Verify UKMTO maritime advisories.",
            indicators_of_escalation=["Transit drop 38%"],
        )
        d = rec.model_dump()
        self.assertEqual(d["cluster_id"], "INTEL_001")
        self.assertEqual(d["tactical_summary"]["primary_domain"], "Maritime")

    def test_deterministic_batch_extraction(self):
        batch = self.extractor.extract_batch(
            self.clusters, self.threats, self.anomalies, self.assessments, use_ollama=False
        )
        self.assertEqual(len(batch), len(self.clusters))

    def test_qa_fallback_when_unconfigured(self):
        c = self.clusters[0]
        res = self.extractor.answer_analyst_question(
            c,
            self.threats[c.cluster_id],
            self.assessments[c.cluster_id],
            "What is happening here?",
            llm_config=LLMConfig(provider="openai", model="gpt-4o-mini", api_key=""),
        )
        self.assertEqual(res["mode"], "fallback")
        self.assertIn("answer", res)


if __name__ == "__main__":
    unittest.main()
