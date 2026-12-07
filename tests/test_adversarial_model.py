"""Unit tests for universal 4-state Global Situation Escalation Model."""

import unittest

from src.adversarial_model.models import SituationState
from src.adversarial_model.state_machine import SituationEscalationModel
from src.config import settings
from src.ingestion.ais_correlator import GlobalInfrastructureCorrelator
from src.ingestion.global_harvester import GlobalOSINTHarvester
from src.ml_engine.anomaly_detector import NarrativeVelocityAnomalyDetector
from src.ml_engine.clusterer import SpatioTemporalClusterer
from src.ml_engine.threat_fusion import EvidentialThreatFuser


class TestSituationEscalationModel(unittest.TestCase):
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

    def test_belief_vector_probabilities_sum_to_one(self):
        for assess in self.assessments.values():
            total = sum(assess.state_belief_vector.values())
            self.assertAlmostEqual(total, 1.0, places=2)
            for s in SituationState:
                self.assertIn(s.value, assess.state_belief_vector)

    def test_executive_brief_and_verification_guidance(self):
        for assess in self.assessments.values():
            self.assertTrue(len(assess.tactical_bluf) > 20)
            self.assertTrue(len(assess.recommended_ccir) > 15)
            self.assertNotIn("CAF", assess.recommended_ccir)
            self.assertNotIn("NORAD", assess.tactical_bluf)


if __name__ == "__main__":
    unittest.main()
