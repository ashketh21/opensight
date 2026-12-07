"""Unit tests for OpenSight Explainable AI (XAI) feature attributions."""

import unittest

from src.config import settings
from src.ingestion.ais_correlator import GlobalInfrastructureCorrelator
from src.ingestion.global_harvester import GlobalOSINTHarvester
from src.ml_engine.anomaly_detector import NarrativeVelocityAnomalyDetector
from src.ml_engine.clusterer import SpatioTemporalClusterer
from src.ml_engine.threat_fusion import EvidentialThreatFuser
from src.xai.explainer import ThreatExplainer


class TestXAIExplainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harvester = GlobalOSINTHarvester(offline_demo_mode=True, data_dir=settings.data_dir)
        correlator = GlobalInfrastructureCorrelator(data_dir=settings.data_dir)
        events, _ = harvester.fetch_global_events()
        infra_map = correlator.correlate_event_batch(events)
        cls.clusters = SpatioTemporalClusterer().cluster_events(events, infra_map)
        cls.anomalies = NarrativeVelocityAnomalyDetector().fit_and_score(cls.clusters)
        cls.threats = EvidentialThreatFuser().evaluate_batch(cls.clusters, cls.anomalies)
        cls.explanations = ThreatExplainer().explain_batch(cls.clusters, cls.threats, cls.anomalies)

    def test_attributions_computed_for_all_clusters(self):
        self.assertEqual(len(self.explanations), len(self.clusters))
        for exp in self.explanations.values():
            self.assertEqual(len(exp.attributions), 6)
            self.assertIn("Counterfactual:", exp.counterfactual_insight)


if __name__ == "__main__":
    unittest.main()
