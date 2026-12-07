"""Unit tests for multivariate anomaly detection and Dempster-Shafer credibility scoring."""

import unittest

from src.config import settings
from src.ingestion.ais_correlator import GlobalInfrastructureCorrelator
from src.ingestion.global_harvester import GlobalOSINTHarvester
from src.ml_engine.anomaly_detector import NarrativeVelocityAnomalyDetector
from src.ml_engine.clusterer import SpatioTemporalClusterer
from src.ml_engine.threat_fusion import EvidentialThreatFuser


class TestThreatFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harvester = GlobalOSINTHarvester(offline_demo_mode=True, data_dir=settings.data_dir)
        correlator = GlobalInfrastructureCorrelator(data_dir=settings.data_dir)
        events, _ = harvester.fetch_global_events()
        infra_map = correlator.correlate_event_batch(events)
        cls.clusters = SpatioTemporalClusterer().cluster_events(events, infra_map)
        cls.anomalies = NarrativeVelocityAnomalyDetector().fit_and_score(cls.clusters)
        cls.fuser = EvidentialThreatFuser()
        cls.threats = cls.fuser.evaluate_batch(cls.clusters, cls.anomalies)

    def test_anomaly_scoring_output(self):
        for c in self.clusters:
            a = self.anomalies[c.cluster_id]
            self.assertGreaterEqual(a.anomaly_score, 0.0)
            self.assertLessEqual(a.anomaly_score, 1.0)

    def test_single_source_has_higher_epistemic_uncertainty(self):
        multi = [c for c in self.clusters if len(c.source_domains) >= 3]
        single = [c for c in self.clusters if len(c.source_domains) == 1]
        self.assertTrue(multi and single)
        u_multi = self.threats[multi[0].cluster_id].epistemic_uncertainty
        u_single = self.threats[single[0].cluster_id].epistemic_uncertainty
        self.assertLess(u_multi, u_single)

    def test_corroborated_high_severity_cluster(self):
        top_score = max(th.threat_index for th in self.threats.values())
        self.assertGreaterEqual(top_score, 40.0)


if __name__ == "__main__":
    unittest.main()
