"""Unit tests for spatio-temporal-semantic clustering on global OSINT events."""

import unittest
import numpy as np

from src.config import settings
from src.ingestion.ais_correlator import GlobalInfrastructureCorrelator
from src.ingestion.global_harvester import GlobalOSINTHarvester
from src.ml_engine.clusterer import SpatioTemporalClusterer


class TestClustering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harvester = GlobalOSINTHarvester(offline_demo_mode=True, data_dir=settings.data_dir)
        correlator = GlobalInfrastructureCorrelator(data_dir=settings.data_dir)
        cls.events, _ = harvester.fetch_global_events()
        cls.infra_map = correlator.correlate_event_batch(cls.events)
        cls.clusterer = SpatioTemporalClusterer()
        cls.clusters = cls.clusterer.cluster_events(cls.events, cls.infra_map)

    def test_semantic_embeddings_unit_norm(self):
        embs = self.clusterer.embedder.embed_texts([e.title for e in self.events[:5]])
        norms = np.linalg.norm(embs, axis=1)
        for n in norms:
            self.assertAlmostEqual(float(n), 1.0, places=3)

    def test_composite_distance_matrix_properties(self):
        dist, _ = self.clusterer.compute_composite_distance_matrix(self.events[:6])
        self.assertEqual(dist.shape, (6, 6))
        np.testing.assert_allclose(dist, dist.T, atol=1e-5)
        np.testing.assert_allclose(np.diag(dist), 0.0, atol=1e-5)

    def test_event_clustering_consolidation(self):
        self.assertGreater(len(self.clusters), 0)
        self.assertLess(len(self.clusters), len(self.events))
        self.assertTrue(any(c.article_count >= 2 for c in self.clusters))

    def test_cluster_centroid_validity(self):
        for c in self.clusters:
            self.assertGreaterEqual(c.centroid_lat, -90.0)
            self.assertLessEqual(c.centroid_lat, 90.0)
            self.assertGreaterEqual(c.centroid_lon, -180.0)
            self.assertLessEqual(c.centroid_lon, 180.0)


if __name__ == "__main__":
    unittest.main()
