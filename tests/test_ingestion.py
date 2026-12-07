"""Unit tests for worldwide OSINT ingestion, global gazetteer, and infrastructure correlation."""

import unittest

from src.config import settings
from src.ingestion.ais_correlator import (
    GlobalInfrastructureCorrelator,
    compute_temporal_delta_hours,
    haversine_distance_km,
)
from src.ingestion.global_gazetteer import geocode_text, nearest_location
from src.ingestion.global_harvester import (
    GlobalOSINTHarvester,
    classify_intelligence_domain,
    is_noise_article,
)


class TestGlobalIngestionAndCorrelation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harvester = GlobalOSINTHarvester(offline_demo_mode=True, data_dir=settings.data_dir)
        cls.correlator = GlobalInfrastructureCorrelator(data_dir=settings.data_dir)
        cls.events, cls.source = cls.harvester.fetch_global_events()

    def test_offline_global_dataset_loads(self):
        self.assertEqual(self.source, "OFFLINE_DEMO")
        self.assertGreaterEqual(len(self.events), 10)
        regions = {e.sector for e in self.events}
        self.assertGreaterEqual(len(regions), 4)

    def test_offline_query_filtering(self):
        matched, _ = self.harvester.fetch_global_events(query="Panama Canal")
        self.assertGreater(len(matched), 0)
        self.assertTrue(any("panama" in e.title.lower() for e in matched))

    def test_gazetteer_forward_and_reverse(self):
        lat, lon, region, name = geocode_text("Container vessels reroute near Bab el-Mandeb")
        self.assertEqual(region, "MIDDLE_EAST")
        self.assertIn("Bab el-Mandeb", name)

        rev = nearest_location(30.4, 32.3)
        self.assertEqual(rev["location_name"], "Suez Canal")
        self.assertEqual(rev["region"], "MIDDLE_EAST")

    def test_domain_classification(self):
        dom, kws = classify_intelligence_domain("Ransomware breach hits power grid and SCADA systems")
        self.assertEqual(dom, "CYBER")
        self.assertIn("ransomware", kws)

        gen_dom, _ = classify_intelligence_domain("Local bakery opens second downtown storefront")
        self.assertEqual(gen_dom, "GENERAL")

    def test_sports_and_entertainment_noise_filter(self):
        self.assertTrue(is_noise_article("Hockey Night in Canada unveils new theme song", "theathletic.com"))
        self.assertTrue(is_noise_article("Canada ends Jamaica's dream run to win Concacaf Championship", "espn.com"))
        self.assertFalse(is_noise_article("Canada warns public websites may go offline after cyber attack", "reuters.com"))

    def test_haversine_distance_accuracy(self):
        # London (51.5, -0.12) to Paris (48.85, 2.35) ~ 343 km
        d = haversine_distance_km(51.5, -0.12, 48.85, 2.35)
        self.assertAlmostEqual(d, 343.0, delta=15.0)

    def test_temporal_delta_computation(self):
        dt = compute_temporal_delta_hours("2026-12-06T08:00:00Z", "2026-12-06T11:30:00Z")
        self.assertAlmostEqual(dt, 3.5, places=2)

    def test_global_infrastructure_correlation(self):
        self.assertGreater(len(self.correlator._features), 5)
        batch = self.correlator.correlate_event_batch(self.events)
        self.assertGreater(len(batch), 0)


if __name__ == "__main__":
    unittest.main()
