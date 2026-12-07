"""Unit tests for OpenSight global configuration and scaffolding."""

import unittest

from src.config import FusionWeights, GLOBAL_REGIONS, INTELLIGENCE_DOMAINS, settings


class TestScaffolding(unittest.TestCase):
    def test_settings_initialization(self):
        self.assertEqual(settings.app_name, "OpenSight")
        self.assertTrue(settings.project_root.exists())
        self.assertTrue(settings.data_dir.exists())

    def test_fusion_weights_validity(self):
        w = FusionWeights()
        w.validate()
        self.assertAlmostEqual(w.alpha_semantic + w.beta_spatial + w.gamma_temporal, 1.0, places=4)

    def test_invalid_fusion_weights_raise_error(self):
        w = FusionWeights(alpha_semantic=0.6, beta_spatial=0.6, gamma_temporal=0.2)
        with self.assertRaises(ValueError):
            w.validate()

    def test_global_regions_and_domains_defined(self):
        for reg in ("GLOBAL", "NORTH_AMERICA", "EUROPE", "MIDDLE_EAST", "ASIA_PACIFIC", "AFRICA"):
            self.assertIn(reg, GLOBAL_REGIONS)
        for dom in ("GEOPOLITICS", "MARITIME", "CYBER", "INFRASTRUCTURE", "CONFLICT", "DISASTER"):
            self.assertIn(dom, INTELLIGENCE_DOMAINS)

    def test_threat_scoring_weights(self):
        tw = settings.threat_weights
        self.assertAlmostEqual(tw.w1_anomaly + tw.w2_goldstein + tw.w3_adversary_keyword, 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
