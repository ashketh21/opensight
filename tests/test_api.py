"""Integration & unit tests for OpenSight REST API, TTL cache, reverse geocoding, and AI endpoints."""

import json
import threading
import time
import unittest
from http.server import HTTPServer
from urllib.request import Request, urlopen

from src.api.main import OpenSightRequestHandler
from src.api.service import OpenSightService
from src.config import settings


class TestOpenSightService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = OpenSightService(data_dir=settings.data_dir)
        cls.intel = cls.service.get_intel(query="", is_online=False)

    def test_get_intel_structure(self):
        self.assertEqual(self.intel["feed_source"], "OFFLINE_DEMO")
        self.assertGreater(self.intel["count"], 0)
        first = self.intel["clusters"][0]
        for field in (
            "cluster_id",
            "representative_title",
            "domain_category",
            "location_name",
            "threat_index",
            "epistemic_uncertainty",
            "current_adversarial_state",
        ):
            self.assertIn(field, first)

    def test_region_and_domain_filtering(self):
        cyber = self.service.get_intel(is_online=False, domain="CYBER")
        for c in cyber["clusters"]:
            self.assertEqual(c["domain_category"], "CYBER")

        me = self.service.get_intel(is_online=False, region="MIDDLE_EAST")
        for c in me["clusters"]:
            self.assertEqual(c["sector"], "MIDDLE_EAST")

    def test_reverse_geocode(self):
        res = self.service.reverse_geocode(9.08, -79.68)
        self.assertEqual(res["location_name"], "Panama Canal")

    def test_ai_settings_never_leak_secrets(self):
        info = self.service.get_ai_settings_info()
        self.assertIn("providers", info)
        self.assertIn("openai", info["providers"])
        self.assertIn("gemini", info["providers"])
        self.assertIn("claude", info["providers"])
        self.assertNotIn("openai_api_key", info)
        self.assertNotIn("gemini_api_key", info)

    def test_export_digest_pinned(self):
        cid = self.intel["clusters"][0]["cluster_id"]
        digest = self.service.export_intsum(cluster_ids=[cid])
        self.assertEqual(digest["cluster_count"], 1)
        self.assertIn("OpenSight — Global OSINT Intelligence Digest", digest["markdown_content"])
        self.assertIn(cid, digest["markdown_content"])


class TestOpenSightHttpServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = 8899
        cls.server = HTTPServer(("127.0.0.1", cls.port), OpenSightRequestHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.4)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _fetch_json(self, path: str, method: str = "GET", body: dict = None, headers: dict = None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        req = Request(url, data=data, method=method, headers=req_headers)
        with urlopen(req, timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_http_intel_and_detail(self):
        res = self._fetch_json("/api/intel?online=false")
        self.assertGreater(res["count"], 0)
        cid = res["clusters"][0]["cluster_id"]
        detail = self._fetch_json(f"/api/intel/{cid}")
        self.assertEqual(detail["cluster"]["cluster_id"], cid)
        self.assertFalse(detail["ai_enhanced"])

    def test_http_ask_fallback_stateless_headers(self):
        res = self._fetch_json("/api/intel?online=false")
        cid = res["clusters"][0]["cluster_id"]
        qa = self._fetch_json(
            f"/api/intel/{cid}/ask",
            method="POST",
            body={"question": "Summarize the key risk"},
            headers={"X-LLM-Provider": "openai", "X-LLM-Model": "gpt-4o-mini"},
        )
        self.assertIn("answer", qa)

    def test_http_ai_settings_and_test(self):
        info = self._fetch_json("/api/settings/ai")
        self.assertIn("providers", info)
        test_res = self._fetch_json(
            "/api/settings/ai/test",
            method="POST",
            headers={"X-LLM-Provider": "gemini", "X-LLM-Model": "gemini-2.5-flash"},
        )
        self.assertFalse(test_res["ok"])

    def test_http_layers_and_geocode(self):
        geo = self._fetch_json("/api/layers/global")
        self.assertEqual(geo["type"], "FeatureCollection")
        rev = self._fetch_json("/api/geocode/reverse?lat=30.45&lon=32.35")
        self.assertEqual(rev["location_name"], "Suez Canal")

    def test_http_static_frontend(self):
        url = f"http://127.0.0.1:{self.port}/index.html"
        with urlopen(url, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("OPENSIGHT", html)
            self.assertIn("ai-settings-modal", html)


if __name__ == "__main__":
    unittest.main()
