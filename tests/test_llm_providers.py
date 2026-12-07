"""Unit tests for stateless multi-provider AI Analyst client (Ollama, OpenAI, Gemini, Claude)."""

import json
import unittest
from unittest.mock import MagicMock, patch

from src.nlp_extractor.llm_client import (
    LLMConfig,
    LLMProviderClient,
    resolve_llm_config_from_headers,
)


class TestLLMProviderClient(unittest.TestCase):
    def setUp(self):
        self.client = LLMProviderClient()

    def test_resolve_headers_stateless(self):
        cfg = resolve_llm_config_from_headers(
            {
                "X-LLM-Provider": "gemini",
                "X-LLM-Model": "gemini-2.5-flash",
                "X-LLM-Api-Key": "test-gemini-key",
            }
        )
        self.assertEqual(cfg.provider, "gemini")
        self.assertEqual(cfg.model, "gemini-2.5-flash")
        self.assertEqual(cfg.api_key, "test-gemini-key")

    @patch("src.nlp_extractor.llm_client.requests.post")
    def test_openai_json_call(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": '{"status": "ok", "summary": "OpenAI works"}'}}]
        }
        mock_post.return_value = mock_resp

        cfg = LLMConfig(provider="openai", model="gpt-4o-mini", api_key="sk-test")
        parsed = self.client.generate_json("prompt", "sys", cfg)
        self.assertEqual(parsed["status"], "ok")
        args, kwargs = mock_post.call_args
        self.assertIn("/chat/completions", args[0])
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer sk-test")

    @patch("src.nlp_extractor.llm_client.requests.post")
    def test_gemini_json_call(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": '{"status": "ok", "provider": "gemini"}'}]}}]
        }
        mock_post.return_value = mock_resp

        cfg = LLMConfig(provider="gemini", model="gemini-2.5-flash", api_key="AIza-test")
        parsed = self.client.generate_json("prompt", "sys", cfg)
        self.assertEqual(parsed["provider"], "gemini")
        args, kwargs = mock_post.call_args
        self.assertIn("gemini-2.5-flash:generateContent", args[0])
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], "AIza-test")

    @patch("src.nlp_extractor.llm_client.requests.post")
    def test_claude_json_call_with_code_fence(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "content": [{"type": "text", "text": '```json\n{"status": "ok", "provider": "claude"}\n```'}]
        }
        mock_post.return_value = mock_resp

        cfg = LLMConfig(provider="claude", model="claude-3-5-haiku-latest", api_key="sk-ant-test")
        parsed = self.client.generate_json("prompt", "sys", cfg)
        self.assertEqual(parsed["provider"], "claude")
        args, kwargs = mock_post.call_args
        self.assertIn("/messages", args[0])
        self.assertEqual(kwargs["headers"]["x-api-key"], "sk-ant-test")

    def test_test_connection_missing_key(self):
        cfg = LLMConfig(provider="openai", model="gpt-4o-mini", api_key="")
        res = self.client.test_connection(cfg)
        self.assertFalse(res["ok"])
        self.assertIn("API key is required", res["message"])


if __name__ == "__main__":
    unittest.main()
