"""Stateless Multi-Provider LLM Client for OpenSight AI Analyst.

Zero-dependency REST adapters (via `requests`) supporting:
- Local Ollama (`ollama`) — Air-gapped / self-hosted
- OpenAI (`openai`) — GPT-4o / GPT-4o-mini / o3-mini
- Google Gemini (`gemini`) — Gemini 2.5 Flash / Pro
- Anthropic Claude (`claude`) — Claude 3.5 Haiku / Sonnet
- OpenAI-Compatible (`openai_compatible`) — OpenRouter, Groq, Together, LM Studio

Designed to be 100% stateless per request so hosted multi-user deployments never
store or leak visitor API keys across sessions.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from src.config import settings

logger = logging.getLogger(__name__)

DEFAULT_MODELS: Dict[str, str] = {
    "ollama": "mistral",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "claude": "claude-3-5-haiku-latest",
    "openai_compatible": "openai/gpt-4o-mini",
}

DEFAULT_BASE_URLS: Dict[str, str] = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "claude": "https://api.anthropic.com/v1",
    "openai_compatible": "https://openrouter.ai/api/v1",
}


@dataclass
class LLMConfig:
    """Per-request LLM provider configuration (never persisted globally for hosted users)."""
    provider: str = "ollama"
    model: str = "mistral"
    api_key: str = ""
    base_url: str = ""
    timeout: int = 45

    def normalized(self) -> "LLMConfig":
        prov = (self.provider or "ollama").strip().lower()
        if prov not in DEFAULT_MODELS:
            prov = "ollama"

        model = (self.model or "").strip() or DEFAULT_MODELS[prov]
        base = (self.base_url or "").strip().rstrip("/")
        if not base:
            if prov == "ollama":
                base = settings.ollama_base_url.rstrip("/")
            elif prov == "openai_compatible" and settings.custom_llm_base_url:
                base = settings.custom_llm_base_url.rstrip("/")
            else:
                base = DEFAULT_BASE_URLS[prov]

        key = (self.api_key or "").strip()
        if not key:
            # Optional fallback to server-side .env keys when self-hosting
            if prov == "openai":
                key = settings.openai_api_key
            elif prov == "gemini":
                key = settings.gemini_api_key
            elif prov == "claude":
                key = settings.anthropic_api_key
            elif prov == "openai_compatible":
                key = settings.custom_llm_api_key

        return LLMConfig(
            provider=prov,
            model=model,
            api_key=key,
            base_url=base,
            timeout=self.timeout or settings.ollama_timeout,
        )


def resolve_llm_config_from_headers(headers: Dict[str, str]) -> LLMConfig:
    """Build a stateless LLMConfig from incoming HTTP headers (case-insensitive)."""
    lowered = {k.lower(): v for k, v in (headers or {}).items()}
    provider = lowered.get("x-llm-provider", "").strip() or settings.llm_provider
    model = lowered.get("x-llm-model", "").strip()
    api_key = lowered.get("x-llm-api-key", "").strip()
    base_url = lowered.get("x-llm-base-url", "").strip()

    if not model:
        if provider.lower() == settings.llm_provider.lower():
            model = settings.llm_model
        else:
            model = DEFAULT_MODELS.get(provider.lower(), "mistral")

    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=settings.ollama_timeout,
    ).normalized()


class LLMProviderClient:
    """Unified stateless REST caller for Ollama, OpenAI, Gemini, and Claude."""

    def list_ollama_models(self, base_url: Optional[str] = None) -> List[str]:
        """Return installed model names from a local Ollama daemon, or [] if unreachable."""
        url = (base_url or settings.ollama_base_url).rstrip("/")
        try:
            resp = requests.get(f"{url}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        except Exception:
            pass
        return []

    def is_configured(self, config: LLMConfig) -> bool:
        """Check whether the given provider config has credentials or an active Ollama daemon."""
        cfg = config.normalized()
        if cfg.provider == "ollama":
            return len(self.list_ollama_models(cfg.base_url)) > 0
        return bool(cfg.api_key)

    def test_connection(self, config: LLMConfig) -> Dict[str, Any]:
        """Perform a lightweight connectivity check for the specified provider configuration."""
        cfg = config.normalized()
        t0 = time.perf_counter()
        try:
            if cfg.provider == "ollama":
                models = self.list_ollama_models(cfg.base_url)
                if not models:
                    return {
                        "ok": False,
                        "provider": cfg.provider,
                        "model": cfg.model,
                        "message": f"Ollama daemon unreachable at {cfg.base_url}.",
                    }
                resolved = self._resolve_ollama_model(cfg.model, models)
                return {
                    "ok": True,
                    "provider": cfg.provider,
                    "model": resolved,
                    "available_models": models,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "message": f"Connected to local Ollama ({resolved}).",
                }

            if not cfg.api_key:
                return {
                    "ok": False,
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "message": f"API key is required for provider '{cfg.provider}'.",
                }

            reply = self.generate_text(
                prompt="Reply with the single word: READY",
                system_prompt="Respond concisely.",
                config=cfg,
                max_tokens=16,
            )
            return {
                "ok": True,
                "provider": cfg.provider,
                "model": cfg.model,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"Connected to {cfg.provider.upper()} ({cfg.model}): {reply.strip()[:40]}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": cfg.provider,
                "model": cfg.model,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"Connection failed: {exc}",
            }

    def generate_json(
        self,
        prompt: str,
        system_prompt: str,
        config: LLMConfig,
    ) -> Dict[str, Any]:
        """Request strict JSON output from the active LLM provider and parse it."""
        raw = self._dispatch(prompt=prompt, system_prompt=system_prompt, config=config, expect_json=True)
        return self._extract_json_object(raw)

    def generate_text(
        self,
        prompt: str,
        system_prompt: str,
        config: LLMConfig,
        max_tokens: int = 450,
    ) -> str:
        """Request concise plain-text / Markdown output from the active LLM provider."""
        return self._dispatch(
            prompt=prompt,
            system_prompt=system_prompt,
            config=config,
            expect_json=False,
            max_tokens=max_tokens,
        )

    def _dispatch(
        self,
        prompt: str,
        system_prompt: str,
        config: LLMConfig,
        expect_json: bool = False,
        max_tokens: int = 700,
    ) -> str:
        cfg = config.normalized()

        if cfg.provider == "ollama":
            return self._call_ollama(prompt, system_prompt, cfg, expect_json)
        if cfg.provider in ("openai", "openai_compatible"):
            return self._call_openai_compat(prompt, system_prompt, cfg, expect_json, max_tokens)
        if cfg.provider == "gemini":
            return self._call_gemini(prompt, system_prompt, cfg, expect_json, max_tokens)
        if cfg.provider == "claude":
            return self._call_claude(prompt, system_prompt, cfg, max_tokens)

        raise ValueError(f"Unsupported LLM provider: {cfg.provider}")

    def _resolve_ollama_model(self, requested: str, installed: List[str]) -> str:
        if not installed:
            return requested
        bases = [n.split(":")[0] for n in installed]
        if requested in installed or requested.split(":")[0] in bases:
            return requested
        if "mistral" in bases or "mistral:latest" in installed:
            return "mistral"
        return installed[0]

    def _call_ollama(
        self,
        prompt: str,
        system_prompt: str,
        cfg: LLMConfig,
        expect_json: bool,
    ) -> str:
        installed = self.list_ollama_models(cfg.base_url)
        model_name = self._resolve_ollama_model(cfg.model, installed)
        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {"temperature": 0.2, "top_p": 0.9},
        }
        if expect_json:
            payload["format"] = "json"

        resp = requests.post(f"{cfg.base_url}/api/generate", json=payload, timeout=cfg.timeout)
        resp.raise_for_status()
        return str(resp.json().get("response", ""))

    def _call_openai_compat(
        self,
        prompt: str,
        system_prompt: str,
        cfg: LLMConfig,
        expect_json: bool,
        max_tokens: int,
    ) -> str:
        if not cfg.api_key:
            raise ValueError(f"Missing API key for {cfg.provider}.")
        headers = {
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(
            f"{cfg.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=cfg.timeout,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices", [])
        if not choices:
            raise ValueError("Empty response from OpenAI-compatible API.")
        return str(choices[0].get("message", {}).get("content", ""))

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: str,
        cfg: LLMConfig,
        expect_json: bool,
        max_tokens: int,
    ) -> str:
        if not cfg.api_key:
            raise ValueError("Missing API key for Google Gemini.")
        url = f"{cfg.base_url}/models/{cfg.model}:generateContent"
        headers = {
            "x-goog-api-key": cfg.api_key,
            "Content-Type": "application/json",
        }
        gen_config: Dict[str, Any] = {
            "temperature": 0.2,
            "maxOutputTokens": max_tokens,
        }
        if expect_json:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout)
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        if not candidates:
            raise ValueError("Empty response from Gemini API.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)

    def _call_claude(
        self,
        prompt: str,
        system_prompt: str,
        cfg: LLMConfig,
        max_tokens: int,
    ) -> str:
        if not cfg.api_key:
            raise ValueError("Missing API key for Anthropic Claude.")
        headers = {
            "x-api-key": cfg.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": cfg.model,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "system": system_prompt,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = requests.post(
            f"{cfg.base_url}/messages",
            headers=headers,
            json=payload,
            timeout=cfg.timeout,
        )
        resp.raise_for_status()
        content = resp.json().get("content", [])
        return "".join(block.get("text", "") for block in content if block.get("type") == "text")

    @staticmethod
    def _extract_json_object(raw_text: str) -> Dict[str, Any]:
        """Parse JSON cleanly even if a provider wraps output in markdown code fences."""
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise
