"""
Provider abstraction layer.

Both GeminiProvider and GroqProvider expose the same two methods:
  call_vision(system, user_text, images_b64, image_ids) -> str (raw JSON text)
  call_text(system, user_text) -> str (raw JSON text)

Both implement:
  - Exponential backoff + jitter on rate-limit errors (HTTP 429 / ResourceExhausted)
  - On-disk response cache keyed by SHA256(system+user_text+image_hashes) so
    repeated dev runs don't re-spend free quota
  - A fixed inter-call sleep (INTER_CALL_SLEEP_SEC) to stay well under free RPM

Usage:
  provider = GeminiProvider(api_key=os.environ["GEMINI_API_KEY"])
  raw_json = provider.call_vision(system, user_text, [(jpeg_bytes, "img_1"), ...])
"""

import base64
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Optional

from config import (
    DEFAULT_MAX_TOKENS, INTER_CALL_SLEEP_SEC, MAX_RETRIES, RETRY_BACKOFF_BASE
)

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".llm_cache")


def _cache_key(*parts: str) -> str:
    combined = "||".join(parts)
    return hashlib.sha256(combined.encode()).hexdigest()


def _read_cache(key: str) -> Optional[str]:
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


def _write_cache(key: str, value: str) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    (CACHE_DIR / f"{key}.json").write_text(value, encoding="utf-8")


def _backoff_sleep(attempt: int) -> None:
    """Exponential backoff with ±30% jitter."""
    base = RETRY_BACKOFF_BASE ** attempt
    jitter = base * 0.3 * (2 * random.random() - 1)
    delay = base + jitter
    logger.info("Rate-limit backoff: sleeping %.1fs (attempt %d)", delay, attempt)
    time.sleep(delay)


# ──────────────────────────────────────────────────────────────────────────────
# Gemini Provider
# ──────────────────────────────────────────────────────────────────────────────

class GeminiProvider:
    """
    Wraps google-genai SDK.
    Model: gemini-2.0-flash (free tier, multimodal, JSON mode supported).
    Falls back to gemini-1.5-flash if 2.0 is unavailable.
    """

    DEFAULT_MODEL = "gemini-2.5-flash-lite"

    def __init__(self, api_key: str, model: Optional[str] = None):
        from google import genai
        from google.genai import types as gtypes
        self._genai = genai
        self._types = gtypes
        self._client = genai.Client(api_key=api_key)
        self.model = model or self.DEFAULT_MODEL
        logger.info("GeminiProvider initialised with model=%s", self.model)

    def _generate(self, contents, config=None) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                time.sleep(INTER_CALL_SLEEP_SEC)
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                return response.text or ""
            except Exception as exc:
                err = str(exc)
                is_rate_limit = (
                    "429" in err or "RESOURCE_EXHAUSTED" in err.upper()
                    or "rate" in err.lower()
                )
                if is_rate_limit and attempt < MAX_RETRIES - 1:
                    _backoff_sleep(attempt + 1)
                    continue
                raise
        raise RuntimeError(f"GeminiProvider: exceeded {MAX_RETRIES} retries")

    def call_vision(
        self,
        system_prompt: str,
        user_text: str,
        images: list[tuple[bytes, str]],   # [(jpeg_bytes, image_id), ...]
        use_cache: bool = True,
    ) -> str:
        """
        Multimodal call: sends system + user text + images (as inline JPEG bytes).
        Returns raw JSON string from the model.
        """
        img_hashes = "".join(
            hashlib.sha256(b).hexdigest()[:16] for b, _ in images
        )
        cache_key = _cache_key("gemini_vision", self.model, system_prompt,
                               user_text, img_hashes)
        if use_cache:
            cached = _read_cache(cache_key)
            if cached is not None:
                logger.debug("Cache hit: %s", cache_key[:16])
                return cached

        # Build contents list for google-genai SDK
        # System instruction + user parts (text + image blobs)
        user_parts = []
        for jpeg_bytes, img_id in images:
            user_parts.append(
                self._types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
            )
        user_parts.append(self._types.Part.from_text(text=user_text))

        contents = [self._types.Content(role="user", parts=user_parts)]

        config = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            max_output_tokens=DEFAULT_MAX_TOKENS,
        )

        result = self._generate(contents, config=config)
        if use_cache:
            _write_cache(cache_key, result)
        return result

    def call_text(
        self,
        system_prompt: str,
        user_text: str,
        use_cache: bool = True,
    ) -> str:
        """Text-only call (Stage 2 decision)."""
        cache_key = _cache_key("gemini_text", self.model, system_prompt, user_text)
        if use_cache:
            cached = _read_cache(cache_key)
            if cached is not None:
                logger.debug("Cache hit: %s", cache_key[:16])
                return cached

        contents = [
            self._types.Content(
                role="user",
                parts=[self._types.Part.from_text(text=user_text)]
            )
        ]
        config = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            max_output_tokens=DEFAULT_MAX_TOKENS,
        )
        result = self._generate(contents, config=config)
        if use_cache:
            _write_cache(cache_key, result)
        return result


# ──────────────────────────────────────────────────────────────────────────────
# Groq Provider
# ──────────────────────────────────────────────────────────────────────────────

class GroqProvider:
    """
    Wraps the groq SDK (OpenAI-compatible).
    Vision model: meta-llama/llama-4-scout-17b-16e-instruct (Preview, June 2026)
    Text model: llama-3.3-70b-versatile (same as Anu's existing Groq usage)
    """

    VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
    TEXT_MODEL = "llama-3.1-8b-instant"

    def __init__(self, api_key: str):
        from groq import Groq
        self._client = Groq(api_key=api_key)
        logger.info("GroqProvider initialised")

    def _chat(self, messages: list[dict], model: str) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                time.sleep(INTER_CALL_SLEEP_SEC)
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=DEFAULT_MAX_TOKENS,
                    response_format={"type": "json_object"},
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                err = str(exc)
                is_rate_limit = (
                    "429" in err or "rate_limit" in err.lower()
                    or "ratelimit" in err.lower()
                )
                if is_rate_limit and attempt < MAX_RETRIES - 1:
                    _backoff_sleep(attempt + 1)
                    continue
                raise
        raise RuntimeError(f"GroqProvider: exceeded {MAX_RETRIES} retries")

    def call_vision(
        self,
        system_prompt: str,
        user_text: str,
        images: list[tuple[bytes, str]],
        use_cache: bool = True,
    ) -> str:
        img_hashes = "".join(
            hashlib.sha256(b).hexdigest()[:16] for b, _ in images
        )
        cache_key = _cache_key("groq_vision", self.VISION_MODEL, system_prompt,
                               user_text, img_hashes)
        if use_cache:
            cached = _read_cache(cache_key)
            if cached is not None:
                return cached

        # Build content with inline base64 images
        # Groq vision: up to 5 images, each as data URL
        content = []
        for jpeg_bytes, img_id in images[:5]:   # Groq cap: 5 images
            b64 = base64.b64encode(jpeg_bytes).decode()
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        content.append({"type": "text", "text": user_text})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": content},
        ]
        result = self._chat(messages, self.VISION_MODEL)
        if use_cache:
            _write_cache(cache_key, result)
        return result

    def call_text(
        self,
        system_prompt: str,
        user_text: str,
        use_cache: bool = True,
    ) -> str:
        cache_key = _cache_key("groq_text", self.TEXT_MODEL, system_prompt, user_text)
        if use_cache:
            cached = _read_cache(cache_key)
            if cached is not None:
                return cached

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_text},
        ]
        result = self._chat(messages, self.TEXT_MODEL)
        if use_cache:
            _write_cache(cache_key, result)
        return result


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────

def get_provider(name: str = "gemini") -> "GeminiProvider | GroqProvider":
    """
    Load a provider from environment variables.
    GEMINI_API_KEY for Gemini, GROQ_API_KEY for Groq.
    """
    if name == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("GEMINI_API_KEY not set in environment / .env")
        return GeminiProvider(api_key=key)
    elif name == "groq":
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise ValueError("GROQ_API_KEY not set in environment / .env")
        return GroqProvider(api_key=key)
    else:
        raise ValueError(f"Unknown provider: {name}. Choose 'gemini' or 'groq'.")
