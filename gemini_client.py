"""Google Gemini API wrapper using the official google-genai Python SDK."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load GEMINI_API_KEY and optional model overrides from .env if present.
load_dotenv()

DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_BATCH_SIZE = 50


class GeminiAPIError(RuntimeError):
    """User-friendly error raised when a Gemini API request cannot complete."""


def _scrub_secrets(message: str, api_key: str | None) -> str:
    """Ensure API key characters never leak into error messages or UI logs."""
    cleaned = message
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, handling optional markdown fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("Model did not return a valid JSON object.")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object response from Gemini.")
    return parsed


class GeminiClient:
    """Handles Gemini reasoning, structured JSON generation, and text embeddings."""

    def __init__(self) -> None:
        # Read credentials exclusively from environment variables.
        self._api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_name = os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
        self.embedding_model = (
            os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
            or DEFAULT_EMBEDDING_MODEL
        )
        self._client: genai.Client | None = None

        if self._api_key and self._api_key != "your_gemini_api_key_here":
            self._client = genai.Client(api_key=self._api_key)

    def is_configured(self) -> bool:
        """Return True if a non-placeholder GEMINI_API_KEY is available."""
        return self._client is not None

    def _require_client(self) -> genai.Client:
        if self._client is None:
            raise GeminiAPIError(
                "GEMINI_API_KEY is not configured. Add it to your .env file "
                "(see .env.example) and restart the app."
            )
        return self._client

    def _handle_exception(self, exc: Exception, action: str) -> GeminiAPIError:
        raw = _scrub_secrets(str(exc), self._api_key)
        lower = raw.lower()
        if "api key" in lower or "401" in lower or "permission" in lower or "403" in lower:
            return GeminiAPIError(
                f"Gemini API authentication failed during {action}. "
                "Please double-check GEMINI_API_KEY in your .env file."
            )
        if "429" in lower or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
            return GeminiAPIError(
                f"Gemini API rate limit or quota reached during {action}. "
                "Please wait a moment and try again."
            )
        if "not found" in lower or "404" in lower:
            return GeminiAPIError(
                f"Configured Gemini model was not found during {action}. "
                f"Check GEMINI_MODEL ({self.model_name}) or GEMINI_EMBEDDING_MODEL ({self.embedding_model})."
            )
        return GeminiAPIError(f"Gemini API error during {action}: {raw}")

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        max_output_tokens: int = 1200,
    ) -> str:
        """Generate a grounded natural-language response using Gemini."""
        client = self._require_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
        )
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise self._handle_exception(exc, "text generation") from exc

        return (response.text or "").strip()

    def generate_json(
        self,
        prompt: str,
        system_instruction: str | None = None,
        max_output_tokens: int = 1000,
    ) -> dict[str, Any]:
        """Generate a structured JSON object response using Gemini."""
        client = self._require_client()
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            max_output_tokens=max_output_tokens,
        )
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            return _extract_json_object(response.text or "")
        except GeminiAPIError:
            raise
        except Exception as exc:
            raise self._handle_exception(exc, "query understanding") from exc

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate embeddings for a list of strings using the Gemini embedding model."""
        if not texts:
            return []

        client = self._require_client()
        all_embeddings: list[list[float]] = []

        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            try:
                response = client.models.embed_content(
                    model=self.embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
            except Exception as exc:
                raise self._handle_exception(exc, "embedding generation") from exc

            if not getattr(response, "embeddings", None):
                raise GeminiAPIError("Gemini returned an empty embedding response.")

            for emb in response.embeddings:
                all_embeddings.append(list(emb.values))

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query for similarity lookup in ChromaDB."""
        vectors = self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]
