"""LLM client wrapper supporting Google Gemini, OpenAI, and OpenAI-compatible APIs."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from prompts.study_prompts import STUDY_AGENT_SYSTEM_PROMPT, build_json_repair_prompt

T = TypeVar("T", bound=BaseModel)

PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_openai_api_key_here",
    "your_api_key_here",
    "replace_me",
}

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "openai_compatible": "llama-3.3-70b-versatile",
}


class LLMConfigurationError(Exception):
    """Raised when the LLM provider or API key is missing or invalid."""


class LLMAPIError(Exception):
    """Raised when an upstream LLM API call fails."""


class LLMResponseValidationError(Exception):
    """Raised when LLM output cannot be parsed or validated against the expected schema."""


@dataclass
class LLMConfig:
    """Runtime configuration for connecting to an LLM provider."""

    provider: str = "gemini"
    api_key: str = ""
    model: str = "gemini-3.5-flash"
    base_url: str | None = None
    timeout_seconds: float = 90.0


def is_api_key_configured(config: LLMConfig) -> bool:
    """Return True if a non-placeholder API key is set (or local base URL is used)."""
    key = (config.api_key or "").strip()
    if key and key.lower() not in PLACEHOLDER_KEYS:
        return True
    # Local Ollama endpoints often use an arbitrary token or empty key
    if config.provider == "openai_compatible" and config.base_url and "localhost" in config.base_url:
        return True
    return False


def load_llm_config_from_env(
    env_path: Path | str | None = None,
    provider_override: str | None = None,
    api_key_override: str | None = None,
    model_override: str | None = None,
    base_url_override: str | None = None,
) -> LLMConfig:
    """Load LLM configuration from `.env` and environment variables with optional UI overrides."""
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path), override=False)
    else:
        load_dotenv(override=False)

    raw_provider = (provider_override or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if raw_provider not in DEFAULT_MODELS:
        raw_provider = "gemini"

    if raw_provider == "gemini":
        env_key = os.getenv("GEMINI_API_KEY", "")
        env_model = os.getenv("GEMINI_MODEL", DEFAULT_MODELS["gemini"])
        env_base_url = None
    else:
        env_key = os.getenv("OPENAI_API_KEY", "")
        env_model = os.getenv("OPENAI_MODEL", DEFAULT_MODELS[raw_provider])
        env_base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

    api_key = (api_key_override if api_key_override is not None else env_key).strip()
    model = (model_override if model_override is not None else env_model).strip() or DEFAULT_MODELS[raw_provider]
    base_url = (
        base_url_override.strip()
        if base_url_override is not None and base_url_override.strip()
        else env_base_url
    )

    return LLMConfig(
        provider=raw_provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
    )


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove leading/trailing markdown code fences around JSON output."""
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json|JSON)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _find_balanced_json_substring(text: str) -> str | None:
    """Locate the first balanced JSON object `{...}` or array `[...]` in text."""
    for start_idx, char in enumerate(text):
        if char not in "{[":
            continue
        open_char = char
        close_char = "}" if char == "{" else "]"
        depth = 0
        in_string = False
        escaped = False

        for idx in range(start_idx, len(text)):
            ch = text[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_string:
                escaped = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == open_char:
                depth += 1
            elif ch == close_char:
                depth -= 1
                if depth == 0:
                    return text[start_idx : idx + 1]
    return None


def extract_json_payload(raw_text: str) -> Any:
    """Parse JSON cleanly from raw LLM output, tolerating markdown fences or stray prose."""
    if not raw_text or not raw_text.strip():
        raise json.JSONDecodeError("Empty response received from LLM.", "", 0)

    cleaned = _strip_markdown_fences(raw_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        candidate = _find_balanced_json_substring(cleaned)
        if candidate:
            return json.loads(candidate)
        raise


class LLMClient:
    """Unified client for generating validated structured JSON responses from LLMs."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._active_gemini_model = config.model
        if not is_api_key_configured(config):
            key_var = "GEMINI_API_KEY" if config.provider == "gemini" else "OPENAI_API_KEY"
            raise LLMConfigurationError(
                f"No valid API key configured for provider '{config.provider}'. "
                f"Please add your real {key_var} in the `.env` file or enter it in the sidebar."
            )

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        from google import genai
        from google.genai import types

        http_opts = types.HttpOptions(
            timeout=int(self.config.timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=1.0,
                max_delay=3.0,
            ),
        )
        client = genai.Client(api_key=self.config.api_key, http_options=http_opts)
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        models_to_try = [self._active_gemini_model]
        if self._active_gemini_model == "gemini-3.5-flash":
            models_to_try.append("gemini-3.5-flash-lite")

        last_exc: Exception | None = None
        for idx, model_name in enumerate(models_to_try):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                text = getattr(response, "text", None)
                if not text:
                    raise LLMAPIError(
                        "Gemini returned an empty response. Try again or inspect document content."
                    )
                self._active_gemini_model = model_name
                return text
            except LLMAPIError:
                raise
            except Exception as exc:
                last_exc = exc
                lowered = str(exc).lower()
                is_overloaded = "503" in lowered or "unavailable" in lowered or "high demand" in lowered
                if is_overloaded and idx < len(models_to_try) - 1:
                    continue
                raise LLMAPIError(self._format_api_error("Gemini", exc)) from exc

        assert last_exc is not None
        raise LLMAPIError(self._format_api_error("Gemini", last_exc)) from last_exc

    def _call_openai_family(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        from openai import OpenAI

        api_key = self.config.api_key or "ollama"
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.config.timeout_seconds,
        }
        if self.config.base_url:
            client_kwargs["base_url"] = self.config.base_url

        client = OpenAI(**client_kwargs)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        request_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        try:
            completion = client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            # Some OpenAI-compatible servers reject response_format=json_object; retry once without it
            if json_mode and "response_format" in str(exc).lower():
                request_kwargs.pop("response_format", None)
                try:
                    completion = client.chat.completions.create(**request_kwargs)
                except Exception as retry_exc:
                    raise LLMAPIError(
                        self._format_api_error(self.config.provider, retry_exc)
                    ) from retry_exc
            else:
                raise LLMAPIError(self._format_api_error(self.config.provider, exc)) from exc

        choices = getattr(completion, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise LLMAPIError(f"{self.config.provider} returned an empty completion.")
        return choices[0].message.content

    @staticmethod
    def _format_api_error(provider: str, exc: Exception) -> str:
        message = str(exc)
        lowered = message.lower()
        if "401" in lowered or "api key" in lowered or "unauthorized" in lowered or "invalid_api_key" in lowered:
            return (
                f"Authentication failed for {provider}. Please verify your API key in `.env` "
                "or the sidebar settings."
            )
        if "429" in lowered or "rate limit" in lowered or "quota" in lowered or "resource_exhausted" in lowered:
            return (
                f"{provider} rate limit or quota exceeded. Wait a moment and retry, "
                "or switch models/providers."
            )
        if "503" in lowered or "unavailable" in lowered or "high demand" in lowered or "overloaded" in lowered:
            return (
                f"{provider} is temporarily experiencing high demand (503). "
                "Please retry in a few seconds, or try a lighter model such as "
                "'gemini-3.5-flash-lite' in the sidebar."
            )
        if "404" in lowered or "not found" in lowered:
            return (
                f"Model '{provider}' endpoint or model name was not found. "
                "Check your model name in `.env` or sidebar settings."
            )
        return f"{provider} API error: {message}"

    def generate_raw(
        self,
        prompt: str,
        system_prompt: str = STUDY_AGENT_SYSTEM_PROMPT,
        temperature: float = 0.2,
        json_mode: bool = True,
        transient_retries: int | None = None,
    ) -> str:
        """Generate a raw text or JSON string from the configured LLM provider."""
        # google-genai handles HTTP retries internally via HttpRetryOptions
        retries = (
            (0 if self.config.provider == "gemini" else 1)
            if transient_retries is None
            else transient_retries
        )
        last_exc: LLMAPIError | None = None
        for attempt in range(retries + 1):
            try:
                if self.config.provider == "gemini":
                    return self._call_gemini(prompt, system_prompt, temperature, json_mode)
                return self._call_openai_family(prompt, system_prompt, temperature, json_mode)
            except LLMAPIError as exc:
                last_exc = exc
                lowered = str(exc).lower()
                is_transient = any(
                    marker in lowered
                    for marker in ("503", "high demand", "temporarily", "rate limit", "429", "timeout")
                )
                if is_transient and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def generate_structured(
        self,
        prompt: str,
        schema_model: Type[T],
        schema_description: str,
        system_prompt: str = STUDY_AGENT_SYSTEM_PROMPT,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> T:
        """Generate JSON from the LLM and validate it strictly against a Pydantic schema.

        Automatically retries with a targeted JSON repair prompt if parsing or
        schema validation fails.
        """
        current_prompt = prompt
        last_error: Exception | None = None
        last_raw = ""

        for attempt in range(max_retries + 1):
            last_raw = self.generate_raw(
                prompt=current_prompt,
                system_prompt=system_prompt,
                temperature=temperature if attempt == 0 else 0.1,
                json_mode=True,
            )
            try:
                parsed = extract_json_payload(last_raw)
                return schema_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                if attempt < max_retries:
                    current_prompt = build_json_repair_prompt(
                        raw_output=last_raw[:8000],
                        expected_schema_description=schema_description,
                        validation_error=str(exc),
                    )

        raise LLMResponseValidationError(
            f"The AI output failed JSON validation after {max_retries + 1} attempts: {last_error}"
        )
