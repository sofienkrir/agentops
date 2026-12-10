"""OpenAI-compatible chat-completions provider (Groq, Ollama, LM Studio, OpenRouter, ...).

Calls `POST {base_url}/chat/completions` with JSON mode, parses the reply as a
JSON object, and retries transient failures (timeouts, 429, 5xx) with backoff.
Some local servers reject `response_format`; the provider then retries once
without it and still parses the JSON from the reply.

Only the final message content is used. Any separate "reasoning" field some
models return is ignored and never stored or displayed.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx

from app.core.errors import ProviderError
from app.providers.base import LLMProvider, LLMResult, ProviderInfo

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def _retry_after_seconds(response: httpx.Response, cap: float = 30.0) -> float | None:
    """Seconds the server asks us to wait (Retry-After header), capped."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, min(cap, float(value)))
    except ValueError:
        return None


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ProviderError("The model did not return JSON.") from None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ProviderError(f"The model returned malformed JSON ({exc.msg}).") from exc
    if not isinstance(data, dict):
        raise ProviderError("The model returned JSON that is not an object.")
    return data


class OpenAICompatibleProvider(LLMProvider):
    is_demo = False

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None,
        temperature: float = 0.1,
        timeout: float = 60.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        # Optional request fields some servers support (e.g. reasoning_effort). Dropped
        # automatically if the server rejects them.
        self._extra = dict(extra_body or {})
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_retries = max_retries
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=timeout, transport=transport
        )
        self._json_mode = True

    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name=self.name, model=self.model, is_demo=False, base_url=self.base_url,
            status="ready", message=f"LLM provider '{self.name}' with model '{self.model}'.",
        )

    def _payload(self, system: str, user: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self._json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self._extra)
        return payload

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        attempts = 0
        last_error = "unknown error"
        started = time.perf_counter()
        while attempts <= self.max_retries:
            attempts += 1
            try:
                response = self._client.post("/chat/completions", json=self._payload(system, user))
            except httpx.TimeoutException:
                last_error = "request timed out"
            except httpx.HTTPError as exc:
                last_error = f"network error ({exc.__class__.__name__})"
            else:
                if response.status_code == 400 and self._json_mode and "response_format" in response.text:
                    self._json_mode = False  # server does not support JSON mode
                    continue
                if response.status_code == 400 and any(k in response.text for k in self._extra):
                    logger.warning("Server rejected optional fields %s; retrying without them",
                                   sorted(self._extra))
                    self._extra = {}
                    continue
                if response.status_code in (401, 403):
                    raise ProviderError(
                        f"The LLM provider rejected the API key (HTTP {response.status_code}).")
                if response.status_code == 400 and "json_validate_failed" in response.text:
                    # Groq: the model's output was not valid JSON. A new attempt usually works.
                    last_error = "the model returned invalid JSON (json_validate_failed)"
                elif response.status_code == 429 or response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}"
                    if response.status_code == 429:
                        last_error += " (rate limit)"
                        retry_after = _retry_after_seconds(response)
                        if retry_after is not None and attempts <= self.max_retries:
                            time.sleep(retry_after)
                            continue
                elif response.status_code >= 400:
                    raise ProviderError(
                        f"The LLM provider returned HTTP {response.status_code}.",
                        details={"body": response.text[:300]},
                    )
                else:
                    body = response.json()
                    try:
                        content = body["choices"][0]["message"]["content"] or ""
                    except (KeyError, IndexError, TypeError) as exc:
                        raise ProviderError("Unexpected response shape from the provider.") from exc
                    try:
                        data = parse_json_object(content)
                    except ProviderError as exc:
                        last_error = exc.message
                        logger.warning("%s: invalid JSON from model (attempt %d)", purpose, attempts)
                        continue
                    return LLMResult(
                        data=data,
                        model=body.get("model", self.model),
                        latency_ms=(time.perf_counter() - started) * 1000,
                        usage=body.get("usage") or {},
                        attempts=attempts,
                    )
            if attempts <= self.max_retries:
                time.sleep(min(8.0, 0.5 * 2 ** (attempts - 1)))
        raise ProviderError(
            f"The LLM call for '{purpose}' failed after {attempts} attempt(s): {last_error}."
        )
