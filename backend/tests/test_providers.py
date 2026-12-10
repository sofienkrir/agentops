import json

import httpx
import pytest

from app.core.config import Settings
from app.core.errors import ProviderError
from app.providers.demo import DemoProvider
from app.providers.factory import build_provider
from app.providers.openai_compatible import OpenAICompatibleProvider, parse_json_object


def reply(content: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"model": "test-model", "usage": {"total_tokens": 5},
                                        "choices": [{"message": {"content": content}}]})


def provider(handler, retries=2) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(name="test", base_url="http://llm.local/v1", model="m",
                                    api_key="secret", max_retries=retries,
                                    transport=httpx.MockTransport(handler))


def test_factory_falls_back_to_demo_without_key_or_url():
    assert build_provider(Settings(llm_provider="demo")).is_demo
    groq = build_provider(Settings(llm_provider="groq", llm_api_key=""))
    assert groq.is_demo and groq.info().status == "demo_fallback"
    compat = build_provider(Settings(llm_provider="openai_compatible", llm_base_url=None))
    assert compat.is_demo
    real = build_provider(Settings(llm_provider="groq", llm_api_key="gsk_test"))
    assert not real.is_demo and real.base_url.startswith("https://api.groq.com")
    local = build_provider(Settings(llm_provider="openai_compatible",
                                    llm_base_url="http://localhost:11434/v1", llm_model="qwen3"))
    assert not local.is_demo and local.info().model == "qwen3"


def test_demo_provider_never_pretends_to_generate():
    with pytest.raises(ProviderError):
        DemoProvider().complete_json("s", "u", purpose="x")


def test_successful_json_call_sends_auth_and_json_mode():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return reply('{"objective": "x"}')

    result = provider(handler).complete_json("system", "user", purpose="t")
    assert result.data == {"objective": "x"}
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["response_format"] == {"type": "json_object"}


def test_fenced_json_is_parsed():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Here you go: {"a": 2} thanks') == {"a": 2}
    with pytest.raises(ProviderError):
        parse_json_object("no json at all")


def test_retries_rate_limits_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={}) if calls["n"] < 2 else reply('{"ok": true}')

    result = provider(handler).complete_json("s", "u", purpose="t")
    assert result.data == {"ok": True} and result.attempts == 2


def test_auth_error_is_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(ProviderError, match="API key"):
        provider(handler).complete_json("s", "u", purpose="t")
    assert calls["n"] == 1


def test_invalid_json_exhausts_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    with pytest.raises(ProviderError, match="failed after 3"):
        provider(lambda r: reply("not json")).complete_json("s", "u", purpose="t")


def test_server_without_json_mode_is_retried_without_it():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, text="response_format is not supported")
        return reply('{"fine": 1}')

    assert provider(handler).complete_json("s", "u", purpose="t").data == {"fine": 1}
    assert "response_format" not in bodies[-1]


def test_groq_json_validate_failed_is_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(400, json={"error": {"code": "json_validate_failed",
                                                       "message": "Failed to generate JSON."}})
        return reply('{"ok": true}')

    result = provider(handler).complete_json("s", "u", purpose="report_narrative")
    assert result.data == {"ok": True} and result.attempts == 2


def test_rate_limit_waits_for_retry_after(monkeypatch):
    waits = []
    monkeypatch.setattr("app.providers.openai_compatible.time.sleep", waits.append)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={"error": "rate limited"})
        return reply('{"ok": true}')

    assert provider(handler).complete_json("s", "u", purpose="x").data == {"ok": True}
    assert waits == [7.0]


def test_groq_gpt_oss_uses_low_reasoning_effort_and_drops_rejected_fields():
    groq = build_provider(Settings(llm_provider="groq", llm_api_key="gsk_test", llm_model="openai/gpt-oss-120b"))
    assert groq._extra == {"reasoning_effort": "low", "include_reasoning": False}
    other = build_provider(Settings(llm_provider="groq", llm_api_key="gsk_test", llm_model="llama-3.3-70b"))
    assert other._extra == {}

    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": {"message": "unknown field reasoning_effort"}})
        return reply('{"ok": true}')

    p = OpenAICompatibleProvider(name="t", base_url="http://llm.local/v1", model="m", api_key=None,
                                 extra_body={"reasoning_effort": "low"}, transport=httpx.MockTransport(handler))
    assert p.complete_json("s", "u", purpose="x").data == {"ok": True}
    assert "reasoning_effort" in bodies[0] and "reasoning_effort" not in bodies[1]
