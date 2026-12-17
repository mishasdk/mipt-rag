"""Тесты OpenAI-совместимого LLM-клиента и конфигурации для внешних моделей."""

import json

import httpx
import pytest

from src.search.config import LLMSettings
from src.search.llm import InvalidModelError, LLMError, OpenAICompatibleLLM


def _llm_with_transport(handler, **overrides) -> OpenAICompatibleLLM:
    settings = LLMSettings(
        base_url=overrides.pop("base_url", "https://openrouter.ai/api/v1/"),
        model=overrides.pop("model", "qwen/qwen3-8b"),
        api_key=overrides.pop("api_key", "  sk-test-key  "),
        retries=overrides.pop("retries", 2),
        **overrides,
    )
    api_key = settings.api_key.strip() if settings.api_key else None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.Client(transport=httpx.MockTransport(handler), headers=headers)
    return OpenAICompatibleLLM(settings, client=client)


def test_external_llm_sends_bearer_and_json_mode():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answerable": false, "claims": []}'}}]},
        )

    llm = _llm_with_transport(handler)
    text = llm.complete([{"role": "user", "content": "hi"}], json_output=True)

    assert text == '{"answerable": false, "claims": []}'
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-key"
    assert captured["body"]["model"] == "qwen/qwen3-8b"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in captured["body"]


def test_external_llm_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setattr("src.search.llm.time.sleep", lambda _: None)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )

    llm = _llm_with_transport(handler, retries=2)
    assert llm.complete([{"role": "user", "content": "hi"}]) == "ok"
    assert calls == 2


def test_external_llm_surfaces_http_error_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text='{"error": "invalid api key"}')

    llm = _llm_with_transport(handler, retries=2)
    with pytest.raises(LLMError, match="HTTP 401.*invalid api key"):
        llm.complete([{"role": "user", "content": "hi"}])


def test_external_llm_supports_content_parts_list():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": [{"type": "text", "text": "часть 1 "}, {"type": "text", "text": "часть 2"}]}}
                ]
            },
        )

    llm = _llm_with_transport(handler)
    assert llm.complete([{"role": "user", "content": "hi"}]) == "часть 1 часть 2"


def test_llm_settings_from_env_strips_whitespace(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", " https://api.openai.com/v1/ ")
    monkeypatch.setenv("LLM_MODEL", " gpt-4o-mini ")
    monkeypatch.setenv("LLM_API_KEY", "  sk-live-123  ")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "   ")
    monkeypatch.setenv("LLM_RETRIES", "3")

    settings = LLMSettings.from_env()
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.model == "gpt-4o-mini"
    assert settings.api_key == "sk-live-123"
    assert settings.reasoning_effort is None
    assert settings.retries == 3


def test_external_llm_overrides_model_and_checks_allowlist(monkeypatch):
    seen_models = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_models.append(json.loads(request.content.decode("utf-8"))["model"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    llm = _llm_with_transport(
        handler,
        model="openai/gpt-4o-mini",
        allowed_models=("openai/gpt-4o-mini", "google/gemini-2.5-flash"),
    )
    assert llm.complete([{"role": "user", "content": "hi"}], model="google/gemini-2.5-flash") == "ok"
    assert seen_models == ["google/gemini-2.5-flash"]

    with pytest.raises(InvalidModelError, match="unknown/model"):
        llm.complete([{"role": "user", "content": "hi"}], model="unknown/model")

    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("LLM_MODELS", "google/gemini-2.5-flash, qwen/qwen3-8b, google/gemini-2.5-flash")
    parsed = LLMSettings.from_env()
    assert parsed.allowed_models == (
        "openai/gpt-4o-mini",
        "google/gemini-2.5-flash",
        "qwen/qwen3-8b",
    )
