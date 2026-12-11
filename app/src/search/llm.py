"""Клиент LLM с OpenAI-совместимым API (`POST {base_url}/chat/completions`)."""

import logging
from collections.abc import Sequence
from typing import Protocol, TypedDict

import httpx

from .config import LLMSettings

logger = logging.getLogger(__name__)


class ChatMessage(TypedDict):
    role: str
    content: str


class LLMError(RuntimeError):
    """LLM недоступна или вернула некорректный ответ."""


class LLMClient(Protocol):
    def complete(self, messages: Sequence[ChatMessage], *, json_output: bool = False) -> str:
        """Возвращает текст ответа модели."""
        ...


class OpenAICompatibleLLM:
    def __init__(self, settings: LLMSettings, client: httpx.Client | None = None) -> None:
        self._settings = settings
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self._client = client or httpx.Client(timeout=settings.timeout, headers=headers)

    def complete(self, messages: Sequence[ChatMessage], *, json_output: bool = False) -> str:
        payload: dict = {
            "model": self._settings.model,
            "messages": list(messages),
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
        }
        if self._settings.reasoning_effort:
            payload["reasoning_effort"] = self._settings.reasoning_effort
        if json_output and self._settings.json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = self._client.post(
                f"{self._settings.base_url}/chat/completions", json=payload
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if not isinstance(content, str):
            raise LLMError("LLM returned empty content")
        return content
