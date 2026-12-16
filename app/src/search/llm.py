"""Клиент LLM с OpenAI-совместимым API (`POST {base_url}/chat/completions`)."""

import logging
import time
from collections.abc import Sequence
from typing import Protocol, TypedDict

import httpx

from .config import LLMSettings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRY_DELAY = 10.0


class ChatMessage(TypedDict):
    role: str
    content: str


class LLMError(RuntimeError):
    """LLM недоступна или вернула некорректный ответ."""


class InvalidModelError(ValueError):
    """Запрошенная модель не входит в разрешённый список `LLM_MODELS`."""

    def __init__(self, model: str, allowed: Sequence[str]) -> None:
        self.model = model
        self.allowed = tuple(allowed)
        super().__init__(
            f"Модель {model!r} не разрешена. Доступны: {', '.join(self.allowed)}"
        )


class LLMClient(Protocol):
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_output: bool = False,
        model: str | None = None,
    ) -> str:
        """Возвращает текст ответа модели."""
        ...


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        header = response.headers.get("Retry-After")
        if header:
            try:
                return min(max(float(header), 0.0), _MAX_RETRY_DELAY)
            except ValueError:
                pass
    return min(1.0 * (attempt + 1), _MAX_RETRY_DELAY)


def _extract_content(raw_content: object) -> str:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = [
            part["text"]
            for part in raw_content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if parts:
            return "".join(parts)
    raise LLMError("LLM returned empty content")


class OpenAICompatibleLLM:
    def __init__(self, settings: LLMSettings, client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._base_url = settings.base_url.rstrip("/")
        api_key = settings.api_key.strip() if settings.api_key else None
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=settings.timeout, headers=headers)

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_output: bool = False,
        model: str | None = None,
    ) -> str:
        selected_model = (model or "").strip() or self._settings.model
        if self._settings.allowed_models and selected_model not in self._settings.allowed_models:
            raise InvalidModelError(selected_model, self._settings.allowed_models)

        payload: dict = {
            "model": selected_model,
            "messages": list(messages),
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
        }
        if self._settings.reasoning_effort:
            payload["reasoning_effort"] = self._settings.reasoning_effort
        if json_output and self._settings.json_mode:
            payload["response_format"] = {"type": "json_object"}

        attempts = max(self._settings.retries, 0) + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                response = self._client.post(f"{self._base_url}/chat/completions", json=payload)
                if response.status_code in _RETRYABLE_STATUS and attempt + 1 < attempts:
                    last_error = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}", request=response.request, response=response
                    )
                    delay = _retry_delay(response, attempt)
                    logger.warning(
                        "LLM returned HTTP %s, retrying in %.1fs (%d/%d)",
                        response.status_code,
                        delay,
                        attempt + 1,
                        attempts,
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                return _extract_content(content)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    delay = _retry_delay(None, attempt)
                    logger.warning(
                        "LLM transport error (%s), retrying in %.1fs (%d/%d)",
                        exc,
                        delay,
                        attempt + 1,
                        attempts,
                    )
                    time.sleep(delay)
            except httpx.HTTPStatusError as exc:
                snippet = exc.response.text.strip()[:300]
                detail = f" — {snippet}" if snippet else ""
                raise LLMError(
                    f"LLM request failed (HTTP {exc.response.status_code}){detail}"
                ) from exc
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMError(f"LLM response parse failed: {exc}") from exc

        raise LLMError(f"LLM request failed after {attempts} attempts: {last_error}") from last_error
