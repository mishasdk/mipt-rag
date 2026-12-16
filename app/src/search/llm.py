"""Клиент LLM с OpenAI-совместимым API (`POST {base_url}/chat/completions`)."""

import logging
import time
from collections.abc import Sequence
from typing import Protocol, TypedDict

import httpx

from ..logger import elapsed_ms
from .config import LLMSettings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRY_DELAY = 10.0


class ChatMessage(TypedDict):
    role: str
    content: str


class LLMError(RuntimeError):
    """LLM недоступна или вернула некорректный ответ."""

    def __init__(self, message: str, *, provider_body: str = "") -> None:
        self.public_detail = message
        super().__init__(f"{message} — {provider_body}" if provider_body else message)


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
    if isinstance(raw_content, str) and raw_content.strip():
        return raw_content
    if isinstance(raw_content, list):
        parts = [
            part["text"]
            for part in raw_content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if any(part.strip() for part in parts):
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
        logger.info("llm.started", extra={"fields": {"model": selected_model, "json_output": json_output}})
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            fields = {"model": selected_model, "attempt": attempt, "max_attempts": attempts}
            try:
                response = self._client.post(f"{self._base_url}/chat/completions", json=payload)
                fields["provider_status"] = response.status_code
                response.raise_for_status()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                fields.update(error_type=type(exc).__name__, duration_ms=elapsed_ms(started))
                failed = exc.response if isinstance(exc, httpx.HTTPStatusError) else None
                if attempt < attempts and (failed is None or failed.status_code in _RETRYABLE_STATUS):
                    delay = _retry_delay(failed, attempt - 1)
                    logger.warning("llm.retry", extra={"fields": {**fields, "delay_s": delay}})
                    time.sleep(delay)
                    continue
                logger.error("llm.failed", extra={"fields": fields})
                if failed is not None:
                    snippet = failed.text.strip()[:300]
                    raise LLMError(
                        f"LLM request failed (HTTP {failed.status_code})", provider_body=snippet
                    ) from exc
                raise LLMError(f"LLM request failed after {attempts} attempts") from exc

            fields["duration_ms"] = elapsed_ms(started)
            try:
                data = response.json()
                usage = data.get("usage")
                if isinstance(usage, dict):
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(usage.get(key), int):
                            fields[key] = usage[key]
                choice = data["choices"][0]
                reason = choice.get("finish_reason")
                fields["finish_reason"] = reason if reason in (
                    None, "stop", "length", "tool_calls", "content_filter", "error", "function_call",
                ) else "other"
                content = _extract_content(choice["message"].get("content"))
            except LLMError:
                logger.error("llm.empty_content", extra={"fields": fields})
                raise
            except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
                logger.error("llm.invalid_response", extra={"fields": fields})
                raise LLMError("LLM response parse failed") from exc
            logger.info("llm.completed", extra={"fields": fields})
            return content
