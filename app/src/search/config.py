"""Настройки модуля «Поиск и ответы».

Все значения читаются из переменных окружения, поэтому смена LLM или внешнего
источника не требует правки кода. Ключи доступа задаются только через окружение.
"""

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_optional(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _env_list(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name) or ""
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(dict.fromkeys(items))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LLMSettings:
    """Подключение к LLM через OpenAI-совместимый API (Ollama, vLLM, LM Studio, OpenRouter и т. п.)."""

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3:8b"
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout: float = 120.0
    retries: int = 2
    json_mode: bool = True
    # Например "none" выключает размышления qwen3 в Ollama. Пусто — параметр не передаётся.
    reasoning_effort: str | None = None
    # Если задан список LLM_MODELS через запятую, запрос принимает только модели из него (+ LLM_MODEL).
    allowed_models: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> "LLMSettings":
        model = _env("LLM_MODEL", cls.model)
        allowed = _env_list("LLM_MODELS")
        if allowed and model not in allowed:
            allowed = (model, *allowed)
        return cls(
            base_url=_env("LLM_BASE_URL", cls.base_url).rstrip("/"),
            model=model,
            api_key=_env_optional("LLM_API_KEY"),
            temperature=_env_float("LLM_TEMPERATURE", cls.temperature),
            max_tokens=_env_int("LLM_MAX_TOKENS", cls.max_tokens),
            timeout=_env_float("LLM_TIMEOUT", cls.timeout),
            retries=_env_int("LLM_RETRIES", cls.retries),
            json_mode=_env_bool("LLM_JSON_MODE", cls.json_mode),
            reasoning_effort=_env_optional("LLM_REASONING_EFFORT"),
            allowed_models=allowed,
        )


@dataclass(frozen=True)
class WikipediaSettings:
    base_url: str = "https://ru.wikipedia.org"
    # Политика Wikimedia требует контакт (URL или email) в User-Agent, иначе ответ 403.
    user_agent: str = "mipt-rag/0.1 (https://github.com/mishasdk/mipt-rag)"
    timeout: float = 5.0
    retries: int = 1
    extract_chars: int = 1500

    @classmethod
    def from_env(cls) -> "WikipediaSettings":
        return cls(
            base_url=_env("WIKI_BASE_URL", cls.base_url).rstrip("/"),
            user_agent=_env("WIKI_USER_AGENT", cls.user_agent),
            timeout=_env_float("WIKI_TIMEOUT", cls.timeout),
            retries=_env_int("WIKI_RETRIES", cls.retries),
            extract_chars=_env_int("WIKI_EXTRACT_CHARS", cls.extract_chars),
        )


@dataclass(frozen=True)
class AgentSettings:
    local_top_k: int = 5
    external_top_k: int = 3
    max_fragment_chars: int = 2000
    rewrite_external_query: bool = True

    @classmethod
    def from_env(cls) -> "AgentSettings":
        return cls(
            local_top_k=_env_int("SEARCH_AGENT_LOCAL_TOP_K", cls.local_top_k),
            external_top_k=_env_int("SEARCH_AGENT_EXTERNAL_TOP_K", cls.external_top_k),
            max_fragment_chars=_env_int("SEARCH_AGENT_MAX_FRAGMENT_CHARS", cls.max_fragment_chars),
            rewrite_external_query=_env_bool(
                "SEARCH_AGENT_REWRITE_EXTERNAL_QUERY", cls.rewrite_external_query
            ),
        )
