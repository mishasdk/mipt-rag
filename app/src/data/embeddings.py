"""Эмбеддинги фрагментов и запроса.

В индекс и в векторный поиск передаётся search_text (название, раздел и текст),
не голый content. Для моделей E5 префиксы `passage: ` и `query: ` добавляются здесь.
"""

import logging
from collections.abc import Sequence
from time import perf_counter
from typing import Protocol

import httpx

from ..logger import elapsed_ms
from .config import IndexingSettings

logger = logging.getLogger(__name__)

_PASSAGE_PREFIX = "passage: "
_QUERY_PREFIX = "query: "
_API_TIMEOUT = 120.0


class EmbeddingError(RuntimeError):
    """Эмбеддинги недоступны или их размерность не равна EMBEDDING_DIM."""


class EmbeddingClient(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Возвращает вектор для каждого текста, в том же порядке."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Возвращает вектор поискового запроса."""
        ...


def needs_e5_prefix(model_name: str) -> bool:
    """Модели семейства E5 обучались с обязательными префиксами."""
    return "e5" in model_name.lower()


def build_embedder(settings: IndexingSettings | None = None) -> EmbeddingClient:
    """Собирает клиент по EMBEDDING_PROVIDER: `local` или `api`."""
    settings = IndexingSettings.from_env() if settings is None else settings
    provider = settings.embedding_provider.strip().lower()
    if provider == "local":
        return LocalSentenceTransformerEmbedder(settings)
    if provider == "api":
        return OpenAICompatibleEmbedder(settings)
    raise ValueError(f"Неизвестный EMBEDDING_PROVIDER: {settings.embedding_provider}")


class LocalSentenceTransformerEmbedder:
    """Локальная модель через sentence-transformers. По умолчанию multilingual-e5-base, 768."""

    def __init__(self, settings: IndexingSettings) -> None:
        self._model_name = settings.embedding_model
        self._dim = settings.embedding_dim
        self._batch_size = max(settings.embedding_batch_size, 1)
        self._e5 = needs_e5_prefix(self._model_name)
        self._model = None

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = [_with_prefix(text, _PASSAGE_PREFIX, enabled=self._e5) for text in texts]
        return self._encode(prepared)

    def embed_query(self, query: str) -> list[float]:
        prepared = _with_prefix(query, _QUERY_PREFIX, enabled=self._e5)
        return self._encode([prepared])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self._load().encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        rows = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
        if rows and not isinstance(rows[0], (list, tuple)):
            rows = [rows]
        return _check_dim(rows, self._dim)

    def _load(self):
        if self._model is None:
            started = perf_counter()
            logger.info("embeddings.loading", extra={"fields": {"dimension": self._dim}})
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device="cpu")
            logger.info("embeddings.ready", extra={"fields": {"duration_ms": elapsed_ms(started)}})
        return self._model


class OpenAICompatibleEmbedder:
    """POST {EMBEDDING_API_BASE}/embeddings. Ключ берётся только из окружения."""

    def __init__(self, settings: IndexingSettings, client: httpx.Client | None = None) -> None:
        base = settings.embedding_api_base.strip()
        if not base:
            raise ValueError("EMBEDDING_API_BASE пуст")
        self._model = settings.embedding_model
        self._dim = settings.embedding_dim
        self._batch_size = max(settings.embedding_batch_size, 1)
        self._e5 = needs_e5_prefix(self._model)
        self._url = base.rstrip("/") + "/embeddings"
        api_key = settings.embedding_api_key.strip()
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=_API_TIMEOUT)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = [_with_prefix(text, _PASSAGE_PREFIX, enabled=self._e5) for text in texts]
        return self._embed(prepared)

    def embed_query(self, query: str) -> list[float]:
        prepared = _with_prefix(query, _QUERY_PREFIX, enabled=self._e5)
        return self._embed([prepared])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._post(texts[start : start + self._batch_size]))
        return vectors

    def _post(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.post(
                self._url,
                json={"model": self._model, "input": list(texts)},
                headers=self._headers,
            )
            response.raise_for_status()
            data = response.json()["data"]
            ordered = sorted(data, key=lambda item: item["index"])
            vectors = [item["embedding"] for item in ordered]
        except httpx.HTTPStatusError as exc:
            snippet = exc.response.text.strip()[:300]
            detail = f": {snippet}" if snippet else ""
            raise EmbeddingError(
                f"Запрос эмбеддингов не выполнен (HTTP {exc.response.status_code}){detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Не удалось получить эмбеддинги: {exc}") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(f"Некорректный ответ эмбеддингов: {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Сервис вернул {len(vectors)} векторов вместо {len(texts)}"
            )
        return _check_dim(vectors, self._dim)


def _with_prefix(text: str, prefix: str, *, enabled: bool) -> str:
    if not enabled or text.startswith(prefix):
        return text
    return prefix + text


def _check_dim(vectors: Sequence[Sequence[float]], expected: int) -> list[list[float]]:
    rows = [[float(value) for value in vector] for vector in vectors]
    for row in rows:
        if len(row) != expected:
            raise EmbeddingError(
                f"Размерность эмбеддинга {len(row)} не равна EMBEDDING_DIM={expected}"
            )
    return rows
