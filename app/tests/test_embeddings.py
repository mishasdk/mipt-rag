"""Эмбеддинги: префиксы E5, размерность и OpenAI-совместимый API."""

import json

import httpx
import pytest

from src.data.config import IndexingSettings
from src.data.embeddings import (
    EmbeddingError,
    LocalSentenceTransformerEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
)


class _FakeModel:
    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.seen: list[list[str]] = []
        self.kwargs: dict = {}

    def encode(self, texts, **kwargs):
        self.seen.append(list(texts))
        self.kwargs = kwargs
        return [[0.1] * self.dim for _ in texts]


def _settings(**overrides) -> IndexingSettings:
    values = dict(
        embedding_provider="local",
        embedding_model="intfloat/multilingual-e5-base",
        embedding_dim=4,
        embedding_batch_size=2,
        embedding_api_base="https://embed.example/v1",
        embedding_api_key="secret-key",
    )
    values.update(overrides)
    return IndexingSettings(**values)


def test_e5_adds_passage_and_query_prefixes():
    model = _FakeModel()
    embedder = LocalSentenceTransformerEmbedder(_settings())
    embedder._model = model

    documents = embedder.embed_documents(["оплата труда", "passage: уже с префиксом"])
    query = embedder.embed_query("когда зарплата")

    assert documents == [[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]]
    assert query == [0.1, 0.1, 0.1, 0.1]
    assert model.seen == [
        ["passage: оплата труда", "passage: уже с префиксом"],
        ["query: когда зарплата"],
    ]
    assert model.kwargs["normalize_embeddings"] is True
    assert model.kwargs["batch_size"] == 2
    assert model.kwargs["show_progress_bar"] is False


def test_non_e5_model_keeps_text_unchanged():
    model = _FakeModel()
    embedder = LocalSentenceTransformerEmbedder(
        _settings(embedding_model="BAAI/bge-m3", embedding_dim=4)
    )
    embedder._model = model

    embedder.embed_documents(["положение"])
    embedder.embed_query("отпуск")

    assert model.seen == [["положение"], ["отпуск"]]


def test_empty_documents_do_not_load_the_model():
    embedder = LocalSentenceTransformerEmbedder(_settings())
    assert embedder.embed_documents([]) == []
    assert embedder._model is None


def test_local_embedder_rejects_wrong_dimension():
    embedder = LocalSentenceTransformerEmbedder(_settings(embedding_dim=4))
    embedder._model = _FakeModel(dim=3)
    with pytest.raises(EmbeddingError, match="EMBEDDING_DIM=4"):
        embedder.embed_documents(["текст"])


def _api(handler, **overrides) -> OpenAICompatibleEmbedder:
    settings = _settings(embedding_provider="api", **overrides)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleEmbedder(settings, client=client)


def test_api_sends_prefixed_batch_and_sorts_by_index():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "body": body,
            }
        )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2, 0.2, 0.2, 0.2]},
                    {"index": 0, "embedding": [0.1, 0.1, 0.1, 0.1]},
                ]
            },
        )

    embedder = _api(handler)
    vectors = embedder.embed_documents(["первый", "второй"])

    assert vectors == [[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]]
    assert captured[0]["url"] == "https://embed.example/v1/embeddings"
    assert captured[0]["auth"] == "Bearer secret-key"
    assert captured[0]["body"] == {
        "model": "intfloat/multilingual-e5-base",
        "input": ["passage: первый", "passage: второй"],
    }


def test_api_query_prefix_and_batches():
    inputs = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs.append(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(index), 0.0, 0.0, 0.0]}
                    for index, _ in enumerate(body["input"])
                ]
            },
        )

    embedder = _api(handler, embedding_batch_size=2)
    query = embedder.embed_query("вопрос")
    documents = embedder.embed_documents(["а", "б", "в"])

    assert query == [0.0, 0.0, 0.0, 0.0]
    assert documents == [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert inputs == [
        ["query: вопрос"],
        ["passage: а", "passage: б"],
        ["passage: в"],
    ]


def test_api_surfaces_http_error_without_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text='{"error": "invalid api key"}')

    embedder = _api(handler)
    with pytest.raises(EmbeddingError, match="HTTP 401") as caught:
        embedder.embed_query("вопрос")
    assert "secret-key" not in str(caught.value)


def test_api_requires_base_url():
    with pytest.raises(ValueError, match="EMBEDDING_API_BASE"):
        OpenAICompatibleEmbedder(_settings(embedding_api_base=""))


def test_build_embedder_selects_provider():
    assert isinstance(build_embedder(_settings(embedding_provider="local")), LocalSentenceTransformerEmbedder)
    assert isinstance(
        build_embedder(_settings(embedding_provider="api")),
        OpenAICompatibleEmbedder,
    )
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        build_embedder(_settings(embedding_provider="qdrant"))
