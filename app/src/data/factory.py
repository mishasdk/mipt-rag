"""Сборка хранилища, гибридного поиска и BM25 по чанкам базы."""

from .bm25_db import DbBm25Index
from .config import IndexingSettings
from .contracts import DataComponents
from .db import create_pool, init_schema
from .embeddings import EmbeddingClient, build_embedder
from .searcher import HybridSearcher
from .storage import CorpusStore


def build_data_components(
    settings: IndexingSettings | None = None,
    embedder: EmbeddingClient | None = None,
) -> DataComponents:
    """Поднимает пул, схему и индексы. Модель эмбеддингов грузится при первой индексации."""
    settings = IndexingSettings.from_env() if settings is None else settings
    pool = create_pool(settings.database_url)
    init_schema(pool, settings.embedding_dim)
    if embedder is None:
        embedder = build_embedder(settings)
    baseline = DbBm25Index(pool)
    store = CorpusStore(
        pool,
        embedder,
        settings,
        on_corpus_changed=baseline.rebuild,
    )
    return DataComponents(
        corpora=store,
        indexer=store,
        fragments=HybridSearcher(pool, embedder, settings),
        baseline=baseline,
    )
