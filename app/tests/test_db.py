"""Настройки индексации и схема PostgreSQL."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "app"))

from src.data.config import IndexingSettings  # noqa: E402
from src.data.db import create_pool, init_schema  # noqa: E402


def test_database_url_expands_placeholders(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FASTAPI_ENV", "development")
    monkeypatch.setenv("POSTGRES_PORT", "15432")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://postgres:secret@localhost:${POSTGRES_PORT:-5432}/rag_${FASTAPI_ENV}",
    )
    settings = IndexingSettings.from_env()
    assert settings.database_url == "postgresql://postgres:secret@localhost:15432/rag_development"


def test_settings_follow_env_and_keep_chunk_defaults(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHUNK_SIZE", "1000")
    monkeypatch.setenv("CHUNK_OVERLAP", "180")
    monkeypatch.setenv("MIN_CHUNK_SIZE", "80")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    monkeypatch.setenv("SUPPORTED_EXTENSIONS", ".docx,.pdf,.txt,.md")
    monkeypatch.setenv("SEARCH_TOP_K", "5")
    monkeypatch.setenv("HYBRID_RRF_K", "60")
    settings = IndexingSettings.from_env()
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 180
    assert settings.min_chunk_size == 80
    assert settings.embedding_dim == 768
    assert settings.extensions_set == {".docx", ".pdf", ".txt", ".md"}
    assert settings.search_top_k == 5
    assert settings.hybrid_rrf_k == 60


def test_init_schema_rejects_non_positive_dimension():
    with pytest.raises(ValueError):
        init_schema(None, 0)  # type: ignore[arg-type]


def test_init_schema_creates_tables():
    settings = IndexingSettings.from_env()
    try:
        pool = create_pool(settings.database_url)
    except Exception as exc:
        pytest.skip(f"PostgreSQL недоступен: {exc}")
    try:
        init_schema(pool, settings.embedding_dim)
        init_schema(pool, settings.embedding_dim)
        with pool.connection() as conn:
            tables = conn.execute(
                """
                SELECT c.relname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public'
                  AND c.relkind = 'r'
                  AND c.relname IN ('corpora', 'documents', 'chunks', 'ingestion_runs')
                ORDER BY c.relname
                """
            ).fetchall()
            embedding = conn.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                WHERE c.relname = 'chunks' AND a.attname = 'embedding'
                """
            ).fetchone()
            indexes = conn.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND indexname IN ('idx_chunks_tsv', 'idx_chunks_embedding_hnsw')
                ORDER BY indexname
                """
            ).fetchall()
        assert [row[0] for row in tables] == [
            "chunks",
            "corpora",
            "documents",
            "ingestion_runs",
        ]
        assert embedding is not None
        assert embedding[0] == f"vector({settings.embedding_dim})"
        assert [row[0] for row in indexes] == [
            "idx_chunks_embedding_hnsw",
            "idx_chunks_tsv",
        ]
    finally:
        pool.close()
