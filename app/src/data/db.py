"""Пул соединений PostgreSQL и создание схемы pgvector."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg import ClientCursor
from psycopg_pool import ConnectionPool

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def create_pool(database_url: str, *, min_size: int = 1, max_size: int = 10) -> ConnectionPool:
    """Открывает пул. На каждом новом соединении регистрируется тип vector."""
    _ensure_vector(database_url)
    return ConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        configure=register_vector,
        open=True,
    )


def init_schema(pool: ConnectionPool, embedding_dim: int) -> None:
    """Создаёт таблицы и индексы. Повторный вызов безопасен, пока размерность не менялась."""
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError(f"EMBEDDING_DIM должен быть положительным целым, получено {embedding_dim!r}")
    ddl = _SCHEMA_PATH.read_text(encoding="utf-8").replace("{EMBEDDING_DIM}", str(embedding_dim))
    with pool.connection() as conn:
        with ClientCursor(conn) as cur:
            cur.execute(ddl)
        conn.commit()


def _ensure_vector(database_url: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
