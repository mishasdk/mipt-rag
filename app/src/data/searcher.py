"""Гибридный поиск: косинус pgvector и русский полнотекстовый индекс, слияние RRF."""

import logging
import re
from collections.abc import Sequence
from time import perf_counter

from psycopg_pool import ConnectionPool

from ..logger import elapsed_ms
from .config import IndexingSettings
from .contracts import DocumentLocation, Fragment
from .embeddings import EmbeddingClient

logger = logging.getLogger(__name__)

_FTS_CLEAN_RE = re.compile(r"[^\w\s-]", re.UNICODE)

_HYBRID_SQL = """
WITH dense AS (
    SELECT
        id,
        1 - (embedding <=> %(query_vec)s::vector) AS dense_score,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vec)s::vector) AS dense_rank
    FROM (
        SELECT id, embedding
        FROM chunks
        WHERE corpus_id = %(corpus_id)s
        ORDER BY embedding <=> %(query_vec)s::vector
        LIMIT %(candidates_k)s
    ) nearest
),
fts AS (
    SELECT
        id,
        ts_rank_cd(tsv, websearch_to_tsquery('russian', %(query_text)s)) AS fts_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('russian', %(query_text)s)) DESC
        ) AS fts_rank
    FROM (
        SELECT id, tsv
        FROM chunks
        WHERE corpus_id = %(corpus_id)s
          AND tsv @@ websearch_to_tsquery('russian', %(query_text)s)
        ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('russian', %(query_text)s)) DESC
        LIMIT %(candidates_k)s
    ) matched
),
combined AS (
    SELECT
        COALESCE(dense.id, fts.id) AS id,
        COALESCE(%(w_dense)s / (%(rrf_k)s + dense.dense_rank), 0.0)
        + COALESCE(%(w_fts)s / (%(rrf_k)s + fts.fts_rank), 0.0) AS rrf_score
    FROM dense
    FULL OUTER JOIN fts ON dense.id = fts.id
)
SELECT
    chunks.id,
    chunks.document_id,
    documents.filename,
    chunks.content,
    chunks.location,
    combined.rrf_score
FROM combined
JOIN chunks ON chunks.id = combined.id
JOIN documents ON documents.id = chunks.document_id
ORDER BY combined.rrf_score DESC, chunks.id
LIMIT %(limit)s
"""


class HybridSearcher:
    """FragmentIndex и RagRetriever по одному корпусу."""

    def __init__(
        self,
        pool: ConnectionPool,
        embedder: EmbeddingClient,
        settings: IndexingSettings,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._settings = settings

    def search(self, corpus_id: str, query: str, *, limit: int) -> Sequence[Fragment]:
        started = perf_counter()
        if limit <= 0 or not query.strip():
            return []
        query_text = _fts_query(query)
        if not query_text:
            return []
        vector = self._embedder.embed_query(query)
        embedding_ms = elapsed_ms(started)
        with self._pool.connection() as conn:
            rows = conn.execute(
                _HYBRID_SQL,
                {
                    "corpus_id": corpus_id,
                    "query_vec": vector,
                    "query_text": query_text,
                    "candidates_k": self._settings.search_candidates_k,
                    "rrf_k": self._settings.hybrid_rrf_k,
                    "w_dense": self._settings.hybrid_dense_weight,
                    "w_fts": self._settings.hybrid_fts_weight,
                    "limit": limit,
                },
            ).fetchall()
        logger.info("rag.hybrid", extra={"fields": {
            "corpus_id": corpus_id, "fragments": len(rows), "limit": limit,
            "embedding_ms": embedding_ms, "duration_ms": elapsed_ms(started),
        }})
        return [_fragment(corpus_id, row) for row in rows]

    def retrieve(
        self, corpus_id: str, query: str, *, limit: int | None = None
    ) -> Sequence[Fragment]:
        if limit is None:
            limit = self._settings.search_top_k
        return self.search(corpus_id, query, limit=limit)


def _fts_query(query: str) -> str:
    """Убирает кавычки и скобки, чтобы полнотекстовый разбор не падал."""
    return " ".join(_FTS_CLEAN_RE.sub(" ", query).split())


def _fragment(corpus_id: str, row: tuple) -> Fragment:
    location = row[4] if isinstance(row[4], dict) else {}
    return Fragment(
        id=row[0],
        text=row[3],
        source=DocumentLocation(
            corpus_id=corpus_id,
            document_id=row[1],
            filename=row[2],
            locator=_locator(location),
        ),
        score=float(row[5]),
    )


def _locator(location: dict) -> str:
    section = location.get("section") or "Общие сведения"
    start = location.get("paragraph_start")
    end = location.get("paragraph_end")
    locator = f"{section}, абз. {start}–{end}"
    page = location.get("page")
    if page is not None:
        locator = f"{locator}, стр. {page}"
    return locator
