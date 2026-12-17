"""BM25 по чанкам PostgreSQL.

Алгоритм тот же, что у файлового `Bm25Index`: `BM25Okapi`, `k1=1.5`, `b=0.75`,
леммы `pymorphy3`, токены от 3 символов. Второй чанкер не используется.
"""

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from psycopg_pool import ConnectionPool
from rank_bm25 import BM25Okapi

from ..logger import elapsed_ms
from .baseline import tokenize
from .contracts import DocumentLocation, Fragment

logger = logging.getLogger(__name__)

_K1 = 1.5
_B = 0.75

_LOAD_SQL = """
SELECT
    chunks.id,
    chunks.document_id,
    documents.filename,
    chunks.content,
    chunks.search_text,
    chunks.location
FROM chunks
JOIN documents ON documents.id = chunks.document_id
WHERE chunks.corpus_id = %s
ORDER BY documents.filename, chunks.chunk_index, chunks.id
"""


@dataclass(frozen=True)
class _Chunk:
    id: str
    document_id: str
    filename: str
    content: str
    location: dict


@dataclass(frozen=True)
class _Ready:
    bm25: BM25Okapi | None
    chunks: tuple[_Chunk, ...]


class DbBm25Index:
    """Лексический индекс по `search_text` чанков одного корпуса."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self._guard = threading.Lock()
        self._generation: dict[str, int] = {}
        self._cache: dict[str, tuple[int, _Ready]] = {}

    def rebuild(self, corpus_id: str) -> None:
        """Сбрасывает индекс корпуса. Следующий поиск читает чанки заново."""
        with self._guard:
            self._generation[corpus_id] = self._generation.get(corpus_id, 0) + 1
            self._cache.pop(corpus_id, None)

    def search(self, corpus_id: str, query: str, *, limit: int) -> Sequence[Fragment]:
        started = perf_counter()
        if limit <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        ready = self._ready(corpus_id)
        scores = ready.bm25.get_scores(query_tokens) if ready.bm25 is not None else []
        ranked = sorted(
            (
                (float(score), index)
                for index, score in enumerate(scores)
                if float(score) > 0
            ),
            key=lambda item: (-item[0], item[1]),
        )
        logger.info("rag.bm25", extra={"fields": {
            "corpus_id": corpus_id, "fragments": min(len(ranked), limit), "limit": limit,
            "duration_ms": elapsed_ms(started),
        }})
        return [
            _fragment(corpus_id, ready.chunks[index], score)
            for score, index in ranked[:limit]
        ]

    def _ready(self, corpus_id: str) -> _Ready:
        while True:
            with self._guard:
                generation = self._generation.get(corpus_id, 0)
                cached = self._cache.get(corpus_id)
                if cached is not None and cached[0] == generation:
                    return cached[1]
            loaded = self._load(corpus_id)
            with self._guard:
                if self._generation.get(corpus_id, 0) == generation:
                    self._cache[corpus_id] = (generation, loaded)
                    return loaded

    def _load(self, corpus_id: str) -> _Ready:
        with self._pool.connection() as conn:
            rows = conn.execute(_LOAD_SQL, (corpus_id,)).fetchall()
        chunks = tuple(
            _Chunk(
                id=row[0],
                document_id=row[1],
                filename=row[2],
                content=row[3],
                location=row[5] if isinstance(row[5], dict) else {},
            )
            for row in rows
        )
        tokenized = [tokenize(row[4]) for row in rows]
        bm25 = BM25Okapi(tokenized, k1=_K1, b=_B) if any(tokenized) else None
        return _Ready(bm25, chunks)


def _fragment(corpus_id: str, chunk: _Chunk, score: float) -> Fragment:
    return Fragment(
        id=chunk.id,
        text=chunk.content,
        source=DocumentLocation(
            corpus_id=corpus_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            locator=_locator(chunk.location),
        ),
        score=score,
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
