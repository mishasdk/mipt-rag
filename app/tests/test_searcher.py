"""Гибридный поиск: свой корпус, RRF и формат ссылки как у BM25."""

import os

import pytest
from psycopg.types.json import Json

from src.data.config import IndexingSettings
from src.data.db import create_pool, init_schema
from src.data.searcher import HybridSearcher


class FixedEmbedder:
    def embed_documents(self, texts):
        return [[0.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str):
        if "зарплат" in query.casefold():
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]


def _settings(**overrides) -> IndexingSettings:
    values = dict(
        embedding_dim=4,
        search_top_k=1,
        search_candidates_k=5,
        hybrid_rrf_k=60,
        hybrid_dense_weight=1.0,
        hybrid_fts_weight=1.0,
    )
    values.update(overrides)
    return IndexingSettings(**values)


@pytest.fixture(scope="module")
def searcher():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL не задан")
    pool = create_pool(url)
    init_schema(pool, 4)
    yield HybridSearcher(pool, FixedEmbedder(), _settings()), pool
    pool.close()


def _corpus(pool, name: str) -> str:
    with pool.connection() as conn:
        row = conn.execute(
            "INSERT INTO corpora (id, name) VALUES (gen_random_uuid()::text, %s) RETURNING id",
            (name,),
        ).fetchone()
    assert row is not None
    return row[0]


def _document(pool, corpus_id: str, filename: str) -> str:
    with pool.connection() as conn:
        row = conn.execute(
            """
            INSERT INTO documents (id, corpus_id, filename, index_status, original)
            VALUES (gen_random_uuid()::text, %s, %s, 'indexed', %s)
            RETURNING id
            """,
            (corpus_id, filename, b"original"),
        ).fetchone()
    assert row is not None
    return row[0]


def _chunk(
    pool,
    corpus_id: str,
    document_id: str,
    content: str,
    search_text: str,
    location: dict,
    vector: list[float],
    *,
    chunk_index: int = 0,
) -> str:
    with pool.connection() as conn:
        row = conn.execute(
            """
            INSERT INTO chunks (
                id, corpus_id, document_id, chunk_index, content, search_text, location, embedding
            )
            VALUES (
                gen_random_uuid()::text, %s, %s, %s, %s, %s, %s, %s
            )
            RETURNING id
            """,
            (corpus_id, document_id, chunk_index, content, search_text, Json(location), vector),
        ).fetchone()
    assert row is not None
    return row[0]


def test_hybrid_stays_inside_corpus_and_merges_dense_with_fts(searcher):
    hybrid, pool = searcher
    corpus_a = _corpus(pool, "A")
    corpus_b = _corpus(pool, "B")
    pay_doc = _document(pool, corpus_a, "pay.txt")
    vacation_doc = _document(pool, corpus_a, "vacation.txt")
    foreign_doc = _document(pool, corpus_b, "pay.txt")
    pay_id = _chunk(
        pool,
        corpus_a,
        pay_doc,
        "Зарплата выплачивается дважды в месяц.",
        "Положение\nОплата\nЗарплата выплачивается дважды в месяц.",
        {"section": "Оплата", "page": 3, "paragraph_start": 2, "paragraph_end": 4},
        [1.0, 0.0, 0.0, 0.0],
    )
    _chunk(
        pool,
        corpus_a,
        vacation_doc,
        "Ежегодный отпуск длится 28 дней.",
        "Отпуск\nОтпуск\nЕжегодный отпуск длится 28 дней.",
        {"section": "Отпуск", "page": None, "paragraph_start": 1, "paragraph_end": 1},
        [0.0, 1.0, 0.0, 0.0],
    )
    _chunk(
        pool,
        corpus_b,
        foreign_doc,
        "Зарплата в другом корпусе.",
        "Чужой\nОплата\nЗарплата в другом корпусе.",
        {"section": "Оплата", "page": 1, "paragraph_start": 1, "paragraph_end": 1},
        [1.0, 0.0, 0.0, 0.0],
    )

    found = hybrid.search(corpus_a, "зарплата (дважды)", limit=1)
    assert found[0].id == pay_id
    assert found[0].text == "Зарплата выплачивается дважды в месяц."
    assert found[0].source.corpus_id == corpus_a
    assert found[0].source.document_id == pay_doc
    assert found[0].source.filename == "pay.txt"
    assert found[0].source.locator == "Оплата, абз. 2–4, стр. 3"
    assert found[0].score is not None and found[0].score > 0

    both = hybrid.search(corpus_a, "зарплата отпуск", limit=2)
    assert {item.source.filename for item in both} == {"pay.txt", "vacation.txt"}
    vacation = next(item for item in both if item.source.filename == "vacation.txt")
    assert vacation.source.locator == "Отпуск, абз. 1–1"


def test_empty_query_and_default_limit(searcher):
    hybrid, pool = searcher
    corpus_id = _corpus(pool, "Пустой запрос")
    document_id = _document(pool, corpus_id, "note.txt")
    _chunk(
        pool,
        corpus_id,
        document_id,
        "Зарплата.",
        "Зарплата",
        {"section": "Оплата", "page": None, "paragraph_start": 1, "paragraph_end": 1},
        [1.0, 0.0, 0.0, 0.0],
    )
    _chunk(
        pool,
        corpus_id,
        document_id,
        "Ещё одна зарплата.",
        "Зарплата ещё",
        {"section": "Оплата", "page": None, "paragraph_start": 2, "paragraph_end": 2},
        [1.0, 0.0, 0.0, 0.0],
        chunk_index=1,
    )

    assert hybrid.search(corpus_id, "   ", limit=5) == []
    assert hybrid.search(corpus_id, "???", limit=5) == []
    assert hybrid.search("missing-corpus", "зарплата", limit=5) == []
    assert len(hybrid.retrieve(corpus_id, "зарплата")) == 1
    assert len(hybrid.search(corpus_id, "зарплата", limit=2)) == 2
