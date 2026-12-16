"""BM25 по чанкам базы: свой корпус, леммы и пересборка после архива."""

import os
import zipfile
from pathlib import Path

import pytest
from psycopg.types.json import Json

from src.data.bm25_db import DbBm25Index
from src.data.config import IndexingSettings
from src.data.db import create_pool, init_schema
from src.data.storage import CorpusStore


class FixedEmbedder:
    def embed_documents(self, texts):
        return [[0.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str):
        return [0.0, 0.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def pool():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL не задан")
    opened = create_pool(url)
    init_schema(opened, 4)
    yield opened
    opened.close()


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


def _chunk(pool, corpus_id: str, document_id: str, content: str, search_text: str, location: dict) -> str:
    with pool.connection() as conn:
        row = conn.execute(
            """
            INSERT INTO chunks (
                id, corpus_id, document_id, chunk_index, content, search_text, location, embedding
            )
            VALUES (
                gen_random_uuid()::text, %s, %s, 0, %s, %s, %s, %s
            )
            RETURNING id
            """,
            (corpus_id, document_id, content, search_text, Json(location), [0.0, 0.0, 0.0, 0.0]),
        ).fetchone()
    assert row is not None
    return row[0]


def test_search_stays_inside_corpus_and_uses_lemmas(pool):
    index = DbBm25Index(pool)
    corpus_a = _corpus(pool, "A")
    corpus_b = _corpus(pool, "B")
    pay_doc = _document(pool, corpus_a, "pay.txt")
    pay_id = _chunk(
        pool,
        corpus_a,
        pay_doc,
        "Размер выплаты указан в договоре.",
        "Положение\nОплата\nРазмер выплаты указан в договоре.",
        {"section": "Оплата", "page": 3, "paragraph_start": 2, "paragraph_end": 4},
    )
    _fill(pool, corpus_a)
    _chunk(
        pool,
        corpus_b,
        _document(pool, corpus_b, "pay.txt"),
        "Размер выплаты указан в договоре.",
        "Положение\nОплата\nРазмер выплаты указан в договоре.",
        {"section": "Оплата", "page": 1, "paragraph_start": 1, "paragraph_end": 1},
    )
    _fill(pool, corpus_b)

    found = index.search(corpus_a, "выплату", limit=5)
    assert [item.id for item in found] == [pay_id]
    assert found[0].text == "Размер выплаты указан в договоре."
    assert found[0].source.corpus_id == corpus_a
    assert found[0].source.document_id == pay_doc
    assert found[0].source.filename == "pay.txt"
    assert found[0].source.locator == "Оплата, абз. 2–4, стр. 3"
    assert found[0].score is not None and found[0].score > 0

    assert index.search(corpus_a, "", limit=5) == []
    assert index.search(corpus_a, "???", limit=5) == []
    assert index.search(corpus_a, "кванториум", limit=5) == []
    assert index.search(corpus_a, "выплату", limit=0) == []
    assert index.search("missing", "выплату", limit=5) == []


def test_ingest_rebuilds_only_that_corpus(pool, tmp_path: Path):
    index = DbBm25Index(pool)
    store = CorpusStore(
        pool,
        FixedEmbedder(),
        IndexingSettings(embedding_dim=4),
        on_corpus_changed=index.rebuild,
    )
    corpus = store.create_corpus("Кадры")
    other = _corpus(pool, "Сосед")
    other_doc = _document(pool, other, "pay.txt")
    other_id = _chunk(
        pool,
        other,
        other_doc,
        "Зарплата выплачивается дважды в месяц.",
        "Зарплата\nОплата\nЗарплата выплачивается дважды в месяц.",
        {"section": "Оплата", "page": None, "paragraph_start": 1, "paragraph_end": 1},
    )
    _fill(pool, other)

    first = tmp_path / "first.zip"
    _zip(
        first,
        {
            "documents/pay.txt": "Зарплата выплачивается дважды в месяц.".encode(),
            **_fill_files(),
        },
    )
    store.ingest_archive(corpus.id, first)
    pay = index.search(corpus.id, "зарплата", limit=5)
    assert [item.source.filename for item in pay] == ["documents/pay.txt"]
    assert pay[0].text == "Зарплата выплачивается дважды в месяц."

    second = tmp_path / "second.zip"
    _zip(
        second,
        {
            "documents/vacation.txt": "Ежегодный отпуск длится двадцать восемь дней.".encode(),
            **_fill_files(),
        },
    )
    store.ingest_archive(corpus.id, second)
    assert index.search(corpus.id, "зарплата", limit=5) == []
    vacation = index.search(corpus.id, "отпуск", limit=5)
    assert [item.source.filename for item in vacation] == ["documents/vacation.txt"]
    assert index.search(other, "зарплата", limit=5)[0].id == other_id

    store.delete_corpus(corpus.id)
    assert index.search(corpus.id, "отпуск", limit=5) == []
    assert index.search(other, "зарплата", limit=5)[0].id == other_id


def _fill(pool, corpus_id: str) -> None:
    """Два чанка без искомых слов: иначе IDF единственного чанка не положительный."""
    for index, (filename, text) in enumerate(_fill_files().items()):
        document_id = _document(pool, corpus_id, filename)
        with pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    id, corpus_id, document_id, chunk_index, content, search_text, location, embedding
                )
                VALUES (
                    gen_random_uuid()::text, %s, %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    corpus_id,
                    document_id,
                    index,
                    text.decode(),
                    text.decode(),
                    Json({"section": "Общие сведения", "page": None, "paragraph_start": 1, "paragraph_end": 1}),
                    [0.0, 0.0, 0.0, 0.0],
                ),
            )


def _fill_files() -> dict[str, bytes]:
    return {
        "documents/trip.txt": "Командировка оформляется приказом руководителя.".encode(),
        "documents/schedule.txt": "График работы утверждается отделом кадров.".encode(),
    }


def _zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zipped:
        for name, content in members.items():
            zipped.writestr(name, content)
