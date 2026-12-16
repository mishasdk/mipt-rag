"""Загрузка корпуса одним zip: ошибки файла, zip-slip и повторный архив."""

import io
import os
import threading
import zipfile
from pathlib import Path

import pytest

from src.data.config import IndexingSettings
from src.data.db import create_pool, init_schema
from src.data.parsers import parse_bytes
from src.data.storage import CorpusBusyError, CorpusStore, DocumentExistsError

pytest.importorskip("pymupdf")


class FixedEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_documents(self, texts):
        self.texts.extend(texts)
        if any("сломать эмбеддинг" in text for text in texts):
            raise RuntimeError("эмбеддинг недоступен")
        return [[1.0, 0.0, 0.0, float(index)] for index, _ in enumerate(texts)]

    def embed_query(self, query: str):
        return [1.0, 0.0, 0.0, 0.0]


def _settings(**overrides) -> IndexingSettings:
    values = dict(
        embedding_dim=4,
        max_archive_bytes=2_000_000,
        max_unpacked_bytes=5_000_000,
        max_files_in_archive=20,
        supported_extensions=".docx,.pdf,.txt,.md",
    )
    values.update(overrides)
    return IndexingSettings(**values)


def _zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zipped:
        for name, content in members.items():
            zipped.writestr(name, content)


def _docx(*paragraphs: str) -> bytes:
    from docx import Document

    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf(text: str) -> bytes:
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    font = pymupdf.Font(fontfile="/System/Library/Fonts/Supplemental/Arial.ttf")
    writer = pymupdf.TextWriter(page.rect)
    writer.append((72, 72), text, font=font)
    writer.write_text(page)
    content = document.tobytes()
    document.close()
    return content


@pytest.fixture(scope="module")
def store():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL не задан")
    pool = create_pool(url)
    init_schema(pool, 4)
    embedder = FixedEmbedder()
    yield CorpusStore(pool, embedder, _settings()), embedder
    pool.close()


def test_txt_cp1251_and_markdown_heading():
    title, blocks = parse_bytes("note.txt", "Привет из текста".encode("cp1251"))
    assert title is None
    assert blocks[0].text == "Привет из текста"

    title, blocks = parse_bytes("note.md", "# Положение\n\n## Раздел 1\n\nТекст раздела.\n".encode())
    assert title == "Положение"
    assert blocks[1].section == "Раздел 1"
    assert blocks[2].text == "Текст раздела."
    assert blocks[2].section == "Раздел 1"


def test_pdf_keeps_page_number():
    title, blocks = parse_bytes("scan.pdf", _pdf("Текст на первой странице"))
    assert title is None
    assert blocks
    assert blocks[0].page == 1
    assert "первой" in blocks[0].text.replace("\xa0", " ")


def test_archive_indexes_files_and_isolates_failures(tmp_path: Path, store):
    corpus_store, embedder = store
    corpus = corpus_store.create_corpus("Корпус")
    archive = tmp_path / "corpus.zip"
    _zip(
        archive,
        {
            "documents/note.docx": _docx("Общие положения про отпуск."),
            "documents/pay.txt": "Зарплата выплачивается дважды в месяц.".encode(),
            "documents/guide.md": "# Регламент\n\n## Оплата\n\nПремия по итогам года.\n".encode(),
            "documents/scan.pdf": _pdf("Командировка оформляется приказом."),
            "documents/broken.docx": b"this is not a docx",
            "documents/empty.txt": b"\n\n",
            "documents/picture.bin": b"raw",
            "README.md": b"# skip",
            "manifest.jsonl": (
                '{"id": "note", "title": "Положение об отпуске"}\n'
            ).encode(),
            "__MACOSX/._note.docx": b"junk",
        },
    )

    report = corpus_store.ingest_archive(corpus.id, archive)
    documents = {item.filename: item for item in corpus_store.list_documents(corpus.id)}

    assert report.indexed_documents == 4
    assert {item.filename for item in report.failures} == {
        "documents/broken.docx",
        "documents/empty.txt",
        "documents/picture.bin",
    }
    assert documents["documents/note.docx"].index_status == "indexed"
    assert documents["documents/broken.docx"].index_status == "failed"
    assert documents["documents/broken.docx"].index_error.startswith("BadZipFile:")
    assert documents["documents/empty.txt"].index_error.startswith("EmptyDocumentError:")
    assert documents["documents/picture.bin"].index_error.startswith("UnsupportedFormatError:")
    assert "README.md" not in documents
    assert any(text.startswith("Положение об отпуске\n") for text in embedder.texts)

    with corpus_store._pool.connection() as conn:
        chunk = conn.execute(
            """
            SELECT c.search_text, c.location->>'section'
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.filename = 'documents/guide.md'
            ORDER BY c.chunk_index
            LIMIT 1
            """
        ).fetchone()
    assert chunk is not None
    assert chunk[0].startswith("Регламент\n")
    assert "Премия по итогам года." in chunk[0]


def test_unsafe_archive_does_not_remove_indexed_files(tmp_path: Path, store):
    corpus_store, _embedder = store
    corpus = corpus_store.create_corpus("Устойчивый")
    good = tmp_path / "good.zip"
    _zip(good, {"keep.txt": "Этот текст должен остаться.".encode()})
    first = corpus_store.ingest_archive(corpus.id, good)
    assert first.indexed_documents == 1

    slipped = tmp_path / "slipped.zip"
    _zip(slipped, {"../outside.txt": b"secret", "other.txt": "Новый текст.".encode()})
    rejected = corpus_store.ingest_archive(corpus.id, slipped)
    names = [item.filename for item in corpus_store.list_documents(corpus.id)]

    assert rejected.indexed_documents == 0
    assert rejected.failures[0].reason.startswith("Небезопасный путь")
    assert names == ["keep.txt"]

    huge = tmp_path / "huge.zip"
    _zip(huge, {"big.txt": b"x" * 20})
    limited = CorpusStore(corpus_store._pool, _embedder, _settings(max_archive_bytes=10))
    rejected_size = limited.ingest_archive(corpus.id, huge)
    assert rejected_size.failures[0].reason == "Архив больше лимита"
    assert [item.filename for item in corpus_store.list_documents(corpus.id)] == ["keep.txt"]


def test_second_archive_drops_missing_files_and_delete_corpus_drops_chunks(tmp_path: Path, store):
    corpus_store, _embedder = store
    corpus = corpus_store.create_corpus("Смена")
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    _zip(first, {"old.txt": "Старый документ.".encode(), "keep.txt": "Общий документ.".encode()})
    _zip(second, {"keep.txt": "Общий документ обновлён.".encode()})

    corpus_store.ingest_archive(corpus.id, first)
    corpus_store.ingest_archive(corpus.id, second)
    documents = corpus_store.list_documents(corpus.id)

    assert [item.filename for item in documents] == ["keep.txt"]
    assert documents[0].index_status == "indexed"
    with corpus_store._pool.connection() as conn:
        count = conn.execute(
            "SELECT count(*) FROM chunks WHERE corpus_id = %s",
            (corpus.id,),
        ).fetchone()
    assert count is not None
    assert count[0] == 1

    corpus_store.delete_corpus(corpus.id)
    assert corpus_store.get_corpus(corpus.id) is None
    with corpus_store._pool.connection() as conn:
        left = conn.execute(
            "SELECT count(*) FROM chunks WHERE corpus_id = %s",
            (corpus.id,),
        ).fetchone()
    assert left is not None
    assert left[0] == 0


def test_add_and_delete_one_document_keeps_the_neighbor(store):
    corpus_store, _embedder = store
    corpus = corpus_store.create_corpus("По одному")
    pay = corpus_store.add_document(
        corpus.id,
        "pay.txt",
        "Зарплата выплачивается дважды в месяц.".encode(),
    )
    trip = corpus_store.add_document(
        corpus.id,
        "trip.txt",
        "Командировка оформляется приказом руководителя.".encode(),
    )

    assert pay.index_status == "indexed"
    assert corpus_store.read_document(corpus.id, pay.id).startswith("Зарплата".encode())
    with pytest.raises(DocumentExistsError):
        corpus_store.add_document(corpus.id, "pay.txt", "Другая зарплата.".encode())

    corpus_store.delete_document(corpus.id, pay.id)
    names = [item.filename for item in corpus_store.list_documents(corpus.id)]
    assert names == ["trip.txt"]
    assert corpus_store.get_document(corpus.id, pay.id) is None
    assert corpus_store.get_document(corpus.id, trip.id) is not None
    with corpus_store._pool.connection() as conn:
        left = conn.execute(
            "SELECT count(*) FROM chunks WHERE document_id = %s",
            (pay.id,),
        ).fetchone()
    assert left is not None
    assert left[0] == 0
    with pytest.raises(KeyError):
        corpus_store.delete_document(corpus.id, pay.id)


def test_ingest_progress_counts_files(tmp_path: Path, store):
    corpus_store, _embedder = store
    corpus = corpus_store.create_corpus("Прогресс")
    archive = tmp_path / "two.zip"
    _zip(archive, {"one.txt": "Первый файл.".encode(), "two.txt": "Второй файл.".encode()})
    seen: list[tuple[int, int]] = []
    original = corpus_store._index_files

    def watch(corpus_id, titles, files):
        current = corpus_store.ingest_progress(corpus_id)
        assert current is not None
        seen.append((current.processed, current.total))
        result = original(corpus_id, titles, files)
        done = corpus_store.ingest_progress(corpus_id)
        assert done is not None
        seen.append((done.processed, done.total))
        return result

    corpus_store._index_files = watch
    report = corpus_store.ingest_archive(corpus.id, archive)

    assert report.indexed_documents == 2
    assert seen == [(0, 2), (2, 2)]
    assert corpus_store.ingest_progress(corpus.id) is None


def test_second_ingest_while_busy_is_rejected(tmp_path: Path, store):
    corpus_store, _embedder = store
    corpus = corpus_store.create_corpus("Занятый")
    archive = tmp_path / "one.zip"
    _zip(archive, {"one.txt": "Один документ.".encode()})
    started = threading.Event()
    release = threading.Event()

    def hold():
        with corpus_store._exclusive(corpus.id):
            started.set()
            release.wait(2)

    thread = threading.Thread(target=hold)
    thread.start()
    started.wait(2)
    try:
        with pytest.raises(CorpusBusyError):
            corpus_store.ingest_archive(corpus.id, archive)
    finally:
        release.set()
        thread.join()
