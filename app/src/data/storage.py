"""Хранилище корпусов: архив заменяет корпус, один файл добавляется или удаляется отдельно."""

import json
import logging
import re
import threading
import zipfile
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from psycopg.types.json import Json
from psycopg_pool import ConnectionPool

from ..logger import elapsed_ms
from .chunker import chunk_blocks
from .cleaner import clean_blocks
from .config import IndexingSettings
from .contracts import Corpus, Document, IndexFailure, IndexReport
from .embeddings import EmbeddingClient
from .parsers import EmptyDocumentError, UnsupportedFormatError, parse_bytes

logger = logging.getLogger(__name__)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class CorpusBusyError(RuntimeError):
    """Пока корпус индексируется, второй прогон в него не записывает чанки."""


class DocumentExistsError(ValueError):
    """В корпусе уже есть документ с таким именем файла."""


@dataclass(frozen=True)
class IngestProgress:
    """Сколько файлов архива уже обработано."""

    processed: int
    total: int


class CorpusStore:
    """CorpusManager и CorpusIndexer поверх PostgreSQL."""

    def __init__(
        self,
        pool: ConnectionPool,
        embedder: EmbeddingClient,
        settings: IndexingSettings,
        on_corpus_changed: Callable[[str], None] | None = None,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._settings = settings
        self._on_corpus_changed = on_corpus_changed
        self._guard = threading.Lock()
        self._busy: set[str] = set()
        self._progress: dict[str, IngestProgress] = {}

    def create_corpus(self, name: str) -> Corpus:
        corpus = Corpus(str(uuid4()), name)
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO corpora (id, name) VALUES (%s, %s)",
                (corpus.id, corpus.name),
            )
        logger.info("corpus.created", extra={"fields": {"corpus_id": corpus.id}})
        return corpus

    def get_corpus(self, corpus_id: str) -> Corpus | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT id, name FROM corpora WHERE id = %s",
                (corpus_id,),
            ).fetchone()
        if row is None:
            return None
        return Corpus(row[0], row[1])

    def list_corpora(self) -> Sequence[Corpus]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, name FROM corpora ORDER BY created_at, id"
            ).fetchall()
        return [Corpus(row[0], row[1]) for row in rows]

    def rename_corpus(self, corpus_id: str, name: str) -> Corpus:
        with self._exclusive(corpus_id):
            with self._pool.connection() as conn:
                row = conn.execute(
                    """
                    UPDATE corpora
                    SET name = %s, updated_at = now()
                    WHERE id = %s
                    RETURNING id, name
                    """,
                    (name, corpus_id),
                ).fetchone()
            if row is None:
                raise KeyError(corpus_id)
            logger.info("corpus.renamed", extra={"fields": {"corpus_id": corpus_id}})
            return Corpus(row[0], row[1])

    def delete_corpus(self, corpus_id: str) -> None:
        with self._exclusive(corpus_id):
            with self._pool.connection() as conn:
                deleted = conn.execute(
                    "DELETE FROM corpora WHERE id = %s",
                    (corpus_id,),
                )
            if deleted.rowcount == 0:
                raise KeyError(corpus_id)
            self._changed(corpus_id)
            logger.info("corpus.deleted", extra={"fields": {"corpus_id": corpus_id}})

    def get_document(self, corpus_id: str, document_id: str) -> Document | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT id, corpus_id, filename, index_status, index_error
                FROM documents
                WHERE corpus_id = %s AND id = %s
                """,
                (corpus_id, document_id),
            ).fetchone()
        if row is None:
            return None
        return _document(row)

    def list_documents(self, corpus_id: str) -> Sequence[Document]:
        if self.get_corpus(corpus_id) is None:
            raise KeyError(corpus_id)
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, corpus_id, filename, index_status, index_error
                FROM documents
                WHERE corpus_id = %s
                ORDER BY filename, id
                """,
                (corpus_id,),
            ).fetchall()
        return [_document(row) for row in rows]

    def add_document(self, corpus_id: str, filename: str, content: bytes) -> Document:
        """Добавляет один файл. Остальные документы корпуса не меняются."""
        with self._exclusive(corpus_id):
            if self.get_corpus(corpus_id) is None:
                raise KeyError(corpus_id)
            if self._filename_taken(corpus_id, filename):
                raise DocumentExistsError(filename)
            document = self._store_file(corpus_id, filename, content, {})
            self._changed(corpus_id)
            return document

    def read_document(self, corpus_id: str, document_id: str) -> bytes:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT original
                FROM documents
                WHERE corpus_id = %s AND id = %s
                """,
                (corpus_id, document_id),
            ).fetchone()
        if row is None:
            raise KeyError(document_id)
        return bytes(row[0])

    def replace_document(
        self,
        corpus_id: str,
        document_id: str,
        filename: str,
        content: bytes,
    ) -> Document:
        """Сохраняет id документа и заменяет его байты и чанки."""
        with self._exclusive(corpus_id):
            current = self.get_document(corpus_id, document_id)
            if current is None:
                raise KeyError(document_id)
            if filename != current.filename and self._filename_taken(corpus_id, filename):
                raise DocumentExistsError(filename)
            started = perf_counter()
            try:
                rows = self._prepare_chunks(filename, content, {})
                status, error = "indexed", None
            except Exception as exc:
                rows, status, error = (), "failed", _error_text(exc)
            self._rewrite_document(
                document_id, corpus_id, filename, content, status, error, rows
            )
            self._changed(corpus_id)
            level = logging.INFO if status == "indexed" else logging.WARNING
            logger.log(level, "document.replaced", extra={"fields": {
                "corpus_id": corpus_id, "document_id": document_id, "status": status,
                "chunks": len(rows), "duration_ms": elapsed_ms(started),
            }})
            return Document(document_id, corpus_id, filename, status, error)

    def delete_document(self, corpus_id: str, document_id: str) -> None:
        """Удаляет один документ и его чанки. Остальные файлы остаются."""
        with self._exclusive(corpus_id):
            with self._pool.connection() as conn:
                deleted = conn.execute(
                    "DELETE FROM documents WHERE corpus_id = %s AND id = %s",
                    (corpus_id, document_id),
                )
            if deleted.rowcount == 0:
                raise KeyError(document_id)
            self._changed(corpus_id)
            logger.info("document.deleted", extra={"fields": {"corpus_id": corpus_id, "document_id": document_id}})

    def ingest_archive(self, corpus_id: str, archive: Path) -> IndexReport:
        """Заменяет содержимое корпуса документами из архива.

        Небезопасный или слишком большой архив не удаляет уже записанные чанки.
        Ошибка одного файла попадает в отчёт и не останавливает остальные.
        """
        if self.get_corpus(corpus_id) is None:
            raise KeyError(corpus_id)
        with self._exclusive(corpus_id):
            started = perf_counter()
            source_name = Path(archive).name
            try:
                reason = self._reject_archive(Path(archive))
                if reason is not None:
                    logger.warning("archive.rejected", extra={"fields": {"corpus_id": corpus_id}})
                    report = IndexReport(0, (IndexFailure(source_name, reason),))
                    self._save_run(corpus_id, source_name, report, perf_counter() - started)
                    return report

                titles, files = _read_archive(Path(archive))
                logger.info("archive.started", extra={"fields": {"corpus_id": corpus_id, "files": len(files)}})
                self._set_progress(corpus_id, 0, len(files))
                self._clear_documents(corpus_id)
                indexed, failures = self._index_files(corpus_id, titles, files)
                report = IndexReport(indexed, tuple(failures))
                self._save_run(corpus_id, source_name, report, perf_counter() - started)
                self._changed(corpus_id)
                logger.info("archive.completed", extra={"fields": {
                    "corpus_id": corpus_id, "indexed": indexed, "failed": len(failures),
                    "duration_ms": elapsed_ms(started),
                }})
                return report
            finally:
                self._clear_progress(corpus_id)

    def _reject_archive(self, archive: Path) -> str | None:
        if not archive.is_file():
            return "Архив не найден"
        if archive.stat().st_size > self._settings.max_archive_bytes:
            return "Архив больше лимита"
        try:
            zipped = zipfile.ZipFile(archive)
        except zipfile.BadZipFile:
            return "Файл не является zip-архивом"
        with zipped:
            unpacked = 0
            file_count = 0
            for info in zipped.infolist():
                if _unsafe_zip_name(info.filename):
                    return f"Небезопасный путь в архиве: {info.filename}"
                if info.is_dir():
                    continue
                file_count += 1
                unpacked += max(info.file_size, 0)
                if file_count > self._settings.max_files_in_archive:
                    return "В архиве слишком много файлов"
                if unpacked > self._settings.max_unpacked_bytes:
                    return "Распакованный архив больше лимита"
        return None

    def ingest_progress(self, corpus_id: str) -> IngestProgress | None:
        """Текущий счётчик файлов. None, если архив сейчас не индексируется."""
        with self._guard:
            return self._progress.get(corpus_id)

    def _set_progress(self, corpus_id: str, processed: int, total: int) -> None:
        with self._guard:
            self._progress[corpus_id] = IngestProgress(processed, total)

    def _clear_progress(self, corpus_id: str) -> None:
        with self._guard:
            self._progress.pop(corpus_id, None)

    def _changed(self, corpus_id: str) -> None:
        if self._on_corpus_changed is not None:
            self._on_corpus_changed(corpus_id)

    def _filename_taken(self, corpus_id: str, filename: str) -> bool:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM documents WHERE corpus_id = %s AND filename = %s",
                (corpus_id, filename),
            ).fetchone()
        return row is not None

    def _rewrite_document(
        self,
        document_id: str,
        corpus_id: str,
        filename: str,
        content: bytes,
        status: str,
        error: str | None,
        chunks: Sequence[tuple],
    ) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    "DELETE FROM chunks WHERE document_id = %s",
                    (document_id,),
                )
                conn.execute(
                    """
                    UPDATE documents
                    SET filename = %s,
                        index_status = %s,
                        index_error = %s,
                        original = %s,
                        updated_at = now()
                    WHERE id = %s AND corpus_id = %s
                    """,
                    (filename, status, error, content, document_id, corpus_id),
                )
                if chunks:
                    with conn.cursor() as cur:
                        cur.executemany(
                            """
                            INSERT INTO chunks (
                                id, corpus_id, document_id, chunk_index,
                                content, search_text, location, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    chunk_id,
                                    corpus_id,
                                    document_id,
                                    index,
                                    text,
                                    search_text,
                                    location,
                                    vector,
                                )
                                for chunk_id, index, text, search_text, location, vector in chunks
                            ],
                        )

    def _clear_documents(self, corpus_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM documents WHERE corpus_id = %s", (corpus_id,))

    def _index_files(
        self,
        corpus_id: str,
        titles: dict[str, str],
        files: list[tuple[str, bytes]],
    ) -> tuple[int, list[IndexFailure]]:
        indexed = 0
        failures: list[IndexFailure] = []
        seen: set[str] = set()
        total = len(files)
        for index, (filename, content) in enumerate(files, start=1):
            try:
                if filename in seen:
                    failures.append(IndexFailure(filename, "Дубль имени файла"))
                    continue
                seen.add(filename)
                document = self._store_file(corpus_id, filename, content, titles)
                if document.index_status == "indexed":
                    indexed += 1
                else:
                    failures.append(
                        IndexFailure(filename, document.index_error or "ошибка индексации")
                    )
            finally:
                self._set_progress(corpus_id, index, total)
        return indexed, failures

    def _store_file(
        self,
        corpus_id: str,
        filename: str,
        content: bytes,
        titles: dict[str, str],
    ) -> Document:
        started = perf_counter()
        document_id = str(uuid4())
        try:
            rows = self._prepare_chunks(filename, content, titles)
        except Exception as exc:
            error = _error_text(exc)
            logger.warning("document.failed", extra={"fields": {
                "corpus_id": corpus_id, "document_id": document_id,
                "error_type": type(exc).__name__, "duration_ms": elapsed_ms(started),
            }})
            self._insert_document(document_id, corpus_id, filename, content, "failed", error, ())
            return Document(document_id, corpus_id, filename, "failed", error)
        self._insert_document(document_id, corpus_id, filename, content, "indexed", None, rows)
        logger.info("document.indexed", extra={"fields": {
            "corpus_id": corpus_id, "document_id": document_id,
            "chunks": len(rows), "duration_ms": elapsed_ms(started),
        }})
        return Document(document_id, corpus_id, filename, "indexed", None)

    def _prepare_chunks(
        self,
        filename: str,
        content: bytes,
        titles: dict[str, str],
    ) -> list[tuple]:
        suffix = Path(filename).suffix.lower()
        if suffix not in self._settings.extensions_set:
            label = suffix or "без расширения"
            raise UnsupportedFormatError(f"Формат {label} не поддерживается")
        extracted_title, blocks = parse_bytes(filename, content)
        drafts = chunk_blocks(clean_blocks(blocks))
        if not drafts:
            raise EmptyDocumentError("После очистки документ пуст")
        title = titles.get(Path(filename).stem) or extracted_title or Path(filename).stem
        search_texts = [f"{title}\n{draft.section}\n{draft.content}" for draft in drafts]
        vectors = self._embedder.embed_documents(search_texts)
        if len(vectors) != len(drafts):
            raise RuntimeError(
                f"Эмбеддингов {len(vectors)} вместо {len(drafts)}"
            )
        rows = []
        for draft, search_text, vector in zip(drafts, search_texts, vectors, strict=True):
            rows.append(
                (
                    str(uuid4()),
                    draft.chunk_index,
                    draft.content,
                    search_text,
                    Json(
                        {
                            "section": draft.section,
                            "page": draft.page,
                            "paragraph_start": draft.paragraph_start,
                            "paragraph_end": draft.paragraph_end,
                        }
                    ),
                    vector,
                )
            )
        return rows

    def _insert_document(
        self,
        document_id: str,
        corpus_id: str,
        filename: str,
        content: bytes,
        status: str,
        error: str | None,
        chunks: Sequence[tuple],
    ) -> None:
        with self._pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO documents
                        (id, corpus_id, filename, index_status, index_error, original)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (document_id, corpus_id, filename, status, error, content),
                )
                if chunks:
                    with conn.cursor() as cur:
                        cur.executemany(
                            """
                            INSERT INTO chunks (
                                id, corpus_id, document_id, chunk_index,
                                content, search_text, location, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    chunk_id,
                                    corpus_id,
                                    document_id,
                                    index,
                                    text,
                                    search_text,
                                    location,
                                    vector,
                                )
                                for chunk_id, index, text, search_text, location, vector in chunks
                            ],
                        )

    def _save_run(
        self,
        corpus_id: str,
        source_name: str,
        report: IndexReport,
        duration_sec: float,
    ) -> None:
        errors = [{"filename": item.filename, "reason": item.reason} for item in report.failures]
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_runs (
                    id, corpus_id, source_name, indexed, failed, errors_json, duration_sec
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid4()),
                    corpus_id,
                    source_name,
                    report.indexed_documents,
                    len(report.failures),
                    Json(errors),
                    duration_sec,
                ),
            )

    @contextmanager
    def _exclusive(self, corpus_id: str):
        with self._guard:
            if corpus_id in self._busy:
                raise CorpusBusyError(f"Корпус {corpus_id} уже индексируется")
            self._busy.add(corpus_id)
        try:
            yield
        finally:
            with self._guard:
                self._busy.discard(corpus_id)


def _document(row: tuple) -> Document:
    return Document(
        id=row[0],
        corpus_id=row[1],
        filename=row[2],
        index_status=row[3],
        index_error=row[4],
    )


def _read_archive(archive: Path) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    titles: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(archive) as zipped:
        for info in sorted(zipped.infolist(), key=lambda item: item.filename):
            if info.is_dir() or _unsafe_zip_name(info.filename):
                continue
            relative = _zip_relative(info.filename)
            if _is_service(relative):
                continue
            content = zipped.read(info)
            if relative.name == "manifest.jsonl":
                titles.update(_titles(content))
                continue
            files.append((relative.as_posix(), content))
    return titles, files


def _titles(content: bytes) -> dict[str, str]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return {}
    titles: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        doc_id = item.get("id")
        title = item.get("title")
        if isinstance(doc_id, str) and isinstance(title, str) and title.strip():
            titles[doc_id] = title.strip()
    return titles


def _unsafe_zip_name(name: str) -> bool:
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        return True
    return ".." in Path(normalized).parts


def _zip_relative(name: str) -> Path:
    return Path(name.replace("\\", "/"))


def _is_service(relative: Path) -> bool:
    if any(part == "__MACOSX" or part.startswith(".") or part.startswith("~$") for part in relative.parts):
        return True
    return relative.name.casefold() == "readme.md" or relative.name == ".DS_Store"


def _error_text(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if len(text) <= 500:
        return text
    return text[:499] + "…"
