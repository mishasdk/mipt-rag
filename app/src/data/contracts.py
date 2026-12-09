from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

IndexStatus = Literal["pending", "indexing", "indexed", "failed"]


@dataclass(frozen=True)
class Corpus:
    id: str
    name: str


@dataclass(frozen=True)
class Document:
    id: str
    corpus_id: str
    filename: str
    index_status: IndexStatus
    index_error: str | None = None


@dataclass(frozen=True)
class DocumentLocation:
    """Место в исходном документе, например страница или раздел."""

    corpus_id: str
    document_id: str
    filename: str
    locator: str


@dataclass(frozen=True)
class Fragment:
    id: str
    text: str
    source: DocumentLocation
    score: float | None = None


@dataclass(frozen=True)
class IndexFailure:
    filename: str
    reason: str


@dataclass(frozen=True)
class IndexReport:
    indexed_documents: int
    failures: tuple[IndexFailure, ...] = ()


class CorpusManager(Protocol):
    """Управление корпусами и просмотр их документов.

    Документы попадают в корпус только через CorpusIndexer.ingest_archive.
    get_corpus и get_document возвращают None для отсутствующего ресурса.
    Остальные операции по ID поднимают KeyError, если корпус или документ не найден.
    """

    def create_corpus(self, name: str) -> Corpus: ...
    def get_corpus(self, corpus_id: str) -> Corpus | None: ...
    def list_corpora(self) -> Sequence[Corpus]: ...
    def rename_corpus(self, corpus_id: str, name: str) -> Corpus: ...

    def delete_corpus(self, corpus_id: str) -> None:
        """Удаляет корпус, его документы и их записи из индекса."""
        ...

    def get_document(self, corpus_id: str, document_id: str) -> Document | None: ...
    def list_documents(self, corpus_id: str) -> Sequence[Document]: ...


class CorpusIndexer(Protocol):
    """Построение индекса корпуса из одного zip-архива."""

    def ingest_archive(self, corpus_id: str, archive: Path) -> IndexReport:
        """Заменяет содержимое корпуса документами из архива и индексирует их.

        Ошибка отдельного файла попадает в отчёт и не останавливает прогон.
        Небезопасный или превышающий лимиты архив отклоняется до изменения корпуса.
        """
        ...


class FragmentIndex(Protocol):
    """Чтение ранжированных фрагментов одного корпуса."""

    def search(self, corpus_id: str, query: str, *, limit: int) -> Sequence[Fragment]:
        """Возвращает до limit фрагментов в порядке убывания релевантности."""
        ...


@dataclass(frozen=True)
class DataComponents:
    """Набор публичных интерфейсов реализации модуля данных."""

    corpora: CorpusManager
    indexer: CorpusIndexer
    fragments: FragmentIndex
    baseline: FragmentIndex
    """Лексический TF-IDF поиск по тем же фрагментам, что и fragments; для сравнения в оценке."""
