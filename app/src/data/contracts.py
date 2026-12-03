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
    """Управление корпусами, документами и их записями в индексе."""

    def create_corpus(self, name: str) -> Corpus: ...
    def get_corpus(self, corpus_id: str) -> Corpus | None: ...
    def list_corpora(self) -> Sequence[Corpus]: ...
    def rename_corpus(self, corpus_id: str, name: str) -> Corpus: ...

    def delete_corpus(self, corpus_id: str) -> None:
        """Удаляет корпус, его документы и их записи из индекса."""
        ...

    def add_document(self, corpus_id: str, filename: str, content: bytes) -> Document:
        """Сохраняет документ и запускает его индексацию."""
        ...

    def get_document(self, corpus_id: str, document_id: str) -> Document | None: ...
    def list_documents(self, corpus_id: str) -> Sequence[Document]: ...
    def read_document(self, corpus_id: str, document_id: str) -> bytes: ...

    def replace_document(
        self, corpus_id: str, document_id: str, filename: str, content: bytes
    ) -> Document:
        """Сохраняет ID документа, исключает старые фрагменты из поиска и запускает индексацию."""
        ...

    def delete_document(self, corpus_id: str, document_id: str) -> None:
        """Удаляет документ и его записи из индекса."""
        ...


class CorpusIndexer(Protocol):
    """Импорт файлов, построение и перестроение индекса существующего корпуса."""

    def index_corpus(self, corpus_id: str) -> IndexReport: ...
    def import_directory(self, corpus_id: str, path: Path) -> IndexReport: ...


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
