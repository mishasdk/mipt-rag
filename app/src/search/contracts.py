from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from ..data import DocumentLocation

SearchMethod = Literal["rag", "bm25"]


@dataclass(frozen=True)
class SearchRequest:
    message: str
    corpus_id: str
    allow_external: bool = False
    method: SearchMethod = "rag"
    model: str | None = None


@dataclass(frozen=True)
class WebSource:
    url: str
    title: str | None = None


@dataclass(frozen=True)
class ExternalFragment:
    text: str
    source: WebSource


@dataclass(frozen=True)
class Citation:
    claim: str
    source: DocumentLocation | WebSource


@dataclass(frozen=True)
class SearchResponse:
    message: str
    refused: bool
    citations: tuple[Citation, ...] = ()


class ExternalSearch(Protocol):
    """
    Поиск по запросу в разрешённом внешнем источнике.
    В notebooks/api/wikipedia.ipynb добавил пример вызова ручки. 
    """

    def search(self, query: str, *, limit: int) -> Sequence[ExternalFragment]: ...


class SearchAgent(Protocol):
    """Формирует ответ по найденным фрагментам или явно сообщает, что подтверждений недостаточно."""

    def query(self, request: SearchRequest) -> SearchResponse:
        """Ищет фрагменты в выбранном корпусе через RagRetriever.

        Обращается к внешнему источнику только при наличии разрешения и передаёт
        ему только поисковый запрос. При сбое источника использует локальные фрагменты.
        """
        ...


@dataclass(frozen=True)
class SearchComponents:
    """Набор публичных интерфейсов реализации поиска."""

    agent: SearchAgent
