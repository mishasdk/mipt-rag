from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..data import Fragment


class RagRetriever(Protocol):
    """Поиск фрагментов для ответа на запрос в указанном корпусе."""

    def retrieve(
        self, corpus_id: str, query: str, *, limit: int | None = None
    ) -> Sequence[Fragment]:
        """Возвращает ранжированные фрагменты.

        Если limit не задан, применяется лимит реализации по умолчанию.
        """
        ...


@dataclass(frozen=True)
class RagComponents:
    """Набор публичных интерфейсов реализации RAG."""

    retriever: RagRetriever
