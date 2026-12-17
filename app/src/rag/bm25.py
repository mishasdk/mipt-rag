"""Подключение лексического BM25 (`src.data.baseline`) к контракту `RagRetriever`."""

import logging
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from ..data import Fragment, FragmentIndex
from ..data.baseline import Bm25Index
from ..logger import elapsed_ms
from .contracts import RagComponents, RagRetriever

logger = logging.getLogger(__name__)


class FragmentIndexRetriever:
    """Адаптер любого `FragmentIndex` (например `DbBm25Index`) под контракт `RagRetriever`."""

    def __init__(self, index: FragmentIndex, *, default_limit: int = 5) -> None:
        self._index = index
        self._default_limit = default_limit

    def retrieve(
        self, corpus_id: str, query: str, *, limit: int | None = None
    ) -> Sequence[Fragment]:
        return self._index.search(
            corpus_id, query, limit=self._default_limit if limit is None else limit
        )


class Bm25Retriever:
    """Адаптер `Bm25Index` под контракт `RagRetriever`.

    Поддерживает два режима:
    - фиксированный индекс (`index=...`): отвечает только для `index.corpus_id`,
      для остальных корпусов возвращает пустой список (изоляция корпусов);
    - многокорпусный режим (`index=None`): лениво загружает и кэширует
      `Bm25Index(corpus_id, data_dir=data_dir)` для каждого запрошенного корпуса.
    """

    def __init__(
        self,
        index: Bm25Index | None = None,
        *,
        data_dir: Path | None = None,
    ) -> None:
        self._fixed_index = index
        self._data_dir = data_dir
        self._indices: dict[str, Bm25Index] = {}
        if index is not None:
            self._indices[index.corpus_id] = index

    def retrieve(
        self, corpus_id: str, query: str, *, limit: int | None = None
    ) -> Sequence[Fragment]:
        started = perf_counter()
        index = self._indices.get(corpus_id)
        if index is None and self._fixed_index is None:
            index = Bm25Index(corpus_id, data_dir=self._data_dir)
            self._indices[corpus_id] = index
        fragments = index.retrieve(query, limit=limit) if index is not None else []
        logger.info("rag.bm25", extra={"fields": {
            "corpus_id": corpus_id, "fragments": len(fragments), "duration_ms": elapsed_ms(started),
        }})
        return fragments


def build_bm25_rag_components(
    dataset_name: str | None = None,
    *,
    data_dir: Path | None = None,
) -> RagComponents:
    """Собирает `RagComponents` поверх лексического индекса BM25.

    Если задано `dataset_name`, индекс строится сразу; иначе корпусы
    подгружаются лениво по `corpus_id`.
    """
    index = Bm25Index(dataset_name, data_dir=data_dir) if dataset_name is not None else None
    retriever: RagRetriever = Bm25Retriever(index=index, data_dir=data_dir)
    return RagComponents(retriever=retriever)
