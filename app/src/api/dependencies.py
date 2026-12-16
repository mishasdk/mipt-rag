from typing import Annotated, Protocol, runtime_checkable

from fastapi import Depends, HTTPException, Request

from ..data import CorpusManager, Document
from ..search import SearchAgent


def get_manager(request: Request) -> CorpusManager:
    manager = request.app.state.corpus_manager
    if manager is None:
        raise HTTPException(503, "Модуль корпусов не подключён")

    return manager


def get_agent(request: Request) -> SearchAgent:
    agent = request.app.state.search_agent
    if agent is None:
        raise HTTPException(503, "Модуль поиска не подключён")

    return agent


Manager = Annotated[CorpusManager, Depends(get_manager)]
Agent = Annotated[SearchAgent, Depends(get_agent)]


@runtime_checkable
class DocumentFileManager(CorpusManager, Protocol):
    """Расширение для работы с отдельными файлами через HTTP API."""

    def add_document(self, corpus_id: str, filename: str, content: bytes) -> Document: ...
    def read_document(self, corpus_id: str, document_id: str) -> bytes: ...
    def replace_document(
        self, corpus_id: str, document_id: str, filename: str, content: bytes
    ) -> Document: ...
    def delete_document(self, corpus_id: str, document_id: str) -> None: ...


def get_file_manager(manager: Manager) -> DocumentFileManager:
    if not isinstance(manager, DocumentFileManager):
        raise HTTPException(503, "Модуль операций с отдельными файлами не подключён")

    return manager


FileManager = Annotated[DocumentFileManager, Depends(get_file_manager)]


def get_indexer(manager: Manager):
    if not callable(getattr(manager, "ingest_archive", None)):
        raise HTTPException(503, "Загрузка архива не подключена")

    return manager


Indexer = Annotated[CorpusManager, Depends(get_indexer)]


def get_fragment_search(request: Request):
    indexes = {
        "bm25": getattr(request.app.state, "bm25_index", None),
        "rag": getattr(request.app.state, "rag_index", None),
    }

    def search(method: str, corpus_id: str, query: str, limit: int):
        index = indexes[method]
        if index is None:
            label = "BM25" if method == "bm25" else "RAG"
            raise HTTPException(503, f"Поиск фрагментов {label} не подключён")
        return index.search(corpus_id, query, limit=limit)

    return search


FragmentSearch = Annotated[object, Depends(get_fragment_search)]
