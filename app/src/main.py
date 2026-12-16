import uvicorn
from fastapi import FastAPI

from .api import corpora, documents, health, search
from .config import APP_HOST, APP_PORT
from .data import CorpusManager, FragmentIndex
from .rag import RagRetriever
from .search import SearchAgent, build_search_components


def init_components(
    app: FastAPI,
    corpus_manager: CorpusManager | None,
    search_agent: SearchAgent | None,
    retriever: RagRetriever | None,
    baseline: FragmentIndex | None,
) -> None:
    if search_agent is None and (retriever is not None or baseline is not None):
        search_agent = build_search_components(
            retriever, bm25_retriever=baseline
        ).agent

    app.state.corpus_manager = corpus_manager
    app.state.search_agent = search_agent
    app.state.rag_index = retriever if callable(getattr(retriever, "search", None)) else None
    app.state.bm25_index = baseline


def init_api(app: FastAPI) -> None:
    for router in (health.router, corpora.router, documents.router, search.router):
        app.include_router(router, prefix="/api/v1")


def create_app(
    *,
    corpus_manager: CorpusManager | None = None,
    search_agent: SearchAgent | None = None,
    retriever: RagRetriever | None = None,
    baseline: FragmentIndex | None = None,
) -> FastAPI:
    app = FastAPI(title="MIPT RAG API", version="1.0")
    init_components(app, corpus_manager, search_agent, retriever, baseline)
    init_api(app)

    return app


app = create_app()


def serve() -> None:
    """Процесс API: корпус из PostgreSQL и гибридный поиск."""
    from .data.factory import build_data_components

    components = build_data_components()
    application = create_app(
        corpus_manager=components.corpora,
        retriever=components.fragments,
        baseline=components.baseline,
    )
    uvicorn.run(application, host=APP_HOST, port=APP_PORT)


if __name__ == "__main__":
    serve()
