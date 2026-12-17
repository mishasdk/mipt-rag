import logging
from http import HTTPStatus
from time import perf_counter
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .api import corpora, documents, health, search
from .config import APP_HOST, APP_PORT
from .data import CorpusManager, FragmentIndex
from .logger import elapsed_ms, init_logger, request_id
from .rag import RagRetriever
from .search import LLMError, SearchAgent, build_search_components

logger = logging.getLogger("src.main")


async def log_request(request: Request, call_next):
    rid = uuid4().hex
    token = request_id.set(rid)
    started = perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("http.error")
            status, detail = 500, "Внутренняя ошибка сервера."
            if isinstance(exc, LLMError):
                status, detail = 502, exc.public_detail
            response = JSONResponse({"detail": detail, "request_id": rid}, status_code=status)

        response.headers["X-Request-ID"] = rid
        route = getattr(request.scope.get("route"), "path", None)
        status = response.status_code
        level = logging.INFO
        if status >= 500:
            level = logging.ERROR
        elif status >= 400:
            level = logging.WARNING
        elif route in {"/api/v1/health", "/api/v1/corpora/{corpus_id}/documents/archive/progress"}:
            level = logging.DEBUG
        try:
            phrase = HTTPStatus(status).phrase
        except ValueError:
            phrase = ""
        logger.log(
            level, '"%s %s HTTP/%s" %d %s | %.2f ms',
            request.method, route or "<unmatched>", request.scope["http_version"],
            status, phrase, elapsed_ms(started),
        )
        return response
    finally:
        request_id.reset(token)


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
    init_logger()
    app = FastAPI(title="MIPT RAG API", version="1.0")
    app.middleware("http")(log_request)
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
    logger.info("api.ready", extra={"fields": {"port": APP_PORT}})
    uvicorn.run(application, host=APP_HOST, port=APP_PORT, access_log=False, log_config=None)


if __name__ == "__main__":
    serve()
