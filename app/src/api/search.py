from fastapi import APIRouter, HTTPException

from ..search import InvalidModelError, RetrieverUnavailableError, SearchRequest
from .dependencies import Agent, FragmentSearch, Manager
from .schemas.common import NOT_FOUND, UNAVAILABLE, ErrorResponse
from .schemas.search import FragmentOut, FragmentSearchBody, SearchBody, SearchResponseOut

router = APIRouter(tags=["Поиск"])


@router.post(
    "/search",
    response_model=SearchResponseOut,
    summary="Задать вопрос по корпусу",
    responses={
        **NOT_FOUND, **UNAVAILABLE,
        502: {"model": ErrorResponse, "description": "Не удалось получить ответ от модели"},
    },
    response_description="Ответ со ссылками или обоснованный отказ",
)
def search(body: SearchBody, manager: Manager, agent: Agent):
    """Передаёт агенту текст вопроса, ID корпуса, метод поиска (rag/bm25), модель LLM и разрешение на внешний поиск."""
    if manager.get_corpus(body.corpus_id) is None:
        raise HTTPException(404, "Корпус не найден")

    try:
        return agent.query(SearchRequest(**body.model_dump()))
    except InvalidModelError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RetrieverUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post(
    "/fragments",
    response_model=list[FragmentOut],
    summary="Найти фрагменты",
    responses={**NOT_FOUND, **UNAVAILABLE},
    response_description="Фрагменты выбранного индекса, без ответа модели",
)
def find_fragments(body: FragmentSearchBody, manager: Manager, search_fragments: FragmentSearch):
    """Ищет фрагменты в корпусе. method=bm25 — лексический BM25, method=rag — гибридный поиск."""
    if manager.get_corpus(body.corpus_id) is None:
        raise HTTPException(404, "Корпус не найден")

    return search_fragments(body.method, body.corpus_id, body.query, body.limit)
