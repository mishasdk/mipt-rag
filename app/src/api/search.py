from fastapi import APIRouter, HTTPException

from ..search import SearchRequest
from .dependencies import Agent, FragmentSearch, Manager
from .schemas.common import NOT_FOUND, UNAVAILABLE
from .schemas.search import FragmentOut, FragmentSearchBody, SearchBody, SearchResponseOut

router = APIRouter(tags=["Поиск"])


@router.post(
    "/search",
    response_model=SearchResponseOut,
    summary="Задать вопрос по корпусу",
    responses={**NOT_FOUND, **UNAVAILABLE},
    response_description="Ответ со ссылками или обоснованный отказ",
)
def search(body: SearchBody, manager: Manager, agent: Agent):
    """Передаёт агенту текст вопроса, ID корпуса и разрешение на внешний поиск."""
    if manager.get_corpus(body.corpus_id) is None:
        raise HTTPException(404, "Корпус не найден")

    return agent.query(SearchRequest(**body.model_dump()))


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
