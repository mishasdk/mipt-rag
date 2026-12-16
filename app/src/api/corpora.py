from fastapi import APIRouter, HTTPException, Response

from .dependencies import Manager
from .schemas.common import NOT_FOUND, UNAVAILABLE
from .schemas.corpora import CorpusName, CorpusOut

router = APIRouter(prefix="/corpora", tags=["Корпусы"], responses=UNAVAILABLE)


@router.post("", response_model=CorpusOut, status_code=201, summary="Создать корпус")
def create_corpus(body: CorpusName, manager: Manager):
    """Создаёт пустой корпус и возвращает его идентификатор."""
    return manager.create_corpus(body.name)


@router.get("", response_model=list[CorpusOut], summary="Получить список корпусов")
def list_corpora(manager: Manager):
    """Возвращает доступные корпусы для выбора в чате."""
    return manager.list_corpora()


@router.get("/{corpus_id}", response_model=CorpusOut, responses=NOT_FOUND, summary="Получить корпус")
def get_corpus(corpus_id: str, manager: Manager):
    """Возвращает идентификатор и текущее название корпуса."""
    corpus = manager.get_corpus(corpus_id)
    if corpus is None:
        raise HTTPException(404, "Корпус не найден")

    return corpus


@router.patch("/{corpus_id}", response_model=CorpusOut, responses=NOT_FOUND, summary="Переименовать корпус")
def rename_corpus(corpus_id: str, body: CorpusName, manager: Manager):
    """Обновляет название и сохраняет идентификатор корпуса."""
    try:
        return manager.rename_corpus(corpus_id, body.name)
    except KeyError as error:
        raise HTTPException(404, "Корпус не найден") from error


@router.delete("/{corpus_id}", status_code=204, responses=NOT_FOUND, summary="Удалить корпус")
def delete_corpus(corpus_id: str, manager: Manager) -> Response:
    """Удаляет корпус вместе с оригиналами документов и их фрагментами."""
    try:
        manager.delete_corpus(corpus_id)
    except KeyError as error:
        raise HTTPException(404, "Корпус не найден") from error

    return Response(status_code=204)
