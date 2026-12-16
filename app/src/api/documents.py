import tempfile
from pathlib import Path, PurePosixPath
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, File, HTTPException, Response, UploadFile

from ..data.storage import CorpusBusyError, DocumentExistsError
from .dependencies import FileManager, Indexer, Manager
from .schemas.common import NOT_FOUND, UNAVAILABLE, ErrorResponse
from .schemas.documents import DocumentOut, IndexReportOut, IngestProgressOut

router = APIRouter(
    prefix="/corpora/{corpus_id}/documents",
    tags=["Документы"],
    responses={**NOT_FOUND, **UNAVAILABLE},
)

MEDIA_TYPES = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}
UPLOAD_ERRORS = {
    400: {"model": ErrorResponse, "description": "Некорректное имя файла или multipart-запрос"},
    415: {"model": ErrorResponse, "description": "Поддерживаются DOCX и TXT"},
}
Original = Annotated[UploadFile, File(description="Один документ DOCX или TXT в UTF-8")]
Archive = Annotated[UploadFile, File(description="Zip-архив документов корпуса")]
ARCHIVE_ERRORS = {
    409: {"model": ErrorResponse, "description": "Корпус уже индексируется"},
    415: {"model": ErrorResponse, "description": "Нужен zip-архив"},
}


def read_upload(file: UploadFile) -> tuple[str, bytes]:
    filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
    if not filename or not filename.isprintable():
        raise HTTPException(400, "Некорректное имя файла")

    if PurePosixPath(filename).suffix.lower() not in MEDIA_TYPES:
        raise HTTPException(415, "Поддерживаются DOCX и TXT")

    return filename, file.file.read()


@router.post("", response_model=DocumentOut, status_code=201, summary="Загрузить файл", responses=UPLOAD_ERRORS)
def add_document(corpus_id: str, file: Original, manager: FileManager):
    """Сохраняет оригинал в выбранном корпусе и возвращает статус индексации."""
    filename, content = read_upload(file)

    try:
        return manager.add_document(corpus_id, filename, content)
    except KeyError as error:
        raise HTTPException(404, "Корпус не найден") from error
    except DocumentExistsError as error:
        raise HTTPException(409, "Файл с таким именем уже есть в корпусе") from error
    except CorpusBusyError as error:
        raise HTTPException(409, "Корпус уже индексируется") from error


@router.post(
    "/archive",
    response_model=IndexReportOut,
    summary="Загрузить архив документов",
    responses=ARCHIVE_ERRORS,
)
def ingest_archive(corpus_id: str, file: Archive, indexer: Indexer):
    """Заменяет документы выбранного корпуса содержимым zip-архива и индексирует их."""
    filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
    if PurePosixPath(filename).suffix.lower() != ".zip":
        raise HTTPException(415, "Нужен zip-архив")

    content = file.file.read()
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / filename
        archive.write_bytes(content)
        try:
            return indexer.ingest_archive(corpus_id, archive)
        except KeyError as error:
            raise HTTPException(404, "Корпус не найден") from error
        except CorpusBusyError as error:
            raise HTTPException(409, "Корпус уже индексируется") from error


@router.get(
    "/archive/progress",
    response_model=IngestProgressOut,
    summary="Прогресс загрузки архива",
)
def archive_progress(corpus_id: str, manager: Manager):
    """Пока архив индексируется, возвращает число обработанных файлов и их общее число."""
    if manager.get_corpus(corpus_id) is None:
        raise HTTPException(404, "Корпус не найден")
    current = getattr(manager, "ingest_progress", None)
    if not callable(current):
        raise HTTPException(503, "Загрузка архива не подключена")
    progress = current(corpus_id)
    if progress is None:
        return IngestProgressOut(processed=0, total=0)
    return progress


@router.get("", response_model=list[DocumentOut], summary="Получить список документов")
def list_documents(corpus_id: str, manager: Manager):
    """Возвращает метаданные документов и состояние индексации каждого файла."""
    try:
        return manager.list_documents(corpus_id)
    except KeyError as error:
        raise HTTPException(404, "Корпус не найден") from error


@router.get("/{document_id}", response_model=DocumentOut, summary="Получить состояние документа")
def get_document(corpus_id: str, document_id: str, manager: Manager):
    """Возвращает имя файла, статус индексации и причину ошибки обработки."""
    document = manager.get_document(corpus_id, document_id)
    if document is None:
        raise HTTPException(404, "Документ не найден в выбранном корпусе")

    return document


@router.get(
    "/{document_id}/content",
    response_class=Response,
    summary="Скачать оригинал",
    responses={
        200: {
            "description": "Исходный файл с именем в Content-Disposition",
            "content": {
                media: {"schema": {"type": "string", "format": "binary"}}
                for media in MEDIA_TYPES.values()
            },
        },
    },
)
def get_content(corpus_id: str, document_id: str, manager: FileManager) -> Response:
    """Позволяет открыть документ по идентификаторам из ссылки на источник."""
    document = manager.get_document(corpus_id, document_id)
    if document is None:
        raise HTTPException(404, "Документ не найден в выбранном корпусе")

    try:
        content = manager.read_document(corpus_id, document_id)
    except KeyError as error:
        raise HTTPException(404, "Документ не найден в выбранном корпусе") from error
    except CorpusBusyError as error:
        raise HTTPException(409, "Корпус уже индексируется") from error

    return Response(
        content=content,
        media_type=MEDIA_TYPES.get(PurePosixPath(document.filename).suffix.lower(), "application/octet-stream"),
        headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(document.filename, safe="")},
    )


@router.put("/{document_id}", response_model=DocumentOut, summary="Заменить файл", responses=UPLOAD_ERRORS)
def replace_document(corpus_id: str, document_id: str, file: Original, manager: FileManager):
    """Сохраняет ID, заменяет оригинал и передаёт новую версию на индексацию."""
    filename, content = read_upload(file)

    try:
        return manager.replace_document(corpus_id, document_id, filename, content)
    except KeyError as error:
        raise HTTPException(404, "Документ не найден в выбранном корпусе") from error
    except DocumentExistsError as error:
        raise HTTPException(409, "Файл с таким именем уже есть в корпусе") from error
    except CorpusBusyError as error:
        raise HTTPException(409, "Корпус уже индексируется") from error


@router.delete("/{document_id}", status_code=204, summary="Удалить документ")
def delete_document(corpus_id: str, document_id: str, manager: FileManager) -> Response:
    """Удаляет документ и его фрагменты из выбранного корпуса."""
    try:
        manager.delete_document(corpus_id, document_id)
    except KeyError as error:
        raise HTTPException(404, "Документ не найден в выбранном корпусе") from error
    except CorpusBusyError as error:
        raise HTTPException(409, "Корпус уже индексируется") from error

    return Response(status_code=204)
