from pydantic import BaseModel, ConfigDict, Field

from ...data import IndexStatus


class IndexFailureOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    filename: str
    reason: str


class IngestProgressOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    processed: int = Field(description="Сколько файлов архива уже обработано")
    total: int = Field(description="Сколько файлов в архиве нужно обработать")


class IndexReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    indexed_documents: int = Field(description="Сколько файлов проиндексировано")
    failures: list[IndexFailureOut] = Field(description="Файлы, которые не попали в индекс")


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    corpus_id: str
    filename: str
    index_status: IndexStatus
    index_error: str | None = Field(description="Причина ошибки обработки, если она возникла")
