from pydantic import BaseModel, ConfigDict, Field

from ...data import IndexStatus


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    corpus_id: str
    filename: str
    index_status: IndexStatus
    index_error: str | None = Field(description="Причина ошибки обработки, если она возникла")
