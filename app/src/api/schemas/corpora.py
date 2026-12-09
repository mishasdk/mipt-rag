from pydantic import BaseModel, ConfigDict, Field

from .common import NonEmptyText


class CorpusName(BaseModel):
    name: NonEmptyText = Field(description="Название корпуса", examples=["Регламенты"])


class CorpusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
