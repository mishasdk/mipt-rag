from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...search import Citation
from .common import NonEmptyText


class SearchBody(BaseModel):
    corpus_id: NonEmptyText = Field(examples=["demo"])
    message: NonEmptyText = Field(examples=["Кто проводит вводный инструктаж?"])
    allow_external: bool = Field(False, description="Разрешить агенту использовать внешний источник")
    method: Literal["rag", "bm25"] = Field(
        "rag",
        description="rag — гибридный поиск (pgvector + FTS), bm25 — лексический поиск BM25",
    )
    model: str | None = Field(
        None,
        description="Идентификатор LLM для ответа (если не задан — берётся LLM_MODEL из окружения)",
        examples=["openai/gpt-4o-mini"],
    )

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class SearchResponseOut(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "examples": [
                {
                    "message": "Срок составляет пять дней.",
                    "refused": False,
                    "citations": [{
                        "claim": "Срок составляет пять дней.",
                        "source": {
                            "corpus_id": "demo",
                            "document_id": "rules",
                            "filename": "Правила.docx",
                            "locator": "Раздел 3",
                        },
                    }],
                },
                {"message": "В источниках нет подтверждения.", "refused": True, "citations": []},
            ]
        },
    )

    message: str
    refused: bool = Field(description="Агенту не хватило подтверждений для ответа")
    citations: list[Citation]


class FragmentSearchBody(BaseModel):
    corpus_id: NonEmptyText = Field(examples=["demo"])
    query: NonEmptyText = Field(examples=["В какие дни выплачивается заработная плата?"])
    method: Literal["bm25", "rag"] = Field(
        description="bm25 — лексический индекс, rag — гибридный поиск фрагментов",
        examples=["bm25"],
    )
    limit: int = Field(5, ge=1, le=50, description="Сколько фрагментов вернуть")


class FragmentSourceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    corpus_id: str
    document_id: str
    filename: str
    locator: str


class FragmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    text: str
    score: float | None = None
    source: FragmentSourceOut
