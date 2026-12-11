from pydantic import BaseModel, ConfigDict, Field

from ...search import Citation
from .common import NonEmptyText


class SearchBody(BaseModel):
    corpus_id: NonEmptyText = Field(examples=["demo"])
    message: NonEmptyText = Field(examples=["Кто проводит вводный инструктаж?"])
    allow_external: bool = Field(False, description="Разрешить агенту использовать внешний источник")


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
