from typing import Annotated

from pydantic import BaseModel, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ErrorResponse(BaseModel):
    detail: str


NOT_FOUND = {404: {"model": ErrorResponse, "description": "Корпус или документ не найден"}}
UNAVAILABLE = {503: {"model": ErrorResponse, "description": "Компонент сервиса недоступен"}}
