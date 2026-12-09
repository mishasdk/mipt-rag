from fastapi import APIRouter

from .schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Проверить доступность API",
    description="Показывает, что процесс сервера принимает HTTP-запросы.",
    response_description="Сервер доступен",
)
def health() -> HealthResponse:
    return HealthResponse(status="ok")
