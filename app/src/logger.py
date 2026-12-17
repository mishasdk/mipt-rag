"""Общий текстовый журнал API и Uvicorn в stderr."""

import logging
import os
import traceback
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_MSK = timezone(timedelta(hours=3), "MSK")


def elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 2)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, _MSK)
        stamp = timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        module = record.name.removeprefix("src.")
        parts = [
            f"{stamp} MSK | {record.levelname:<7} | {module} | {record.getMessage()}"
        ]
        for key, value in getattr(record, "fields", {}).items():
            if value is not None:
                parts.append(f"{key}={value}")
        if record.exc_info:
            # Тексты исключений могут содержать тело ответа провайдера или SQL с данными.
            error, _, tb = record.exc_info
            if error:
                parts.append(f"error_type={error.__name__}")
            frames = traceback.extract_tb(tb, limit=-5)
            if frames:
                stack = " > ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames)
                parts.append(f"| {stack}")
        if rid := request_id.get():
            parts.append(f"| request_id={rid}")
        return " ".join(parts).replace("\r", r"\r").replace("\n", r"\n").replace("\x1b", r"\x1b")


def init_logger() -> None:
    """Повторное создание FastAPI не добавляет дублирующих обработчиков."""
    level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    handler = next((h for h in logging.getLogger(__package__).handlers if h.name == "mipt-rag"), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler.name = "mipt-rag"
        handler.setFormatter(TextFormatter())

    for name in (__package__, "uvicorn"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.getLevelNamesMapping().get(level, logging.INFO))
        logger.propagate = False
        logger.addHandler(handler)
