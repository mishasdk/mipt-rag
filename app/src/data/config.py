"""Настройки индексации.

Все значения читаются из переменных окружения. Чанкер по-прежнему режет текст
константами 1000 и 180; эти же числа лежат здесь и понадобятся при записи в БД.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _expand(value: str) -> str:
    """Подставляет ${VAR} и ${VAR:-default}, как это делает Compose в .env."""

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        found = os.environ.get(name)
        if found is None or found.strip() == "":
            return "" if default is None else default
        return found.strip()

    return _PLACEHOLDER.sub(replace, value)


def _database_url() -> str:
    raw = os.environ.get("DATABASE_URL")
    if raw is not None and raw.strip():
        return _expand(raw.strip())
    password = _env("POSTGRES_PASSWORD", "change_me")
    port = _env("POSTGRES_PORT", "5432")
    fastapi_env = _env("FASTAPI_ENV", "development")
    return f"postgresql://postgres:{password}@localhost:{port}/rag_{fastapi_env}"


@dataclass(frozen=True)
class IndexingSettings:
    database_url: str = "postgresql://postgres:change_me@localhost:5432/rag_development"
    dataset_archive: Path = Path("/data/Dataset_A.zip")
    corpus_name: str = "Dataset_A"
    supported_extensions: str = ".docx,.pdf,.txt,.md"
    max_archive_bytes: int = 209_715_200
    max_unpacked_bytes: int = 524_288_000
    max_files_in_archive: int = 5000
    chunk_size: int = 1000
    chunk_overlap: int = 180
    min_chunk_size: int = 80
    embedding_provider: str = "local"
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_dim: int = 768
    embedding_batch_size: int = 32
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    search_top_k: int = 5
    search_candidates_k: int = 30
    hybrid_rrf_k: int = 60
    hybrid_dense_weight: float = 1.0
    hybrid_fts_weight: float = 1.0

    @property
    def extensions_set(self) -> set[str]:
        return {
            ext.strip().lower()
            for ext in self.supported_extensions.split(",")
            if ext.strip()
        }

    @classmethod
    def from_env(cls) -> "IndexingSettings":
        return cls(
            database_url=_database_url(),
            dataset_archive=Path(_env("DATASET_ARCHIVE", str(cls.dataset_archive))),
            corpus_name=_env("CORPUS_NAME", cls.corpus_name),
            supported_extensions=_env("SUPPORTED_EXTENSIONS", cls.supported_extensions),
            max_archive_bytes=_env_int("MAX_ARCHIVE_BYTES", cls.max_archive_bytes),
            max_unpacked_bytes=_env_int("MAX_UNPACKED_BYTES", cls.max_unpacked_bytes),
            max_files_in_archive=_env_int("MAX_FILES_IN_ARCHIVE", cls.max_files_in_archive),
            chunk_size=_env_int("CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_env_int("CHUNK_OVERLAP", cls.chunk_overlap),
            min_chunk_size=_env_int("MIN_CHUNK_SIZE", cls.min_chunk_size),
            embedding_provider=_env("EMBEDDING_PROVIDER", cls.embedding_provider),
            embedding_model=_env("EMBEDDING_MODEL", cls.embedding_model),
            embedding_dim=_env_int("EMBEDDING_DIM", cls.embedding_dim),
            embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", cls.embedding_batch_size),
            embedding_api_base=_env("EMBEDDING_API_BASE", cls.embedding_api_base),
            embedding_api_key=_env("EMBEDDING_API_KEY", cls.embedding_api_key),
            search_top_k=_env_int("SEARCH_TOP_K", cls.search_top_k),
            search_candidates_k=_env_int("SEARCH_CANDIDATES_K", cls.search_candidates_k),
            hybrid_rrf_k=_env_int("HYBRID_RRF_K", cls.hybrid_rrf_k),
            hybrid_dense_weight=_env_float("HYBRID_DENSE_WEIGHT", cls.hybrid_dense_weight),
            hybrid_fts_weight=_env_float("HYBRID_FTS_WEIGHT", cls.hybrid_fts_weight),
        )
