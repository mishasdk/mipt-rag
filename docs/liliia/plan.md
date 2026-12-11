# Подробное техническое решение: модуль «Корпус и индексация» (`PostgreSQL + pgvector + FTS`)

Документ описывает пошаговую архитектуру и план реализации модуля индексации и поиска для проекта `mipt-rag`. Написан так, чтобы его можно было реализовать последовательно шаг за шагом, без скрытых зависимостей.

---

## 1. Цель и ключевые требования

Модуль «Корпус и индексация» отвечает за:
1. Единовременную загрузку корпуса: пользователь один раз передаёт zip-архив через интерфейс. Сервис распаковывает его и индексирует все документы за один прогон.
2. Извлечение текста (включая таблицы!), очистку и разбиение на фрагменты (чанки) с сохранением привязки к месту в оригинальном документе.
3. Вычисление эмбеддингов и сохранение данных в `PostgreSQL` (`pgvector` + полнотекстовый индекс `tsvector`).
4. Операции с корпусом: создание из архива, просмотр документов и отчёта, удаление корпуса вместе с индексом. Поштучная дозагрузка, замена и удаление отдельных файлов не входят в сценарий.
5. Изоляцию ошибок на уровне файла и выдачу отчёта об ошибках чтения/индексации.
6. Гибридный поиск (векторный + полнотекстовый) строго в пределах выбранного `corpus_id`.
7. **Главное правило хакатона**: переход с `Dataset A` на `Dataset B` после freeze выполняется **без правки кода, моделей, промптов и порогов**. Новый корпус — другой zip через тот же интерфейс (для автопроверки — тот же CLI с другим путём к архиву). Форматы, чанкинг и эмбеддинги остаются в конфигурации.

### 1.1. Единовременная загрузка zip через интерфейс

Пользователь не указывает каталог на диске и не загружает документы по одному. В интерфейсе одно действие: выбрать `.zip` и отправить его на сервер. Архив — это весь корпус.

Что делает сервер за один запрос:

1. Принимает архив (`multipart/form-data`, поле `file`). Всё, кроме `.zip`, отклоняет.
2. Проверяет лимиты размера архива, распакованного объёма и числа файлов.
3. Распаковывает во временный каталог. Запись с `..`, абсолютным путём или выходом за пределы каталога останавливает весь прогон (zip-slip), чанки не пишутся. Служебное (`__MACOSX`, `.DS_Store`, `~$...`) пропускается.
4. Один раз индексирует распакованный каталог: каждый файл проходит `parse → clean → chunk → embed → запись в БД`. Ошибка одного файла не останавливает остальные.
5. Сохраняет один отчёт (`ingestion_runs`) и возвращает его в интерфейс: сколько файлов проиндексировано и список ошибок с именем файла и причиной.
6. Удаляет временный каталог.

Повторная отправка архива в тот же корпус — снова один прогон, а не дополнение. Документы и чанки этого корпуса удаляются и строятся заново. После прогона индекс совпадает с последним zip и не содержит файлов из прошлого архива.

`manifest.jsonl` по-прежнему необязателен: если он лежит в архиве, метаданные читаются из него; если нет — название берётся из текста документа или из имени файла.

### Что важно знать про реальные данные (`Dataset A`)
По результатам анализа `mipt-rag/data/Dataset_A`:
- Всего **88 файлов `.docx`**, суммарно ~1.77 млн символов (в среднем ~20 тыс. символов на файл; от 414 до 166 тыс. символов). При чанке ~1000 символов это всего **~2 000–2 500 чанков** — для `PostgreSQL + pgvector` это очень лёгкая нагрузка.
- В документах **378 таблиц** (например, в `A-HR-006.docx` — 25 таблиц). **Если читать только `doc.paragraphs`, все таблицы будут потеряны.** Нужно обходить тело документа целиком (абзацы и таблицы в порядке следования).
- Почти все абзацы имеют стиль `Normal` (`None`), стиль `Heading1` стоит только у названия документа. Поэтому заголовки разделов нужно определять не только по стилям Word, но и по тексту (например, `Раздел 1.`, `1. Общие положения`, `Приложение 1`).
- В 24 OCR-документах есть маркеры вида `[страница 1]`, `[страница 2]` — их можно использовать, чтобы записывать номер страницы для ссылок.
- Рядом с документами лежит `manifest.jsonl` (`id`, `title`, `topic`, `sha256`). **Нельзя делать `manifest.jsonl` обязательным**: в `Dataset B` его может не быть, или в нём могут быть другие поля, а файлы могут оказаться `.pdf`, `.txt`, `.md`.

---

## 2. Общая архитектура

```mermaid
flowchart LR
    subgraph inputs [Источник данных]
        Zip["Zip-архив через интерфейс"]
    end

    subgraph pipeline [Пайплайн индексации app/src/data]
        Cfg["Config (.env)"]
        Parser["Parsers (DOCX / PDF / TXT / MD)"]
        Cleaner["Cleaner (очистка текста)"]
        Chunker["Chunker (разбиение + location)"]
        Embedder["EmbeddingClient (локальный / API)"]
        Storage["FragmentStorage (ACID-запись + отчёт)"]
    end

    subgraph db [PostgreSQL + pgvector]
        PG_Meta["Таблицы corpora, documents, ingestion_runs"]
        PG_Chunks["Таблица chunks (HNSW vector + GIN tsvector)"]
    end

    subgraph search [Поиск]
        Searcher["FragmentSearcher (Hybrid RRF)"]
        RAG["Модуль Поиск и ответы (LLM)"]
    end

    Zip --> Storage
    Cfg --> Storage
    Cfg --> Searcher
    Storage --> Parser --> Cleaner --> Chunker --> Embedder --> PG_Chunks
    Storage --> PG_Meta
    RAG -->|"corpus_id, query, top_k"| Searcher
    Searcher -->|"embed_query"| Embedder
    Searcher -->|"Hybrid SQL (cosine + FTS)"| PG_Chunks
    Searcher -->|"SearchResult[] с location"| RAG
```

---

## 3. Структура файлов в репозитории

Все новые файлы модуля ложатся в уже существующую структуру `mipt-rag/`:

```text
mipt-rag/
├── docker-compose.yml              # Сервисы: db (pgvector) и app (FastAPI)
├── .env.example                    # Шаблон переменных окружения (без секретов!)
├── app/
│   ├── Dockerfile                  # Сборка Python-приложения
│   ├── requirements.txt            # Зависимости Python
│   ├── tests/
│   │   └── test_indexing.py        # Автотесты парсера, чанкера, CRUD, изоляции корпусов и ошибок
│   └── src/
│       ├── main.py                 # FastAPI app (подключает роутеры)
│       ├── api/
│       │   ├── health.py           # Уже есть; можно добавить проверку подключения к БД
│       │   └── corpora.py          # REST: один zip на корпус, список документов, отчёт индексации
│       ├── data/
│       │   ├── __init__.py
│       │   ├── config.py           # Настройки через pydantic-settings (.env)
│       │   ├── contracts.py        # Уже есть; публичные контракты модуля (источник истины)
│       │   ├── db.py               # Подключение к PostgreSQL, пул, инициализация схемы
│       │   ├── schema.sql          # DDL-скрипт создания таблиц и индексов
│       │   ├── parsers.py          # Парсеры .docx (с таблицами!), .pdf, .txt, .md
│       │   ├── cleaner.py          # Нормализация и очистка текста
│       │   ├── chunker.py          # Разбиение на чанки с сохранением location
│       │   ├── embeddings.py       # Адаптер эмбеддингов (локальный и OpenAI-совместимый API)
│       │   ├── storage.py          # FragmentStorage: CRUD + транзакционная индексация + отчёт
│       │   ├── searcher.py         # FragmentSearcher: гибридный поиск (pgvector + FTS + RRF)
│       │   └── baseline.py         # TfidfBaseline: лексический TF-IDF поиск для сравнения в оценке
│       └── scripts/
│           └── ingest.py           # CLI: тот же пайплайн по пути к zip (для проверки, не для пользователя)
```

### Зависимости (`app/requirements.txt`)

К уже имеющимся `fastapi`, `uvicorn`, `httpx` добавляем:

```text
psycopg[binary]==3.2.6          # Современный драйвер PostgreSQL для Python 3
psycopg-pool==3.2.6             # Пул соединений с БД
pgvector==0.3.6                 # Регистрация типа vector в psycopg
pydantic-settings==2.8.1        # Чтение конфигурации из .env
python-docx==1.1.2              # Парсинг .docx (абзацы и таблицы)
pymupdf==1.25.3                 # Быстрый парсинг .pdf (на случай PDF в Dataset B)
python-multipart==0.0.20        # Приём одного zip-архива через FastAPI UploadFile
sentence-transformers==3.4.1    # Локальные эмбеддинги (если EMBEDDING_PROVIDER=local)
scikit-learn==1.6.1             # TfidfVectorizer для лексического бейзлайна
pytest==8.3.5                   # Тесты
```

> **Совет джуну про размер Docker-образа**: если `sentence-transformers` ставит тяжёлый CUDA-версии PyTorch (~3 ГБ), а запускаетесь на CPU/Mac, ставьте CPU-версию PyTorch в `Dockerfile`:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu` перед `pip install -r requirements.txt`.

---

## 4. Docker Compose и конфигурация (переносимость A -> B)

### 4.1. Файл `.env.example`

```env
# --- База данных ---
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=rag_password
POSTGRES_DB=rag_db
DATABASE_URL=postgresql://rag_user:rag_password@db:5432/rag_db

# --- Загрузка корпуса (МЕНЯЕТСЯ ПРИ ПЕРЕХОДЕ НА DATASET B) ---
# Интерфейс принимает zip напрямую. Путь ниже — для CLI и автопроверки, тот же пайплайн.
DATASET_ARCHIVE=/data/Dataset_A.zip
CORPUS_NAME=Dataset_A
SUPPORTED_EXTENSIONS=.docx,.pdf,.txt,.md
MAX_ARCHIVE_BYTES=209715200
MAX_UNPACKED_BYTES=524288000
MAX_FILES_IN_ARCHIVE=5000

# --- Параметры чанкинга (ФИКСИРУЮТСЯ ДО FREEZE) ---
CHUNK_SIZE=1000
CHUNK_OVERLAP=180
MIN_CHUNK_SIZE=80

# --- Эмбеддинги (ФИКСИРУЮТСЯ ДО FREEZE) ---
# local — модель через sentence-transformers; api — OpenAI-совместимый эндпоинт
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=intfloat/multilingual-e5-base
EMBEDDING_DIM=768
EMBEDDING_BATCH_SIZE=32
# Заполняются только если EMBEDDING_PROVIDER=api (ключи вне репозитория!)
EMBEDDING_API_BASE=
EMBEDDING_API_KEY=

# --- Поиск (ФИКСИРУЮТСЯ ДО FREEZE) ---
SEARCH_TOP_K=5
SEARCH_CANDIDATES_K=30
HYBRID_RRF_K=60
HYBRID_DENSE_WEIGHT=1.0
HYBRID_FTS_WEIGHT=1.0
```

### 4.2. Файл `docker-compose.yml`

```yaml
services:
  db:
    image: pgvector/pgvector:pg16
    container_name: rag-postgres
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-rag_user}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-rag_password}
      POSTGRES_DB: ${POSTGRES_DB:-rag_db}
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${POSTGRES_USER:-rag_user} -d ${POSTGRES_DB:-rag_db}"]
      interval: 5s
      timeout: 5s
      retries: 10

  app:
    build:
      context: ./app
    container_name: rag-app
    env_file:
      - .env
    ports:
      - "8000:8000"
    depends_on:
      db:
        condition: service_healthy
    volumes:
      # Zip для CLI-проверки. Загрузка из интерфейса пишется во временный каталог контейнера.
      - ./data:/data:ro
      # Кэш HuggingFace, чтобы модель эмбеддингов не скачивалась при каждом перезапуске
      - hf_cache:/root/.cache/huggingface
    command: uvicorn src.main:app --host 0.0.0.0 --port 8000

volumes:
  pgdata:
  hf_cache:
```

### 4.3. Как происходит переход на `Dataset B` (после freeze)

Ни одной строки кода не меняется. Пользователь загружает zip `Dataset B` через интерфейс в новый корпус. Повторная загрузка в уже существующий корпус пересобирает его целиком, а не дополняет файлами.

Для проверки без UI тот же пайплайн запускается по пути к архиву:

```bash
DATASET_ARCHIVE=/data/Dataset_B.zip CORPUS_NAME=Dataset_B \
  docker compose run --rm app python -m src.scripts.ingest --report-out /tmp/report_b.json
```

Или меняются две строки в `.env` (`DATASET_ARCHIVE` и `CORPUS_NAME`) и выполняется `docker compose run --rm app python -m src.scripts.ingest`.

---

## 5. Схема базы данных (`app/src/data/schema.sql`)

> **Важно**: размерность вектора (`{EMBEDDING_DIM}`) подставляется из конфига при первой инициализации схемы (например, `768` для `intfloat/multilingual-e5-base` или `1024` для `BAAI/bge-m3`), чтобы не хардкодить её в нескольких местах.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Корпуса (Dataset A, Dataset B, пользовательские корпуса из UI)
CREATE TABLE IF NOT EXISTS corpora (
    id          UUID PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. Документы внутри корпуса
CREATE TABLE IF NOT EXISTS documents (
    id            UUID PRIMARY KEY,
    corpus_id     UUID NOT NULL REFERENCES corpora(id) ON DELETE CASCADE,
    external_id   TEXT,                          -- например, A-HR-001 (из manifest или имени файла)
    filename      TEXT NOT NULL,                 -- имя файла (уникально в рамках корпуса)
    title         TEXT NOT NULL,                 -- человекочитаемое название
    topic         TEXT NOT NULL DEFAULT '',      -- тема (если есть в manifest)
    sha256        TEXT NOT NULL DEFAULT '',      -- хэш файла для идемпотентности и детекции изменений
    source_path   TEXT NOT NULL DEFAULT '',      -- путь файла внутри загруженного zip
    status        TEXT NOT NULL DEFAULT 'pending', -- pending | indexed | failed
    error_message TEXT,                          -- причина ошибки (если status = 'failed')
    chunks_count  INTEGER NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (corpus_id, filename)
);

-- 3. Фрагменты (чанки) с векторным и полнотекстовым индексом
CREATE TABLE IF NOT EXISTS chunks (
    id          UUID PRIMARY KEY,
    corpus_id   UUID NOT NULL REFERENCES corpora(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,                -- порядковый номер чанка в документе (0, 1, 2...)
    content     TEXT NOT NULL,                   -- чистый текст фрагмента (для LLM и показа в UI)
    search_text TEXT NOT NULL,                   -- title + section + content (для улучшения FTS)
    location    JSONB NOT NULL,                  -- {"section": "...", "page": 3, "paragraph_start": 10, "paragraph_end": 14}
    embedding   vector({EMBEDDING_DIM}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('russian', search_text)
                ) STORED,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

-- 4. Журнал единовременных прогонов zip (для отчёта об ошибках)
CREATE TABLE IF NOT EXISTS ingestion_runs (
    id           UUID PRIMARY KEY,
    corpus_id    UUID NOT NULL REFERENCES corpora(id) ON DELETE CASCADE,
    source_dir   TEXT NOT NULL,                  -- имя загруженного zip-архива
    total_files  INTEGER NOT NULL DEFAULT 0,
    indexed      INTEGER NOT NULL DEFAULT 0,
    skipped      INTEGER NOT NULL DEFAULT 0,
    failed       INTEGER NOT NULL DEFAULT 0,
    errors_json  JSONB NOT NULL DEFAULT '[]'::jsonb, -- [{"filename": "...", "reason": "..."}]
    duration_sec DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Индексы для быстрого поиска и фильтрации по корпусу
CREATE INDEX IF NOT EXISTS idx_documents_corpus_id ON documents (corpus_id);
CREATE INDEX IF NOT EXISTS idx_chunks_corpus_id ON chunks (corpus_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks (document_id);

-- Полнотекстовый GIN-индекс (русская морфология)
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);

-- Векторный HNSW-индекс (косинусное расстояние)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

### Почему эта схема удобна
- `ON DELETE CASCADE` гарантирует: удалили документ → автоматически удалились все его чанки; удалили корпус → удалились все документы и чанки. Никакого мусора в индексе.
- `tsv ... GENERATED ALWAYS AS (...) STORED` — Postgres сам пересчитывает полнотекстовый индекс при каждом `INSERT` в `chunks`.
- `UNIQUE (corpus_id, filename)` не даёт записать два документа с одним именем внутри одного прогона архива.
- Повторная загрузка zip в тот же корпус не дополняет индекс: перед новым прогоном документы и чанки этого корпуса удаляются.

---

## 6. Подробная реализация каждого модуля

### 6.1. Конфигурация (`app/src/data/config.py`)

Используйте `pydantic-settings`. Все параметры доступны через один объект `settings = IndexingSettings()`.

```python
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class IndexingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag_user:rag_password@localhost:5432/rag_db"

    dataset_archive: Path = Path("/data/Dataset_A.zip")
    corpus_name: str = "Dataset_A"
    supported_extensions: str = ".docx,.pdf,.txt,.md"
    max_archive_bytes: int = 209_715_200
    max_unpacked_bytes: int = 524_288_000
    max_files_in_archive: int = 5000

    chunk_size: int = 1000
    chunk_overlap: int = 180
    min_chunk_size: int = 80

    embedding_provider: str = "local"  # "local" | "api"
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
        return {ext.strip().lower() for ext in self.supported_extensions.split(",") if ext.strip()}
```

### 6.2. Контракты данных (`app/src/data/contracts.py`)

Источник истины для публичных типов модуля — `app/src/data/contracts.py` (реэкспорт через `app/src/data/__init__.py`). Модуль «Поиск и ответы» уже импортирует оттуда `DocumentLocation`, поэтому отдельный файл моделей не заводим, а имена из этого плана сводим к контрактам:

| В плане | В `contracts.py` |
| --- | --- |
| `SearchResult` | `Fragment` (+ `DocumentLocation` в поле `source`) |
| `location` (dict) | `DocumentLocation.locator` (строка, например `"Раздел 2, стр. 4, абз. 25–31"`) |
| `IngestionReport` | `IndexReport` |
| `DocumentError` | `IndexFailure` |
| `status` / `error_message` документа | `Document.index_status` / `Document.index_error` |
| `FragmentSearcher.search` | `FragmentIndex.search(corpus_id, query, *, limit)`, поле `DataComponents.fragments` |
| `TfidfBaseline.search` | тот же `FragmentIndex`, поле `DataComponents.baseline` |
| операции с корпусом в `FragmentStorage` | `CorpusManager` |
| `ingest_archive` | `CorpusIndexer.ingest_archive(corpus_id, archive)`; `ingest_directory` и `upsert_document` — внутренние шаги, в контракт не входят |

Идентификаторы в контрактах — `str`, поэтому `UUID` из БД отдаём наружу через `str(uuid)`. Статус `indexing` из `IndexStatus` нужно добавить в допустимые значения `documents.status`.

Внутренние типы пайплайна наружу не выходят и в контракты не попадают. Они лежат рядом с кодом, который их создаёт:

```python
# parsers.py
@dataclass
class ParsedBlock:
    """Один логический блок документа (абзац или таблица)."""
    text: str
    block_type: str          # "heading" | "paragraph" | "table"
    section: str             # текущий заголовок раздела
    page: int | None         # номер страницы, если удалось определить
    paragraph_idx: int       # порядковый номер блока в документе (1-based)


# chunker.py
@dataclass
class ChunkDraft:
    """Готовый фрагмент до записи в БД."""
    chunk_index: int
    content: str
    search_text: str
    location: dict[str, Any] # {"section": ..., "page": ..., "paragraph_start": ..., "paragraph_end": ...}
```

Структурированный `location` хранится в `chunks.location` (JSONB), а в `DocumentLocation.locator` при выдаче из `FragmentIndex.search` превращается в строку.

### 6.3. Подключение к БД (`app/src/data/db.py`)

Важный нюанс с `pgvector` и `psycopg`: на **каждом новом соединении** нужно вызвать `register_vector(conn)`, иначе `psycopg` не поймёт тип `vector`. В пуле `ConnectionPool` это делается одной строкой через `configure=register_vector`:

```python
from pathlib import Path
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector


def create_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=10,
        configure=register_vector,
        open=True,
    )


def init_schema(pool: ConnectionPool, embedding_dim: int) -> None:
    sql_path = Path(__file__).parent / "schema.sql"
    ddl = sql_path.read_text(encoding="utf-8").replace("{EMBEDDING_DIM}", str(embedding_dim))
    with pool.connection() as conn:
        # Сначала включаем расширение, чтобы register_vector работал корректно
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
        conn.execute(ddl)
        conn.commit()
```

### 6.4. Парсеры документов (`app/src/data/parsers.py`)

Сделайте общий роутер `parse_file(path: Path) -> tuple[str | None, list[ParsedBlock]]` (возвращает найденный `title` и список блоков).

#### Правильный парсинг `.docx` (с таблицами, разделами и номерами страниц!)
Типичная ошибка — писать `for p in doc.paragraphs`. Так вы потеряете все 378 таблиц! Вместо этого итерируйтесь по дочерним тегам `doc.element.body`:

```python
import re
from pathlib import Path
from docx import Document
from docx.document import Document as _Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

PAGE_MARKER_RE = re.compile(r"^\[страница\s+(\d+)\]$", re.IGNORECASE)
HEADING_TEXT_RE = re.compile(
    r"^(Раздел\s+\d+|Глава\s+\d+|Приложение\s+\d+|\d+(?:\.\d+){0,2}\.\s+[А-ЯЁA-Z])"
)


def iter_docx_items(doc: _Document):
    """Возвращает абзацы и таблицы ровно в том порядке, в каком они идут в файле."""
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def table_to_markdown(table: Table) -> str:
    """Преобразует таблицу DOCX в читаемый текстовый вид с сохранением структуры строк."""
    rows: list[str] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)
```

Логика обхода одного `.docx`:
1. Заводим `current_section = "Общие сведения"`, `current_page = None`, `extracted_title = None`, `para_idx = 0`.
2. Для каждого элемента из `iter_docx_items(doc)`:
   - Если это `Paragraph`:
     - Берём `text = p.text.strip()`. Если пусто — пропускаем.
     - Проверяем `PAGE_MARKER_RE.match(text)`: если совпало (например `[страница 3]`), обновляем `current_page = int(m.group(1))` и **не добавляем** сам маркер в текст.
     - Проверяем стиль `p.style.name` (`Heading 1` / `Heading1`): если это первый `Heading 1` — сохраняем как `extracted_title`.
     - Если стиль начинается на `Heading` или `HEADING_TEXT_RE.match(text)` и длина строки < 160 символов (и нет длинного многоточия как в оглавлении `……`) → обновляем `current_section = text` и добавляем блок с `block_type="heading"`.
     - Иначе → увеличиваем `para_idx` и добавляем `ParsedBlock(text, "paragraph", current_section, current_page, para_idx)`.
   - Если это `Table`:
     - Преобразуем через `table_to_markdown(item)`. Если не пусто → увеличиваем `para_idx` и добавляем `ParsedBlock(md_text, "table", current_section, current_page, para_idx)`.

#### Поддержка других форматов (для переносимости на `Dataset B`)
- **`.pdf`** (через `fitz` / `pymupdf`): идём по `for page_num, page in enumerate(doc, start=1):`, извлекаем текст `page.get_text("text")`, режем на абзацы по `\n\n`, ставим `page=page_num`. Если страница без текстового слоя (скан без OCR) — логируем предупреждение, а если весь PDF пустой → бросаем `EmptyDocumentError("PDF не содержит текстового слоя")`.
- **`.txt` / `.md`**: читаем `utf-8` (с fallback на `cp1251` — в российских документах часто встречается!). В `.md` строки вида `# ...` / `## ...` обновляют `current_section`.
- Неподдерживаемое расширение → бросаем `UnsupportedFormatError(f"Формат {ext} не поддерживается")`.

#### Опциональное чтение `manifest.jsonl`
Напишите вспомогательную функцию `load_manifest(dataset_dir: Path) -> dict[str, dict]`:
- Ищет `manifest.jsonl` в `dataset_dir` (или на уровень выше, если путь указан прямо на `documents/`).
- Если файла нет — спокойно возвращает `{}`.
- Если файл есть — строит словарь `{item["id"]: item}` (и сопоставляет с именем файла без расширения `file_path.stem`).

### 6.5. Очистка текста (`app/src/data/cleaner.py`)

Только **универсальные правила** (никаких костылей под конкретные слова из Dataset A!):
- Убрать нулевые байты `\x00` (иначе PostgreSQL кинет ошибку `invalid byte sequence`!), мягкие переносы `\u00ad`, неразрывные пробелы `\u00a0` → обычный пробел.
- Привести переносы строк `\r\n` / `\r` → `\n`.
- Склеить разорванные переносом слова: `re.sub(r"([а-яёa-z])-\n([а-яёa-z])", r"\1\2", text)`.
- Схлопнуть длинные линейки точек/подчёркиваний в оглавлениях и бланках: `[…\.]{5,}` → `...`, `_{5,}` → `___`.
- Убрать лишние пробелы в строках, но **сохранить `\n` внутри таблиц и между абзацами**.
- Если после очистки во всём документе меньше `MIN_CHUNK_SIZE` символов (или 0 блоков) → бросить `EmptyDocumentError`.

### 6.6. Чанкинг (`app/src/data/chunker.py`)

Главная задача чанкера — чтобы в одном чанке лежал законченный факт (не обрезанный на полуслове) и было понятно, откуда он взят.

**Пошаговый алгоритм (простой и надёжный)**:
1. Идём по очищенным `ParsedBlock` документа, накапливая буфер текущего чанка `buf_blocks`.
2. Условия закрытия текущего чанка и начала нового:
   - Сменился раздел (`block.section != current_section`) И текущий буфер уже длиннее `min_chunk_size`.
   - Добавление следующего блока превысит `chunk_size` (по умолчанию 1000 символов).
3. **Если один блок сам длиннее `chunk_size`**:
   - Для обычного текста: режем его по предложениям (regex `(?<=[.!?])\s+`), а если предложение всё равно длиннее `chunk_size` — по словам.
   - Для длинной таблицы (`block_type == "table"`): режем по строкам (`\n`), при этом **первую строку таблицы (шапку)** дублируем в начало каждого следующего куска этой таблицы — так LLM всегда будет знать, к какой колонке относится число!
4. **Перекрытие (`chunk_overlap = 180`)**:
   - Когда чанк закрылся внутри того же раздела (не на границе нового раздела), берём последние ~180 символов предыдущего чанка (выровненные по границе слова/предложения) и добавляем в начало следующего чанка.
5. **Формирование `location` и `search_text`**:
   - `location`:
     ```json
     {
       "section": "Раздел 2. Порядок обучения по охране труда",
       "page": 4,
       "paragraph_start": 25,
       "paragraph_end": 31
     }
     ```
   - `content`: чистый текст фрагмента (его увидит пользователь и LLM).
   - `search_text`: `f"{doc_title}\n{section}\n{content}"` — подаётся в `tsv` и в эмбеддинг! Благодаря этому запрос «положение об оплате труда премия» найдёт нужный чанк, даже если слова «оплата труда» были только в названии документа, а не в конкретном абзаце.

### 6.7. Клиент эмбеддингов (`app/src/data/embeddings.py`)

Делаем абстрактный интерфейс `EmbeddingClient` с двумя методами:
- `embed_documents(texts: list[str]) -> list[list[float]]`
- `embed_query(query: str) -> list[float]`

> **Критическая деталь для моделей семейства `E5` (`intfloat/multilingual-e5-*`)!**
> Эти модели обучались со строгими префиксами:
> - для документов (чанков): `"passage: " + text`
> - для поискового запроса: `"query: " + query`
> Если забыть префиксы, качество поиска сильно просядет. Для `BAAI/bge-m3` префиксы не нужны.
> В `LocalSentenceTransformerEmbedder` проверяйте `if "e5" in self.model_name.lower():` и добавляйте префиксы автоматически.

Рекомендуемая стартовая модель: **`intfloat/multilingual-e5-base`** (`EMBEDDING_DIM=768`) — хорошо работает с русским языком, быстро считается на CPU (~2500 чанков проиндексируются за ~1–3 минуты на ноутбуке), занимает ~1.1 ГБ. Если есть GPU или время позволяет — можно проверить `BAAI/bge-m3` (`EMBEDDING_DIM=1024`) на бенчмарке коллеги и зафиксировать лучшую до freeze.

Для режима `EMBEDDING_PROVIDER=api` делается простая обёртка через `httpx.post(f"{api_base}/embeddings", json={"model": model, "input": batch})` — пригодится, если команда решит считать эмбеддинги через облачный API.

### 6.8. Хранилище и индексация (`app/src/data/storage.py`)

Класс `FragmentStorage` работает с корпусом целиком. Пользовательский вход один — `ingest_archive`. Обход каталога и запись одного файла нужны только как шаги этого прогона.

1. **Операции с корпусом**:
   - `get_or_create_corpus(name: str, description: str = "") -> UUID`
   - `list_corpora() -> list[dict]`
   - `rename_corpus(corpus_id: UUID, new_name: str)`
   - `delete_corpus(corpus_id: UUID)` — `DELETE FROM corpora WHERE id = %s` (каскадно удалит все документы и чанки). Отдельного удаления одного файла нет: корпус либо удаляется, либо целиком заменяется новым архивом.

2. **Единовременная загрузка `ingest_archive(corpus_id, zip_path: Path) -> IngestionReport`**:
   - Проверяет, что файл — zip и его размер не больше `max_archive_bytes`. Иначе возвращает ошибку прогона, не начиная индексацию.
   - Распаковывает архив во временный каталог через `zipfile.ZipFile`.
   - Для каждой записи архива:
     - абсолютный путь, `..` в частях пути или выход за временный каталог — zip-slip: прогон прерывается, в отчёт пишется имя архива и причина;
     - по ходу распаковки считаются суммарный размер и число файлов. Превышение `max_unpacked_bytes` или `max_files_in_archive` прерывает прогон (защита от zip-bomb).
   - Перед индексацией очищает корпус: `DELETE FROM documents WHERE corpus_id = %s` (чанки удалятся каскадом). Старые фрагменты не остаются в поиске.
   - Вызывает `ingest_directory` по распакованному каталогу. В `ingestion_runs.source_dir` сохраняет имя zip, а не путь временного каталога.
   - В `finally` удаляет временный каталог, даже если индексация упала.
   - Возвращает один `IngestionReport` на весь архив.

3. **Обход распакованного каталога `ingest_directory(corpus_id, dir_path: Path) -> IngestionReport`**:
   - Вызывается только из `ingest_archive` (и из CLI, который сначала распаковывает zip тем же методом). Это не отдельная пользовательская загрузка папки.
   - Рекурсивно находит файлы (`sorted(dir_path.rglob("*"))`), пропуская скрытые файлы (`.DS_Store`, `~$temp.docx`), `README.md` (если он служебный — или можно задавать `ignore_files` в конфиге) и `manifest.jsonl`.
   - Читает опциональный `manifest.jsonl`.
   - Для каждого файла:
     - Если расширение не входит в `settings.extensions_set` — фиксирует ошибку в `report.errors` (не падает).
     - Если то же имя файла уже встретилось в этом архиве — фиксирует ошибку «дубль имени» и не перезаписывает первый документ.
     - Иначе вызывает `upsert_document(...)` и обновляет счётчики `indexed` / `failed`. Счётчик `skipped` для этого сценария остаётся 0: прогон всегда строит корпус заново.
   - Сохраняет `IngestionReport` в таблицу `ingestion_runs` и возвращает объект отчёта.

4. **Индексация одного файла внутри прогона `upsert_document(corpus_id, file_path, metadata=None)`**:
   - Шаг A: посчитать `sha256` и записать его в `documents` (для отчёта и сверки, не для дозагрузки файла).
   - Шаг B (внутри `try:`):
     - `extracted_title, blocks = parse_file(file_path)`
     - `clean_blocks = clean_blocks_pipeline(blocks)`
     - `title = (metadata or {}).get("title") or extracted_title or file_path.stem`
     - `chunks = chunk_blocks(clean_blocks, doc_title=title, settings=self.settings)`
     - `vectors = self.embedder.embed_documents([c.search_text for c in chunks])`
     - **В одной транзакции (`with conn.transaction():`)**:
       1. `INSERT INTO documents (...) VALUES (...) RETURNING id` (ставим `status='indexed'`, `error_message=NULL`, `chunks_count=len(chunks)`, `sha256=...`, `source_path` — путь внутри архива).
       2. `executemany("INSERT INTO chunks (...) VALUES (...)", rows)` — вставляем чанки этого файла.
     - Возвращаем `"indexed"`.
   - Шаг C (`except Exception as exc:`):
     - Логируем ошибку с именем файла.
     - Записываем в `documents` `status='failed'`, `error_message=f"{type(exc).__name__}: {exc}"`, `chunks_count=0`.
     - Возвращаем `("failed", str(exc))` — **исключение наружу не пробрасываем**, чтобы прогон архива продолжил остальные файлы.

### 6.9. Гибридный поиск (`app/src/data/searcher.py`)

Класс `FragmentSearcher` реализует контракт для модуля «Поиск и ответы»:

```python
HYBRID_SEARCH_SQL = """
WITH dense AS (
    SELECT
        id,
        1 - (embedding <=> %(query_vec)s::vector) AS dense_score,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vec)s::vector) AS dense_rank
    FROM chunks
    WHERE corpus_id = %(corpus_id)s
    ORDER BY embedding <=> %(query_vec)s::vector
    LIMIT %(candidates_k)s
),
fts AS (
    SELECT
        id,
        ts_rank_cd(tsv, websearch_to_tsquery('russian', %(query_text)s)) AS fts_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('russian', %(query_text)s)) DESC
        ) AS fts_rank
    FROM chunks
    WHERE corpus_id = %(corpus_id)s
      AND tsv @@ websearch_to_tsquery('russian', %(query_text)s)
    ORDER BY fts_score DESC
    LIMIT %(candidates_k)s
),
combined AS (
    SELECT
        COALESCE(d.id, f.id) AS id,
        COALESCE(%(w_dense)s / (%(rrf_k)s + d.dense_rank), 0.0)
        + COALESCE(%(w_fts)s / (%(rrf_k)s + f.fts_rank), 0.0) AS rrf_score,
        d.dense_score,
        f.fts_score
    FROM dense d
    FULL OUTER JOIN fts f ON d.id = f.id
)
SELECT
    c.id AS chunk_id,
    c.document_id,
    doc.filename,
    doc.title AS doc_title,
    c.content,
    c.location,
    comb.rrf_score AS score,
    comb.dense_score,
    comb.fts_score
FROM combined comb
JOIN chunks c ON c.id = comb.id
JOIN documents doc ON doc.id = c.document_id
ORDER BY comb.rrf_score DESC
LIMIT %(top_k)s;
"""
```

#### Зачем здесь 2 важных штриха:
1. **Защита от пустого/некорректного запроса в FTS**: перед передачей `query_text` очистите его от лишних кавычек/операторов (`re.sub(r"[^\w\s-]", " ", query)`) или используйте `plainto_tsquery('russian', ...)` — тогда запрос пользователя с кавычками или скобками никогда не вызовет SQL-ошибку.
2. **Для анализа в бенчмарке** можно добавить внутренние методы `search_fts(...)` (только CTE `fts`) и `search_dense(...)` (только CTE `dense`), чтобы показать вклад каждой половины гибрида. Обязательный бейзлайн из кейса — отдельный TF-IDF, см. 6.10.

### 6.10. Лексический бейзлайн TF-IDF (`app/src/data/baseline.py`)

Кейс требует сравнить итоговый поиск с простым лексическим (BM25 или TF-IDF). Класс `TfidfBaseline` реализует тот же протокол `FragmentIndex`, что и `FragmentSearcher`, и отдаётся в `DataComponents.baseline`. Бенчмарк просто подставляет одну реализацию вместо другой: те же вопросы, тот же корпус, те же фрагменты и тот же формат `Fragment`, поэтому метрики сравнимы.

Почему TF-IDF в Python, а не FTS в PostgreSQL: `ts_rank_cd` не учитывает редкость слова по корпусу (нет IDF), то есть это не TF-IDF и не BM25 в смысле кейса.

Устройство:
1. **Источник данных — таблица `chunks`.** Бейзлайн не режет документы сам: берёт `id`, `search_text`, `location` и имя файла тех же чанков корпуса (`WHERE corpus_id = %s`). Так разница в метриках объясняется только ранжированием, а не чанкингом.
2. **Индекс на корпус в памяти.** `TfidfVectorizer` обучается на `search_text` всех чанков корпуса при первом запросе и кэшируется по `corpus_id`. Ключ кэша — `(corpus_id, id последнего ingestion_runs)`: после повторной загрузки архива индекс строится заново. На ~2 500 чанков Dataset A это доли секунды и несколько мегабайт.
3. **Параметры фиксированы в коде** (часть бейзлайна, а не настройка под датасет): `lowercase=True`, `token_pattern=r"(?u)\b\w\w+\b"`, `sublinear_tf=True`, `ngram_range=(1, 1)`, без стемминга и стоп-слов.
4. **Поиск.** Запрос переводится тем же векторизатором; так как векторы TF-IDF L2-нормированы, косинус считается через `linear_kernel(query_vec, matrix)`. Берём `limit` лучших с оценкой > 0 и собираем `Fragment` тем же хелпером, что и `FragmentSearcher` (одинаковый `DocumentLocation.locator`).
5. **Пустой корпус или запрос без известных слов** — возвращает пустой список, без исключений.

```python
class TfidfBaseline:
    def __init__(self, pool: ConnectionPool) -> None: ...
    def search(self, corpus_id: str, query: str, *, limit: int) -> Sequence[Fragment]: ...
```

---

## 7. CLI-скрипт и REST API

### 7.1. CLI-скрипт (`app/src/scripts/ingest.py`)

Нужен для автопроверки и локального прогона, не для пользователя. Пользователь загружает тот же zip через интерфейс. Запуск: `python -m src.scripts.ingest` (архив и имя корпуса из `.env`; флаги `--archive`, `--corpus-name`, `--report-out` их переопределяют).
1. Инициализирует конфиг, пул БД, схему (`init_schema`) и `EmbeddingClient`.
2. Вызывает `corpus_id = storage.get_or_create_corpus(corpus_name)`.
3. Вызывает `report = storage.ingest_archive(corpus_id, dataset_archive)`.
4. Печатает краткую сводку в stdout (всего файлов, проиндексировано, ошибок, время, список ошибок).
5. Если передан `--report-out`, сохраняет JSON-отчёт в файл (удобно показывать заказчику на защите!).

### 7.2. Эндпоинты REST API (`app/src/api/corpora.py`)

Согласуйте с тимлидом (компонент «Сервис и интеграция»). Загрузка файлов — одно действие в интерфейсе: пользователь выбирает zip, клиент отправляет его одним запросом. Поштучных эндпоинтов загрузки, замены и удаления файла нет.

- `GET /corpora` — список корпусов.
- `POST /corpora/archive` — создать корпус и сразу проиндексировать его. Тело: `multipart/form-data`, поля `file` (zip) и `name` (имя корпуса). Ответ: `corpus_id` и один отчёт индексации.
- `POST /corpora/{corpus_id}/archive` — ещё раз загрузить zip в существующий корпус. Содержимое пересобирается целиком, старые чанки в поиск не попадают.
- `PATCH /corpora/{corpus_id}` — переименовать корпус.
- `DELETE /corpora/{corpus_id}` — удалить корпус и весь его индекс.
- `GET /corpora/{corpus_id}/documents` — список документов со статусами (`indexed`/`failed`) и текстом ошибки.
- `GET /corpora/{corpus_id}/ingestion-reports` — история прогонов. Для интерфейса важен последний отчёт: счётчики и ошибки по файлам внутри архива.
- `POST /corpora/{corpus_id}/search` — отладочный эндпоинт поиска (`{"query": "...", "top_k": 5}`) для быстрой ручной проверки и тестов.

Пока идёт `ingest_archive`, повторный запрос на тот же `corpus_id` отвечает `409`: корпус уже индексируется. Клиент показывает отчёт одного завершённого прогона, а не статус каждого файла по отдельной загрузке.

---

## 8. Пошаговый план реализации (для джуна)

### Этап 1. MVP (до 7 декабря)

Делайте шаги строго по порядку, проверяя каждый шаг сразу после написания:

1. **Поднять PostgreSQL с pgvector**
   - Создать `docker-compose.yml` и `.env.example` (скопировать в `.env`).
   - Запустить `docker compose up -d db` и убедиться, что `docker exec -it rag-postgres psql -U rag_user -d rag_db -c "SELECT 1;"` работает.
2. **Создать `config.py`, `schema.sql`, `db.py`** (контракты уже лежат в `contracts.py`)
   - Запустить короткий скрипт, который вызывает `init_schema(pool, 768)` и проверить через `\dt` в `psql`, что создались 4 таблицы (`corpora`, `documents`, `chunks`, `ingestion_runs`).
3. **Реализовать `parsers.py` и `cleaner.py` (сначала для `.docx`)**
   - Прогнать парсер локально на всех 88 файлах из `data/Dataset_A/documents/` и вывести в консоль: сколько файлов распарсилось без ошибок, сколько таблиц извлеклось (должно быть ~378), сколько символов получилось.
4. **Реализовать `chunker.py`**
   - Прогнать на 2–3 файлах (`A-HR-001.docx`, `A-HR-006.docx`, `A-REG-004.docx`) и глазами проверить 10 первых чанков: не режутся ли слова пополам, попали ли таблицы, заполнен ли `location` (`section`, `page`, `paragraph_start`).
5. **Реализовать `embeddings.py` и `storage.py`**
   - Собрать маленький zip из 3 файлов и проиндексировать его через `ingest_archive`. Затем прогнать `data/Dataset_A.zip` через `python -m src.scripts.ingest`.
   - Проверить в БД: `SELECT status, count(*) FROM documents GROUP BY status;` и `SELECT count(*) FROM chunks;`.
6. **Реализовать `searcher.py` (гибридный поиск)**
   - Проверить на 5–10 реальных вопросах к `Dataset A` (например, про охрану труда, пароль, командировки, ипотеку, OpenVPN): попадает ли нужный документ и нужный абзац в `top-5`.
   - Передать `FragmentSearcher` коллеге из модуля «Поиск и ответы».
   - Реализовать `baseline.py` (TF-IDF) и на тех же вопросах сравнить его `top-5` с гибридом. Передать `TfidfBaseline` коллеге из модуля «Бенчмарк и оценка».

### Этап 2. Релизная версия (до 16 декабря)

7. **Добавить парсеры `.pdf`, `.txt`, `.md`** — чтобы `Dataset B` с другими форматами не сломал пайплайн.
8. **Доделать REST API (`corpora.py`) и приём zip в интерфейсе** — создание корпуса одним архивом, повторная загрузка zip как полная пересборка, переименование и удаление корпуса, просмотр документов и одного отчёта об ошибках. Отдельной загрузки файла нет.
9. **Упаковать всё в Docker Compose** — собрать `app/Dockerfile`, проверить полный запуск с нуля по `README.md` (`docker compose up -d --build` и один zip через интерфейс или `ingest`).
10. **Провести репетицию `Dataset B`** — собрать `Dataset_B_test.zip` **без `manifest.jsonl`**: 2 `.docx`, 1 `.pdf`, 1 `.txt`, 1 пустой `.txt` и 1 битый `.docx` (например, переименованный бинарник). Загрузить его тем же эндпоинтом архива (или CLI со сменой только `DATASET_ARCHIVE` и `CORPUS_NAME`) и проверить отчёт об ошибках и изоляцию поиска.
11. **Написать автотесты (`app/tests/test_indexing.py`)** и замерить время индексации + пиковую память на `Dataset A` (пригодится для презентации).

---

## 9. Чек-лист приёмки и типичные ошибки

### Как проверить, что модуль готов к сдаче
- [ ] `Dataset A` (88 документов в одном zip) индексируется одним прогоном без падений; в отчёте указаны количества `indexed`, `failed` и время работы.
- [ ] Повторная загрузка того же zip пересобирает корпус и не оставляет второй копии чанков.
- [ ] Загрузка другого zip в тот же корпус убирает из поиска документы, которых нет в новом архиве.
- [ ] Удаление корпуса полностью убирает его фрагменты из результатов поиска.
- [ ] Битый или пустой файл внутри архива не роняет прогон, а попадает в отчёт с именем файла и понятной причиной.
- [ ] Архив не-zip, zip-slip и архив больше лимита отклоняются до записи чанков.
- [ ] Поиск с `corpus_id = Dataset_B` никогда не возвращает чанки из `Dataset_A` (и наоборот).
- [ ] `TfidfBaseline` ищет по тем же чанкам, что и гибрид, возвращает `Fragment` в том же формате и пересобирает индекс после повторной загрузки архива.
- [ ] Переход на `Dataset_B_test.zip` работает без единой правки Python-кода: тот же интерфейс или смена `DATASET_ARCHIVE` и `CORPUS_NAME`.

### Частые ошибки, которых стоит избегать
1. **Чтение `.docx` только через `doc.paragraphs`** → потеря всех таблиц. Всегда итерируйтесь по `doc.element.body`.
2. **Отсутствие префиксов `"passage: "` / `"query: "` для моделей `E5`** → резкое падение качества векторного поиска.
3. **Забыли `register_vector(conn)`** → ошибки сериализации `list[float]` при записи/поиске в `psycopg`.
4. **Нулевой байт `\x00` в тексте из PDF/OCR** → падение `INSERT` в PostgreSQL. Обязательно удаляйте `\x00` в `cleaner.py`.
5. **Хардкод `manifest.jsonl` или структуры папок `Dataset_A/documents`** → поломка на `Dataset B`. Делайте рекурсивный обход `rglob("*")` и опциональное чтение манифеста.
6. **Поиск без `WHERE corpus_id = ...`** → утечка фрагментов из другого корпуса (прямое нарушение требований кейса).
