# Что осталось: корпус и индексация

Лексический бейзлайн — **BM25**, не TF-IDF. Парсер, очистка, чанкер, схема PostgreSQL, эмбеддинги, загрузка корпуса из zip, гибридный поиск и BM25 по чанкам базы уже есть. Ниже только то, чего в коде ещё нет: сборка модуля в `create_app`.

Docker Compose, React-клиент и HTTP API уже собраны. Хранилище нужно вписать в них, а не проектировать второй сервис и второй набор ручек.

## Как устроен продукт сейчас

- База уже есть: сервис `db` в `docker-compose.yaml`, образ `pgvector/pgvector:pg18`. Строка подключения — `DATABASE_URL` из `.env`.
- Клиент по-прежнему загружает **один файл** (`POST /api/v1/corpora/{corpus_id}/documents`). Архив принимается отдельным методом `POST .../documents/archive`.
- API документов принимает только `.docx` и `.txt`. Замена файла — `PUT`, скачивание оригинала — `GET .../content`, удаление — `DELETE`. Контракт этих операций — `DocumentFileManager` в `app/src/api/dependencies.py`.
- Список, создание, переименование и удаление корпуса висят на `CorpusManager`. Процесс API поднимает его из PostgreSQL. Тесты по-прежнему вызывают `create_app()` без менеджера и получают 503.
- Вопрос из чата идёт в `POST /api/v1/search`. Агент берёт фрагменты у `RagRetriever.retrieve(corpus_id, query, limit=...)`. Отдельной ручки гибридного поиска нет: гибрид подставляется тем же контрактом, что сейчас занимает BM25.
- Пакетная загрузка Dataset A / Dataset B остаётся в `CorpusIndexer.ingest_archive` и в `.env` (`DATASET_ARCHIVE`, `CORPUS_NAME`). После freeze меняются только путь к архиву и имя корпуса.
- `manifest.jsonl` по-прежнему необязателен.

Формат ссылки уже зафиксирован в BM25, гибрид должен собирать такую же строку `DocumentLocation.locator`:

`{раздел}, абз. {start}–{end}` и, если в документе был маркер `[страница N]`, ещё `, стр. {N}`.

Поля `Fragment`: `id`, `text` (без названия документа), `score`, `source.corpus_id`, `source.document_id`, `source.filename`, `source.locator`.

## 1. Схема и подключение

Заполнить `app/src/data/schema.sql`, `db.py` и `config.py`.

- Читать уже существующие переменные: `DATABASE_URL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MIN_CHUNK_SIZE`, `EMBEDDING_*`, `SEARCH_TOP_K`, `SEARCH_CANDIDATES_K`, `HYBRID_*`, `DATASET_ARCHIVE`, `CORPUS_NAME`, `SUPPORTED_EXTENSIONS`, лимиты архива. Чанкер сейчас зашит на 1000 / 180 — при индексации в БД брать те же числа из конфига, алгоритм нарезки не менять.
- Таблицы: `corpora`, `documents`, `chunks`, `ingestion_runs`.
- У документа хранить имя файла, статус (`pending` | `indexing` | `indexed` | `failed`), текст ошибки и оригинальные байты (их отдаёт `read_document`).
- У чанка: `corpus_id`, `document_id`, `chunk_index`, `content`, `search_text` (`title`, раздел, текст), `location` jsonb, `embedding vector({EMBEDDING_DIM})`, `tsv` по `search_text` (`to_tsvector('russian', ...)`).
- `ON DELETE CASCADE` с корпуса на документы и чанки и с документа на чанки.
- Индексы: фильтр по `corpus_id`, GIN по `tsv`, HNSW по косинусу.
- На каждом соединении пула вызывать `register_vector`. Размерность подставлять из `EMBEDDING_DIM` при создании схемы.
- В `requirements.txt` добавить `psycopg[binary]`, `psycopg-pool`, `pgvector`. `scikit-learn` не нужен.

## 2. Эмбеддинги

Заполнить `app/src/data/embeddings.py`.

- `embed_documents(texts)` и `embed_query(query)`.
- `EMBEDDING_PROVIDER=local`: `intfloat/multilingual-e5-base`, размерность 768. Для этой модели к чанку добавлять префикс `passage: `, к запросу — `query: `.
- `EMBEDDING_PROVIDER=api`: OpenAI-совместимый `POST {EMBEDDING_API_BASE}/embeddings`. Ключ только из окружения.
- В индекс и в векторный поиск идёт `search_text`, не голый `content`.

## 3. Хранилище из архива

Документы попадают в корпус только через `CorpusIndexer.ingest_archive`. Отдельной загрузки, замены и удаления файла нет.

`CorpusStore` в `app/src/data/storage.py` закрывает `CorpusManager` и `CorpusIndexer`:

- создать, получить, список, переименовать и удалить корпус. Удаление корпуса убирает документы и чанки. Чужой id — `KeyError`, `get_*` для отсутствующего — `None`;
- `ingest_archive` проверяет zip, размер, zip-slip и лимиты распаковки. Нарушение возвращает отчёт и не стирает уже записанные чанки;
- иначе корпус пересобирается целиком. Служебное (`__MACOSX`, `.DS_Store`, `~$...`, `manifest.jsonl`, `README.md`) не индексируется;
- файл проходит `parse → clean → chunk → embed` по `search_text`. Пустой, битый или неподдерживаемый файл остаётся со статусом `failed` и не останавливает остальные;
- название берётся из `manifest.jsonl`, иначе из первого Heading 1, иначе из имени файла;
- отчёт пишется в `ingestion_runs`. Повторный прогон того же корпуса, пока первый не закончился, получает отказ.

Парсеры: `.docx` уже есть. `.txt` читается как utf-8 с запасом на cp1251, `.md` понимает заголовки `#`, `.pdf` читается через PyMuPDF. В HTTP по-прежнему нет загрузки одного файла.

## 4. Гибридный поиск

`HybridSearcher` в `app/src/data/searcher.py` ищет только по чанкам выбранного `corpus_id`. `search(corpus_id, query, limit=...)` и `retrieve` отдают до `limit` фрагментов. Если лимит не передан, берётся `SEARCH_TOP_K`.

Плотная часть — косинус по `embedding`, не больше `SEARCH_CANDIDATES_K`. Полнотекстовая — `websearch_to_tsquery('russian', ...)` и `ts_rank_cd`; кавычки и скобки из запроса убираются заранее. Списки сливаются через RRF с `HYBRID_RRF_K`, `HYBRID_DENSE_WEIGHT` и `HYBRID_FTS_WEIGHT`.

`Fragment.text` — текст чанка без названия документа. `locator` такой же, как у BM25: `{раздел}, абз. {start}–{end}` и при наличии страницы `, стр. {N}`. Пустой запрос и пустой корпус дают `[]`. Полнотекстовый ранг не заменяет BM25: у него нет IDF по корпусу.

## 5. BM25 по чанкам базы

`DbBm25Index` в `app/src/data/bm25_db.py` реализует `FragmentIndex.search(corpus_id, query, *, limit)`. Ранжирование то же, что у файлового индекса: `BM25Okapi`, `k1=1.5`, `b=0.75`, леммы `pymorphy3`, токены от 3 символов. Текст для сравнения — `search_text` уже записанных чанков, без второго чанкера.

`Fragment.text` — `content` чанка. `locator` такой же, как у гибрида. Пустой запрос, запрос без известных слов и чужой `corpus_id` дают `[]`.

После успешного `ingest_archive` и после `delete_corpus` хранилище вызывает `rebuild` этого корпуса. Отклонённый архив индекс не сбрасывает. Файловый `Bm25Index` и `app/src/rag/bm25.py` остаются для ноутбуков. В `DataComponents` поле `baseline` — этот индекс, поле `fragments` — гибрид.

## 6. Сборка и проверка

- `build_data_components` поднимает пул, схему, эмбеддер, хранилище, гибрид и BM25 и отдаёт `DataComponents`. `serve()` передаёт хранилище и гибрид в `create_app`.
- На сервис `api` повешен том `hf-cache` (`HF_HOME=/cache/huggingface`), чтобы модель не скачивалась при каждом старте.
- CLI поверх `ingest_archive`: архив и имя корпуса из `.env`, флаги пути и файла отчёта их перекрывают. Это путь автопроверки Dataset B.

Прогон `app/tests/test_indexing.py`:

- один битый или пустой файл не отменяет остальные, причина есть в статусе документа и в `IndexReport`;
- замена файла меняет его чанки и не трогает чанки соседа;
- удаление документа и удаление корпуса убирают фрагменты из гибрида и из BM25;
- поиск с другим `corpus_id` не возвращает чужие чанки;
- архив не-zip, zip-slip и архив больше лимита не стирают уже проиндексированный корпус;
- повторный `ingest_archive` не оставляет чанки файлов, которых нет в новом архиве;
- гибрид и BM25 на одном вопросе возвращают `Fragment` одного вида.

Ручная проверка перед сдачей: проиндексировать Dataset A (docx через архив), задать несколько контрольных вопросов гибридом и BM25, затем прогнать второй корпус сменой только `DATASET_ARCHIVE` и `CORPUS_NAME`. В тестовом архиве без манифеста достаточно смеси docx, txt, пустого файла и битого docx.
