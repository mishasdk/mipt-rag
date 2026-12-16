# Модуль «Поиск и ответы» (`src.search`)

Получает вопрос и `corpus_id`, берёт top-k фрагментов через `RagRetriever`, при
`allow_external=True` ищет в русской Википедии и просит LLM составить ответ, где
у каждого утверждения есть ссылка на источник. Если подтверждений нет, возвращает отказ.

```python
from src.data.factory import build_data_components
from src.search import SearchRequest, build_search_components

data = build_data_components()
search = build_search_components(data.fragments, bm25_retriever=data.baseline)

# Гибридный поиск (pgvector + FTS):
rag_resp = search.agent.query(
    SearchRequest("Сколько дней отпуска?", corpus_id, allow_external=True, method="rag")
)
# Лексический BM25 по тем же чанкам:
bm25_resp = search.agent.query(
    SearchRequest("Сколько дней отпуска?", corpus_id, allow_external=True, method="bm25")
)
```

Без PostgreSQL (только файловый BM25 из `data/Dataset_A.zip`):

```python
from src.rag import build_bm25_rag_components
from src.search import SearchRequest, build_search_components

bm25 = build_bm25_rag_components("Dataset_A")
search = build_search_components(bm25_retriever=bm25.retriever)
response = search.agent.query(
    SearchRequest("Сколько дней отпуска?", "Dataset_A", allow_external=True, method="bm25")
)
```

## Как это устроено

Сначала локальный корпус, Википедия — только если локально ответа нет.

1. `retriever.retrieve(corpus_id, question, limit=SEARCH_AGENT_LOCAL_TOP_K)`: локальные фрагменты `L1..Ln`.
2. LLM отвечает **только по локальным фрагментам**. Если ответ полный (`complete: true`), он возвращается сразу, Википедия не вызывается.
3. Если локально отказ, фрагментов нет или ответ неполный (`complete: false`) и `allow_external=True`: LLM выделяет из **только вопроса** 1–3 коротких понятия/запроса (текст документов во внешний источник не уходит), `WikipediaSearch` находит статьи и берёт их вступления (для коротких вступлений добирает начало основного текста до 1200 символов): `W1..Wn`. LLM отвечает второй раз по `L*` + `W*` (при противоречии локального документа и Википедии приоритет у локального документа; при противоречии двух локальных документов указываются обе версии со ссылками и отмечается более новая редакция/приказ).
   Любой сбой Википедии (таймаут, 429/5xx, нет сети) пишется в лог, и сохраняется локальный результат (частичный ответ или отказ).

На каждом шаге ответа LLM получает фрагменты внутри `<source id="...">` (текст документов считается
данными, а не инструкциями) и возвращает JSON `{"answerable": bool, "complete": bool, "claims": [{"text", "sources": ["L1"]}]}`.
Утверждения без существующей ссылки отбрасываются. Если ничего не осталось, `answerable=false`
или JSON не разобрался, это отказ `REFUSAL_MESSAGE`.

Число вызовов LLM: 1, если ответ нашёлся локально; до 3 (ответ, переписывание запроса, ответ), если пришлось идти в Википедию.

`SearchResponse.message` — утверждения ответа подряд, `citations` — пары «утверждение → источник»
(`DocumentLocation` или `WebSource`).

## HTTP API (`POST /api/v1/search`)

Ручка принимает все параметры выбора режима, внешнего источника и модели:

```json
{
  "corpus_id": "<id корпуса>",
  "message": "В какие дни выплачивается заработная плата?",
  "allow_external": false,
  "method": "rag",
  "model": "openai/gpt-4o-mini"
}
```

- `method` — `"rag"` (по умолчанию, гибридный pgvector + FTS) или `"bm25"` (лексический `DbBm25Index`).
- `allow_external` — разрешить добор сведений из русской Википедии (по умолчанию `false`).
- `model` — опциональное переопределение `LLM_MODEL` на конкретный запрос (если в `.env` задан `LLM_MODELS`, модель проверяется по этому списку).
- Коды ошибок: `400` — модель не из `LLM_MODELS`, `404` — корпус не найден, `502` — ошибка внешнего провайдера LLM, `503` — модуль поиска или выбранный метод (`rag`/`bm25`) не подключён.

## Переменные окружения

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-совместимый API (Ollama, vLLM, LM Studio, OpenRouter…) |
| `LLM_MODEL` | `qwen3:8b` | Модель по умолчанию (можно переопределить полем `model` в `SearchRequest` / `/api/v1/search`) |
| `LLM_MODELS` | — | Опциональный белый список моделей через запятую; если пусто — допускается любая модель провайдера |
| `LLM_API_KEY` | — | Ключ, если нужен (только через окружение, не в репозиторий) |
| `LLM_TEMPERATURE` | `0` | Детерминированность ответов на повторных запросах |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT` | `2048` / `120` | |
| `LLM_RETRIES` | `2` | Повторы при 429/5xx и сетевых сбоях внешнего API |
| `LLM_JSON_MODE` | `1` | Передавать `response_format: json_object` (выключить, если провайдер не поддерживает) |
| `LLM_REASONING_EFFORT` | — | Например `none`: в Ollama отключает «размышления» qwen3; для внешних API не задавать |
| `EXTERNAL_SOURCE` | `wikipedia` | `wikipedia` или `none` |
| `WIKI_BASE_URL` | `https://ru.wikipedia.org` | |
| `WIKI_USER_AGENT` | `mipt-rag/0.1 (https://github.com/mishasdk/mipt-rag)` | Wikimedia отвечает 403 без контакта в User-Agent |
| `WIKI_TIMEOUT` / `WIKI_RETRIES` | `5` / `1` | |
| `SEARCH_AGENT_LOCAL_TOP_K` / `SEARCH_AGENT_EXTERNAL_TOP_K` | `5` / `3` | Сколько фрагментов передавать в LLM |
| `SEARCH_AGENT_MAX_FRAGMENT_CHARS` | `2000` | Обрезка длинных фрагментов |
| `SEARCH_AGENT_REWRITE_EXTERNAL_QUERY` | `1` | Переписывать вопрос в ключевые слова для Википедии |

## Подключение внешней LLM и запуск с BM25

1. Скопировать `.env.example` в `.env` (в корне репозитория; в git `.env` не попадает) и задать провайдера:

   ```env
   # Пример: OpenRouter (подойдёт любой OpenAI-совместимый API)
   LLM_BASE_URL=https://openrouter.ai/api/v1
   LLM_MODEL=qwen/qwen3-8b
   LLM_API_KEY=sk-or-...
   ```

2. Задать один вопрос в режиме `bm25` или `rag` (при желании переопределив модель через `--model`):

   ```bash
   # Файловый BM25 (без PostgreSQL):
   python notebooks/search/ask.py --method bm25 "В какие дни выплачивается заработная плата?"
   python notebooks/search/ask.py --method bm25 --external --show-fragments "Что такое OpenVPN?"

   # Гибридный RAG из PostgreSQL (pgvector + FTS) и BM25 из PostgreSQL:
   python notebooks/search/ask.py --method rag --model openai/gpt-4o-mini "В какие дни выплачивается заработная плата?"
   python notebooks/search/ask.py --method bm25 --from-db "В какие дни выплачивается заработная плата?"
   ```

3. Прогнать все 30 контрольных вопросов и посчитать метрики:

   ```bash
   python notebooks/search/run_eval.py --method bm25                              # файловый BM25
   python notebooks/search/run_eval.py --method rag --model google/gemini-2.5-flash # гибридный RAG (PostgreSQL)
   python notebooks/search/run_eval.py --method bm25 --from-db                    # BM25 из PostgreSQL
   python eval/evaluate.py data/eval/eval_questions_A.jsonl runs/<файл>.jsonl
   ```

## Тесты

```bash
pip install -r app/requirements.txt
python -m pytest app/tests/search
```
