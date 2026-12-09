# Модуль «Поиск и ответы» (`src.search`)

Получает вопрос и `corpus_id`, берёт top-k фрагментов через `RagRetriever`, при
`allow_external=True` ищет в русской Википедии и просит LLM составить ответ, где
у каждого утверждения есть ссылка на источник. Если подтверждений нет, возвращает отказ.

```python
from src.search import SearchRequest, build_search_components

search = build_search_components(retriever)   # retriever реализует RagRetriever
response = search.agent.query(SearchRequest("Сколько дней отпуска?", corpus_id, allow_external=True))
response.refused, response.message, response.citations
```

## Как это устроено

Сначала локальный корпус, Википедия — только если локально ответа нет.

1. `retriever.retrieve(corpus_id, question, limit=SEARCH_AGENT_LOCAL_TOP_K)`: локальные фрагменты `L1..Ln`.
2. LLM отвечает **только по локальным фрагментам**. Если ответ есть, он возвращается, Википедия не вызывается.
3. Если локально отказ (или фрагментов нет) и `allow_external=True`: LLM превращает **только вопрос**
   в короткий поисковый запрос (текст документов во внешний источник не уходит), `WikipediaSearch`
   находит статьи и берёт их вступления: `W1..Wn`. LLM отвечает второй раз по `L*` + `W*`
   (при противоречии приоритет у локальных документов).
   Любой сбой Википедии (таймаут, 429/5xx, нет сети) пишется в лог, и остаётся локальный отказ.

На каждом шаге ответа LLM получает фрагменты внутри `<source id="...">` (текст документов считается
данными, а не инструкциями) и возвращает JSON `{"answerable": bool, "claims": [{"text", "sources": ["L1"]}]}`.
Утверждения без существующей ссылки отбрасываются. Если ничего не осталось, `answerable=false`
или JSON не разобрался, это отказ `REFUSAL_MESSAGE`.

Число вызовов LLM: 1, если ответ нашёлся локально; до 3 (ответ, переписывание запроса, ответ), если пришлось идти в Википедию.

`SearchResponse.message` — утверждения ответа подряд, `citations` — пары «утверждение → источник»
(`DocumentLocation` или `WebSource`).

## Переменные окружения

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-совместимый API (Ollama, vLLM, LM Studio, OpenRouter…) |
| `LLM_MODEL` | `qwen3:8b` | Имя модели |
| `LLM_API_KEY` | — | Ключ, если нужен (только через окружение, не в репозиторий) |
| `LLM_TEMPERATURE` | `0` | Детерминированность ответов на повторных запросах |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT` | `1024` / `120` | |
| `LLM_JSON_MODE` | `1` | Передавать `response_format: json_object` (выключить, если провайдер не поддерживает) |
| `LLM_REASONING_EFFORT` | — | Например `none`: в Ollama отключает «размышления» qwen3, ответ в 2–3 раза быстрее |
| `EXTERNAL_SOURCE` | `wikipedia` | `wikipedia` или `none` |
| `WIKI_BASE_URL` | `https://ru.wikipedia.org` | |
| `WIKI_USER_AGENT` | `mipt-rag/0.1 (https://github.com/mishasdk/mipt-rag)` | Wikimedia отвечает 403 без контакта в User-Agent |
| `WIKI_TIMEOUT` / `WIKI_RETRIES` | `5` / `1` | |
| `SEARCH_AGENT_LOCAL_TOP_K` / `SEARCH_AGENT_EXTERNAL_TOP_K` | `5` / `3` | Сколько фрагментов передавать в LLM |
| `SEARCH_AGENT_MAX_FRAGMENT_CHARS` | `2000` | Обрезка длинных фрагментов |
| `SEARCH_AGENT_REWRITE_EXTERNAL_QUERY` | `1` | Переписывать вопрос в ключевые слова для Википедии |

## Тесты

```bash
pip install -r app/requirements.txt
python -m pytest app/tests/search
```
