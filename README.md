# mipt-rag

Проект по разработке RAG-системы в рамках проектного практикума в МФТИ.

## Быстрый старт

Для локального развертывания всех сервисов используется Docker Compose из корня проекта.
0. Нобходимые утилиты
   - Git
   - Docker с Compose. Образы тянут python:3.12-slim, node:22-alpine и pgvector/pgvector:pg18
   - Память Docker не меньше 4 ГБ
   - Свободные порты 5432, 8000 и 8080. Если они заняты, свой список портов задаётся в compose.override.yml. Этот файл в gitignore, в чистом клоне его нет.
   - **Языковая модель в образы не входит. (!!!!!)**

1. Перед первым запуском создайте файл `.env` из шаблона и заполните обязательные параметры:
   - `POSTGRES_PASSWORD` — без него Compose не стартует;
   - `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` — подключение к OpenAI-совместимой LLM (OpenRouter, OpenAI или локальная Ollama; подробнее в [app/src/search/README.md](app/src/search/README.md)).

   ```sh
   cp .env.example .env
   ```

2. Соберите и запустите все сервисы.

   ```sh
   docker compose up
   ```

| Сервис | Адрес по умолчанию |
| --- | --- |
| Веб-клиент | [http://localhost:8080](http://localhost:8080) |
| API (Swagger UI) | [http://localhost:8000/docs](http://localhost:8000/docs) |
| PostgreSQL | `localhost:5432` |

## Структура проекта

- `app/` — бэкенд RAG-сервиса ([индексация и BM25](app/src/data/README.md), [поиск, LLM и Википедия](app/src/search/README.md)).
- `client/` — клиентское приложение с чатом для поиска по корпусам текстов.
- `data/` — датасеты проекта.
- `docs/` — документация по проекту.
- `eval/` — скрипт оценки качества поиска по контрольным вопросам и примеры ответов для проверки метрик.
- `notebooks/` — Jupyter-ноутбуки для экспериментов и бенчмарков.
