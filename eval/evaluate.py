import argparse
import json
from http.client import HTTPException
from pathlib import Path
from time import perf_counter  # Измеряем длительность монотонным таймером.
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit  # Проверяем схему и адрес перед прогоном.
from urllib.request import Request, urlopen  # Отправляем POST без зависимостей.

# Описание структур
JsonRecord = dict[str, Any]
RecordsById = dict[str, JsonRecord]
EvaluationRows = list[JsonRecord]
EvaluationSummary = dict[str, int | float | None | dict[str, int]]

# Константы
RETRIEVED_LIMIT = 5
ASK_TIMEOUT_SECONDS = 60  # Жесткий таймаут приемки.
ASK_MODES = ("local_only", "local_plus_external")
EXTERNAL_STATUSES = {"ok", "disabled", "unavailable", "timeout", "error"}


# JSON по ID, чтобы подготовить записи для соединения.
def load_jsonl(path: str | Path) -> RecordsById:
    """Читает JSONL и индексирует записи по идентификаторам.

    Args:
        path: Путь к файлу JSONL в кодировке UTF-8.

    Returns:
        Словарь записей по `id` в порядке их появления в файле.

    Raises:
        OSError: Файл не удалось открыть или прочитать.
        UnicodeDecodeError: Файл содержит данные вне кодировки UTF-8.
        ValueError: Строка содержит некорректный JSON, пропущенный,
            недопустимый или повторный идентификатор.
    """
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue # Пропускаю пустые строки.
            try: 
                row = json.loads(line)  # Преобразуем строку в объект.
            except json.JSONDecodeError as error: 
                raise ValueError(f"{path}:{number}: {error.msg}") from error
            
            row_id = row.get("id") if isinstance(row, dict) else None
            
            # Отклонем запись без корректного идентификатора.
            if not isinstance(row_id, str) or not row_id.strip():
                raise ValueError(f"{path}:{number}: нужен непустой id")
            if row_id in rows:  # Отловить повтор до перезаписи.
                raise ValueError(f"{path}:{number}: повтор id {row_id}")
            
            rows[row_id] = row  # Сохранение записи по ID.
    return rows


# Сравниваем две коллекции по ID, чтобы получить строки отчета.
def evaluate(gold: RecordsById, responses: RecordsById) -> EvaluationRows:
    """Сопоставляет эталонные вопросы с ответами и оценивает поиск.

    Args:
        gold: Эталонные вопросы и ожидаемые результаты по `id`.
        responses: Ответы прогона по `id`.

    Returns:
        Строки отчета в порядке gold со статусами, фрагментами и метриками
        попадания HitRate@5 и полноты Recall@5 для каждого вопроса.

    Raises:
        ValueError: В ответах встречается идентификатор, которого нет в gold.
        KeyError: В вопросе, ответе или фрагменте пропущено поле для оценки.
    """
    unknown = responses.keys() - gold.keys()
    if unknown:
        # Ответы, которые не относятся к этому gold.
        raise ValueError(f"Неизвестные ID в прогоне: {sorted(unknown)}")
    
    rows = []
    for row_id, question in gold.items():
        response = responses.get(row_id)
        expected = set(question.get("expected_doc_ids") or [])
        status = "missing"
        retrieved = []
        if response is not None:
            status = response["status"]
            retrieved = response["retrieved"]
        found = set()
        for item in retrieved[:RETRIEVED_LIMIT]:
            if item["source_type"] == "local":
                found.add(item["doc_id"])
        count = len(expected & found)
        eligible = question.get("mode", "local_only") == "local_only" and bool(expected)
        measured = eligible and response is not None
        rows.append({
            "id": row_id,
            "question": question["question"],
            "reference_answer": question.get("reference_answer"),
            "expected_status": question.get("expected_status"),
            "status": status,
            "answer": response["answer"] if response else None,
            "retrieved": retrieved,
            "eligible": eligible,
            "hit": int(count > 0) if measured else None,
            "recall": count / len(expected) if measured else None,
        })
    return rows  # Возвращаю результаты в порядке gold.


# Метрики и статусы, чтобы рядом с метриками поиска показать покрытие, отказы и ошибки.
def summarize(rows: EvaluationRows) -> EvaluationSummary:
    """Собирает итоговые метрики поиска и счетчики статусов.

    Args:
        rows: Строки отчета, сформированные функцией `evaluate`.

    Returns:
        Сводку с HitRate@5, Recall@5, покрытием, статусами и счетчиками отказов.

    Raises:
        KeyError: В переданной строке отчета пропущено поле для сводки.
    """
    eligible = [row for row in rows if row["eligible"]]
    measured = [row for row in eligible if row["hit"] is not None]
    size = len(measured)
    hits = sum(row["hit"] for row in measured)
    recall = sum(row["recall"] for row in measured)
    statuses = {}
    for row in rows:
        status = row["status"]
        statuses[status] = statuses.get(status, 0) + 1
    refusals = [row for row in rows if row["status"] == "insufficient_evidence"]
    scored_refusals = [row for row in refusals if row["expected_status"] is not None]
    correct = sum(row["expected_status"] == "insufficient_evidence" for row in scored_refusals)

    # Метрики вместе с объемом проверенной выборки.
    return {
        "HitRate@5": hits / size if size else None,
        "Recall@5": recall / size if size else None,
        "hits": hits,
        "scored": size, 
        "eligible": len(eligible),  # Полный размер среза.
        "statuses": statuses,  # Технические ошибки и пропуски.
        "correct_refusals": correct,  # Ожидаемые отказы.
        "incorrect_refusals": len(scored_refusals) - correct,
        "unscored_refusals": len(refusals) - len(scored_refusals),
    } 


def validate_ask_response(body: bytes) -> JsonRecord:
    """Проверяет поля, необходимые для записи и оценки ответа по контракту."""
    record = json.loads(body)
    required = {"status", "answer", "sources", "retrieved", "external_source"}
    if not isinstance(record, dict) or not required.issubset(record):
        raise ValueError("В ответе /ask отсутствуют обязательные поля")

    if (
        record["status"] not in ("answered", "insufficient_evidence", "error")
        or not isinstance(record["answer"], str)
        or not isinstance(record["sources"], list)
        or not isinstance(record["retrieved"], list)
    ):
        raise ValueError("Некорректный формат ответа /ask")
    if record["status"] == "answered" and not record["sources"]:
        raise ValueError("В ответе со статусом answered нужны источники")

    external = record["external_source"]
    if (
        not isinstance(external, dict)
        or not isinstance(external.get("used"), bool)
        or not isinstance(external.get("status"), str)
        or external["status"] not in EXTERNAL_STATUSES
    ):
        raise ValueError("Некорректный формат external_source в ответе /ask")

    for item in record["retrieved"]:
        if not isinstance(item, dict) or item.get("source_type") not in ("local", "external"):
            raise ValueError("Некорректный source_type в элементе retrieved")
        if item["source_type"] == "local" and not isinstance(item.get("doc_id"), str):
            raise ValueError("В локальном элементе retrieved нужен строковый doc_id")
    return record


def request_ask(
    ask_url: str, question: JsonRecord, *, include_http_status: bool = False,
) -> JsonRecord:
    """Отправляет вопрос в /ask и возвращает запись прогона с задержкой."""
    payload = {
        "question": question["question"],
        "mode": question.get("mode", "local_only"),
        "top_k": RETRIEVED_LIMIT,
    }
    request = Request(
        ask_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = perf_counter()
    http_status = None
    client_timeout = False
    try:
        try:
            with urlopen(request, timeout=ASK_TIMEOUT_SECONDS) as response:
                http_status = response.status
                body = response.read()
        except HTTPError as error:
            http_status = error.code
            with error:
                if error.code not in (500, 503):
                    raise
                record = validate_ask_response(error.read())
                if record["status"] != "error":
                    raise
        else:
            record = validate_ask_response(body)
    except (OSError, HTTPException, ValueError) as error:
        cause = error.reason if isinstance(error, URLError) else error
        client_timeout = isinstance(cause, TimeoutError)
        detail = f"timeout: {cause}" if client_timeout else str(error)
        record = {
            "status": "error",
            "answer": "",
            "sources": [],
            "retrieved": [],
            "external_source": {
                "used": False,
                "status": "disabled" if payload["mode"] == "local_only" else "unavailable",
            },
            "error_message": detail,
        }

    elapsed_ms = round((perf_counter() - started) * 1000, 3)
    if include_http_status:
        record["http_status"] = http_status
        record["client_timeout"] = client_timeout
    return {
        **record,
        "id": question["id"],
        "question": payload["question"],
        "latency_ms": elapsed_ms,
    }


# Записываем результаты в порядке gold, чтобы затем пересчитать оценку из JSONL.
def run_http(gold: RecordsById, ask_url: str, output: Path) -> None:
    """Записывает результат каждого HTTP-вызова в новую строку JSONL.

    Args:
        gold: Эталонные вопросы по `id` в порядке прогона.
        ask_url: Полный адрес HTTP-ручки /ask.
        output: Путь к новому файлу JSONL для результатов.

    Returns:
        None. Результаты записываются в файл `output`.

    Raises:
        FileExistsError: Выходной файл уже существует.
        OSError: Выходной файл не удалось создать или записать.
        KeyError: В записи gold пропущено поле, нужное для прогона.
        ValueError: Адрес непригоден для создания объекта HTTP-запроса.
    """
    # Создаем новый файл прогона.
    with output.open("x", encoding="utf-8") as stream: 
        for question in gold.values():
            record = request_ask(ask_url, question)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оценка прогона RAG",
        epilog="Для сравнения методов укажите два адреса /ask. Каждый сервис "
               "должен быть заранее настроен на свой метод поиска.",
    )
    parser.add_argument("gold", type=Path, help="JSONL вопросов, эталонные поля необязательны")
    parser.add_argument(
        "responses", type=Path,
        help="Файл JSONL ответов или каталог для bm25.jsonl и rag.jsonl",
    )
    parser.add_argument("--ask-url", help="Адрес /ask для одиночного прогона")
    parser.add_argument("--bm25-ask-url", help="Адрес /ask сервиса с BM25")
    parser.add_argument("--rag-ask-url", help="Адрес /ask сервиса с гибридным поиском")
    args = parser.parse_args()

    dual_run = args.bm25_ask_url is not None or args.rag_ask_url is not None
    if dual_run and (args.ask_url or not args.bm25_ask_url or not args.rag_ask_url):
        parser.error("Укажите либо --ask-url, либо пару --bm25-ask-url и --rag-ask-url")

    if dual_run and args.bm25_ask_url == args.rag_ask_url:
        parser.error("Адреса /ask для BM25 и гибридного поиска должны различаться")

    gold = load_jsonl(args.gold)
    destinations = {}
    if dual_run:
        destinations = {
            "bm25": (args.bm25_ask_url, args.responses / "bm25.jsonl"),
            "rag": (args.rag_ask_url, args.responses / "rag.jsonl"),
        }
    elif args.ask_url:
        destinations = {"single": (args.ask_url, args.responses)}

    if destinations:
        # Проверяем весь вход и пути до первого HTTP-запроса.
        for question in gold.values():
            message = question.get("question")
            if not isinstance(message, str) or not message.strip():
                parser.error(f'{question["id"]}: нужен непустой question')
            if question.get("mode", "local_only") not in ASK_MODES:
                parser.error(f'{question["id"]}: неизвестный mode')
        for endpoint, output in destinations.values():
            url = urlsplit(endpoint)
            if url.scheme not in {"http", "https"} or not url.hostname:
                parser.error(f"Ожидался полный адрес /ask: {endpoint}")
            if output.exists():
                parser.error(f"Выходной файл уже существует: {output}")
        if dual_run:
            args.responses.mkdir(parents=True, exist_ok=True)

        summaries = {}
        for method, (endpoint, output) in destinations.items():
            run_http(gold, endpoint, output)
            summaries[method] = summarize(evaluate(gold, load_jsonl(output)))
        summary = summaries if dual_run else summaries["single"]
    else:
        summary = summarize(evaluate(gold, load_jsonl(args.responses)))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
