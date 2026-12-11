import argparse
import json

from http.client import HTTPException
from pathlib import Path
from time import perf_counter  # Измеряем длительность монотонным таймером.
from typing import Any
from urllib.parse import urlsplit  # Проверяем схему и адрес перед прогоном.
from urllib.request import Request, urlopen  # Отправляем POST без зависимостей.


# Описание структур
JsonRecord = dict[str, Any]
RecordsById = dict[str, JsonRecord]
EvaluationRows = list[JsonRecord]
EvaluationSummary = dict[str, int | float | None | dict[str, int]]

# Константы
RETRIEVED_LIMIT = 5
ASK_TIMEOUT_SECONDS = 30  # Ограничиваем ожидание одного ответа.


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
        попадания и полноты для каждого вопроса.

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
        expected = set(question["expected_doc_ids"])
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
        eligible = question["mode"] == "local_only" and bool(expected)
        measured = eligible and response is not None
        rows.append({
            "id": row_id,
            "question": question["question"],
            "reference_answer": question["reference_answer"],
            "expected_status": question["expected_status"],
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
    correct = sum(row["status"] == row["expected_status"] for row in refusals)

    # Метрики вместе с объемом проверенной выборки.
    return {
        "HitRate@5": hits / size if size else None,
        "Recall@5": recall / size if size else None,
        "hits": hits,
        "scored": size, 
        "eligible": len(eligible),  # Полный размер среза.
        "statuses": statuses,  # Технические ошибки и пропуски.
        "correct_refusals": correct,  # Ожидаемые отказы.
        "incorrect_refusals": len(refusals) - correct,  # Лишние.
    } 


# Отправляем вопрос в /ask и измеряем время, чтобы получить запись прогона.
def request_ask(ask_url: str, question: JsonRecord) -> JsonRecord:
    """Отправляет один вопрос в /ask и измеряет задержку на стороне клиента.

    Args:
        ask_url: Полный адрес HTTP-ручки /ask.
        question: Запись из gold с идентификатором, текстом и режимом поиска.

    Returns:
        Ответ сервера или запись о техническом сбое. В обоих случаях
        запись содержит `id` из gold и измеренную задержку `latency_ms`.

    Raises:
        KeyError: В записи отсутствует `id`, `question` или `mode`.
        ValueError: Адрес непригоден для создания объекта HTTP-запроса.
    """
    # Собираем только поля запроса, предусмотренные контрактом.
    payload = {
        "question": question["question"],  # Исходный текст из gold.
        "mode": question["mode"],  # Режим поиска 
        "top_k": RETRIEVED_LIMIT, 
    } 

    # Собираем HTTP-запрос для одного вопроса
    request = Request(
        ask_url, 
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    ) 
    started = perf_counter()
    try:
        # Закрываем соединение после чтения, включая случай ошибки.
        with urlopen(request, timeout=ASK_TIMEOUT_SECONDS) as response:
            body = response.read()
        record = json.loads(body) 
        # Перечисляем поля, которые сервер обязан вернуть по контракту.
        required = {"status", "answer", "sources", "retrieved", "external_source"}
        
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError("В ответе /ask отсутствуют обязательные поля")

        if (
            not isinstance(record["status"], str)
            or not isinstance(record["retrieved"], list)
        ):  
            raise ValueError("Некорректный тип status или retrieved в ответе /ask")
        for item in record["retrieved"][:RETRIEVED_LIMIT]:  # Проверяем позиции для @5.
            if not isinstance(item, dict) or not isinstance(item.get("source_type"), str):
                raise ValueError("В элементе retrieved нужен строковый source_type")
            if item["source_type"] == "local" and not isinstance(item.get("doc_id"), str):
                raise ValueError("В локальном элементе retrieved нужен строковый doc_id")

    # Сеть, HTTP или формат ответа.
    except (OSError, HTTPException, ValueError) as error:  
        record = {
            "status": "error",
            "answer": "",
            "sources": [],
            "retrieved": [],
            "external_source": {
                "used": False,
                "status": (
                    "disabled"
                    if question["mode"] == "local_only"
                    else "unavailable"
                ),
            },
            "error": str(error),
        }
        
    elapsed_ms = round((perf_counter() - started) * 1000, 3)  # Секунды в мс.
    return {**record, "id": question["id"], "latency_ms": elapsed_ms}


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
    """Разбирает аргументы командной строки и печатает сводку оценки.

    Args:
        Нет параметров. Аргументы считываются из командной строки.

    Returns:
        None. Сводка печатается в стандартный вывод в формате JSON.

    Raises:
        SystemExit: Запрошена справка или переданы некорректные аргументы.
        OSError: Входной файл не удалось прочитать или выходной создать
            либо записать.
        ValueError: Входные данные или адрес прогона не прошли проверку.
        KeyError: В данных пропущено поле, нужное для запроса или оценки.
    """
    parser = argparse.ArgumentParser(description="Оценка прогона RAG")
    parser.add_argument("gold", type=Path)
    parser.add_argument("responses", type=Path, help="JSONL ответов")
    parser.add_argument("--ask-url", help="Адрес /ask. Создает новый JSONL")
    args = parser.parse_args() 

    gold = load_jsonl(args.gold)
    if args.ask_url is not None:
        url = urlsplit(args.ask_url)
        
        if url.scheme not in {"http", "https"} or not url.hostname:
            parser.error("--ask-url должен быть полным адресом HTTP или HTTPS")
        run_http(gold, args.ask_url, args.responses)

    # Общий расчет метрик.
    rows = evaluate(gold, load_jsonl(args.responses))  
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main() 
