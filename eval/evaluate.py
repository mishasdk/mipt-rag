import argparse
import json

from http.client import HTTPException  # Учитываем обрывы HTTP-ответа.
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


# NB! Отправляем вопрос в /ask и измеряем время, чтобы получить запись прогона.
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
    payload = {  # Собираем только поля запроса, предусмотренные контрактом.
        "question": question["question"],  # Передаем исходный текст из gold.
        "mode": question["mode"],  # Сохраняем режим поиска этого вопроса.
        "top_k": RETRIEVED_LIMIT,  # Просим пять фрагментов для оценки @5.
    }  # Запрос собран, теперь его можно закодировать в JSON.
    request = Request(  # Собираем HTTP-запрос для одного вопроса.
        ask_url,  # Используем адрес /ask, заданный для этого прогона.
        # Кодируем текст вопроса в UTF-8 для передачи по HTTP.
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},  # Объявляем формат тела.
        method="POST",  # Вызываем /ask с телом запроса.
    )  # Запрос готов к отправке.
    started = perf_counter()  # Отсчитываем время непосредственно перед сетью.
    try:  # Превращаем сбой одного вызова в запись и продолжаем прогон.
        # Закрываем соединение после чтения, включая случай ошибки.
        with urlopen(request, timeout=ASK_TIMEOUT_SECONDS) as response:
            body = response.read()  # Считываем тело до закрытия соединения.
        record = json.loads(body)  # Разбираем полученный JSON для проверки полей.
        # Перечисляем поля, которые сервер обязан вернуть по контракту.
        required = {"status", "answer", "sources", "retrieved", "external_source"}
        # Сверяем обязательные поля перед сохранением ответа.
        if not isinstance(record, dict) or not required.issubset(record):
            # Записываем сбой вместо неполной строки, которую нельзя оценить.
            raise ValueError("В ответе /ask отсутствуют обязательные поля")
        # Оценщику нужны строковый ключ статуса и список ранжированных фрагментов.
        if (
            not isinstance(record["status"], str)  # Статус нужен для сводки.
            or not isinstance(record["retrieved"], list)  # Список нужен для @5.
        ):  # При нарушении любого условия сохраняем ошибку схемы.
            # Указываем причину в записи о сбое.
            raise ValueError("Некорректный тип status или retrieved в ответе /ask")
        for item in record["retrieved"][:RETRIEVED_LIMIT]:  # Проверяем позиции для @5.
            # Тип источника нужен, чтобы выбрать локальные фрагменты.
            if not isinstance(item, dict) or not isinstance(item.get("source_type"), str):
                # Объясняем, почему фрагмент нельзя отнести к источнику.
                raise ValueError("В элементе retrieved нужен строковый source_type")
            # У локального фрагмента нужен ID для сравнения с эталоном.
            if item["source_type"] == "local" and not isinstance(item.get("doc_id"), str):
                # Объясняем, почему фрагмент нельзя сопоставить с эталоном.
                raise ValueError("В локальном элементе retrieved нужен строковый doc_id")
    except (OSError, HTTPException, ValueError) as error:  # Сеть, HTTP или формат ответа.
        record = {  # Формируем запись, которую оценщик учтет как технический сбой.
            "status": "error",  # Статус позволяет посчитать сбои в сводке.
            "answer": "",  # Текст ответа получить не удалось.
            "sources": [],  # Источники ответа недоступны.
            "retrieved": [],  # Данных о найденных фрагментах нет.
            "external_source": {  # Фиксируем, что клиент не получил внешних данных.
                "used": False,  # В этой записи нет результата внешнего источника.
                "status": (  # Выбираем отметку по запрошенному режиму.
                    "disabled"  # В локальном режиме источник выключен.
                    if question["mode"] == "local_only"  # Проверяем режим gold.
                    else "unavailable"  # При внешнем режиме результат недоступен.
                ),  # Добавляем отметку в описание технического сбоя.
            },  # Сохраняем структуру поля для совместимости с форматом /ask.
            "error": str(error),  # Оставляем причину для разбора сбоя.
        }  # Запись о сбое готова к добавлению метаданных.
    elapsed_ms = round((perf_counter() - started) * 1000, 3)  # Секунды в мс.
    # Дополняем ответ метаданными клиента и связываем его с gold.
    return {**record, "id": question["id"], "latency_ms": elapsed_ms}


# NB! Записываем результаты в порядке gold, чтобы затем пересчитать оценку из JSONL.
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
    with output.open("x", encoding="utf-8") as stream:  # Создаем новый файл прогона.
        for question in gold.values():  # Сохраняем исходный порядок вопросов.
            record = request_ask(ask_url, question)  # Получаем ответ или запись о сбое.
            # Записываем один JSON-объект на строку для повторного расчета.
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()  # Сохраняем завершенные строки при остановке прогона.


# NB! Выбираем сохраненный или HTTP-прогон, чтобы вывести сводку тем же оценщиком.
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
    # Описание, которое CLI покажет в справке.
    parser = argparse.ArgumentParser(description="Оценка прогона RAG")
    parser.add_argument("gold", type=Path)  # Разметка заказчика.
    # Используем тот же позиционный путь для чтения или нового файла прогона.
    parser.add_argument("responses", type=Path, help="JSONL ответов")
    # Включаем HTTP-режим только при явной передаче адреса.
    parser.add_argument("--ask-url", help="Адрес /ask. Создает новый JSONL")
    args = parser.parse_args()  # Разбираю пути из командной строки.

    gold = load_jsonl(args.gold)  # Проверяем gold до сетевых вызовов.
    if args.ask_url is not None:  # Без флага читаем прежний файл ответов.
        url = urlsplit(args.ask_url)  # Отделяем схему и адрес для проверки.
        # Пустой хост или другая схема означают ошибку аргумента.
        if url.scheme not in {"http", "https"} or not url.hostname:
            # Показываем ошибку аргумента до создания файла.
            parser.error("--ask-url должен быть полным адресом HTTP или HTTPS")
        run_http(gold, args.ask_url, args.responses)  # Пишем ответы до оценки.

    # Связываю gold с прогоном перед расчетом итогов.
    rows = evaluate(gold, load_jsonl(args.responses))  # Общий расчет метрик.
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))  # Вывожу сводку в JSON.


if __name__ == "__main__":
    main()  # Запускаю оценку с параметрами командной строки.
