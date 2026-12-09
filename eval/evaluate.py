import argparse
import json

from pathlib import Path
from typing import Any


# Описание структур
JsonRecord = dict[str, Any]
RecordsById = dict[str, JsonRecord]
EvaluationRows = list[JsonRecord]
EvaluationSummary = dict[str, int | float | None | dict[str, int]]

# Константы
RETRIEVED_LIMIT = 5


# JSON по ID, чтобы подготовить записи для соединения.
def load_jsonl(path: str | Path) -> RecordsById:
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


# Терминал. Ппринимаю два пути, чтобы пересчитать отчет из сохраненных файлов и вывести результат.
def main() -> None:
    # Описание, которое CLI покажет в справке.
    parser = argparse.ArgumentParser(description="Оценка прогона RAG")
    parser.add_argument("gold", type=Path)  # Разметка заказчика.
    parser.add_argument("responses", type=Path)  # Ответы прогона.
    args = parser.parse_args()  # Разбираю пути из командной строки.
    
    # Связываю gold с прогоном перед расчетом итогов.
    rows = evaluate(load_jsonl(args.gold), load_jsonl(args.responses))
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))  # Вывожу сводку в JSON.


if __name__ == "__main__":
    main()  # Запускаю оценку с параметрами командной строки.
