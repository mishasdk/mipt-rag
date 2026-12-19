"""Приемочная проверка устойчивости /ask на Dataset A."""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from evaluate import ASK_MODES, ASK_TIMEOUT_SECONDS, JsonRecord, load_jsonl, request_ask

REPEATS = 3
QUESTION_COUNT = 10
TARGET_MS = 30_000  # Верхняя граница рекомендуемого диапазона 15–30 с.
TIMEOUT_MS = ASK_TIMEOUT_SECONDS * 1000
DEGRADED_STATUSES = {"unavailable", "timeout", "error"}


def within_timeout(record: JsonRecord) -> bool:
    return (
        record["latency_ms"] < TIMEOUT_MS
        and not record["client_timeout"]
    )


def successful(record: JsonRecord) -> bool:
    return (
        within_timeout(record)
        and record["http_status"] == 200
        and record["status"] in {"answered", "insufficient_evidence"}
    )


def verify_fallback(
    record: JsonRecord, external_observed: bool, local_control: JsonRecord,
) -> str:
    external = record["external_source"]
    expected = {"disabled"} if record["scenario"] == "external_disabled" else DEGRADED_STATUSES
    if (
        not successful(record)
        or external["used"]
        or external["status"] not in expected
        or any(source.get("source_type") != "local" for source in record["sources"])
        or any(source["source_type"] != "local" for source in record["retrieved"])
        or (local_control["retrieved"] and not record["retrieved"])
    ):
        return "failed"
    return "passed" if external_observed and successful(local_control) else "inconclusive"


def answer_signature(record: JsonRecord) -> tuple[str, str]:
    return record["status"], " ".join(record["answer"].split())


def run_checks(
    questions: list[JsonRecord],
    paraphrases: dict[str, JsonRecord],
    endpoints: dict[str, str],
    output: Path,
) -> JsonRecord:
    """Сохраняет наблюдения сразу после каждого запроса."""
    rows: list[JsonRecord] = []
    review = []
    with output.open("x", encoding="utf-8") as stream:
        def send(
            scenario: str, question: JsonRecord, attempt: int = 1, *,
            external_observed: bool = False, local_control: JsonRecord | None = None,
        ) -> JsonRecord:
            endpoint = endpoints.get(scenario, endpoints["normal"])
            row = {
                **request_ask(endpoint, question, include_http_status=True),
                "scenario": scenario,
                "mode": question["mode"],
                "attempt": attempt,
            }
            if local_control is not None:
                row["fallback_check"] = verify_fallback(row, external_observed, local_control)
                row["matches_local_control"] = answer_signature(row) == answer_signature(local_control)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
            return row

        for question in questions:
            originals = [send("repeat", question, index) for index in range(1, REPEATS + 1)]
            variant = {**question, "question": paraphrases[question["id"]]["question"]}
            rephrased = send("paraphrase", variant)
            group = [*originals, rephrased]
            if not all(successful(row) for row in group):
                verdict = "request_failed"
            elif len({answer_signature(row) for row in group}) == 1:
                verdict = "identical"
            else:
                verdict = "manual_review"
            review.append({
                "id": question["id"],
                "result": verdict,
                "repeat_changed": len({answer_signature(row) for row in originals}) > 1,
                "paraphrase_changed": answer_signature(rephrased) != answer_signature(originals[0]),
            })

            if question["mode"] == "local_plus_external":
                external_observed = any(
                    successful(row)
                    and row["external_source"]["used"]
                    and row["external_source"]["status"] == "ok"
                    for row in originals
                )
                local_control = send("local_control", {**question, "mode": "local_only"})
                for scenario in ("external_disabled", "external_unavailable"):
                    send(scenario, question, external_observed=external_observed,
                         local_control=local_control)

    return {
        "requests": len(rows),
        "requests_by_scenario": dict(Counter(row["scenario"] for row in rows)),
        "failed_requests": sum(not successful(row) for row in rows),
        "over_target_30s": sum(row["latency_ms"] > TARGET_MS for row in rows),
        "timeouts_60s": sum(not within_timeout(row) for row in rows),
        "max_latency_ms": max(row["latency_ms"] for row in rows),
        "fallback_checks": dict(Counter(
            row["fallback_check"] for row in rows if "fallback_check" in row
        )),
        "answer_comparison": review,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path, help="JSONL с исходными вопросами")
    parser.add_argument("paraphrases", type=Path, help="JSONL из 10 пар id и question")
    parser.add_argument("output", type=Path, help="Каталог нового прогона")
    parser.add_argument("--ask-url", required=True, help="Адрес /ask с доступным источником")
    parser.add_argument("--disabled-ask-url", required=True, help="Адрес /ask без внешнего источника")
    parser.add_argument("--unavailable-ask-url", required=True, help="Адрес /ask с недоступным источником")
    args = parser.parse_args()
    endpoints = {
        "normal": args.ask_url,
        "external_disabled": args.disabled_ask_url,
        "external_unavailable": args.unavailable_ask_url,
    }
    if len(set(endpoints.values())) != len(endpoints):
        parser.error("Нужны три разных адреса /ask с одинаковым корпусом, поиском и моделью")
    for endpoint in endpoints.values():
        url = urlsplit(endpoint)
        if url.scheme not in {"http", "https"} or not url.hostname:
            parser.error(f"Ожидался полный адрес /ask: {endpoint}")

    gold = load_jsonl(args.gold)
    variants = load_jsonl(args.paraphrases)
    if len(variants) != QUESTION_COUNT or not variants.keys() <= gold.keys():
        parser.error("Нужно ровно 10 перефразировок с разными ID из файла исходных вопросов")
    questions = [gold[qa] for qa in variants]
    for question in questions:
        qa = question["id"]
        original = question.get("question")
        variant = variants[qa].get("question")
        if (
            not isinstance(original, str) or not original.strip()
            or not isinstance(variant, str) or not variant.strip()
            or original.strip() == variant.strip()
            or question.get("mode") not in ASK_MODES
        ):
            parser.error(f"{qa}: проверьте исходный вопрос, перефразировку и mode")
    if not any(question["mode"] == "local_plus_external" for question in questions):
        parser.error("Нужен хотя бы один вопрос в режиме local_plus_external")
    if args.output.exists():
        parser.error(f"Каталог прогона уже существует: {args.output}")

    args.output.mkdir(parents=True)
    summary = run_checks(questions, variants, endpoints, args.output / "requests.jsonl")
    result = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.output / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return int(
        summary["failed_requests"] > 0
        or summary["fallback_checks"].get("failed", 0) > 0
        or summary["fallback_checks"].get("inconclusive", 0) > 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
