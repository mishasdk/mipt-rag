"""Прогон контрольных вопросов через агента с лексическим поиском BM25 (`src.data.baseline`).

Модель берётся из `.env` или переменных окружения (см. `.env.example`).
Ответы пишутся в формате `eval/evaluate.py`:

    python notebooks/search/run_eval.py                      # -> runs/<модель>-<время>.jsonl
    python eval/evaluate.py data/eval/eval_questions_A.jsonl runs/<файл>.jsonl

Контракт SearchResponse не содержит найденных фрагментов и статуса внешнего источника,
поэтому прогон оборачивает retriever и внешний поиск и записывает их сам.
"""

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
load_dotenv(ROOT / ".env", override=False)

from src.data import DocumentLocation  # noqa: E402
from src.rag import build_bm25_rag_components  # noqa: E402
from src.search import SearchRequest, build_external_search, build_search_components  # noqa: E402
from src.search.config import LLMSettings  # noqa: E402


class RecordingRetriever:
    def __init__(self, inner):
        self.inner = inner
        self.last = []

    def retrieve(self, corpus_id, query, *, limit=None):
        self.last = list(self.inner.retrieve(corpus_id, query, limit=limit))
        return self.last


class RecordingExternal:
    def __init__(self, inner):
        self.inner = inner
        self.status = "not_called"

    def search(self, query, *, limit):
        try:
            result = self.inner.search(query, limit=limit)
        except Exception:
            if self.status != "ok":
                self.status = "error"
            raise
        if result:
            self.status = "ok"
        elif self.status != "ok":
            self.status = "empty"
        return result


def source_record(source, claim):
    if isinstance(source, DocumentLocation):
        return {
            "doc_id": source.document_id,
            "source_type": "local",
            "excerpt": claim,
            "url": None,
            "locator": f"{source.filename}, {source.locator}",
        }
    return {
        "doc_id": None,
        "source_type": "external",
        "excerpt": claim,
        "url": source.url,
        "title": source.title,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Прогон контрольных вопросов через RagSearchAgent + BM25"
    )
    parser.add_argument(
        "gold", type=Path, nargs="?", default=ROOT / "data" / "eval" / "eval_questions_A.jsonl"
    )
    parser.add_argument("out", type=Path, nargs="?", help="по умолчанию runs/<модель>-<время>.jsonl")
    parser.add_argument("--dataset-name", default="Dataset_A", help="имя корпуса в data/")
    parser.add_argument("--data-dir", type=Path, default=None, help="каталог с датасетами (по умолчанию data/)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    llm = LLMSettings.from_env()
    if args.out is None:
        name = re.sub(r"[^\w.-]+", "_", llm.model)
        args.out = ROOT / "runs" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    print(f"Корпус: {args.dataset_name} (BM25)")
    print(f"LLM: {llm.model} @ {llm.base_url} (ключ: {'задан' if llm.api_key else 'нет'})")
    print(f"Результаты: {args.out}\n")

    rag = build_bm25_rag_components(args.dataset_name, data_dir=args.data_dir)
    retriever = RecordingRetriever(rag.retriever)
    raw_external = build_external_search()
    external = RecordingExternal(raw_external) if raw_external is not None else None
    agent = build_search_components(retriever, external=external).agent

    questions = [
        json.loads(line) for line in args.gold.read_text("utf-8").splitlines() if line.strip()
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for q in questions:
            allow_external = q["mode"] == "local_plus_external"
            if external is not None:
                external.status = "not_called" if allow_external else "disabled"
            ext_status = "disabled"
            started = time.perf_counter()
            try:
                response = agent.query(
                    SearchRequest(q["question"], args.dataset_name, allow_external)
                )
                status = "insufficient_evidence" if response.refused else "answered"
                answer = "" if response.refused else response.message
                sources = [source_record(c.source, c.claim) for c in response.citations]
            except Exception as exc:  # noqa: BLE001
                status, answer, sources = "error", f"{type(exc).__name__}: {exc}", []
            latency = int((time.perf_counter() - started) * 1000)
            if external is not None:
                ext_status = external.status
            record = {
                "id": q["id"],
                "status": status,
                "answer": answer,
                "sources": sources,
                "retrieved": [
                    {
                        "doc_id": f.source.document_id,
                        "source_type": "local",
                        "rank": i,
                        "score": f.score,
                        "excerpt": f.text[:300],
                    }
                    for i, f in enumerate(retriever.last, 1)
                ],
                "external_source": {"used": ext_status == "ok", "status": ext_status},
                "latency_ms": latency,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            mark = "OK " if status == q["expected_status"] else "!! "
            print(
                f"{mark}{q['id']} {q['category']:<16} {status:<22} {latency / 1000:5.1f}s "
                f"ext={ext_status}"
            )

    print(f"\nМетрики:\n  python eval/evaluate.py {args.gold} {args.out}")


if __name__ == "__main__":
    main()
