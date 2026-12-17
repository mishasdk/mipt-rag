"""Прогон контрольных вопросов через агента в режиме `bm25` или `rag`.

Модель берётся из `.env` или переменных окружения (см. `.env.example`).
Ответы пишутся в формате `eval/evaluate.py`:

    # Файловый BM25 (без PostgreSQL):
    python notebooks/search/run_eval.py --method bm25

    # Гибридный RAG (PostgreSQL + pgvector + FTS):
    python notebooks/search/run_eval.py --method rag

    # BM25 из PostgreSQL по тем же чанкам (для прямого сравнения с rag):
    python notebooks/search/run_eval.py --method bm25 --from-db

    python eval/evaluate.py data/eval/eval_questions_A.jsonl runs/<файл>.jsonl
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
from src.rag import FragmentIndexRetriever, build_bm25_rag_components  # noqa: E402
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


def _eval_doc_id(source: DocumentLocation) -> str:
    """В eval_questions_A.jsonl ожидаются ID вида `A-HR-006` (stem имени файла)."""
    return Path(source.filename).stem if source.filename else source.document_id


def source_record(source, claim):
    if isinstance(source, DocumentLocation):
        return {
            "doc_id": _eval_doc_id(source),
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


def _resolve_db_corpus_id(corpora, target: str) -> str:
    found = corpora.get_corpus(target)
    if found is not None:
        return found.id
    all_corpora = list(corpora.list_corpora())
    for corpus in all_corpora:
        if corpus.name == target:
            return corpus.id
    names = ", ".join(f"{c.name} ({c.id})" for c in all_corpora) or "нет корпусов"
    raise SystemExit(f"Корпус {target!r} не найден в PostgreSQL. Доступны: {names}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Прогон контрольных вопросов через RagSearchAgent (bm25 или rag)"
    )
    parser.add_argument(
        "gold", type=Path, nargs="?", default=ROOT / "data" / "eval" / "eval_questions_A.jsonl"
    )
    parser.add_argument(
        "out", type=Path, nargs="?", help="по умолчанию runs/<метод>-<модель>-<время>.jsonl"
    )
    parser.add_argument("--method", choices=("bm25", "rag"), default="bm25")
    parser.add_argument("--model", default=None, help="модель LLM (переопределяет LLM_MODEL из .env)")
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="брать корпус и BM25 из PostgreSQL (для --method rag включается автоматически)",
    )
    parser.add_argument("--dataset-name", default="Dataset_A", help="имя или ID корпуса")
    parser.add_argument("--data-dir", type=Path, default=None, help="каталог с датасетами (по умолчанию data/)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    use_db = args.method == "rag" or args.from_db
    if use_db:
        from src.data.factory import build_data_components

        data = build_data_components()
        corpus_id = _resolve_db_corpus_id(data.corpora, args.dataset_name)
        rag_rec = RecordingRetriever(data.fragments)
        bm25_rec = RecordingRetriever(FragmentIndexRetriever(data.baseline))
        source_label = f"PostgreSQL ({args.method})"
    else:
        corpus_id = args.dataset_name
        rag_rec = None
        bm25_rec = RecordingRetriever(
            build_bm25_rag_components(args.dataset_name, data_dir=args.data_dir).retriever
        )
        source_label = "файловый BM25"

    active_rec = rag_rec if args.method == "rag" else bm25_rec

    llm = LLMSettings.from_env()
    selected_model = args.model or llm.model
    if args.out is None:
        name = re.sub(r"[^\w.-]+", "_", selected_model)
        args.out = ROOT / "runs" / f"{args.method}-{name}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    print(f"Корпус: {args.dataset_name} -> {corpus_id} [{source_label}]")
    print(f"LLM: {selected_model} @ {llm.base_url} (ключ: {'задан' if llm.api_key else 'нет'})")
    print(f"Результаты: {args.out}\n")

    raw_external = build_external_search()
    external = RecordingExternal(raw_external) if raw_external is not None else None
    agent = build_search_components(rag_rec, bm25_retriever=bm25_rec, external=external).agent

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
            active_rec.last = []
            started = time.perf_counter()
            try:
                response = agent.query(
                    SearchRequest(
                        q["question"],
                        corpus_id,
                        allow_external,
                        method=args.method,
                        model=args.model,
                    )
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
                        "doc_id": _eval_doc_id(f.source),
                        "source_type": "local",
                        "rank": i,
                        "score": f.score,
                        "excerpt": f.text[:300],
                    }
                    for i, f in enumerate(active_rec.last, 1)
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
