"""CLI для одиночного вопроса к модулю «Поиск и ответы» в режиме `bm25` или `rag`.

Модель и ключ читаются из `.env` или переменных окружения (см. `.env.example`).
Запуск из корня репозитория:

    # Файловый BM25 (без PostgreSQL):
    python notebooks/search/ask.py "В какие дни выплачивается заработная плата?"
    python notebooks/search/ask.py --method bm25 --external "Что такое OpenVPN?"

    # Гибридный RAG (PostgreSQL + pgvector + FTS):
    python notebooks/search/ask.py --method rag "В какие дни выплачивается заработная плата?"

    # BM25 из PostgreSQL по тем же чанкам:
    python notebooks/search/ask.py --method bm25 --from-db "В какие дни выплачивается заработная плата?"
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
load_dotenv(ROOT / ".env", override=False)

from src.rag import FragmentIndexRetriever, build_bm25_rag_components  # noqa: E402
from src.search import SearchRequest, build_search_components  # noqa: E402
from src.search.config import LLMSettings  # noqa: E402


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
    parser = argparse.ArgumentParser(description="Задать вопрос RagSearchAgent (bm25 или rag)")
    parser.add_argument("question")
    parser.add_argument("--method", choices=("bm25", "rag"), default="bm25")
    parser.add_argument("--model", default=None, help="модель LLM (переопределяет LLM_MODEL из .env)")
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="брать корпус и BM25 из PostgreSQL (для --method rag включается автоматически)",
    )
    parser.add_argument("--dataset-name", default="Dataset_A", help="имя или ID корпуса")
    parser.add_argument("--data-dir", type=Path, default=None, help="каталог с zip/docx для файлового BM25")
    parser.add_argument("--external", action="store_true", help="разрешить Википедию")
    parser.add_argument("--show-fragments", action="store_true", help="показать найденные фрагменты")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")

    use_db = args.method == "rag" or args.from_db
    if use_db:
        from src.data.factory import build_data_components

        data = build_data_components()
        corpus_id = _resolve_db_corpus_id(data.corpora, args.dataset_name)
        rag_retriever = data.fragments
        bm25_retriever = FragmentIndexRetriever(data.baseline)
        source_label = f"PostgreSQL ({args.method})"
    else:
        corpus_id = args.dataset_name
        rag_retriever = None
        bm25_retriever = build_bm25_rag_components(args.dataset_name, data_dir=args.data_dir).retriever
        source_label = "файловый BM25"

    llm = LLMSettings.from_env()
    selected_model = args.model or llm.model
    print(f"Корпус: {args.dataset_name} -> {corpus_id} [{source_label}]")
    print(f"LLM: {selected_model} @ {llm.base_url} (ключ: {'задан' if llm.api_key else 'нет'})\n")

    active_retriever = rag_retriever if args.method == "rag" else bm25_retriever
    if args.show_fragments and active_retriever is not None:
        for i, f in enumerate(active_retriever.retrieve(corpus_id, args.question, limit=5), 1):
            score = f"{f.score:.4f}" if f.score is not None else "n/a"
            print(f"--- L{i} {f.source.filename}, {f.source.locator} (score {score})")
            print(f.text[:400], "\n")

    agent = build_search_components(rag_retriever, bm25_retriever=bm25_retriever).agent
    started = time.perf_counter()
    response = agent.query(
        SearchRequest(
            args.question,
            corpus_id,
            allow_external=args.external,
            method=args.method,
            model=args.model,
        )
    )
    elapsed = time.perf_counter() - started

    print(f"Вопрос: {args.question}")
    print(f"Отказ: {response.refused}   ({elapsed:.1f} c)")
    print(f"Ответ: {response.message}\n")
    for c in response.citations:
        src = c.source
        where = getattr(src, "url", None) or f"{src.filename}, {src.locator}"
        print(f"  • {c.claim}\n      → {where}")


if __name__ == "__main__":
    main()
