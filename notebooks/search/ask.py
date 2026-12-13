"""CLI для одиночного вопроса к модулю «Поиск и ответы» поверх BM25.

Модель и ключ читаются из `.env` или переменных окружения (см. `.env.example`).
Запуск из корня репозитория:

    python notebooks/search/ask.py "В какие дни выплачивается заработная плата?"
    python notebooks/search/ask.py --external "Что такое OpenVPN?"
    python notebooks/search/ask.py --show-fragments "Сколько дней ежегодного отпуска?"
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

from src.rag import build_bm25_rag_components  # noqa: E402
from src.search import SearchRequest, build_search_components  # noqa: E402
from src.search.config import LLMSettings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Задать вопрос RagSearchAgent поверх BM25")
    parser.add_argument("question")
    parser.add_argument("--dataset-name", default="Dataset_A")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--external", action="store_true", help="разрешить Википедию")
    parser.add_argument("--show-fragments", action="store_true", help="показать найденные фрагменты")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")

    llm = LLMSettings.from_env()
    print(f"Корпус: {args.dataset_name} (BM25)")
    print(f"LLM: {llm.model} @ {llm.base_url} (ключ: {'задан' if llm.api_key else 'нет'})\n")

    retriever = build_bm25_rag_components(args.dataset_name, data_dir=args.data_dir).retriever

    if args.show_fragments:
        for i, f in enumerate(retriever.retrieve(args.dataset_name, args.question, limit=5), 1):
            print(f"--- L{i} {f.source.filename}, {f.source.locator} (score {f.score:.2f})")
            print(f.text[:400], "\n")

    agent = build_search_components(retriever).agent
    started = time.perf_counter()
    response = agent.query(
        SearchRequest(args.question, args.dataset_name, allow_external=args.external)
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
