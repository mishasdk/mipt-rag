"""Демо лексического BM25 по Dataset A: только найденные фрагменты, без ответа модели.

Запуск из корня репозитория:

    python app/src/data/demo.py "В какие дни выплачивается заработная плата?"
    python app/src/data/demo.py --dataset notebooks/data/data/Dataset_A "Сколько дней ежегодного отпуска?"
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app"))

from src.data.baseline import Bm25Index  # noqa: E402


def default_dataset() -> Path:
    primary = ROOT / "data" / "Dataset_A"
    if (primary / "documents").is_dir():
        return primary
    return ROOT / "notebooks" / "data" / "data" / "Dataset_A"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--dataset", default=str(default_dataset()))
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    index = Bm25Index(Path(args.dataset), "demo")
    print(f"Фрагментов в индексе: {index.chunk_count}\n")
    fragments = index.retrieve("demo", args.question, limit=args.limit)
    if not fragments:
        print("Ничего не найдено.")
        return

    for i, fragment in enumerate(fragments, 1):
        print(
            f"--- L{i} {fragment.source.filename}, "
            f"{fragment.source.locator} (score {fragment.score})"
        )
        print(fragment.text[:400], "\n")


if __name__ == "__main__":
    main()
