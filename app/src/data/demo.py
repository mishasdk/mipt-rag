"""Демо лексического BM25: только найденные фрагменты, без ответа модели.

Запуск из корня репозитория. Zip `data/{dataset_name}.zip` распаковывается в `data` и удаляется.

    python app/src/data/demo.py "В какие дни выплачивается заработная плата?"
    python app/src/data/demo.py --dataset-name Dataset_A "Сколько дней ежегодного отпуска?"
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app"))

from src.data.baseline import Bm25Index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--dataset-name", default="Dataset_A")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    index = Bm25Index(args.dataset_name)
    print(f"Корпус: {index.corpus_id}")
    print(f"Каталог: {index.dataset_dir}")
    print(f"Фрагментов в индексе: {index.chunk_count}\n")
    fragments = index.retrieve(index.corpus_id, args.question, limit=args.limit)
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
