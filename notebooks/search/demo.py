"""Демо модуля «Поиск и ответы» без модуля данных.

Вместо настоящего индекса — временный лексический поиск по абзацам docx из Dataset A.
Запуск из корня репозитория:

    python notebooks/search/demo.py "Сколько дней ежегодного отпуска?"
    python notebooks/search/demo.py --external "Что такое персональные данные?"
    python notebooks/search/demo.py --show-fragments "..."
"""

import argparse
import logging
import re
import sys
import time
import zipfile
from collections import Counter
from math import log
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

from src.data import DocumentLocation, Fragment  # noqa: E402
from src.search import SearchRequest, build_search_components  # noqa: E402

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def read_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    paragraphs = []
    for p in root.iter(f"{W_NS}p"):
        text = "".join(t.text or "" for t in p.iter(f"{W_NS}t")).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def stem(word: str) -> str:
    # Грубое «стеммирование»: первые 5 букв, чтобы «отпуск/отпуска/отпуском» совпадали.
    return word.lower()[:5]


def tokens(text: str) -> list[str]:
    return [stem(w) for w in WORD_RE.findall(text) if len(w) > 2]


class LexicalRetriever:
    """Временная замена RagRetriever: BM25 по окнам из нескольких абзацев."""

    def __init__(self, dataset: Path, window: int = 3) -> None:
        self.fragments: list[Fragment] = []
        for path in sorted((dataset / "documents").glob("*.docx")):
            paragraphs = read_paragraphs(path)
            for start in range(0, len(paragraphs), window):
                text = "\n".join(paragraphs[start : start + window])
                location = DocumentLocation(
                    corpus_id="demo",
                    document_id=path.stem,
                    filename=path.name,
                    locator=f"абзацы {start + 1}–{min(start + window, len(paragraphs))}",
                )
                self.fragments.append(Fragment(f"{path.stem}:{start}", text, location))
        self.docs = [Counter(tokens(f.text)) for f in self.fragments]
        self.avg_len = sum(sum(d.values()) for d in self.docs) / len(self.docs)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def retrieve(self, corpus_id, query, *, limit=None):
        q = set(tokens(query))
        scored = []
        for fragment, doc in zip(self.fragments, self.docs):
            length = sum(doc.values())
            score = sum(
                self.idf[t] * doc[t] * 2.2 / (doc[t] + 1.2 * (0.25 + 0.75 * length / self.avg_len))
                for t in q
                if t in doc
            )
            if score > 0:
                scored.append((score, fragment))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            Fragment(f.id, f.text, f.source, score=round(s, 2)) for s, f in scored[: limit or 5]
        ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--external", action="store_true", help="разрешить Википедию")
    parser.add_argument("--show-fragments", action="store_true")
    parser.add_argument("--dataset", default=str(ROOT / "data" / "Dataset_A"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(name)s: %(message)s")
    retriever = LexicalRetriever(Path(args.dataset))
    print(f"Фрагментов в демо-индексе: {len(retriever.fragments)}\n")

    if args.show_fragments:
        for i, f in enumerate(retriever.retrieve("demo", args.question, limit=5), 1):
            print(f"--- L{i} {f.source.filename}, {f.source.locator} (score {f.score})")
            print(f.text[:400], "\n")

    agent = build_search_components(retriever).agent
    started = time.perf_counter()
    response = agent.query(SearchRequest(args.question, "demo", allow_external=args.external))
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
