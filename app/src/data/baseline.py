"""Лексический BM25 по фрагментам корпуса.

Индекс строится в памяти из каталога `documents/*.docx` и необязательного
`manifest.jsonl`. Название документа попадает в текст для поиска, но не в
`Fragment.text`.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymorphy3
from rank_bm25 import BM25Okapi

from .chunker import chunk_blocks
from .cleaner import clean_blocks
from .contracts import DocumentLocation, Fragment
from .parsers import parse_docx

_WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_MORPH = pymorphy3.MorphAnalyzer()
_LEMMA_CACHE: dict[str, str] = {}

_K1 = 1.5
_B = 0.75
_DEFAULT_LIMIT = 5


@dataclass(frozen=True)
class _Chunk:
    document_id: str
    filename: str
    chunk_index: int
    content: str
    search_text: str
    section: str
    page: int | None
    paragraph_start: int
    paragraph_end: int


def lemma(word: str) -> str:
    """Нормальная форма слова. Если разбор не удался — строчная форма как есть."""
    cached = _LEMMA_CACHE.get(word)
    if cached is not None:
        return cached
    parsed = _MORPH.parse(word)
    normal = parsed[0].normal_form if parsed else word
    _LEMMA_CACHE[word] = normal
    return normal


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if len(word) < 3:
            continue
        tokens.append(lemma(word))
    return tokens


class Bm25Index:
    """BM25Okapi по фрагментам одного корпуса. Реализует FragmentIndex.search."""

    def __init__(self, dataset_dir: Path, corpus_id: str) -> None:
        self.corpus_id = corpus_id
        self._chunks = _load_chunks(Path(dataset_dir))
        tokenized = [tokenize(chunk.search_text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized, k1=_K1, b=_B) if any(tokenized) else None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def search(self, corpus_id: str, query: str, *, limit: int) -> Sequence[Fragment]:
        if corpus_id != self.corpus_id or limit <= 0 or self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            (
                (float(score), index)
                for index, score in enumerate(scores)
                if float(score) > 0
            ),
            key=lambda item: (-item[0], item[1]),
        )
        return [
            _fragment(self.corpus_id, self._chunks[index], score)
            for score, index in ranked[:limit]
        ]

    def retrieve(
        self, corpus_id: str, query: str, *, limit: int | None = None
    ) -> Sequence[Fragment]:
        return self.search(corpus_id, query, limit=_DEFAULT_LIMIT if limit is None else limit)


def _fragment(corpus_id: str, chunk: _Chunk, score: float) -> Fragment:
    locator = f"{chunk.section}, абз. {chunk.paragraph_start}–{chunk.paragraph_end}"
    if chunk.page is not None:
        locator = f"{locator}, стр. {chunk.page}"
    return Fragment(
        id=f"{chunk.document_id}:{chunk.chunk_index}",
        text=chunk.content,
        source=DocumentLocation(
            corpus_id=corpus_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            locator=locator,
        ),
        score=score,
    )


def _load_chunks(dataset_dir: Path) -> list[_Chunk]:
    titles = _load_titles(dataset_dir)
    chunks: list[_Chunk] = []
    for path in _document_paths(dataset_dir):
        extracted_title, blocks = parse_docx(path)
        drafts = chunk_blocks(clean_blocks(blocks))
        title = titles.get(path.stem) or extracted_title or path.stem
        for draft in drafts:
            chunks.append(
                _Chunk(
                    document_id=path.stem,
                    filename=path.name,
                    chunk_index=draft.chunk_index,
                    content=draft.content,
                    search_text=f"{title}\n{draft.section}\n{draft.content}",
                    section=draft.section,
                    page=draft.page,
                    paragraph_start=draft.paragraph_start,
                    paragraph_end=draft.paragraph_end,
                )
            )
    return chunks


def _document_paths(dataset_dir: Path) -> list[Path]:
    root = dataset_dir / "documents"
    if not root.is_dir():
        return []
    return [
        path
        for path in sorted(root.iterdir())
        if path.is_file()
        and path.suffix.lower() == ".docx"
        and not path.name.startswith(".")
        and not path.name.startswith("~$")
    ]


def _load_titles(dataset_dir: Path) -> dict[str, str]:
    path = dataset_dir / "manifest.jsonl"
    if not path.is_file() and dataset_dir.name == "documents":
        path = dataset_dir.parent / "manifest.jsonl"
    if not path.is_file():
        return {}
    titles: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        doc_id = item.get("id")
        title = item.get("title")
        if isinstance(doc_id, str) and isinstance(title, str) and title.strip():
            titles[doc_id] = title.strip()
    return titles
