"""Лексический BM25 по фрагментам корпуса.

Индекс строится по имени датасета: zip `data/{dataset_name}.zip` распаковывается
в каталог `data` и удаляется. Затем читаются `documents/*.docx` и необязательный
`manifest.jsonl`. Название документа попадает в текст для поиска, но не в
`Fragment.text`.
"""

import json
import re
import zipfile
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


def default_data_dir() -> Path:
    """Каталог `data` в корне репозитория."""
    return Path(__file__).resolve().parents[3] / "data"


def prepare_dataset(dataset_name: str, data_dir: Path | None = None) -> Path:
    """Распаковывает `data/{dataset_name}.zip` в `data` и возвращает каталог корпуса.

    После успешной распаковки архив удаляется. Если документы уже на диске и
    не старше zip, повторно он не распаковывается, но оставшийся файл тоже удаляется.
    """
    name = _validate_dataset_name(dataset_name)
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    dataset_dir = root / name
    archive = root / f"{name}.zip"
    documents = dataset_dir / "documents"
    extracted = documents.is_dir() and any(documents.glob("*.docx"))
    if extracted and (not archive.is_file() or archive.stat().st_mtime <= documents.stat().st_mtime):
        _remove_archive(archive)
        return dataset_dir
    if not archive.is_file():
        raise FileNotFoundError(f"Нет архива {archive} и каталога {documents}")
    destination = root if _zip_contains_dataset_dir(archive, name) else dataset_dir
    destination.mkdir(parents=True, exist_ok=True)
    _extract_zip(archive, destination)
    if not documents.is_dir():
        raise FileNotFoundError(f"В архиве {archive} нет каталога documents")
    _remove_archive(archive)
    return dataset_dir


class Bm25Index:
    """BM25Okapi по фрагментам одного корпуса. Реализует FragmentIndex.search."""

    def __init__(self, dataset_name: str, data_dir: Path | None = None) -> None:
        self.corpus_id = _validate_dataset_name(dataset_name)
        self.dataset_dir = prepare_dataset(self.corpus_id, data_dir)
        self._chunks = _load_chunks(self.dataset_dir)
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


def _validate_dataset_name(dataset_name: str) -> str:
    name = dataset_name.strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"Некорректное имя датасета: {dataset_name!r}")
    return name


def _zip_contains_dataset_dir(archive: Path, dataset_name: str) -> bool:
    prefix = f"{dataset_name}/"
    with zipfile.ZipFile(archive) as zipped:
        return any(info.filename == prefix or info.filename.startswith(prefix) for info in zipped.infolist())


def _remove_archive(archive: Path) -> None:
    if archive.is_file():
        archive.unlink()


def _extract_zip(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            relative = Path(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Небезопасный путь в архиве: {info.filename}")
            if any(part == "__MACOSX" or part.startswith(".") or part.startswith("~$") for part in relative.parts):
                continue
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Небезопасный путь в архиве: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as source, target.open("wb") as output:
                output.write(source.read())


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
