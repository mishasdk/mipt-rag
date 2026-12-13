"""Нарезка блоков документа на фрагменты фиксированного размера.

Параметры не подстраиваются под конкретный корпус: фрагмент около 1000 символов,
перекрытие 180 символов по границе слова внутри того же раздела.
"""

import re
from dataclasses import dataclass

from .parsers import ParsedBlock

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 180
SECTION_BREAK_MIN = 200

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    content: str
    section: str
    page: int | None
    paragraph_start: int
    paragraph_end: int


@dataclass(frozen=True)
class _Unit:
    text: str
    section: str
    page: int | None
    paragraph_idx: int
    block_type: str


def chunk_blocks(blocks: list[ParsedBlock]) -> list[ChunkDraft]:
    units = [unit for block in blocks for unit in _expand(block)]
    if not units:
        return []

    chunks: list[ChunkDraft] = []
    buf: list[_Unit] = []
    prefix = ""

    def buf_len() -> int:
        return len("\n".join(unit.text for unit in buf))

    def projected(extra: _Unit) -> int:
        parts: list[str] = []
        if prefix:
            parts.append(prefix)
        parts.extend(unit.text for unit in buf)
        parts.append(extra.text)
        return len("\n".join(parts))

    def emit(next_unit: _Unit | None) -> None:
        nonlocal buf, prefix
        if not buf:
            prefix = ""
            return
        body = "\n".join(unit.text for unit in buf)
        content = f"{prefix}\n{body}" if prefix else body
        section = buf[0].section
        # У кусков одной таблицы шапка уже повторена, отдельное перекрытие не нужно.
        continues_table = (
            next_unit is not None
            and next_unit.block_type == "table"
            and next_unit.paragraph_idx == buf[-1].paragraph_idx
            and all(unit.block_type == "table" for unit in buf)
        )
        same_section = (
            next_unit is not None
            and next_unit.section == buf[-1].section
            and not continues_table
        )
        pages = [unit.page for unit in buf if unit.page is not None]
        chunks.append(
            ChunkDraft(
                chunk_index=len(chunks),
                content=content,
                section=section,
                page=pages[0] if pages else None,
                paragraph_start=min(unit.paragraph_idx for unit in buf),
                paragraph_end=max(unit.paragraph_idx for unit in buf),
            )
        )
        prefix = _tail_overlap(content) if same_section else ""
        buf = []

    for unit in units:
        if buf and unit.section != buf[-1].section and buf_len() > SECTION_BREAK_MIN:
            emit(unit)
        if buf and projected(unit) > CHUNK_SIZE:
            emit(unit)
        if not buf and prefix and len(prefix) + 1 + len(unit.text) > CHUNK_SIZE:
            prefix = ""
        buf.append(unit)
    emit(None)
    return chunks


def _expand(block: ParsedBlock) -> list[_Unit]:
    if block.block_type == "table":
        parts = _split_table(block.text)
    else:
        parts = _split_plain(block.text)
    return [
        _Unit(part, block.section, block.page, block.paragraph_idx, block.block_type)
        for part in parts
        if part.strip()
    ]


def _split_plain(text: str) -> list[str]:
    if len(text) <= CHUNK_SIZE:
        return [text]
    sentences: list[str] = []
    for sentence in _SENTENCE_RE.split(text):
        if not sentence:
            continue
        if len(sentence) <= CHUNK_SIZE:
            sentences.append(sentence)
        else:
            sentences.extend(_split_words(sentence))
    return _pack(sentences, " ")


def _split_words(text: str) -> list[str]:
    return _pack(text.split(), " ")


def _pack(pieces: list[str], sep: str) -> list[str]:
    packed: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for piece in pieces:
        if not piece:
            continue
        if len(piece) > CHUNK_SIZE:
            if buf:
                packed.append(sep.join(buf))
                buf, buf_len = [], 0
            packed.extend(piece[index : index + CHUNK_SIZE] for index in range(0, len(piece), CHUNK_SIZE))
            continue
        extra = len(piece) if not buf else buf_len + len(sep) + len(piece)
        if buf and extra > CHUNK_SIZE:
            packed.append(sep.join(buf))
            buf, buf_len = [piece], len(piece)
        else:
            buf.append(piece)
            buf_len = extra
    if buf:
        packed.append(sep.join(buf))
    return packed


def _split_table(text: str) -> list[str]:
    rows = text.split("\n")
    if len(text) <= CHUNK_SIZE:
        return [text] if text else []
    header = rows[0]
    pieces: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if buf:
            pieces.append("\n".join(buf))
            buf = []

    for index, row in enumerate(rows):
        segments = [row] if len(row) <= CHUNK_SIZE else _split_words(row)
        for segment in segments:
            if not buf:
                if index > 0 and segment != header and _fits(header, segment):
                    buf = [header]
                buf.append(segment)
                continue
            if len("\n".join([*buf, segment])) <= CHUNK_SIZE:
                buf.append(segment)
                continue
            flush()
            if segment != header and _fits(header, segment):
                buf = [header, segment]
            else:
                buf = [segment]
    flush()
    return pieces


def _fits(header: str, segment: str) -> bool:
    return len(header) + 1 + len(segment) <= CHUNK_SIZE


def _tail_overlap(text: str) -> str:
    window = text if len(text) <= CHUNK_OVERLAP else text[-CHUNK_OVERLAP:]
    for sep in ("\n", ". ", "! ", "? "):
        idx = window.find(sep)
        if idx != -1 and idx + len(sep) < len(window):
            window = window[idx + len(sep) :]
            break
    else:
        space = window.find(" ")
        if space != -1 and space + 1 < len(window):
            window = window[space + 1 :]
    return window.strip()
