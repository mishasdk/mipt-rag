"""Разбор docx, pdf, txt и md на абзацы, заголовки и таблицы."""

import logging
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

PAGE_MARKER_RE = re.compile(r"^\[страница\s+(\d+)\]$", re.IGNORECASE)
HEADING_TEXT_RE = re.compile(
    r"^(?:Раздел\s+\d+|Глава\s+\d+|Приложение\s+\d+|\d+(?:\.\d+){0,2}\.\s+[А-ЯЁA-Z])"
)
ELLIPSIS_RE = re.compile(r"[…\.]{5,}")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(\S.*?)\s*$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")

logger = logging.getLogger(__name__)


class UnsupportedFormatError(ValueError):
    """Расширение файла не поддерживается."""


class EmptyDocumentError(ValueError):
    """В документе не осталось текста."""


@dataclass(frozen=True)
class ParsedBlock:
    """Один абзац, заголовок или таблица."""

    text: str
    block_type: str  # heading | paragraph | table
    section: str
    page: int | None
    paragraph_idx: int


def iter_docx_items(document: DocxDocument):
    """Абзацы и таблицы в том порядке, в каком они идут в файле."""
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def table_to_text(table: Table) -> str:
    """Строки таблицы через ` | `. Пустая ячейка остаётся пустым полем."""
    rows: list[str] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse_docx(path: Path) -> tuple[str | None, list[ParsedBlock]]:
    """Возвращает заголовок из первого Heading 1 и блоки тела документа.

    Маркер `[страница N]` в текст не входит: он только меняет текущую страницу.
    """
    return _parse_docx_document(Document(str(path)))


def parse_bytes(filename: str, content: bytes) -> tuple[str | None, list[ParsedBlock]]:
    """Разбирает содержимое файла по расширению."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".docx":
        return _parse_docx_document(Document(BytesIO(content)))
    if suffix == ".pdf":
        return _parse_pdf(content)
    if suffix == ".txt":
        return _parse_prose(_decode_text(content), markdown=False)
    if suffix == ".md":
        return _parse_prose(_decode_text(content), markdown=True)
    label = suffix or "без расширения"
    raise UnsupportedFormatError(f"Формат {label} не поддерживается")


def _parse_docx_document(document: DocxDocument) -> tuple[str | None, list[ParsedBlock]]:
    current_section = "Общие сведения"
    current_page: int | None = None
    extracted_title: str | None = None
    paragraph_idx = 0
    blocks: list[ParsedBlock] = []

    for item in iter_docx_items(document):
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            page_match = PAGE_MARKER_RE.match(text)
            if page_match:
                current_page = int(page_match.group(1))
                continue

            style_name = item.style.name if item.style is not None else ""
            style_key = style_name.replace(" ", "")
            if extracted_title is None and style_key.casefold() == "heading1":
                extracted_title = text

            is_heading = (
                style_key.lower().startswith("heading") or HEADING_TEXT_RE.match(text) is not None
            ) and len(text) < 160 and "…" not in text and ELLIPSIS_RE.search(text) is None
            paragraph_idx += 1
            if is_heading:
                current_section = text
                block_type = "heading"
            else:
                block_type = "paragraph"
            blocks.append(
                ParsedBlock(text, block_type, current_section, current_page, paragraph_idx)
            )
            continue

        text = table_to_text(item)
        if not text:
            continue
        paragraph_idx += 1
        blocks.append(ParsedBlock(text, "table", current_section, current_page, paragraph_idx))

    return extracted_title, blocks


def _decode_text(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1251")


def _parse_prose(text: str, *, markdown: bool) -> tuple[str | None, list[ParsedBlock]]:
    current_section = "Общие сведения"
    current_page: int | None = None
    title: str | None = None
    blocks: list[ParsedBlock] = []
    paragraph_idx = 0

    for raw in _PARAGRAPH_SPLIT_RE.split(text):
        paragraph = raw.strip()
        if not paragraph:
            continue
        page_match = PAGE_MARKER_RE.match(paragraph)
        if page_match:
            current_page = int(page_match.group(1))
            continue
        if markdown and "\n" not in paragraph:
            heading_match = _MD_HEADING_RE.match(paragraph)
            if heading_match:
                heading = heading_match.group(2).strip()
                if title is None and heading_match.group(1) == "#":
                    title = heading
                current_section = heading
                paragraph_idx += 1
                blocks.append(ParsedBlock(heading, "heading", current_section, current_page, paragraph_idx))
                continue
        paragraph_idx += 1
        blocks.append(ParsedBlock(paragraph, "paragraph", current_section, current_page, paragraph_idx))
    return title, blocks


def _parse_pdf(content: bytes) -> tuple[str | None, list[ParsedBlock]]:
    import pymupdf

    document = pymupdf.open(stream=content, filetype="pdf")
    try:
        blocks: list[ParsedBlock] = []
        paragraph_idx = 0
        for page_num, page in enumerate(document, start=1):
            text = page.get_text("text")
            if not text.strip():
                logger.warning("PDF без текстового слоя на странице %s", page_num)
                continue
            for raw in _PARAGRAPH_SPLIT_RE.split(text):
                paragraph = raw.strip()
                if not paragraph:
                    continue
                paragraph_idx += 1
                blocks.append(
                    ParsedBlock(paragraph, "paragraph", "Общие сведения", page_num, paragraph_idx)
                )
    finally:
        document.close()
    if not blocks:
        raise EmptyDocumentError("PDF не содержит текстового слоя")
    return None, blocks
