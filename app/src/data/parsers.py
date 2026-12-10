"""Разбор docx: абзацы и таблицы в порядке документа."""

import re
from dataclasses import dataclass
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
    document = Document(str(path))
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
