"""Очистка текста перед нарезкой на фрагменты.

Убирает только то, что ломает токены. Переводы строк, в том числе внутри таблиц,
сохраняются. Пустые ячейки таблицы остаются пустыми полями между ` | `.
"""

import re
from dataclasses import replace

from .parsers import ParsedBlock

_HYPHEN_BREAK_RE = re.compile(r"([а-яёa-z])-\n([а-яёa-z])", re.IGNORECASE)
_MULTISPACE_RE = re.compile(r" {2,}")


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\u00ad", "")
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = [_clean_line(line) for line in text.split("\n")]
    return "\n".join(lines).strip("\n")


def clean_blocks(blocks: list[ParsedBlock]) -> list[ParsedBlock]:
    cleaned: list[ParsedBlock] = []
    for block in blocks:
        text = clean_text(block.text)
        if not text:
            continue
        section = clean_text(block.section) or block.section
        if block.block_type == "heading":
            section = text
        cleaned.append(replace(block, text=text, section=section))
    return cleaned


def _clean_line(line: str) -> str:
    if " | " in line or line.startswith(" | ") or line.endswith(" | "):
        cells = [_MULTISPACE_RE.sub(" ", cell).strip() for cell in line.split(" | ")]
        return " | ".join(cells)
    return _MULTISPACE_RE.sub(" ", line).strip()
