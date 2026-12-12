"""Интеграция модуля «Поиск и ответы» с лексическим BM25 (`src.data.baseline`)."""

import json
import zipfile
from pathlib import Path

from docx import Document

from src.data import DocumentLocation
from src.rag import Bm25Retriever, build_bm25_rag_components
from src.search import SearchRequest, build_search_components


def _build_corpus_zip(data_dir: Path, name: str, docs: dict[str, list[str]]) -> None:
    source = data_dir / f"_src_{name}"
    documents = source / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    for stem, paragraphs in docs.items():
        doc = Document()
        for text in paragraphs:
            doc.add_paragraph(text)
        doc.save(documents / f"{stem}.docx")

    archive = data_dir / f"{name}.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in source.rglob("*"):
            if path.is_file():
                zipped.write(path, Path(name) / path.relative_to(source))


class _EchoFirstSourceLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages, *, json_output=False) -> str:
        self.calls.append(list(messages))
        return json.dumps(
            {
                "answerable": True,
                "claims": [{"text": "Выплата производится 10 и 25 числа.", "sources": ["L1"]}],
            },
            ensure_ascii=False,
        )


def test_agent_answers_through_bm25_retriever(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _build_corpus_zip(
        data_dir,
        "Corpus_A",
        {
            "A-HR-001": [
                "[страница 2]",
                "Раздел 1. Оплата труда",
                "Заработная плата выплачивается 10 и 25 числа каждого месяца.",
            ],
            "A-HR-002": ["Инструкция по настройке корпоративного принтера."],
            "A-HR-003": ["Регламент резервного копирования серверов."],
        },
    )

    rag = build_bm25_rag_components("Corpus_A", data_dir=data_dir)
    llm = _EchoFirstSourceLLM()
    agent = build_search_components(rag.retriever, llm=llm, external=None).agent

    response = agent.query(SearchRequest("Когда выплачивается заработная плата?", "Corpus_A"))

    assert not response.refused
    assert response.citations
    source = response.citations[0].source
    assert isinstance(source, DocumentLocation)
    assert source.corpus_id == "Corpus_A"
    assert source.document_id == "A-HR-001"
    assert "стр. 2" in source.locator
    assert "10 и 25 числа" in llm.calls[0][1]["content"]


def test_fixed_bm25_retriever_isolates_corpora(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _build_corpus_zip(
        data_dir,
        "Corpus_A",
        {
            "doc1": ["Отпуск составляет 28 календарных дней."],
            "doc2": ["Регламент доступа в офис."],
            "doc3": ["Правила командировок сотрудников."],
        },
    )

    rag = build_bm25_rag_components("Corpus_A", data_dir=data_dir)

    assert rag.retriever.retrieve("Corpus_A", "календарных дней отпуска", limit=3)
    assert rag.retriever.retrieve("Corpus_B", "календарных дней отпуска", limit=3) == []


def test_lazy_bm25_retriever_loads_and_isolates_multiple_corpora(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _build_corpus_zip(
        data_dir,
        "Corpus_A",
        {
            "a1": ["Уникальный параметр альфа равен 10."],
            "a2": ["Общие правила работы в офисе."],
            "a3": ["Инструкция по почте."],
        },
    )
    _build_corpus_zip(
        data_dir,
        "Corpus_B",
        {
            "b1": ["Уникальный параметр бета равен 20."],
            "b2": ["Общие правила работы в офисе."],
            "b3": ["Инструкция по почте."],
        },
    )

    retriever = Bm25Retriever(data_dir=data_dir)

    res_a = retriever.retrieve("Corpus_A", "альфа", limit=3)
    res_b = retriever.retrieve("Corpus_B", "бета", limit=3)
    cross = retriever.retrieve("Corpus_B", "альфа", limit=3)

    assert res_a and res_a[0].source.document_id == "a1"
    assert res_b and res_b[0].source.document_id == "b1"
    assert cross == []
