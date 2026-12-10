"""BM25 по docx: леммы, таблицы и замер на контрольных вопросах Dataset A."""

import json
import sys
from pathlib import Path

import pytest
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from src.data.baseline import Bm25Index, lemma  # noqa: E402
from src.data.chunker import chunk_blocks  # noqa: E402
from src.data.parsers import ParsedBlock  # noqa: E402

DATASET = ROOT / "notebooks" / "data" / "data" / "Dataset_A"
QUESTIONS = ROOT / "data" / "eval" / "eval_questions_A.jsonl"
CORPUS_ID = "dataset-a"


def test_inflected_payout_forms_share_lemma():
    # «выплата/выплату/выплаты» — формы одного существительного.
    # «выплачивается» — глагол, его нормальная форма «выплачиваться».
    assert lemma("выплата") == lemma("выплату") == lemma("выплаты")
    assert lemma("выплачивается") == lemma("выплачиваться")


def test_table_phrase_is_found_and_title_stays_out_of_fragment(tmp_path: Path):
    documents = tmp_path / "documents"
    documents.mkdir()
    path = documents / "note.docx"
    document = Document()
    document.add_paragraph("[страница 3]")
    document.add_paragraph("Общие положения без секретного слова.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = ""
    table.cell(0, 1).text = "Секретный кварцит лежит только в таблице"
    document.save(path)
    # Ещё два файла, чтобы слово из одного документа получило положительный IDF.
    for name, text in (
        ("other.docx", "Совершенно другой текст про отпуск и график работы."),
        ("third.docx", "Инструкция по настройке принтера в офисе."),
    ):
        filler = Document()
        filler.add_paragraph(text)
        filler.save(documents / name)
    (tmp_path / "manifest.jsonl").write_text(
        json.dumps({"id": "note", "title": "Уникальное название зеленчук"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    saved = Document(path)
    assert all("кварцит" not in paragraph.text.lower() for paragraph in saved.paragraphs)

    index = Bm25Index(tmp_path, "lab")
    found = index.search("lab", "кварцит", limit=5)
    assert found
    top = found[0]
    assert top.source.filename == "note.docx"
    assert top.source.document_id == "note"
    assert top.score is not None and top.score > 0
    assert "кварцит" in top.text.lower()
    assert "[страница" not in top.text
    assert "стр. 3" in top.source.locator
    assert " | " in top.text

    by_title = index.search("lab", "зеленчук", limit=3)
    assert by_title
    assert "зеленчук" not in by_title[0].text.lower()

    assert index.search("other", "кварцит", limit=5) == []
    assert index.search("lab", "   ", limit=5) == []


def test_long_table_repeats_header():
    header = "колонка один | колонка два"
    row = "ячейка " * 80
    block = ParsedBlock("\n".join([header, row, row, row]), "table", "Раздел", None, 1)
    chunks = chunk_blocks([block])
    assert len(chunks) > 1
    assert all(chunk.content.startswith(header) for chunk in chunks)


def test_section_break_closes_long_buffer():
    first = ParsedBlock("а" * 250, "paragraph", "Раздел 1", None, 1)
    second = ParsedBlock("б" * 50, "paragraph", "Раздел 2", None, 2)
    chunks = chunk_blocks([first, second])
    assert [chunk.section for chunk in chunks] == ["Раздел 1", "Раздел 2"]

    short = chunk_blocks(
        [
            ParsedBlock("а" * 50, "paragraph", "Раздел 1", None, 1),
            ParsedBlock("б" * 50, "paragraph", "Раздел 2", None, 2),
        ]
    )
    assert len(short) == 1


def test_overlap_stays_inside_section_and_on_word_boundary():
    first = ParsedBlock(" ".join(["первое"] * 271), "paragraph", "Раздел 1", None, 4)
    second = ParsedBlock(" ".join(["второе"] * 40), "paragraph", "Раздел 1", None, 5)
    chunks = chunk_blocks([first, second])
    assert len(chunks) > 1
    assert chunks[-1].paragraph_start == 5
    assert chunks[-1].content.startswith("первое")
    assert all(word in {"первое", "второе"} for word in chunks[-1].content.split())


def _questions() -> list[dict]:
    rows = []
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def dataset_index() -> Bm25Index:
    if not (DATASET / "documents").is_dir():
        pytest.skip("Dataset A не распакован")
    return Bm25Index(DATASET, CORPUS_ID)


def test_eval_retrieval(dataset_index: Bm25Index, capsys: pytest.CaptureFixture[str]):
    measured = 0
    hits = 0
    recall_sum = 0.0
    misses: list[str] = []
    qa01_ids: list[str] = []

    for question in _questions():
        expected = question.get("expected_doc_ids") or []
        if not expected:
            continue
        found: list[str] = []
        for fragment in dataset_index.search(CORPUS_ID, question["question"], limit=5):
            doc_id = fragment.source.document_id
            if doc_id not in found:
                found.append(doc_id)
        if question["id"] == "QA-01":
            qa01_ids = found
        matched = len(set(expected) & set(found))
        measured += 1
        hits += int(matched > 0)
        recall_sum += matched / len(expected)
        if matched == 0:
            misses.append(question["id"])

    hit_rate = hits / measured
    recall = recall_sum / measured
    with capsys.disabled():
        print(
            f"\nBM25 HitRate@5={hit_rate:.3f} Recall@5={recall:.3f} "
            f"вопросов={measured} промахи={', '.join(misses) or 'нет'}"
        )
        print(f"QA-01 top-5: {qa01_ids}")

    assert "A-HR-006" in qa01_ids
