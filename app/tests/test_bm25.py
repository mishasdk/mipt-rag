"""BM25 по docx: леммы, таблицы и замер на контрольных вопросах Dataset A."""

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest
from docx import Document

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "app"))

from src.data.baseline import Bm25Index, lemma  # noqa: E402
from src.data.chunker import chunk_blocks  # noqa: E402
from src.data.parsers import ParsedBlock  # noqa: E402

QUESTIONS = REPO / "data" / "eval" / "eval_questions_A.jsonl"
CORPUS_ID = "Dataset_A"


def test_inflected_payout_forms_share_lemma():
    # «выплата/выплату/выплаты» — формы одного существительного.
    # «выплачивается» — глагол, его нормальная форма «выплачиваться».
    assert lemma("выплата") == lemma("выплату") == lemma("выплаты")
    assert lemma("выплачивается") == lemma("выплачиваться")


def _zip_dataset(data_dir: Path, dataset_name: str, source: Path) -> None:
    archive = data_dir / f"{dataset_name}.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in source.rglob("*"):
            if path.is_file():
                zipped.write(path, Path(dataset_name) / path.relative_to(source))


def test_table_phrase_is_found_and_title_stays_out_of_fragment(tmp_path: Path):
    source = tmp_path / "source"
    documents = source / "documents"
    documents.mkdir(parents=True)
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
    (source / "manifest.jsonl").write_text(
        json.dumps({"id": "note", "title": "Уникальное название зеленчук"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    saved = Document(path)
    assert all("кварцит" not in paragraph.text.lower() for paragraph in saved.paragraphs)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _zip_dataset(data_dir, "lab", source)
    index = Bm25Index("lab", data_dir=data_dir)
    assert (data_dir / "lab" / "documents" / "note.docx").is_file()
    assert not (data_dir / "lab.zip").exists()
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


def test_unsafe_zip_path_is_rejected(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    archive = data_dir / "lab.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("../outside.txt", "secret")
    with pytest.raises(ValueError, match="Небезопасный путь"):
        Bm25Index("lab", data_dir=data_dir)
    assert archive.is_file()


@pytest.fixture(scope="module")
def dataset_index(tmp_path_factory: pytest.TempPathFactory) -> Bm25Index:
    archive = REPO / "data" / f"{CORPUS_ID}.zip"
    unpacked = REPO / "data" / CORPUS_ID / "documents"
    if archive.is_file():
        data_dir = tmp_path_factory.mktemp("data")
        shutil.copy(archive, data_dir / archive.name)
        return Bm25Index(CORPUS_ID, data_dir=data_dir)
    if unpacked.is_dir() and any(unpacked.glob("*.docx")):
        return Bm25Index(CORPUS_ID)
    pytest.skip("Нет data/Dataset_A.zip и распакованного корпуса")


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
