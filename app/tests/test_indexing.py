"""Сборка модуля: архив, изоляция корпусов, один вид Fragment у гибрида и BM25."""

import json
import os
import zipfile
from pathlib import Path

import pytest

from src.data.config import IndexingSettings
from src.data.factory import build_data_components
from src.data.ingest import load_corpus, resolve_archive


class FixedEmbedder:
    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0, 0.0] if "зарплат" in text.casefold() else [0.0, 1.0, 0.0, 0.0]
            for text in texts
        ]

    def embed_query(self, query: str):
        if "зарплат" in query.casefold():
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def components():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL не задан")
    settings = IndexingSettings(
        database_url=url,
        embedding_dim=4,
        search_top_k=5,
        search_candidates_k=5,
        max_archive_bytes=2_000_000,
        max_unpacked_bytes=5_000_000,
        max_files_in_archive=20,
    )
    built = build_data_components(settings, embedder=FixedEmbedder())
    yield built
    built.corpora._pool.close()


def test_flags_override_archive_path():
    settings = IndexingSettings(dataset_archive=Path("/data/Dataset_A.zip"), corpus_name="Dataset_A")
    assert resolve_archive(None, settings) == Path("/data/Dataset_A.zip")
    assert resolve_archive(Path("data/Dataset_B.zip"), settings) == Path("data/Dataset_B.zip")


def test_broken_file_does_not_cancel_the_rest(tmp_path: Path, components):
    corpus = components.corpora.create_corpus("Смесь")
    archive = tmp_path / "mixed.zip"
    _zip(
        archive,
        {
            "pay.txt": "Зарплата выплачивается дважды в месяц.".encode(),
            "trip.txt": "Командировка оформляется приказом руководителя.".encode(),
            "schedule.txt": "График работы утверждается отделом кадров.".encode(),
            "broken.docx": b"this is not a docx",
            "empty.txt": b"\n\n",
        },
    )

    report = components.indexer.ingest_archive(corpus.id, archive)
    documents = {item.filename: item for item in components.corpora.list_documents(corpus.id)}

    assert report.indexed_documents == 3
    assert {item.filename for item in report.failures} == {"broken.docx", "empty.txt"}
    assert documents["pay.txt"].index_status == "indexed"
    assert documents["broken.docx"].index_status == "failed"
    assert documents["broken.docx"].index_error
    assert documents["empty.txt"].index_status == "failed"


def test_search_is_isolated_and_fragments_match(tmp_path: Path, components):
    corpus = components.corpora.create_corpus("Кадры")
    other = components.corpora.create_corpus("Чужой")
    _zip(tmp_path / "ours.zip", _corpus_files())
    _zip(tmp_path / "theirs.zip", {"pay.txt": "Зарплата выплачивается дважды в месяц.".encode(), **_fill_files()})
    components.indexer.ingest_archive(corpus.id, tmp_path / "ours.zip")
    components.indexer.ingest_archive(other.id, tmp_path / "theirs.zip")

    hybrid = components.fragments.search(corpus.id, "зарплата", limit=1)
    baseline = components.baseline.search(corpus.id, "зарплата", limit=1)
    assert _identity(hybrid[0]) == _identity(baseline[0])
    assert hybrid[0].score is not None and hybrid[0].score > 0
    assert baseline[0].score is not None and baseline[0].score > 0
    assert hybrid[0].text == "Зарплата выплачивается дважды в месяц."
    assert hybrid[0].source.corpus_id == corpus.id
    assert components.fragments.search(other.id, "зарплата", limit=5)[0].source.corpus_id == other.id
    assert all(item.source.corpus_id == corpus.id for item in components.fragments.search(corpus.id, "зарплата", limit=5))
    assert components.fragments.search(corpus.id, "", limit=5) == []
    assert components.baseline.search(corpus.id, "кванториум", limit=5) == []


def test_rejected_archive_keeps_indexed_chunks(tmp_path: Path, components):
    corpus = components.corpora.create_corpus("Устойчивый")
    good = tmp_path / "good.zip"
    _zip(good, _corpus_files())
    assert components.indexer.ingest_archive(corpus.id, good).indexed_documents == 3

    not_zip = tmp_path / "notes.zip"
    not_zip.write_bytes(b"this is not a zip")
    rejected = components.indexer.ingest_archive(corpus.id, not_zip)
    assert rejected.failures[0].reason == "Файл не является zip-архивом"

    slipped = tmp_path / "slipped.zip"
    _zip(slipped, {"../outside.txt": b"secret"})
    slipped_report = components.indexer.ingest_archive(corpus.id, slipped)
    assert slipped_report.failures[0].reason.startswith("Небезопасный путь")

    huge = tmp_path / "huge.zip"
    _zip(huge, {"big.txt": b"x" * 30})
    limited = IndexingSettings(
        database_url=components.corpora._settings.database_url,
        embedding_dim=4,
        max_archive_bytes=10,
    )
    from src.data.storage import CorpusStore

    small = CorpusStore(components.corpora._pool, FixedEmbedder(), limited)
    assert small.ingest_archive(corpus.id, huge).failures[0].reason == "Архив больше лимита"
    assert components.fragments.search(corpus.id, "зарплата", limit=1)[0].text.startswith("Зарплата")


def test_second_archive_and_delete_remove_fragments(tmp_path: Path, components):
    corpus = components.corpora.create_corpus("Смена")
    components.indexer.ingest_archive(corpus.id, _zip(tmp_path / "first.zip", _corpus_files()))
    second = {
        "vacation.txt": "Ежегодный отпуск длится двадцать восемь дней.".encode(),
        **_fill_files(),
    }
    components.indexer.ingest_archive(corpus.id, _zip(tmp_path / "second.zip", second))

    names = sorted(item.filename for item in components.corpora.list_documents(corpus.id))
    assert names == ["schedule.txt", "trip.txt", "vacation.txt"]
    assert components.baseline.search(corpus.id, "зарплата", limit=5) == []
    assert all(item.source.filename != "pay.txt" for item in components.fragments.search(corpus.id, "зарплата", limit=5))
    found = components.baseline.search(corpus.id, "отпуск", limit=1)
    assert found[0].source.filename == "vacation.txt"

    components.corpora.delete_corpus(corpus.id)
    assert components.fragments.search(corpus.id, "отпуск", limit=5) == []
    assert components.baseline.search(corpus.id, "отпуск", limit=5) == []


def test_cli_reuses_corpus_name_and_writes_report(tmp_path: Path, components):
    archive = tmp_path / "cli.zip"
    _zip(archive, _corpus_files())
    report_path = tmp_path / "out" / "report.json"

    first = load_corpus(components, archive, "Автопроверка", report_path)
    second = load_corpus(components, archive, "Автопроверка", report_path)
    names = [item.name for item in components.corpora.list_corpora() if item.name == "Автопроверка"]

    assert first.indexed_documents == 3
    assert second.indexed_documents == 3
    assert names == ["Автопроверка"]
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["indexed_documents"] == 3
    assert saved["failures"] == []


def _identity(fragment):
    source = fragment.source
    return (fragment.id, fragment.text, source.corpus_id, source.document_id, source.filename, source.locator)


def _corpus_files() -> dict[str, bytes]:
    return {
        "pay.txt": "Зарплата выплачивается дважды в месяц.".encode(),
        **_fill_files(),
    }


def _fill_files() -> dict[str, bytes]:
    return {
        "trip.txt": "Командировка оформляется приказом руководителя.".encode(),
        "schedule.txt": "График работы утверждается отделом кадров.".encode(),
    }


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zipped:
        for name, content in members.items():
            zipped.writestr(name, content)
    return path
