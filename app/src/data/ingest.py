"""Загрузка zip-архива в корпус. Путь и имя берутся из окружения.

Запуск из корня репозитория:

    python app/src/data/ingest.py
    python app/src/data/ingest.py --archive data/Dataset_B.zip --report runs/report.json

`--archive` перекрывает `DATASET_ARCHIVE`, `--report` записывает отчёт в файл.
Имя корпуса берётся из `CORPUS_NAME`. Если корпус с таким именем уже есть,
архив заменяет его документы.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "app"))

from src.data.config import IndexingSettings  # noqa: E402
from src.data.contracts import DataComponents, IndexReport  # noqa: E402
from src.data.factory import build_data_components  # noqa: E402
from src.logger import init_logger  # noqa: E402


def resolve_archive(archive: Path | None, settings: IndexingSettings) -> Path:
    return settings.dataset_archive if archive is None else archive


def load_corpus(
    components: DataComponents,
    archive: Path,
    corpus_name: str,
    report_path: Path | None = None,
) -> IndexReport:
    """Создаёт корпус с этим именем или берёт уже существующий и индексирует архив."""
    corpus = next(
        (item for item in components.corpora.list_corpora() if item.name == corpus_name),
        None,
    )
    if corpus is None:
        corpus = components.corpora.create_corpus(corpus_name)
    report = components.indexer.ingest_archive(corpus.id, archive)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(_report_json(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    init_logger()
    parser = argparse.ArgumentParser(description="Индексирует zip-архив в корпус из настроек.")
    parser.add_argument("--archive", type=Path, default=None, help="Путь к zip вместо DATASET_ARCHIVE")
    parser.add_argument("--report", type=Path, default=None, help="Куда записать отчёт индексации")
    args = parser.parse_args(argv)
    settings = IndexingSettings.from_env()
    components = build_data_components(settings)
    try:
        report = load_corpus(
            components,
            resolve_archive(args.archive, settings),
            settings.corpus_name,
            args.report,
        )
    finally:
        components.corpora._pool.close()
    print(_report_json(report))
    return 0


def _report_json(report: IndexReport) -> str:
    payload = {
        "indexed_documents": report.indexed_documents,
        "failures": [
            {"filename": item.filename, "reason": item.reason}
            for item in report.failures
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
