# Лексический поиск BM25 (`src.data`)

`Bm25Index` строит в памяти индекс по каталогу docx и возвращает фрагменты
`Fragment`. PostgreSQL не нужен. Класс реализует `FragmentIndex.search` и
`RagRetriever.retrieve`, поэтому его можно отдать в модуль «Поиск и ответы».

## Что запустить

Из корня репозитория:

```bash
pip install -r app/requirements.txt
```

Для BM25 из этого файла нужны `python-docx`, `rank-bm25`, `pymorphy3` и
`pymorphy3-dicts-ru`.

Корпус — каталог с подкаталогом `documents/*.docx` и необязательным
`manifest.jsonl` рядом. Распакованный Dataset A лежит в
`notebooks/data/data/Dataset_A`. Если рядом есть `data/Dataset_A/documents`,
демо возьмёт его.

Проверка парсера, таблиц и замер по контрольным вопросам:

```bash
python -m pytest app/tests/test_bm25.py
```

Демо печатает только найденные фрагменты и не обращается к модели:

```bash
python app/src/data/demo.py "В какие дни выплачивается заработная плата?"
python app/src/data/demo.py --dataset notebooks/data/data/Dataset_A "Сколько дней ежегодного отпуска?"
```

## Как вызвать из кода

Запуск из корня, чтобы пакет `src` импортировался из `app/`:

```bash
PYTHONPATH=app python
```

```python
from pathlib import Path

from src.data.baseline import Bm25Index

index = Bm25Index(Path("notebooks/data/data/Dataset_A"), corpus_id="dataset-a")
fragments = index.search("dataset-a", "в какие дни выплачивается заработная плата", limit=5)

for fragment in fragments:
    source = fragment.source
    print(fragment.score, source.document_id, source.locator)
    print(fragment.text[:400])
```

`corpus_id` в `search` должен совпадать с тем, что передан в конструктор.
Чужой идентификатор, пустой запрос и запрос без известных слов дают `[]`.

`retrieve(corpus_id, query)` делает то же самое и подставляет `limit=5`,
если лимит не передан. Этот метод ждёт модуль поиска.

У фрагмента:

- `id` — `{document_id}:{chunk_index}`, например `A-HR-006:12`;
- `text` — текст фрагмента без названия документа;
- `score` — оценка BM25, больше нуля;
- `source.filename`, `source.document_id` и `source.locator` вида
`"{раздел}, абз. {start}–{end}, стр. {N}"`. Страница есть только если в
документе встретился маркер `[страница N]`.

## Что попадает в индекс

Берутся абзацы и таблицы в порядке документа, не только `document.paragraphs`.
Текст режется на фрагменты около 1000 символов с перекрытием 180 внутри одного
раздела. Длинная таблица режется по строкам, первая строка повторяется в каждом
куске.

Для сравнения с запросом к фрагменту добавляются название и раздел:
`"{title}\n{section}\n{content}"`. Название берётся из `manifest.jsonl` по
`id` файла без расширения. Если манифеста нет — из первого стиля Heading 1,
иначе из имени файла. `topic`, `ocr` и `transforms` в индекс не входят.
Сам `manifest.jsonl` и `README.md` как документы не индексируются.

Слова запроса и документов приводятся к одной нормальной форме (`pymorphy3`),
поэтому «выплату» и «выплаты» совпадают с «выплата». Параметры BM25
фиксированы: `k1=1.5`, `b=0.75`.
