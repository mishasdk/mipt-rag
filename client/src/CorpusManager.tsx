import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
} from 'react';
import {
  api,
  errorText,
  originalUrl,
  type Corpus,
  type CorpusDocument,
  type IndexReport,
  type IngestProgress,
} from './api';
import { useList } from './useList';

const statusLabels = {
  pending: 'В очереди',
  indexing: 'Индексируется',
  indexed: 'В индексе',
  failed: 'Ошибка индексации',
};

function stillIndexing(documents: CorpusDocument[]) {
  return documents.some(
    (doc) => doc.index_status === 'pending' || doc.index_status === 'indexing',
  );
}

interface FilesProps {
  corpus: Corpus;
  busy: boolean;
  setBusy: (busy: boolean) => void;
}

function Documents({ corpus, busy, setBusy }: FilesProps) {
  const load = useCallback(
    (signal: AbortSignal) => api.documents(corpus.id, signal),
    [corpus],
  );
  const list = useList(load, stillIndexing);
  const [error, setError] = useState('');
  const [activity, setActivity] = useState('');
  const [report, setReport] = useState<IndexReport | null>(null);
  const [progress, setProgress] = useState<IngestProgress | null>(null);

  async function change(action: () => Promise<unknown>, activity: string) {
    setError('');
    setActivity(activity);
    setBusy(true);
    try {
      await action();
    } catch (e) {
      setError(errorText(e));
    } finally {
      list.refresh();
      setActivity('');
      setBusy(false);
    }
  }

  function uploadFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (file) {
      setReport(null);
      void change(() => api.upload(corpus.id, file), 'Загружаем файл…');
    }
  }

  function uploadArchive(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const prompt = `Архив заменит документы корпуса «${corpus.name}». Продолжить?`;
    if (!window.confirm(prompt)) return;
    setReport(null);
    setProgress({ processed: 0, total: 0 });
    void change(async () => {
      try {
        setReport(
          await api.uploadArchive(corpus.id, file, (processed, total) => {
            setProgress((current) => {
              if (total === 0 && current && current.total > 0) return current;
              return { processed, total };
            });
          }),
        );
      } finally {
        setProgress(null);
      }
    }, '');
  }

  function deleteFile(doc: CorpusDocument) {
    const prompt = `Удалить файл «${doc.filename}» из корпуса «${corpus.name}»?`;
    if (window.confirm(prompt)) {
      void change(() => api.remove(corpus.id, doc.id), 'Удаляем файл…');
    }
  }

  return (
    <section aria-label="Состав корпуса">
      <div className="section-head">
        <h3>Файлы корпуса</h3>
        <div className="section-actions">
          <label className="file-picker btn-secondary">
            Загрузить архив
            <input
              type="file"
              accept=".zip,application/zip"
              aria-label="Загрузить архив"
              disabled={busy}
              onChange={uploadArchive}
            />
          </label>
          <label className="file-picker btn-secondary">
            Добавить файл
            <input
              type="file"
              aria-label="Добавить файл"
              disabled={busy}
              onChange={uploadFile}
            />
          </label>
        </div>
      </div>

      {(activity || list.loading) && (
        <p role="status">{activity || 'Загружаем список…'}</p>
      )}

      {progress && (
        <div className="archive-progress">
          <p role="status">
            {progress.total > 0
              ? `Файлы архива: ${progress.processed} из ${progress.total}`
              : 'Индексируем архив…'}
          </p>
          {progress.total > 0 ? (
            <progress
              aria-label="Прогресс загрузки архива"
              max={progress.total}
              value={progress.processed}
            />
          ) : (
            <progress aria-label="Прогресс загрузки архива" />
          )}
        </div>
      )}

      {report && (
        <div
          className="archive-report"
          role="status"
        >
          <p>Проиндексировано файлов: {report.indexed_documents}.</p>
          {report.failures.length > 0 && (
            <ul>
              {report.failures.map((item) => (
                <li key={item.filename}>
                  {item.filename}: {item.reason}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {error && (
        <p
          className="error"
          role="alert"
        >
          {error}
        </p>
      )}
      {list.error && (
        <div
          className="notice"
          role="alert"
        >
          {list.error}
          <button
            onClick={list.refresh}
            disabled={busy}
          >
            Повторить
          </button>
        </div>
      )}
      {!list.loading && !list.error && !list.items.length && (
        <p>В этом корпусе пока нет файлов.</p>
      )}

      <ul className="file-list">
        {list.items.map((doc) => (
          <li key={doc.id}>
            <div>
              <a
                href={originalUrl(corpus.id, doc.id)}
                target="_blank"
                rel="noreferrer"
              >
                {doc.filename}
              </a>
              <small className={doc.index_status === 'failed' ? 'error' : ''}>
                {statusLabels[doc.index_status]}
                {doc.index_error && ' · ' + doc.index_error}
              </small>
            </div>
            <button
              className="btn-clear"
              disabled={busy}
              aria-label={`Удалить ${doc.filename}`}
              onClick={() => deleteFile(doc)}
            >
              Удалить
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

interface Props {
  corpora: Corpus[];
  active?: Corpus;
  loading: boolean;
  error: string;
  refresh: () => void;
  onSelect: (id: string) => void;
  onCreated: (corpus: Corpus) => void;
  onClose: () => void;
}

export function CorpusManager({
  corpora,
  active,
  loading,
  error,
  refresh,
  onSelect,
  onCreated,
  onClose,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [createError, setCreateError] = useState('');

  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);

  async function create() {
    if (!name.trim() || busy) return;
    setBusy(true);
    setCreateError('');
    try {
      const corpus = await api.createCorpus(name.trim());
      onCreated(corpus);
      setName('');
      refresh();
    } catch (e) {
      setCreateError(errorText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      aria-labelledby="manager-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
    >
      <div className="section-head">
        <h2 id="manager-title">Корпусы</h2>
        <button
          className="btn-clear"
          disabled={busy}
          onClick={onClose}
        >
          Закрыть
        </button>
      </div>

      <form
        className="create-form"
        onSubmit={(e) => {
          e.preventDefault();
          void create();
        }}
      >
        <label htmlFor="corpus-name">Новый корпус</label>
        <div className="input-row">
          <input
            id="corpus-name"
            placeholder="Название корпуса"
            value={name}
            disabled={busy}
            onChange={(e) => setName(e.target.value)}
          />
          <button
            className="btn-primary"
            disabled={busy || loading || !name.trim()}
          >
            Создать
          </button>
        </div>
        {createError && (
          <p
            className="error"
            role="alert"
          >
            {createError}
          </p>
        )}
      </form>

      <label htmlFor="active-corpus">Выбранный корпус</label>
      <div className="input-row">
        <select
          id="active-corpus"
          value={active?.id ?? ''}
          disabled={busy || loading || !corpora.length}
          onChange={(e) => onSelect(e.target.value)}
        >
          {!corpora.length && (
            <option value="">{loading ? 'Загрузка…' : 'Нет корпусов'}</option>
          )}
          {corpora.map((c) => (
            <option
              value={c.id}
              key={c.id}
            >
              {c.name}
            </option>
          ))}
        </select>
        <button
          className="btn-secondary"
          disabled={busy || loading}
          onClick={refresh}
        >
          Обновить
        </button>
      </div>

      {error && (
        <p
          className="error"
          role="alert"
        >
          {error}
        </p>
      )}

      {active && (
        <Documents
          key={active.id}
          corpus={active}
          busy={busy || loading}
          setBusy={setBusy}
        />
      )}
    </dialog>
  );
}
