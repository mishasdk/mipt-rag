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
} from './api';
import type { Indexing } from './useIndexing';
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
  indexing: Indexing;
  busy: boolean;
  setBusy: (busy: boolean) => void;
}

function Documents({ corpus, indexing, busy, setBusy }: FilesProps) {
  const { label, report, upload } = indexing;
  const inProgress = Boolean(label);
  const locked = busy || inProgress;
  const load = useCallback(
    (signal: AbortSignal) => api.documents(corpus.id, signal),
    [corpus, inProgress, indexing.processed],
  );
  const list = useList(load, stillIndexing);
  const [error, setError] = useState('');
  const [deleting, setDeleting] = useState(false);

  function uploadFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (file) {
      setError('');
      void upload(file, 'file');
    }
  }

  function uploadArchive(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const prompt = `Архив заменит документы корпуса «${corpus.name}». Продолжить?`;
    if (!window.confirm(prompt)) return;
    setError('');
    void upload(file, 'archive');
  }

  async function deleteFile(doc: CorpusDocument) {
    if (!window.confirm(`Удалить файл «${doc.filename}» из корпуса «${corpus.name}»?`)) return;
    setError('');
    setDeleting(true);
    setBusy(true);
    try {
      await api.remove(corpus.id, doc.id);
    } catch (e) {
      setError(errorText(e));
    } finally {
      list.refresh();
      setDeleting(false);
      setBusy(false);
    }
  }

  const indexed = list.items.filter((doc) => doc.index_status === 'indexed').length;
  const total = list.items.length;
  const finished = !list.loading && !list.error && total > 0 && !stillIndexing(list.items);
  const summary = indexed === total
    ? `Индексация 100% · в индексе ${indexed} из ${total}`
    : `Индексация завершена · в индексе ${indexed} из ${total} · ошибок ${total - indexed}`;

  return (
    <section aria-label="Состав корпуса">
      {(label || finished) && (
        <p className="indexing-status" role="status">
          {label || summary}
        </p>
      )}
      <div className="section-head">
        <h3>Файлы корпуса</h3>
        <div className="section-actions">
          <label className="file-picker btn-secondary">
            Загрузить архив
            <input
              type="file"
              accept=".zip,application/zip"
              aria-label="Загрузить архив"
              disabled={locked}
              onChange={uploadArchive}
            />
          </label>
          <label className="file-picker btn-secondary">
            Добавить файл
            <input
              type="file"
              aria-label="Добавить файл"
              disabled={locked}
              onChange={uploadFile}
            />
          </label>
        </div>
      </div>

      {(deleting || (list.loading && !inProgress)) && (
        <p role="status">{deleting ? 'Удаляем файл…' : 'Загружаем список…'}</p>
      )}

      {report && report.failures.length > 0 && (
        <ul className="archive-report" role="alert">
          {report.failures.map((item, index) => (
            <li key={index}>
              {item.filename}: {item.reason}
            </li>
          ))}
        </ul>
      )}

      {(error || indexing.error) && (
        <p
          className="error"
          role="alert"
        >
          {error || indexing.error}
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
            disabled={locked}
          >
            Повторить
          </button>
        </div>
      )}
      {!list.loading && !list.error && !list.items.length && !inProgress && (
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
              disabled={locked}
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
  indexing: Indexing;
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
  indexing,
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
          indexing={indexing}
          busy={busy || loading}
          setBusy={setBusy}
        />
      )}
    </dialog>
  );
}
