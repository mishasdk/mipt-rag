import { useEffect, useRef, useState } from 'react';
import {
  api, errorText, originalUrl, searchMethods, searchModels,
  type Answer, type Corpus, type SearchOptions,
} from './api';
import type { Indexing } from './useIndexing';

interface Turn {
  id: number;
  corpusId: string;
  question: string;
  answer?: Answer;
  error?: string;
}

interface Props {
  corpora: Corpus[];
  active?: Corpus;
  indexing: Indexing;
  onSelect: (id: string) => void;
  onManage: () => void;
  loading: boolean;
  error: string;
  onRetry: () => void;
}

function Sources({ citations }: Pick<Answer, 'citations'>) {
  if (!citations.length) return null;
  return (
    <ol
      className="sources"
      aria-label="Источники"
    >
      {citations.map(({ claim, source }, i) => {
        const external = 'url' in source;
        const title = external
          ? source.title || source.url
          : [source.filename, source.locator].filter(Boolean).join(' · ');
        const href = external
          ? /^https?:\/\//i.test(source.url)
            ? source.url
            : undefined
          : originalUrl(source.corpus_id, source.document_id);
        return (
          <li key={i}>
            <span>{claim}</span>{' '}
            <a
              href={href}
              target="_blank"
              rel="noreferrer"
            >
              {title}
            </a>
          </li>
        );
      })}
    </ol>
  );
}

export function Chat({
  corpora,
  active,
  indexing,
  onSelect,
  onManage,
  loading,
  error,
  onRetry,
}: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [text, setText] = useState('');
  const [options, setOptions] = useState<SearchOptions>({
    allow_external: false,
    method: 'rag',
    model: 'openai/gpt-4o-mini',
  });
  const requests = useRef(new Map<string, AbortController>());
  const nextId = useRef(0);
  const scroll = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);

  const visible = turns.filter((turn) => turn.corpusId === active?.id);
  const busy = active && requests.current.has(active.id);

  useEffect(() => {
    const current = requests.current;
    return () => current.forEach((controller) => controller.abort());
  }, []);

  useEffect(() => {
    if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [turns, active?.id]);

  useEffect(() => {
    if (!input.current) return;
    input.current.style.height = 'auto';
    input.current.style.height =
      Math.min(input.current.scrollHeight, 200) + 'px';
  }, [text]);

  async function send() {
    const question = text.trim();
    if (!active || !question || requests.current.has(active.id)) return;
    const corpusId = active.id;
    const id = ++nextId.current;
    const controller = new AbortController();
    requests.current.set(corpusId, controller);
    setTurns((prev) => [...prev, { id, corpusId, question }]);
    setText('');
    let result: Pick<Turn, 'answer' | 'error'>;
    try {
      result = {
        answer: await api.search(corpusId, question, options, controller.signal),
      };
    } catch (e) {
      result = {
        error: controller.signal.aborted ? 'Запрос остановлен.' : errorText(e),
      };
    } finally {
      requests.current.delete(corpusId);
    }
    setTurns((prev) =>
      prev.map((turn) => (turn.id === id ? { ...turn, ...result } : turn)),
    );
  }

  return (
    <>
      {error && (
        <div
          className="notice"
          role="alert"
        >
          Не удалось загрузить корпуса. {error}
          <button
            onClick={onRetry}
            disabled={loading}
          >
            Повторить
          </button>
        </div>
      )}

      <div
        className="chat-scroll"
        ref={scroll}
      >
        {visible.length === 0 ? (
          <div className="empty">
            <h2>Введите ваш запрос</h2>
            {active ? (
              <p>Задайте вопрос по документам выбранного корпуса.</p>
            ) : loading ? (
              <p>Загружаем корпусы…</p>
            ) : (
              !error && (
                <p>
                  Чтобы начать,{' '}
                  <button
                    className="text-button"
                    onClick={onManage}
                  >
                    добавьте корпус
                  </button>{' '}
                  с документами.
                </p>
              )
            )}
          </div>
        ) : (
          <div
            className="chat-inner"
            role="log"
            aria-label="Переписка"
          >
            {visible.map((turn) => (
              <div
                className="turn"
                key={turn.id}
              >
                <div className="msg-user">{turn.question}</div>
                <div className="msg-assistant">
                  <span className="msg-role">
                    {turn.answer?.refused ? 'Недостаточно данных' : 'Ассистент'}
                  </span>
                  {turn.answer ? (
                    <>
                      <div className="msg-answer">{turn.answer.message}</div>
                      <Sources citations={turn.answer.citations} />
                    </>
                  ) : turn.error ? (
                    <div role="status">{turn.error}</div>
                  ) : (
                    <div role="status">Ищу ответ…</div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="composer-wrap">
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            void send();
          }}
        >
          <textarea
            aria-label="Вопрос"
            ref={input}
            rows={1}
            placeholder={
              import.meta.env.MODE === 'demo' && active?.id === 'dataset-a'
                ? 'Кто проводит вводный инструктаж?'
                : 'Задайте вопрос по документам…'
            }
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === 'Enter' &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                void send();
              }
            }}
          />

          <div className="composer-row">
            <div className="composer-options">
              <div
                className="corpus-chip"
                title={indexing.label || active?.name}
              >
                {indexing.label && (
                  <span
                    key={active?.id}
                    className="corpus-fill"
                    style={{ width: `${indexing.percent ?? 0}%` }}
                    aria-hidden="true"
                  />
                )}
                <select
                  aria-label="Корпус для поиска"
                  aria-describedby={indexing.label ? 'indexing-progress' : undefined}
                  value={active?.id ?? ''}
                  disabled={!corpora.length}
                  onChange={(e) => onSelect(e.target.value)}
                >
                  {!corpora.length && <option value="">Корпус не выбран</option>}
                  {corpora.map((c) => (
                    <option key={c.id} value={c.id}>{c.name}</option>
                  ))}
                </select>
                {indexing.label && (
                  <span
                    id="indexing-progress"
                    className="corpus-percent"
                    role="progressbar"
                    aria-label="Индексация корпуса"
                    aria-valuenow={indexing.percent ?? undefined}
                    aria-valuetext={indexing.label}
                  >
                    {indexing.percent === null ? '…' : `${indexing.percent}%`}
                  </span>
                )}
              </div>
              <label
                className="wiki-toggle"
                title="Искать в Википедии, если в корпусе недостаточно сведений"
              >
                <input
                  type="checkbox"
                  checked={options.allow_external}
                  onChange={(e) =>
                    setOptions({ ...options, allow_external: e.target.checked })
                  }
                />
                Wikipedia
              </label>
              <select
                aria-label="Тип поиска"
                value={options.method}
                onChange={(e) =>
                  setOptions({ ...options, method: e.target.value as SearchOptions['method'] })
                }
              >
                {Object.entries(searchMethods).map(([value, label]) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select>
              <select
                aria-label="Модель"
                value={options.model}
                onChange={(e) =>
                  setOptions({ ...options, model: e.target.value as SearchOptions['model'] })
                }
              >
                {Object.entries(searchModels).map(([value, label]) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select>
            </div>
            <div className="spacer" />
            {visible.length > 0 && (
              <button
                type="button"
                className="btn-clear"
                disabled={busy}
                onClick={() =>
                  setTurns((prev) =>
                    prev.filter((turn) => turn.corpusId !== active?.id),
                  )
                }
              >
                Очистить
              </button>
            )}
            {busy ? (
              <button
                type="button"
                className="btn-send"
                onClick={() => requests.current.get(active.id)?.abort()}
              >
                Стоп
              </button>
            ) : (
              <button
                className="btn-send"
                disabled={!active || !text.trim()}
              >
                Отправить
              </button>
            )}
          </div>
        </form>
      </div>
    </>
  );
}
