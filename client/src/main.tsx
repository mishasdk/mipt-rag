import { StrictMode, useState } from 'react';
import { createRoot } from 'react-dom/client';

import { api, type Corpus } from './api';
import { Chat } from './Chat';
import { CorpusManager } from './CorpusManager';
import { useIndexing } from './useIndexing';
import { useList } from './useList';
import './styles.css';

function App() {
  const corpora = useList(api.corpora);
  const [selectedId, select] = useState('');
  const [managing, setManaging] = useState(false);

  const active =
    corpora.items.find((corpus) => corpus.id === selectedId) ??
    corpora.items[0];
  const indexing = useIndexing(active?.id);

  function openManager() {
    corpora.refresh();
    setManaging(true);
  }

  function selectCreated(corpus: Corpus) {
    corpora.setItems((items) => [...items, corpus]);
    select(corpus.id);
  }

  function removeDeleted(id: string) {
    corpora.setItems((items) => items.filter((corpus) => corpus.id !== id));
    select('');
  }

  return (
    <main className="chat">
      <header className="chat-header">
        <h1 className="chat-title">
          МФТИ · RAG
          {import.meta.env.MODE === 'demo' && (
            <span className="demo-label">демо</span>
          )}
        </h1>

        <button
          className="btn-clear"
          onClick={openManager}
        >
          Корпусы
        </button>
      </header>

      <Chat
        corpora={corpora.items}
        active={active}
        indexing={indexing}
        onSelect={select}
        onManage={openManager}
        loading={corpora.loading}
        error={corpora.error}
        onRetry={corpora.refresh}
      />

      {managing && (
        <CorpusManager
          corpora={corpora.items}
          active={active}
          indexing={indexing}
          onSelect={select}
          onCreated={selectCreated}
          onDeleted={removeDeleted}
          loading={corpora.loading}
          error={corpora.error}
          refresh={corpora.refresh}
          onClose={() => setManaging(false)}
        />
      )}
    </main>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
