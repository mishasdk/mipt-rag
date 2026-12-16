-- Схема индекса. {EMBEDDING_DIM} подставляет init_schema из EMBEDDING_DIM.
-- Повторный запуск не меняет размерность уже созданной колонки embedding.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS corpora (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    corpus_id    TEXT NOT NULL REFERENCES corpora(id) ON DELETE CASCADE,
    filename     TEXT NOT NULL,
    index_status TEXT NOT NULL DEFAULT 'pending'
                 CHECK (index_status IN ('pending', 'indexing', 'indexed', 'failed')),
    index_error  TEXT,
    original     BYTEA NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (corpus_id, filename)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    corpus_id   TEXT NOT NULL REFERENCES corpora(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    search_text TEXT NOT NULL,
    location    JSONB NOT NULL,
    embedding   vector({EMBEDDING_DIM}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('russian', search_text)
                ) STORED,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id           TEXT PRIMARY KEY,
    corpus_id    TEXT NOT NULL REFERENCES corpora(id) ON DELETE CASCADE,
    source_name  TEXT NOT NULL,
    indexed      INTEGER NOT NULL DEFAULT 0,
    failed       INTEGER NOT NULL DEFAULT 0,
    errors_json  JSONB NOT NULL DEFAULT '[]'::jsonb,
    duration_sec DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_corpus_id ON documents (corpus_id);
CREATE INDEX IF NOT EXISTS idx_chunks_corpus_id ON chunks (corpus_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_ingestion_runs_corpus_id ON ingestion_runs (corpus_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
