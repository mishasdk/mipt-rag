export interface Corpus {
  id: string;
  name: string;
}

export interface CorpusDocument {
  id: string;
  corpus_id: string;
  filename: string;
  index_status: 'pending' | 'indexing' | 'indexed' | 'failed';
  index_error: string | null;
}

export interface IndexReport {
  indexed_documents: number;
  failures: { filename: string; reason: string }[];
}

export interface IngestProgress {
  processed: number;
  total: number;
}

type Source =
  | {
      corpus_id: string;
      document_id: string;
      filename: string;
      locator: string;
    }
  | { url: string; title?: string | null };

export interface Answer {
  message: string;
  refused: boolean;
  citations: { claim: string; source: Source }[];
}

const base = '/api/v1';
const documentsPath = (corpusId: string) =>
  `/corpora/${encodeURIComponent(corpusId)}/documents`;
const documentPath = (corpusId: string, id: string) =>
  `${documentsPath(corpusId)}/${encodeURIComponent(id)}`;

export function originalUrl(corpusId: string, id: string) {
  return `${base}${documentPath(corpusId, id)}/content`;
}

async function request(path: string, options?: RequestInit) {
  let response: Response;
  try {
    response = await fetch(base + path, options);
  } catch (error) {
    if (options?.signal?.aborted) throw error;
    throw new Error('Не удалось связаться с сервером.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail =
      typeof body?.detail === 'string' ? body.detail : response.statusText;
    throw new Error(
      `Ошибка сервера (${response.status})${detail ? ' — ' + detail : ''}`,
    );
  }
  return response;
}

function jsonPost(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

export const api = {
  async corpora(signal: AbortSignal): Promise<Corpus[]> {
    return (await request('/corpora', { signal })).json();
  },
  async createCorpus(name: string): Promise<Corpus> {
    return (await request('/corpora', jsonPost({ name }))).json();
  },
  async documents(
    corpusId: string,
    signal: AbortSignal,
  ): Promise<CorpusDocument[]> {
    return (await request(documentsPath(corpusId), { signal })).json();
  },
  async upload(corpusId: string, file: File): Promise<CorpusDocument> {
    const body = new FormData();
    body.append('file', file);
    return (
      await request(documentsPath(corpusId), { method: 'POST', body })
    ).json();
  },
  async archiveProgress(corpusId: string): Promise<IngestProgress> {
    return (
      await request(`${documentsPath(corpusId)}/archive/progress`)
    ).json();
  },
  async uploadArchive(
    corpusId: string,
    file: File,
    onProgress?: (processed: number, total: number) => void,
  ): Promise<IndexReport> {
    let timer: number | undefined;
    if (onProgress) {
      const poll = async () => {
        try {
          const progress = await this.archiveProgress(corpusId);
          onProgress(progress.processed, progress.total);
        } catch {
          // Индексация ещё не началась или запрос прогресса не успел.
        }
      };
      timer = window.setInterval(() => void poll(), 400);
    }
    const body = new FormData();
    body.append('file', file);
    try {
      return (
        await request(`${documentsPath(corpusId)}/archive`, {
          method: 'POST',
          body,
        })
      ).json();
    } finally {
      if (timer !== undefined) window.clearInterval(timer);
    }
  },
  async remove(corpusId: string, id: string) {
    await request(documentPath(corpusId, id), { method: 'DELETE' });
  },
  async search(
    corpusId: string,
    message: string,
    signal: AbortSignal,
  ): Promise<Answer> {
    return (
      await request('/search', {
        ...jsonPost({ corpus_id: corpusId, message }),
        signal,
      })
    ).json();
  },
};

export function errorText(error: unknown) {
  if (error instanceof SyntaxError)
    return 'Сервер вернул ответ в неожиданном формате.';
  return error instanceof Error
    ? error.message
    : 'Не удалось выполнить запрос.';
}
