import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import express from 'express';

const seedId = 'A-HR-001';
const seedName = seedId + '.docx';
const documentsPath = '/corpora/:corpusId/documents';

export async function createDemoApi() {
  const corpus = { id: 'dataset-a', name: 'Dataset A' };
  const path = new URL(
    '../../data/Dataset_A/documents/A-HR-001.docx',
    import.meta.url,
  );
  const original = new File([await readFile(path)], seedName);
  const metadata = {
    id: seedId,
    corpus_id: corpus.id,
    filename: seedName,
    index_status: 'indexed',
    index_error: null,
  };

  const corpora = new Map([[corpus.id, corpus]]);
  const seedFiles = new Map([[seedId, { file: original, metadata }]]);
  const documents = new Map([[corpus.id, seedFiles]]);

  const router = express.Router();
  router.use(express.json());

  router.get('/corpora', (req, res) => {
    res.json([...corpora.values()]);
  });

  router.post('/corpora', (req, res) => {
    const name = req.body?.name;
    if (typeof name !== 'string' || !name.trim()) {
      return res.status(422).json({ detail: 'Введите название.' });
    }

    const item = { id: randomUUID(), name: name.trim() };
    corpora.set(item.id, item);
    documents.set(item.id, new Map());
    res.status(201).json(item);
  });

  router.param('corpusId', (req, res, next, id) => {
    const files = documents.get(id);
    if (!files) {
      return res.status(404).json({ detail: 'Корпус не найден.' });
    }
    res.locals.files = files;
    next();
  });

  router.delete('/corpora/:corpusId', (req, res) => {
    corpora.delete(req.params.corpusId);
    documents.delete(req.params.corpusId);
    res.status(204).end();
  });

  router.get(documentsPath, (req, res) => {
    const items = [...res.locals.files.values()];
    res.json(items.map((item) => item.metadata));
  });

  router.get(documentsPath + '/archive/progress', (req, res) => {
    res.json({ processed: 0, total: 0 });
  });

  router.post(documentsPath + '/archive', async (req, res) => {
    const request = new Request('http://localhost', {
      method: 'POST',
      headers: req.headers,
      body: req,
      duplex: 'half',
    });
    const file = (await request.formData()).get('file');
    if (!(file instanceof File) || !file.name.toLowerCase().endsWith('.zip')) {
      return res.status(415).json({ detail: 'Нужен zip-архив.' });
    }

    res.locals.files.clear();
    const metadata = {
      id: randomUUID(),
      corpus_id: req.params.corpusId,
      filename: file.name,
      index_status: 'failed',
      index_error: 'Деморежим не индексирует архив.',
    };
    res.locals.files.set(metadata.id, { metadata, file });
    res.json({
      indexed_documents: 0,
      failures: [{ filename: file.name, reason: metadata.index_error }],
    });
  });

  router.post(documentsPath, async (req, res) => {
    const request = new Request('http://localhost', {
      method: 'POST',
      headers: req.headers,
      body: req,
      duplex: 'half',
    });
    const file = (await request.formData()).get('file');
    if (!(file instanceof File)) {
      return res.status(422).json({ detail: 'Выберите файл.' });
    }

    const metadata = {
      id: randomUUID(),
      corpus_id: req.params.corpusId,
      filename: file.name,
      index_status: 'failed',
      index_error: 'Для индексации загруженных файлов нужен RAG-сервис.',
    };
    res.locals.files.set(metadata.id, { metadata, file });
    res.status(201).json(metadata);
  });

  router.param('documentId', (req, res, next, id) => {
    const item = res.locals.files.get(id);
    if (!item) {
      return res.status(404).json({ detail: 'Файл не найден.' });
    }
    res.locals.file = item.file;
    next();
  });

  router.get(documentsPath + '/:documentId/content', async (req, res) => {
    const file = res.locals.file;
    res.attachment(file.name);
    res.type('application/octet-stream');
    res.send(Buffer.from(await file.arrayBuffer()));
  });

  router.delete(documentsPath + '/:documentId', (req, res) => {
    res.locals.files.delete(req.params.documentId);
    res.sendStatus(204);
  });

  router.post('/search', (req, res) => {
    const { corpus_id, message } = req.body ?? {};
    const files = documents.get(corpus_id);
    if (!files) {
      return res.status(404).json({ detail: 'Корпус не найден.' });
    }
    if (typeof message !== 'string' || !message.trim()) {
      return res.status(422).json({ detail: 'Введите вопрос.' });
    }

    const question = message
      .trim()
      .toLowerCase()
      .replace(/[?.!]$/, '');
    if (question !== 'кто проводит вводный инструктаж' || !files.has(seedId)) {
      return res.json({
        message: 'В деморежиме для этого вопроса нет подтверждённого ответа.',
        refused: true,
        citations: [],
      });
    }

    const claim = 'Вводный инструктаж проводит специалист по охране труда.';
    res.json({
      message: claim,
      refused: false,
      citations: [
        {
          claim,
          source: {
            corpus_id,
            document_id: seedId,
            filename: seedName,
            locator: 'п. 2.1.2',
          },
        },
      ],
    });
  });

  router.use((req, res) => {
    res.status(404).json({ detail: 'Маршрут не найден.' });
  });

  return router;
}
