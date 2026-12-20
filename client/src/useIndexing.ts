import { useEffect, useState } from 'react';
import { api, errorText, type IndexReport, type IngestProgress } from './api';

type UploadKind = 'archive' | 'file';

interface Job {
  uploading?: UploadKind;
  progress?: IngestProgress;
  report?: IndexReport;
  error?: string;
}

export function useIndexing(corpusId?: string) {
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const job = corpusId ? jobs[corpusId] : undefined;
  const uploading = job?.uploading;

  // Запрос загрузки живёт независимо от окна «Корпусы» и выбранного корпуса.
  async function upload(file: File, kind: UploadKind, targetId = corpusId) {
    if (!targetId || jobs[targetId]?.uploading || jobs[targetId]?.progress) return;
    const update = (next: Job) =>
      setJobs((current) => ({ ...current, [targetId]: next }));
    update({ uploading: kind });
    try {
      if (kind === 'archive') {
        update({ report: await api.uploadArchive(targetId, file) });
      } else {
        await api.upload(targetId, file);
        update({});
      }
    } catch (error) {
      update({ error: errorText(error) });
    }
  }

  useEffect(() => {
    if (!corpusId || uploading === 'file') return;
    const id = corpusId;
    const controller = new AbortController();
    let timer: number;

    async function poll() {
      let delay = 3000;
      try {
        const progress = await api.archiveProgress(id, controller.signal);
        if (controller.signal.aborted) return;
        const active = progress.total > 0;
        delay = active || uploading ? 1000 : 5000;
        setJobs((current) => {
          const previous = current[id];
          if (previous?.uploading !== uploading) return current;
          if (!active && (!previous?.progress || uploading)) return current;
          if (
            previous?.progress?.processed === progress.processed &&
            previous.progress.total === progress.total
          ) return current;
          return { ...current, [id]: active ? { uploading, progress } : {} };
        });
      } catch {
        // При временной потере связи оставляем последний известный счётчик.
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, delay);
    }

    void poll();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [corpusId, uploading]);

  const progress = job?.progress;
  const percent = progress
    ? Math.floor((100 * progress.processed) / progress.total)
    : null;
  let label = '';
  if (progress) {
    label = `Индексация ${percent}% · обработано ${progress.processed} из ${progress.total}`;
  } else if (uploading) {
    label = uploading === 'archive' ? 'Подготовка архива…' : 'Индексация файла…';
  }

  return {
    upload, label, percent,
    processed: progress?.processed,
    report: job?.report,
    error: job?.error,
  };
}

export type Indexing = ReturnType<typeof useIndexing>;
