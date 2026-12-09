import { useCallback, useEffect, useState } from 'react';
import { errorText } from './api';

export function useList<T>(
  load: (signal: AbortSignal) => Promise<T[]>,
  needsPolling?: (items: T[]) => boolean,
) {
  const [items, setItems] = useState<T[]>([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const refresh = useCallback(() => setRevision((value) => value + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function read() {
      try {
        const result = await load(controller.signal);
        if (controller.signal.aborted) return;
        setItems(result);
        setError('');
        if (needsPolling?.(result)) timer = setTimeout(read, 2000);
      } catch (e) {
        if (!controller.signal.aborted) setError(errorText(e));
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    setLoading(true);
    void read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [load, needsPolling, revision]);

  return { items, setItems, loading, error, refresh };
}
