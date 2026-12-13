import { useCallback, useState } from 'react';
import type { ProgressEvent } from '../types';

interface LiveRun<T> {
  running: boolean;
  events: ProgressEvent[];
  startedAt: number | null;
  error: string | null;
  run: (task: (onEvent: (event: ProgressEvent) => void) => Promise<T>) => Promise<T | null>;
  reset: () => void;
}

/** Keep the live progress of one agent run: steps, elapsed time and error. */
export function useLiveRun<T>(): LiveRun<T> {
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<ProgressEvent[]>([]);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(
    async (task: (onEvent: (event: ProgressEvent) => void) => Promise<T>) => {
      setRunning(true);
      setError(null);
      setEvents([]);
      setStartedAt(Date.now());
      try {
        return await task((event) => setEvents((prev) => [...prev, event]));
      } catch (err) {
        setError(err instanceof Error ? err.message : 'The agent run failed.');
        return null;
      } finally {
        setRunning(false);
      }
    },
    [],
  );

  const reset = useCallback(() => {
    setEvents([]);
    setError(null);
    setStartedAt(null);
  }, []);

  return { running, events, startedAt, error, run, reset };
}
