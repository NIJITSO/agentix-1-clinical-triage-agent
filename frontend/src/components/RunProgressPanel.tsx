import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, Info, Loader2, PauseCircle, Radio } from 'lucide-react';
import type { ProgressEvent } from '../types';

interface RunProgressPanelProps {
  running: boolean;
  events: ProgressEvent[];
  startedAt: number | null;
  error: string | null;
}

const eventIcon = (event: ProgressEvent) => {
  if (event.status === 'done') return <CheckCircle2 size={13} color="var(--status-success)" />;
  if (event.status === 'failed') return <AlertCircle size={13} color="var(--status-critical)" />;
  if (event.status === 'paused') return <PauseCircle size={13} color="var(--status-warning)" />;
  if (event.status === 'running') return <Loader2 size={13} className="spin" color="var(--accent-primary)" />;
  return <Info size={13} color="var(--text-muted)" />;
};

/** Show every step of the running agent, so the user never waits blind. */
export const RunProgressPanel: React.FC<RunProgressPanelProps> = ({
  running,
  events,
  startedAt,
  error,
}) => {
  const [elapsedMs, setElapsedMs] = useState(0);
  const listEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (startedAt === null) {
      setElapsedMs(0);
      return;
    }
    setElapsedMs(Date.now() - startedAt);
    if (!running) return;
    const timer = window.setInterval(() => setElapsedMs(Date.now() - startedAt), 500);
    return () => window.clearInterval(timer);
  }, [running, startedAt]);

  useEffect(() => {
    listEndRef.current?.scrollIntoView({ block: 'nearest' });
  }, [events.length]);

  if (!running && events.length === 0 && !error) return null;

  const seconds = Math.max(0, elapsedMs / 1000);
  const slow = running && seconds > 20;

  return (
    <section className="run-progress" aria-live="polite" aria-label="Agent live activity">
      <div className="run-progress-head">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
          {running ? (
            <Loader2 size={15} className="spin" color="var(--accent-primary)" />
          ) : (
            <Radio size={15} color={error ? 'var(--status-critical)' : 'var(--status-success)'} />
          )}
          <span style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-primary)' }}>
            {running
              ? 'Agent is working. Every step shows here.'
              : error
                ? 'The agent stopped with an error.'
                : 'Agent run finished.'}
          </span>
        </div>
        <span className="mono tabular" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
          {startedAt !== null ? `${seconds.toFixed(1)} s` : ''}
          {events.length > 0 ? ` · ${events.length} event${events.length === 1 ? '' : 's'}` : ''}
        </span>
      </div>

      {running && (
        <div className="run-progress-track" role="progressbar" aria-label="Work in progress">
          <div className="run-progress-bar" />
        </div>
      )}

      {slow && (
        <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 6 }}>
          Still working. The local model can take up to a minute. Do not refresh the page.
        </div>
      )}

      {error && (
        <div style={{ fontSize: 12.5, color: '#fca5a5', marginTop: 6 }}>{error}</div>
      )}

      {events.length > 0 && (
        <div className="run-progress-list">
          {events.map((event, index) => (
            <div
              key={`${index}-${event.message}`}
              className={`run-progress-row${event.status ? ` is-${event.status}` : ''}`}
            >
              <span className="run-progress-icon">{eventIcon(event)}</span>
              <span className="run-progress-msg">{event.message}</span>
              {event.timestamp && (
                <span className="mono tabular run-progress-time">
                  {new Date(event.timestamp).toLocaleTimeString([], {
                    hour12: false,
                    hour: '2-digit',
                    minute: '2-digit',
                    second: '2-digit',
                  })}
                </span>
              )}
            </div>
          ))}
          <div ref={listEndRef} />
        </div>
      )}
    </section>
  );
};
