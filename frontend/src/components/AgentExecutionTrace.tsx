import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Terminal } from 'lucide-react';
import type { ToolExecutionRecord } from '../types';
import { ToolStatusBadge } from './ui/StatusBadge';

interface AgentExecutionTraceProps {
  executionPlan: string[];
  toolTrace: ToolExecutionRecord[];
}

function formatDurationMs(startIso: string, endIso: string): string {
  const start = Date.parse(startIso);
  const end = Date.parse(endIso);
  if (Number.isNaN(start) || Number.isNaN(end)) return '—';
  const diff = Math.max(0, end - start);
  return `${diff} ms`;
}

function formatTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().slice(11, 23) + 'Z';
}

export const AgentExecutionTrace: React.FC<AgentExecutionTraceProps> = ({
  executionPlan,
  toolTrace,
}) => {
  const [expandedInputs, setExpandedInputs] = useState<Record<number, boolean>>({});

  const toggleInput = (idx: number) => {
    setExpandedInputs((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  return (
    <section className="panel" aria-labelledby="execution-trace-heading">
      <div className="panel-header">
        <h2 id="execution-trace-heading" className="panel-title">
          <Terminal size={15} color="var(--accent-primary)" /> Observable Agent Execution Trace
        </h2>
        <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
          {toolTrace.length} TOOL INVOCATION{toolTrace.length === 1 ? '' : 'S'}
        </span>
      </div>

      <div className="panel-body stack-md">
        {executionPlan.length > 0 && (
          <div>
            <h3 className="section-heading">Orchestrator Decision Sequence</h3>
            <ol style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: 'var(--text-secondary)' }}>
              {executionPlan.map((step, idx) => (
                <li key={idx} className="mono" style={{ marginBottom: 4 }}>
                  {step}
                </li>
              ))}
            </ol>
          </div>
        )}

        <div>
          <h3 className="section-heading">Tool Execution Timeline</h3>
          {toolTrace.length === 0 ? (
            <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
              No tool invocations recorded for this encounter.
            </div>
          ) : (
            <div className="trace-timeline">
              {toolTrace.map((rec, idx) => {
                const isExpanded = Boolean(expandedInputs[idx]);
                return (
                  <div key={`${rec.tool_id}-${idx}`} className="trace-row">
                    <div className="trace-id-col">
                      <span className="mono" style={{ fontSize: 12, fontWeight: 600, color: 'var(--accent-primary)' }}>
                        {rec.tool_id}
                      </span>
                      <span className="mono tabular" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        {formatDurationMs(rec.started_at, rec.completed_at)}
                      </span>
                    </div>

                    <div style={{ minWidth: 0 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                        <span style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-primary)' }}>
                          {rec.tool_name}
                        </span>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          {typeof rec.input_summary?.transport === 'string' && (
                            <span
                              className="mono"
                              style={{
                                fontSize: 10.5,
                                padding: '1px 6px',
                                border:
                                  rec.input_summary.transport === 'in-process-fallback'
                                    ? '1px solid #fca5a5'
                                    : '1px solid var(--border-subtle)',
                                borderRadius: 4,
                                background:
                                  rec.input_summary.transport === 'in-process-fallback'
                                    ? 'rgba(220, 38, 38, 0.18)'
                                    : 'transparent',
                                color:
                                  rec.input_summary.transport === 'mcp'
                                    ? 'var(--accent-primary)'
                                    : rec.input_summary.transport === 'in-process-fallback'
                                      ? '#fca5a5'
                                      : 'var(--text-muted)',
                              }}
                              title="How this tool was reached"
                            >
                              {rec.input_summary.transport === 'in-process-fallback'
                                ? 'DEGRADED: IN-PROCESS FALLBACK'
                                : String(rec.input_summary.transport).toUpperCase()}
                            </span>
                          )}
                          <span className="mono tabular" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                            {formatTime(rec.started_at)} → {formatTime(rec.completed_at)}
                          </span>
                          <ToolStatusBadge status={rec.status} />
                        </div>
                      </div>

                      {rec.error_message && (
                        <div className="alert-banner" style={{ marginTop: 8, padding: '8px 10px' }}>
                          <span className="mono" style={{ fontSize: 12, color: '#fca5a5' }}>
                            ERROR: {rec.error_message}
                          </span>
                        </div>
                      )}

                      <pre className="trace-payload">
                        {JSON.stringify(rec.output_summary, null, 2)}
                      </pre>

                      {Object.keys(rec.input_summary || {}).length > 0 && (
                        <div style={{ marginTop: 6 }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            style={{ padding: '2px 8px', fontSize: 11 }}
                            onClick={() => toggleInput(idx)}
                          >
                            {isExpanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                            {isExpanded ? 'Hide Input Summary' : 'Inspect Input Summary'}
                          </button>
                          {isExpanded && (
                            <pre className="trace-payload">
                              {JSON.stringify(rec.input_summary, null, 2)}
                            </pre>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
};
