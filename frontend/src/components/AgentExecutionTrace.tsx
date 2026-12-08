import React from 'react';
import { Cpu } from 'lucide-react';
import type { ToolExecutionRecord } from '../types';

interface AgentExecutionTraceProps {
  executionPlan: string[];
  toolTrace: ToolExecutionRecord[];
}

export const AgentExecutionTrace: React.FC<AgentExecutionTraceProps> = ({
  executionPlan,
  toolTrace,
}) => {
  return (
    <div className="card">
      <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
        <Cpu size={18} /> EmergencyTriageAgent Execution Trace
      </h3>

      {executionPlan.length > 0 && (
        <div style={{ marginBottom: '1rem' }}>
          <div className="muted" style={{ fontWeight: 600, marginBottom: '0.35rem' }}>
            Orchestrator Planning Steps
          </div>
          <ol style={{ margin: 0, paddingLeft: '1.2rem', fontSize: '0.85rem' }}>
            {executionPlan.map((step, idx) => (
              <li key={idx} style={{ marginBottom: '0.2rem' }}>
                {step}
              </li>
            ))}
          </ol>
        </div>
      )}

      <div className="muted" style={{ fontWeight: 600, marginBottom: '0.45rem' }}>
        Tool Invocations ({toolTrace.length})
      </div>
      {toolTrace.length === 0 ? (
        <p className="muted">No tool invocations recorded yet.</p>
      ) : (
        toolTrace.map((rec, idx) => (
          <div key={`${rec.tool_id}-${idx}`} className={`trace-item ${rec.status === 'failed' ? 'failed' : ''}`}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong>
                {rec.tool_id} — {rec.tool_name}
              </strong>
              <span
                className={`badge ${
                  rec.status === 'success'
                    ? 'badge-ok'
                    : rec.status === 'failed'
                    ? 'badge-critical'
                    : 'badge-neutral'
                }`}
              >
                {rec.status}
              </span>
            </div>
            {rec.error_message && (
              <div style={{ color: '#991b1b', fontSize: '0.82rem', marginTop: '0.25rem' }}>
                Error: {rec.error_message}
              </div>
            )}
            <pre
              style={{
                margin: '0.4rem 0 0',
                fontSize: '0.75rem',
                background: '#ffffff',
                padding: '0.45rem',
                borderRadius: '6px',
                overflowX: 'auto',
                border: '1px solid #e2e8f0',
              }}
            >
              {JSON.stringify(rec.output_summary, null, 2)}
            </pre>
          </div>
        ))
      )}
    </div>
  );
};
