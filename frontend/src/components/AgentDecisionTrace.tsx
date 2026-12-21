import React from 'react';
import { BrainCircuit, CheckCircle2, XCircle } from 'lucide-react';
import type { AgentDecision, ReportVerification } from '../types';

interface AgentDecisionTraceProps {
  decisions: AgentDecision[];
  verification?: ReportVerification | null;
  agentMode?: 'agent' | 'baseline';
}

const Chip: React.FC<{ children: React.ReactNode; tone?: 'info' | 'warn' | 'danger' }> = ({ children, tone }) => (
  <span className={`status-badge ${tone ?? 'info'}`} style={{ fontSize: 11 }}>
    {children}
  </span>
);

export const AgentDecisionTrace: React.FC<AgentDecisionTraceProps> = ({ decisions, verification, agentMode }) => {
  return (
    <section className="panel" aria-labelledby="decision-trace-heading">
      <div className="panel-header">
        <h2 id="decision-trace-heading" className="panel-title">
          <BrainCircuit size={15} color="var(--accent-primary)" /> Agent Decision Trace
        </h2>
        <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
          {agentMode === 'baseline' ? 'BASELINE PIPELINE' : 'AGENT'} · {decisions.length} DECISION
          {decisions.length === 1 ? '' : 'S'}
        </span>
      </div>

      <div className="panel-body stack-md">
        {decisions.length === 0 ? (
          <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>No decisions recorded for this encounter.</div>
        ) : (
          <div className="stack-sm">
            {decisions.map((decision, idx) => (
              <div key={`${decision.step}-${idx}`} className="trace-row">
                <div className="trace-id-col">
                  <span className="mono" style={{ fontSize: 12, fontWeight: 600, color: 'var(--accent-primary)' }}>
                    STEP {decision.step}
                  </span>
                  <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>
                    {decision.model ? `${decision.mode} · ${decision.model}` : decision.mode}
                  </span>
                  {decision.planner_duration_ms != null && (
                    <span className="mono tabular" style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
                      {decision.planner_duration_ms < 1000
                        ? `${decision.planner_duration_ms} ms`
                        : `${(decision.planner_duration_ms / 1000).toFixed(2)} s`} planning
                    </span>
                  )}
                </div>

                <div style={{ minWidth: 0 }} className="stack-sm">
                  <div>
                    <h3 className="section-heading" style={{ marginBottom: 4 }}>
                      Observed
                    </h3>
                    <div className="tag-list">
                      {(decision.observed.symptoms ?? []).map((s) => (
                        <Chip key={`sym-${s}`}>{s}</Chip>
                      ))}
                      {decision.observed.vital_analysis_status === 'completed' && (
                        <Chip>No missing vitals</Chip>
                      )}
                      {(decision.observed.missing_measurements ?? []).map((m) => (
                        <Chip key={`miss-${m}`} tone="warn">
                          missing: {m}
                        </Chip>
                      ))}
                      {(decision.observed.abnormal_observations ?? []).map((a) => (
                        <Chip key={`abn-${a}`} tone="danger">
                          {a}
                        </Chip>
                      ))}
                      {(decision.observed.contradictions ?? []).map((c) => (
                        <Chip key={`con-${c}`} tone="warn">
                          contradiction: {c}
                        </Chip>
                      ))}
                      {(decision.observed.protocols ?? []).map((p) => (
                        <Chip key={`proto-${p}`}>{p}</Chip>
                      ))}
                      {decision.observed.safety_status && <Chip tone="warn">safety: {decision.observed.safety_status}</Chip>}
                    </div>
                  </div>

                  <div style={{ fontSize: 12.5, color: 'var(--text-primary)' }}>
                    <span className="mono" style={{ color: 'var(--accent-secondary)' }}>
                      CHOSE:
                    </span>{' '}
                    <strong>{decision.chose}</strong>
                    <div style={{ color: 'var(--text-secondary)', marginTop: 2 }}>{decision.rationale}</div>
                  </div>

                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    CONSIDERED: {decision.considered.join(' · ') || 'none'}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {verification && (
          <div
            className="alert-banner"
            style={{ background: 'var(--surface-raised)', borderColor: verification.supported ? 'var(--status-success)' : 'var(--status-critical)' }}
            role="status"
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, fontWeight: 600 }}>
              {verification.supported ? (
                <CheckCircle2 size={15} color="var(--status-success)" />
              ) : (
                <XCircle size={15} color="var(--status-critical)" />
              )}
              <span>
                Report verification: {verification.claims_checked} statement(s) checked,{' '}
                {verification.supported ? 'all supported by input, tool output or protocol' : `${verification.unsupported.length} unsupported`}
              </span>
            </div>
            {verification.unsupported.length > 0 && (
              <ul style={{ margin: '6px 0 0', paddingLeft: 18, fontSize: 12, color: 'var(--text-secondary)' }}>
                {verification.unsupported.map((item, i) => (
                  <li key={i} className="mono">
                    {item}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </section>
  );
};
