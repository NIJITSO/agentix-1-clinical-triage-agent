import React from 'react';
import { ArrowRight, BookOpen, ShieldAlert } from 'lucide-react';
import { apiClient } from '../api/client';
import { AgentDecisionTrace } from '../components/AgentDecisionTrace';
import { AgentExecutionTrace } from '../components/AgentExecutionTrace';
import { AlertPanel } from '../components/AlertPanel';
import { FollowUpQuestionCard } from '../components/FollowUpQuestionCard';
import { RunProgressPanel } from '../components/RunProgressPanel';
import { EmptyState, ErrorBanner } from '../components/ui/FeedbackStates';
import { useLiveRun } from '../hooks/useLiveRun';
import { SafetyStatusBadge, ValidationStatusBadge } from '../components/ui/StatusBadge';
import type { EscalationAlert, FollowUpAnswerPayload, TriageEncounterResult } from '../types';

interface TriageResultsProps {
  encounter: TriageEncounterResult | null;
  onOpenReport: () => void;
  onGoToIntake: () => void;
  onUpdated: (updated: TriageEncounterResult) => void;
  onAlertUpdated: (alert: EscalationAlert) => void;
}

export const TriageResults: React.FC<TriageResultsProps> = ({
  encounter,
  onOpenReport,
  onGoToIntake,
  onUpdated,
  onAlertUpdated,
}) => {
  const live = useLiveRun<TriageEncounterResult>();

  if (!encounter) {
    return (
      <div className="stack-md">
        <div className="page-header">
          <div>
            <h1 className="page-title">Triage Results & Clinical Synthesis</h1>
            <p className="page-desc">Inspect urgency classification, red flags, protocol evidence, and tool traces.</p>
          </div>
        </div>
        <EmptyState
          title="No Active Encounter Selected"
          description="Submit a patient intake or select an encounter from the Overview queue to inspect triage results."
          action={
            <button type="button" className="btn btn-primary btn-sm" onClick={onGoToIntake}>
              Go to Patient Intake
            </button>
          }
        />
      </div>
    );
  }

  const handleAnswer = async (payload: FollowUpAnswerPayload) => {
    const updated = await live.run((onEvent) =>
      apiClient.answerFollowUpStream(
        encounter.encounter_id,
        { ...payload, answered_by: 'triage_nurse' },
        onEvent,
      ),
    );
    if (updated) onUpdated(updated);
  };

  const report = encounter.triage_report;
  const latestFirst = [...encounter.tool_trace].reverse();
  const riskTrace = latestFirst.find((t) => t.tool_id === 'TOOL_05');
  const vitalsTrace = latestFirst.find((t) => t.tool_id === 'TOOL_02');
  const ragTrace = latestFirst.find((t) => t.tool_id === 'TOOL_04');
  const imageTrace = encounter.tool_trace.find((t) => t.tool_id === 'TOOL_03');
  const imageFindings = Array.isArray(imageTrace?.output_summary?.candidate_findings)
    ? (imageTrace.output_summary.candidate_findings as string[])
    : [];
  const imageModels = Array.isArray(imageTrace?.output_summary?.model_status)
    ? (imageTrace.output_summary.model_status as Record<string, unknown>[])
    : [];

  const riskScore =
    riskTrace?.output_summary && typeof riskTrace.output_summary.risk_score === 'number'
      ? riskTrace.output_summary.risk_score
      : null;
  const news2Score =
    riskTrace?.output_summary && typeof riskTrace.output_summary.news2_score === 'number'
      ? riskTrace.output_summary.news2_score
      : null;
  const news2Band =
    riskTrace?.output_summary && typeof riskTrace.output_summary.news2_risk_band === 'string'
      ? riskTrace.output_summary.news2_risk_band
      : null;
  const acuityBand =
    riskTrace?.output_summary && typeof riskTrace.output_summary.proposed_acuity_band === 'string'
      ? riskTrace.output_summary.proposed_acuity_band
      : report?.proposed_priority ?? 'requires_professional_assessment';

  // Before the report exists (follow-up question pending) show the vitals tool output
  const observations = report
    ? report.clinical_observations
    : Array.isArray(vitalsTrace?.output_summary?.abnormal_findings)
      ? (vitalsTrace.output_summary.abnormal_findings as string[])
      : [];
  const missingItems = report
    ? report.missing_information
    : Array.isArray(vitalsTrace?.output_summary?.missing_measurements)
      ? (vitalsTrace.output_summary.missing_measurements as string[])
      : [];

  const criticalAlerts = Array.isArray(riskTrace?.output_summary?.critical_alerts)
    ? (riskTrace.output_summary.critical_alerts as string[])
    : [];

  return (
    <div className="stack-md">
      {/* 1. Encounter Header & Urgency Outcome */}
      <div className="page-header">
        <div>
          <div className="mono" style={{ fontSize: 12, color: 'var(--accent-primary)', marginBottom: 4 }}>
            ENCOUNTER {encounter.encounter_id} · PATIENT {encounter.patient_id}
          </div>
          <h1 className="page-title">Triage Results & Clinical Evidence</h1>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <SafetyStatusBadge status={encounter.safety_status} />
          <ValidationStatusBadge status={encounter.validation_status} />
          {report && !encounter.planner_error && (
            <button type="button" className="btn btn-primary" onClick={onOpenReport}>
              {encounter.triage_completion ? 'View Report' : 'Review Report & Validate'} <ArrowRight size={14} />
            </button>
          )}
        </div>
      </div>

      {/* 2. Red Flags & Deterministic Escalation */}
      <AlertPanel
        safetyStatus={encounter.safety_status}
        alerts={encounter.escalation_records}
        errors={encounter.errors}
        onAlertUpdated={onAlertUpdated}
      />

      {/* 3. Agent Follow-Up Question */}
      {encounter.planner_error && (
        <section className="panel panel-body stack-sm" aria-label="LLM planner paused">
          <ErrorBanner title="LLM planner paused" message={encounter.planner_error} />
          <button type="button" className="btn" disabled={live.running} onClick={async () => {
            const updated = await live.run((onEvent) => apiClient.retryPlannerStream(encounter.encounter_id, onEvent));
            if (updated) onUpdated(updated);
          }}>Retry LLM planner</button>
        </section>
      )}
      {encounter.pending_question && (
        <FollowUpQuestionCard
          question={encounter.pending_question}
          submitting={live.running}
          error={live.error}
          onSubmit={(vitalSigns) => void handleAnswer({ vital_signs: vitalSigns })}
          onSkip={() => void handleAnswer({ skip: true })}
        />
      )}

      <RunProgressPanel
        running={live.running}
        events={live.events}
        startedAt={live.startedAt}
        error={live.error}
      />

      {/* 4. Visible decision trace, verification result */}
      <AgentDecisionTrace
        decisions={encounter.decision_trace ?? []}
        verification={encounter.verification}
        agentMode={encounter.agent_mode}
      />

      {/* 5. Clinical Synthesis Grid */}
      <div className="grid-asymmetric">
        <div className="stack-md">
          {/* Vital-Sign Interpretation & Missing/Conflicting Data */}
          <section className="panel" aria-labelledby="vitals-interp-heading">
            <div className="panel-header">
              <h2 id="vitals-interp-heading" className="panel-title">
                Vital-Sign Interpretation & Data Completeness
              </h2>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                TOOL_02 + VALIDATION
              </span>
            </div>
            <div className="panel-body stack-md">
              <div>
                <h3 className="section-heading">Abnormal Physiological Findings</h3>
                {observations.length > 0 ? (
                  <div className="tag-list">
                    {observations.map((obs, idx) => (
                      <span key={idx} className="tag-item mono">
                        {obs}
                      </span>
                    ))}
                  </div>
                ) : (
                  <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                    {vitalsTrace ? 'No abnormal vital measurements detected.' : 'Vital signs tool was not executed.'}
                  </div>
                )}
              </div>

              <div className="grid-2">
                <div>
                  <h3 className="section-heading">Missing / Unavailable Data</h3>
                  {missingItems.length > 0 ? (
                    <div className="tag-list">
                      {missingItems.map((m, idx) => (
                        <span key={idx} className="status-badge warning">
                          {m}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>None reported.</div>
                  )}
                </div>

                <div>
                  <h3 className="section-heading">Conflicting Findings</h3>
                  {report && report.conflicting_findings.length > 0 ? (
                    <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: '#fcd34d' }}>
                      {report.conflicting_findings.map((c, idx) => (
                        <li key={idx}>{c}</li>
                      ))}
                    </ul>
                  ) : (
                    <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No contradictions detected.</div>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* Supporting Protocol Evidence (RAG) */}
          <section className="panel" aria-labelledby="protocol-evidence-heading">
            <div className="panel-header">
              <h2 id="protocol-evidence-heading" className="panel-title">
                <BookOpen size={15} color="var(--accent-secondary)" /> Retrieved Protocol Evidence (TOOL_04)
              </h2>
              {ragTrace?.output_summary?.confidence !== undefined && (
                <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                  TOP SIMILARITY: {String(ragTrace.output_summary.confidence)}
                </span>
              )}
            </div>
            <div className="panel-body">
              {report && report.supporting_protocols.length > 0 ? (
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: 'var(--text-primary)' }}>
                  {report.supporting_protocols.map((proto, idx) => (
                    <li key={idx} style={{ marginBottom: 6 }}>
                      {proto}
                    </li>
                  ))}
                </ul>
              ) : (
                <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                  No approved protocol passages retrieved for this encounter.
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Right: Auditable Risk & Synthesis Breakdown */}
        <section className="panel-elevated" aria-labelledby="risk-audit-heading">
          <div className="panel-header">
            <h2 id="risk-audit-heading" className="panel-title">
              <ShieldAlert size={15} color="var(--accent-primary)" /> Auditable Risk Assessment
            </h2>
            <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
              TOOL_05 + TOOL_07
            </span>
          </div>

          <div className="panel-body stack-md">
            <div>
              <h3 className="section-heading">1. Deterministic Safety Rules</h3>
              {criticalAlerts.length > 0 ? (
                <div className="tag-list">
                  {criticalAlerts.map((rule, idx) => (
                    <span key={idx} className="status-badge critical">
                      {rule}
                    </span>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                  No critical red-flag rule IDs triggered.
                </div>
              )}
            </div>

            <div>
              <h3 className="section-heading">2. Proposed Acuity Band (Advisory)</h3>
              <div className="status-badge info">{acuityBand}</div>
            </div>

            <div>
              <h3 className="section-heading">3. Standardized Clinical Score (NEWS2) & ML Status</h3>
              <div className="mono tabular" style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-primary)' }}>
                {news2Score !== null
                  ? `NEWS2: ${news2Score} (${news2Band ?? 'evaluated'})`
                  : 'NEWS2: Unavailable (no vitals)'}
              </div>
              <div className="mono tabular" style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 4 }}>
                {riskScore !== null
                  ? `Validated ML Probability: ${riskScore.toFixed(4)}`
                  : 'External ML Model: Not loaded (using NEWS2 + qSOFA + Deterministic Guardrails)'}
              </div>
            </div>

            {report && (
              <div>
                <h3 className="section-heading">4. Bounded Clinical Synthesis</h3>
                <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>{report.explanation}</p>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* 6. Imaging findings (TOOL_03) */}
      {(imageTrace || (report && report.image_findings_summary.length > 0)) && (
        <section className="panel" aria-labelledby="imaging-findings-heading">
          <div className="panel-header">
            <h2 id="imaging-findings-heading" className="panel-title">
              Imaging Findings (TOOL_03)
            </h2>
            <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
              PRETRAINED DENSE NET-121 · ADVISORY
            </span>
          </div>
          <div className="panel-body stack-md">
            {imageModels.length > 0 && (
              <div className="mono tabular" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                {imageModels.map((m, idx) => (
                  <div key={idx}>
                    {String(m.pipeline ?? 'image')} · {String(m.inference_status ?? 'unknown')}
                    {m.model_loaded ? ` · ${String(m.device ?? 'cpu')}` : ''}
                    {typeof m.inference_duration_ms === 'number'
                      ? ` · ${Math.round(m.inference_duration_ms as number)} ms`
                      : ''}
                  </div>
                ))}
              </div>
            )}
            {imageFindings.length > 0 ? (
              <div className="tag-list">
                {imageFindings.map((finding, idx) => (
                  <span key={idx} className="status-badge warning">
                    {finding}
                  </span>
                ))}
              </div>
            ) : (
              <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                No candidate finding above the model threshold. This does not rule out disease.
              </div>
            )}
            <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Raw model scores are not calibrated probabilities. A radiologist must review the image.
            </div>
          </div>
        </section>
      )}

      {/* 7. Observable Agent Execution Trace */}
      <AgentExecutionTrace
        executionPlan={encounter.execution_plan}
        toolTrace={encounter.tool_trace}
      />
    </div>
  );
};
