import React from 'react';
import { ArrowRight, RefreshCw } from 'lucide-react';
import { AlertPanel } from '../components/AlertPanel';
import { PatientHistoryPanel } from '../components/PatientHistoryPanel';
import { EmptyState, ErrorBanner, LoadingState } from '../components/ui/FeedbackStates';
import { SafetyStatusBadge, ValidationStatusBadge } from '../components/ui/StatusBadge';
import type { EscalationAlert, HealthStatus, TriageEncounterResult } from '../types';

interface DashboardProps {
  encounters: TriageEncounterResult[];
  alerts: EscalationAlert[];
  health: HealthStatus | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onAlertUpdated: (alert: EscalationAlert) => void;
  onSelectEncounter: (encounter: TriageEncounterResult) => void;
  onOpenEncounter: (encounterId: string) => Promise<void>;
  onStartIntake: () => void;
}

export const Dashboard: React.FC<DashboardProps> = ({
  encounters,
  alerts,
  health,
  loading,
  error,
  onRefresh,
  onAlertUpdated,
  onSelectEncounter,
  onOpenEncounter,
  onStartIntake,
}) => {
  const pendingReviewCount = encounters.filter(
    (e) => e.validation_status === 'pending_human_review' || e.validation_status === 'additional_info_requested',
  ).length;
  const urgentCasesCount = encounters.filter(
    (e) => e.safety_status === 'urgent_human_assessment_required',
  ).length;

  const latestEncounter = encounters.reduce<TriageEncounterResult | null>((latest, encounter) => {
    if (!latest?.updated_at) return encounter;
    if (encounter.updated_at && Date.parse(encounter.updated_at) > Date.parse(latest.updated_at)) return encounter;
    return latest;
  }, null);
  const recentToolEvents = latestEncounter?.tool_trace ?? [];

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Clinical Operations Overview</h1>
          <p className="page-desc">
            Active triage queue, pending clinician validations, deterministic alerts, and workflow status.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
          <button type="button" className="btn btn-primary" onClick={onStartIntake}>
            New Patient Intake <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {error && <ErrorBanner title="Failed to Load Operational State" message={error} />}

      {/* Operational Counters (100% Real Data Only) */}
      <div className="grid-4">
        <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
          <div className="section-heading" style={{ marginBottom: 6 }}>Encounters Shown</div>
          <div className="mono tabular" style={{ fontSize: 24, fontWeight: 600, color: 'var(--text-primary)' }}>
            {encounters.length}
          </div>
        </div>

        <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
          <div className="section-heading" style={{ marginBottom: 6 }}>Pending Human Review</div>
          <div
            className="mono tabular"
            style={{
              fontSize: 24,
              fontWeight: 600,
              color: pendingReviewCount > 0 ? 'var(--status-warning)' : 'var(--text-primary)',
            }}
          >
            {pendingReviewCount}
          </div>
        </div>

        <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
          <div className="section-heading" style={{ marginBottom: 6 }}>Urgent Escalated Cases</div>
          <div
            className="mono tabular"
            style={{
              fontSize: 24,
              fontWeight: 600,
              color: urgentCasesCount > 0 ? 'var(--status-critical)' : 'var(--text-primary)',
            }}
          >
            {urgentCasesCount}
          </div>
        </div>

        <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
          <div className="section-heading" style={{ marginBottom: 6 }}>Dispatched Alerts</div>
          <div className="mono tabular" style={{ fontSize: 24, fontWeight: 600, color: 'var(--accent-primary)' }}>
            {alerts.length}
          </div>
        </div>
      </div>

      {loading && encounters.length === 0 ? (
        <LoadingState label="Synchronizing encounter queue..." />
      ) : (
        <div className="grid-asymmetric">
          {/* Left: Encounter Queue Table */}
          <section className="panel" aria-labelledby="triage-queue-heading">
            <div className="panel-header">
              <h2 id="triage-queue-heading" className="panel-title">
                Triage Queue
              </h2>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                {encounters.length} SHOWN
              </span>
            </div>

            {encounters.length === 0 ? (
              <div className="panel-body">
                <EmptyState
                  title="No Active Triage Encounters"
                  description="Start an intake or search Patient History below."
                  action={
                    <button type="button" className="btn btn-primary btn-sm" onClick={onStartIntake}>
                      Open Patient Intake
                    </button>
                  }
                />
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table" aria-labelledby="triage-queue-heading">
                  <caption className="triage-queue-caption">Urgency first. Earliest arrival first within each level.</caption>
                  <thead>
                    <tr>
                      <th scope="col">Rank</th>
                      <th>Encounter</th>
                      <th>Patient</th>
                      <th>Safety Status</th>
                      <th>Validation</th>
                      <th>Updated</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {encounters.map((enc, index) => (
                      <tr
                        key={enc.encounter_id}
                        className={enc.safety_status === 'urgent_human_assessment_required' ? 'row-critical' : ''}
                      >
                        <td className="mono tabular">{index + 1}</td>
                        <td className="mono" style={{ fontWeight: 600, color: 'var(--accent-primary)' }}>
                          {enc.encounter_id}
                        </td>
                        <td className="mono">{enc.patient_id}</td>
                        <td>
                          <SafetyStatusBadge status={enc.safety_status} />
                        </td>
                        <td>
                          <ValidationStatusBadge status={enc.validation_status} />
                        </td>
                        <td className="mono tabular" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                          {enc.updated_at ? new Date(enc.updated_at).toISOString().slice(11, 19) + 'Z' : '—'}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onSelectEncounter(enc)}
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <PatientHistoryPanel onOpenEncounter={onOpenEncounter} />
          </section>

          {/* Right: Alerts + Recent Agent Activity + System Status */}
          <div className="stack-md">
            <AlertPanel
              safetyStatus={
                alerts.length > 0 ? 'urgent_human_assessment_required' : 'routine'
              }
              alerts={[...alerts].sort((a, b) =>
                Number(Boolean(a.handoff?.acknowledged_at)) - Number(Boolean(b.handoff?.acknowledged_at)),
              ).slice(0, 4)}
              onAlertUpdated={onAlertUpdated}
            />

            <section className="panel" aria-labelledby="recent-activity-heading">
              <div className="panel-header">
                <h2 id="recent-activity-heading" className="panel-title">
                  Latest Queue Activity
                </h2>
                {latestEncounter && (
                  <span className="mono" style={{ fontSize: 11, color: 'var(--accent-primary)' }}>
                    {latestEncounter.encounter_id}
                  </span>
                )}
              </div>
              <div className="panel-body">
                {recentToolEvents.length === 0 ? (
                  <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
                    No recent tool executions recorded yet.
                  </div>
                ) : (
                  <div className="stack-sm">
                    {recentToolEvents.map((ev, i) => (
                      <div
                        key={`${ev.tool_id}-${i}`}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          fontSize: 12,
                          paddingBottom: 6,
                          borderBottom: '1px solid var(--border-subtle)',
                        }}
                      >
                        <span>
                          <span className="mono" style={{ color: 'var(--accent-primary)', marginRight: 8 }}>
                            {ev.tool_id}
                          </span>
                          {ev.tool_name}
                        </span>
                        <span
                          className="mono"
                          style={{
                            color:
                              ev.status === 'success'
                                ? 'var(--status-success)'
                                : ev.status === 'failed'
                                ? 'var(--status-critical)'
                                : 'var(--text-muted)',
                          }}
                        >
                          {ev.status.toUpperCase()}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </section>

            <section className="panel" aria-labelledby="workflow-status-heading">
              <div className="panel-header">
                <h2 id="workflow-status-heading" className="panel-title">
                  System & Workflow Status
                </h2>
              </div>
              <div className="panel-body stack-sm" style={{ fontSize: 12.5 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Application</span>
                  <span className="mono">{health?.version ?? 'unavailable'}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>LLM Reasoning Mode</span>
                  <span className="mono">{health?.llm_mode ?? 'unavailable'}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Indexed Protocol Chunks</span>
                  <span className="mono tabular">{health?.indexed_protocol_chunks ?? '—'}</span>
                </div>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
};
