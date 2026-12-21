import React, { useState } from 'react';
import { apiClient } from '../api/client';
import { AlertPanel } from '../components/AlertPanel';
import { ReportViewer } from '../components/ReportViewer';
import { RunProgressPanel } from '../components/RunProgressPanel';
import { EmptyState, ErrorBanner } from '../components/ui/FeedbackStates';
import { useLiveRun } from '../hooks/useLiveRun';
import type { EscalationAlert, HumanValidationPayload, TriageCompletion, TriageEncounterResult } from '../types';

interface ClinicalReportProps {
  encounter: TriageEncounterResult | null;
  onUpdated: (updated: TriageEncounterResult) => void;
  onCompleted: (completion: TriageCompletion) => void;
  onAlertUpdated: (alert: EscalationAlert) => void;
  onGoToIntake: () => void;
}

export const ClinicalReport: React.FC<ClinicalReportProps> = ({
  encounter,
  onUpdated,
  onCompleted,
  onAlertUpdated,
  onGoToIntake,
}) => {
  const live = useLiveRun<TriageEncounterResult>();
  const [completing, setCompleting] = useState(false);
  const [completionError, setCompletionError] = useState<string | null>(null);

  if (!encounter || !encounter.triage_report) {
    return (
      <div className="stack-md">
        <div className="page-header">
          <div>
            <h1 className="page-title">Clinical Triage Report & Validation</h1>
            <p className="page-desc">Structured clinical documentation awaiting authorized clinician sign-off.</p>
          </div>
        </div>
        <EmptyState
          title="No Clinical Report Available"
          description="Execute a triage assessment from Patient Intake or select an existing encounter from Overview."
          action={
            <button type="button" className="btn btn-primary btn-sm" onClick={onGoToIntake}>
              Open Patient Intake
            </button>
          }
        />
      </div>
    );
  }

  const handleValidate = async (payload: HumanValidationPayload) => {
    const updated = await live.run((onEvent) =>
      apiClient.validateEncounterStream(encounter.encounter_id, payload, onEvent),
    );
    if (updated) onUpdated(updated);
  };

  const completion = encounter.triage_completion;
  const reviewRecorded = ['approved', 'modified', 'rejected'].includes(encounter.validation_status);

  const handleComplete = async () => {
    setCompleting(true);
    setCompletionError(null);
    try {
      onCompleted(await apiClient.completeTriage(encounter.encounter_id));
    } catch (err) {
      setCompletionError(err instanceof Error ? err.message : 'Unable to complete triage.');
    } finally {
      setCompleting(false);
    }
  };

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <div className="mono" style={{ fontSize: 12, color: 'var(--accent-primary)', marginBottom: 4 }}>
            DOCUMENTATION & HITL CHECKPOINT · {encounter.encounter_id}
          </div>
          <h1 className="page-title">Clinical Report & Clinician Validation</h1>
        </div>
      </div>

      {live.error && <ErrorBanner title="Validation Submission Failed" message={live.error} />}
      {completionError && <ErrorBanner title="Unable to complete triage" message={completionError} />}

      {reviewRecorded && (
        <section className="panel" aria-label="Triage completion">
          <div className="panel-body stack-sm">
            {completion ? (
              <p role="status">
                <strong>Triage complete.</strong> Recorded by {completion.completed_by} on{' '}
                {new Date(completion.completed_at).toLocaleString()}.
              </p>
            ) : (
              <>
                <p>Complete triage to remove this encounter from the active queue and keep it in Patient History.</p>
                <button type="button" className="btn btn-primary" disabled={completing || live.running}
                  onClick={() => void handleComplete()}>
                  {completing ? 'Completing triage…' : 'Complete Triage'}
                </button>
              </>
            )}
          </div>
        </section>
      )}

      <AlertPanel
        safetyStatus={encounter.safety_status}
        alerts={encounter.escalation_records}
        errors={encounter.errors}
        onAlertUpdated={onAlertUpdated}
      />

      <RunProgressPanel
        running={live.running}
        events={live.events}
        startedAt={live.startedAt}
        error={live.error}
      />

      <ReportViewer
        report={encounter.triage_report}
        onValidate={completion ? undefined : handleValidate}
        validating={live.running}
        verificationBlocked={encounter.verification?.supported === false}
      />
    </div>
  );
};
