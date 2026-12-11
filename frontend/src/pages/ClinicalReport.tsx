import React, { useState } from 'react';
import { apiClient } from '../api/client';
import { AlertPanel } from '../components/AlertPanel';
import { ReportViewer } from '../components/ReportViewer';
import { EmptyState, ErrorBanner } from '../components/ui/FeedbackStates';
import type { HumanValidationPayload, TriageEncounterResult } from '../types';

interface ClinicalReportProps {
  encounter: TriageEncounterResult | null;
  onUpdated: (updated: TriageEncounterResult) => void;
  onGoToIntake: () => void;
}

export const ClinicalReport: React.FC<ClinicalReportProps> = ({
  encounter,
  onUpdated,
  onGoToIntake,
}) => {
  const [validating, setValidating] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
    setValidating(true);
    setError(null);
    try {
      const updated = await apiClient.validateEncounter(encounter.encounter_id, payload);
      onUpdated(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Validation request failed');
    } finally {
      setValidating(false);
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

      {error && <ErrorBanner title="Validation Submission Failed" message={error} />}

      <AlertPanel
        safetyStatus={encounter.safety_status}
        alerts={encounter.escalation_records}
        errors={encounter.errors}
      />

      <ReportViewer
        report={encounter.triage_report}
        onValidate={handleValidate}
        validating={validating}
      />
    </div>
  );
};
