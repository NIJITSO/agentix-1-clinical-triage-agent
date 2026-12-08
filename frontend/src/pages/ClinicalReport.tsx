import React, { useState } from 'react';
import { apiClient } from '../api/client';
import { AlertPanel } from '../components/AlertPanel';
import { ReportViewer } from '../components/ReportViewer';
import type { HumanValidationPayload, TriageEncounterResult } from '../types';

interface ClinicalReportProps {
  encounter: TriageEncounterResult | null;
  onUpdated: (updated: TriageEncounterResult) => void;
}

export const ClinicalReport: React.FC<ClinicalReportProps> = ({ encounter, onUpdated }) => {
  const [validating, setValidating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!encounter || !encounter.triage_report) {
    return (
      <div className="card">
        <h3>No Clinical Report Available</h3>
        <p className="muted">Run a patient triage workflow first to generate an explainable report.</p>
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
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {error && (
        <div className="alert-box">
          <strong>Validation Error:</strong> {error}
        </div>
      )}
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
