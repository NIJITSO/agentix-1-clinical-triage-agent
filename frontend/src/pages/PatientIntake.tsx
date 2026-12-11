import React, { useState } from 'react';
import { apiClient } from '../api/client';
import { PatientForm } from '../components/PatientForm';
import { ErrorBanner } from '../components/ui/FeedbackStates';
import type { PatientIntakePayload, TriageEncounterResult } from '../types';

interface PatientIntakeProps {
  onComplete: (result: TriageEncounterResult) => void;
}

export const PatientIntake: React.FC<PatientIntakeProps> = ({ onComplete }) => {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (payload: PatientIntakePayload) => {
    setSubmitting(true);
    setError(null);
    try {
      const result = await apiClient.runTriage(payload);
      onComplete(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to execute triage workflow');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Patient Intake & Clinical Acquisition</h1>
          <p className="page-desc">
            Collect multimodal patient context and vital signs to initiate the bounded LangGraph triage workflow.
          </p>
        </div>
      </div>

      {error && <ErrorBanner title="Triage Workflow Execution Error" message={error} />}

      <PatientForm
        submitting={submitting}
        onLoadP001={() => apiClient.getSampleP001()}
        onSubmit={handleSubmit}
      />
    </div>
  );
};
