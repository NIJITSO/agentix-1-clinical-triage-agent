import React, { useState } from 'react';
import { apiClient } from '../api/client';
import { PatientForm } from '../components/PatientForm';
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
    <div>
      {error && (
        <div className="alert-box">
          <strong>Error:</strong> {error}
        </div>
      )}
      <PatientForm
        submitting={submitting}
        onLoadP001={() => apiClient.getSampleP001()}
        onSubmit={handleSubmit}
      />
    </div>
  );
};
