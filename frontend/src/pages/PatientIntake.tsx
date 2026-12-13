import React from 'react';
import { apiClient } from '../api/client';
import { PatientForm } from '../components/PatientForm';
import { RunProgressPanel } from '../components/RunProgressPanel';
import { ErrorBanner } from '../components/ui/FeedbackStates';
import { useLiveRun } from '../hooks/useLiveRun';
import type { PatientIntakePayload, TriageEncounterResult } from '../types';

interface PatientIntakeProps {
  onComplete: (result: TriageEncounterResult) => void;
}

export const PatientIntake: React.FC<PatientIntakeProps> = ({ onComplete }) => {
  const live = useLiveRun<TriageEncounterResult>();

  const handleSubmit = async (payload: PatientIntakePayload) => {
    const result = await live.run((onEvent) => apiClient.runTriageStream(payload, onEvent));
    if (result) onComplete(result);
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

      {live.error && <ErrorBanner title="Triage Workflow Execution Error" message={live.error} />}

      <PatientForm
        submitting={live.running}
        onLoadScenario={(id) => apiClient.getScenario(id)}
        onSubmit={handleSubmit}
      />

      <RunProgressPanel
        running={live.running}
        events={live.events}
        startedAt={live.startedAt}
        error={live.error}
      />
    </div>
  );
};
