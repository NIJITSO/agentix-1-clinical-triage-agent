import React, { useState } from 'react';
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
  const [autoRun, setAutoRun] = useState(true);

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

      <div className="panel-blueprint" style={{ padding: '12px 16px', display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
        <label style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 12.5 }}>
          <input
            type="checkbox"
            checked={autoRun}
            onChange={(e) => setAutoRun(e.target.checked)}
            disabled={live.running}
          />
          Autonomous run: start the agent as soon as a scenario is loaded
        </label>
        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
          The local LLM chooses every tool. The safety layer still runs first.
        </span>
      </div>

      <PatientForm
        submitting={live.running}
        autoRunOnScenario={autoRun}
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
