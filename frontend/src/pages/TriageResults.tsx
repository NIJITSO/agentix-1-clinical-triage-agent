import React from 'react';
import { AgentExecutionTrace } from '../components/AgentExecutionTrace';
import { AlertPanel } from '../components/AlertPanel';
import type { TriageEncounterResult } from '../types';

interface TriageResultsProps {
  encounter: TriageEncounterResult | null;
  onOpenReport: () => void;
}

export const TriageResults: React.FC<TriageResultsProps> = ({ encounter, onOpenReport }) => {
  if (!encounter) {
    return (
      <div className="card">
        <h3>No Active Encounter Selected</h3>
        <p className="muted">Submit a patient intake or select an encounter from the Dashboard.</p>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
        <div>
          <h2 style={{ margin: 0 }}>
            Encounter {encounter.encounter_id} — Patient {encounter.patient_id}
          </h2>
          <span className="muted">Validation Status: {encounter.validation_status}</span>
        </div>
        {encounter.triage_report && (
          <button className="btn btn-primary" onClick={onOpenReport}>
            Review Clinical Report & Validate
          </button>
        )}
      </div>

      <AlertPanel
        safetyStatus={encounter.safety_status}
        alerts={encounter.escalation_records}
        errors={encounter.errors}
      />

      <AgentExecutionTrace
        executionPlan={encounter.execution_plan}
        toolTrace={encounter.tool_trace}
      />
    </div>
  );
};
