import React, { useState } from 'react';
import { apiClient } from '../api/client';
import type { PatientHistory } from '../types';
import { ErrorBanner } from './ui/FeedbackStates';

export const PatientHistoryPanel: React.FC<{
  onOpenEncounter: (encounterId: string) => Promise<void>;
}> = ({ onOpenEncounter }) => {
  const [patientId, setPatientId] = useState('');
  const [history, setHistory] = useState<PatientHistory | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const search = async (event: React.FormEvent) => {
    event.preventDefault();
    const id = patientId.trim();
    if (!id || busy) return;

    setBusy(true);
    setHistory(null);
    setError(null);
    try {
      setHistory(await apiClient.getPatientHistory(id));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load patient history.');
    } finally {
      setBusy(false);
    }
  };

  const openEncounter = async (encounterId: string) => {
    setBusy(true);
    setError(null);
    try {
      await onOpenEncounter(encounterId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to open encounter.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <section aria-labelledby="patient-history-heading">
      <div className="panel-header">
        <h2 id="patient-history-heading" className="panel-title">Patient History</h2>
      </div>
      <div className="panel-body stack-sm">
        <form className="stack-sm" onSubmit={(event) => void search(event)}>
          <label htmlFor="history-patient-id" className="field-label">Patient ID</label>
          <div style={{ display: 'flex', gap: 8 }}>
            <input id="history-patient-id" className="input" value={patientId} disabled={busy}
              onChange={(event) => setPatientId(event.target.value)} required />
            <button type="submit" className="btn" disabled={busy || !patientId.trim()}>Search history</button>
          </div>
        </form>
        {error && <ErrorBanner message={error} />}
        {history && (
          <>
            <p role="status">
              {history.encounters.length === 0
                ? `No encounters found for ${history.patient_id}.`
                : `Encounters for ${history.patient_id}`}
            </p>
            {history.encounters.length > 0 && (
              <ul className="stack-sm">
                {history.encounters.map((encounter) => (
                  <li key={encounter.encounter_id}>
                    <button type="button" className="btn btn-sm" disabled={busy}
                      onClick={() => void openEncounter(encounter.encounter_id)}>
                      View {encounter.encounter_id}
                    </button>{' '}
                    {encounter.triage_completion
                      ? `Completed ${new Date(encounter.triage_completion.completed_at).toLocaleString()}`
                      : 'Active'}
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    </section>
  );
};
