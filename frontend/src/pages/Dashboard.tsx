import React, { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { apiClient } from '../api/client';
import { AlertPanel } from '../components/AlertPanel';
import type { EscalationAlert, TriageEncounterResult } from '../types';

interface DashboardProps {
  onSelectEncounter: (encounter: TriageEncounterResult) => void;
}

export const Dashboard: React.FC<DashboardProps> = ({ onSelectEncounter }) => {
  const [encounters, setEncounters] = useState<TriageEncounterResult[]>([]);
  const [alerts, setAlerts] = useState<EscalationAlert[]>([]);
  const [health, setHealth] = useState<{ llm_mode: string; indexed_protocol_chunks: number } | null>(null);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [encRes, alertRes, healthRes] = await Promise.all([
        apiClient.listEncounters(),
        apiClient.getAlerts(),
        apiClient.getHealth(),
      ]);
      setEncounters(encRes.encounters);
      setAlerts(alertRes.alerts);
      setHealth(healthRes);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
  }, []);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
        <div>
          <h2 style={{ margin: 0 }}>Emergency Department Agent Monitoring Dashboard</h2>
          <span className="muted">
            Reasoning Mode: <strong>{health?.llm_mode ?? '...'}</strong> | Indexed Protocol Passages:{' '}
            <strong>{health?.indexed_protocol_chunks ?? '...'}</strong>
          </span>
        </div>
        <button className="btn btn-secondary" onClick={loadData} disabled={loading}>
          <RefreshCw size={15} /> Refresh
        </button>
      </div>

      <AlertPanel
        safetyStatus={alerts.length > 0 ? 'urgent_human_assessment_required' : 'routine'}
        alerts={alerts}
      />

      <div className="card">
        <h3>Recent Patient Triage Encounters ({encounters.length})</h3>
        {encounters.length === 0 ? (
          <p className="muted">No encounters recorded yet. Start a triage workflow from Patient Intake.</p>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem' }}>
              <thead>
                <tr style={{ textAlign: 'left', borderBottom: '1px solid #dde4ee' }}>
                  <th style={{ padding: '0.55rem' }}>Encounter</th>
                  <th style={{ padding: '0.55rem' }}>Patient</th>
                  <th style={{ padding: '0.55rem' }}>Safety Status</th>
                  <th style={{ padding: '0.55rem' }}>Validation</th>
                  <th style={{ padding: '0.55rem' }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {encounters.map((enc) => (
                  <tr key={enc.encounter_id} style={{ borderBottom: '1px solid #f1f5f9' }}>
                    <td style={{ padding: '0.55rem', fontWeight: 600 }}>{enc.encounter_id}</td>
                    <td style={{ padding: '0.55rem' }}>{enc.patient_id}</td>
                    <td style={{ padding: '0.55rem' }}>
                      <span
                        className={`badge ${
                          enc.safety_status === 'urgent_human_assessment_required'
                            ? 'badge-critical'
                            : enc.safety_status === 'elevated_attention'
                            ? 'badge-warn'
                            : 'badge-ok'
                        }`}
                      >
                        {enc.safety_status}
                      </span>
                    </td>
                    <td style={{ padding: '0.55rem' }}>{enc.validation_status}</td>
                    <td style={{ padding: '0.55rem' }}>
                      <button className="btn btn-secondary" onClick={() => onSelectEncounter(enc)}>
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
