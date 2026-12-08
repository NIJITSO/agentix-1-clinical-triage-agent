import type {
  EscalationAlert,
  HumanValidationPayload,
  PatientIntakePayload,
  TriageEncounterResult,
} from '../types';

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(`API ${resp.status}: ${detail}`);
  }
  return resp.json() as Promise<T>;
}

export const apiClient = {
  getHealth: () =>
    requestJson<{
      status: string;
      app_name: string;
      version: string;
      llm_mode: string;
      indexed_protocol_chunks: number;
      disclaimer: string;
    }>('/health'),

  getSampleP001: () => requestJson<PatientIntakePayload>('/api/patients/sample/p001'),

  runTriage: (payload: PatientIntakePayload) =>
    requestJson<TriageEncounterResult>('/api/triage/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  validateEncounter: (encounterId: string, payload: HumanValidationPayload) =>
    requestJson<TriageEncounterResult>(`/api/triage/encounters/${encounterId}/validate`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listEncounters: () =>
    requestJson<{ encounters: TriageEncounterResult[] }>('/api/triage/encounters'),

  getAlerts: () => requestJson<{ alerts: EscalationAlert[] }>('/api/triage/alerts'),
};
