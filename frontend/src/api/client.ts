import type {
  AuditEvent,
  ImageReference,
  EscalationAlert,
  FollowUpAnswerPayload,
  HealthStatus,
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
  getHealth: () => requestJson<HealthStatus>('/health'),

  getSampleP001: () => requestJson<PatientIntakePayload>('/api/patients/sample/p001'),

  uploadImage: async (file: File, imageType: ImageReference['image_type']) => {
    const form = new FormData();
    form.append('file', file);
    form.append('image_type', imageType);
    const resp = await fetch('/api/triage/upload-image', { method: 'POST', body: form });
    if (!resp.ok) {
      const detail = await resp.text();
      throw new Error(`API ${resp.status}: ${detail}`);
    }
    return resp.json() as Promise<ImageReference & { size_bytes: number }>;
  },

  runTriage: (payload: PatientIntakePayload) =>
    requestJson<TriageEncounterResult>('/api/triage/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  answerFollowUp: (encounterId: string, payload: FollowUpAnswerPayload) =>
    requestJson<TriageEncounterResult>(`/api/triage/encounters/${encounterId}/answer`, {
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

  getEncounter: (encounterId: string) =>
    requestJson<TriageEncounterResult>(`/api/triage/encounters/${encounterId}`),

  getAlerts: () => requestJson<{ alerts: EscalationAlert[] }>('/api/triage/alerts'),

  getAuditTrail: (encounterId: string) =>
    requestJson<{ encounter_id: string; events: AuditEvent[] }>(`/api/reports/${encounterId}/audit`),
};
