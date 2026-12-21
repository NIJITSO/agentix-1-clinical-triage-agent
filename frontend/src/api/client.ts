import type {
  AuditEvent,
  ImageReference,
  EscalationAlert,
  FollowUpAnswerPayload,
  HealthStatus,
  HumanValidationPayload,
  ModelStackReport,
  PatientHistory,
  PatientIntakePayload,
  ProgressEvent,
  TriageCompletion,
  TriageEncounterResult,
} from '../types';

export type ProgressListener = (event: ProgressEvent) => void;

export interface KnowledgeDocumentSummary {
  document_id: string;
  title: string;
  category: string;
  approval_status: string;
  version: string;
  effective_date: string;
  source_note: string;
  chunk_count: number;
}

export interface KnowledgeIngestResponse {
  document: KnowledgeDocumentSummary;
  pages_extracted: number;
  pages_not_extracted: number;
  chunks: number;
  indexed_chunks_total: number;
  message: string;
}

const TOKEN_KEY = 'agentix_clinician_token';

export function getClinicianToken(): string {
  try {
    return window.localStorage.getItem(TOKEN_KEY) ?? '';
  } catch {
    return '';
  }
}

export function setClinicianToken(token: string): void {
  try {
    if (token.trim()) window.localStorage.setItem(TOKEN_KEY, token.trim());
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Storage may be blocked; the token then lasts for this page only.
  }
}

function authHeaders(): Record<string, string> {
  const token = getClinicianToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...authHeaders(), ...(options?.headers || {}) },
  });
  if (!resp.ok) {
    const detail = await resp.text();
    if (resp.status === 401) {
      throw new Error(
        'Missing or invalid clinician token. Type a valid token in the Clinician token field in the top bar, then press Enter.',
      );
    }
    throw new Error(`API ${resp.status}: ${detail}`);
  }
  return resp.json() as Promise<T>;
}

async function* readProgressStream(response: Response): AsyncGenerator<ProgressEvent> {
  const reader = response.body?.getReader();
  if (!reader) throw new Error('This browser cannot read the live progress stream.');
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index = buffer.indexOf('\n');
    while (index >= 0) {
      const line = buffer.slice(0, index).trim();
      buffer = buffer.slice(index + 1);
      if (line) yield JSON.parse(line) as ProgressEvent;
      index = buffer.indexOf('\n');
    }
  }

  const rest = buffer.trim();
  if (rest) yield JSON.parse(rest) as ProgressEvent;
}

async function postWithProgress<T>(
  url: string,
  fallbackUrl: string | null,
  payload: unknown,
  onEvent?: ProgressListener,
): Promise<T> {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    if (fallbackUrl && (response.status === 404 || response.status === 405)) {
      // Older server without the stream route: run without live steps.
      onEvent?.({
        type: 'info',
        message: 'This server has no live progress. The run continues in the background.',
      });
      return requestJson<T>(fallbackUrl, { method: 'POST', body: JSON.stringify(payload) });
    }
    const detail = await response.text();
    if (response.status === 401) {
      throw new Error(
        'Missing or invalid clinician token. Type a valid token in the Clinician token field in the top bar, then press Enter.',
      );
    }
    throw new Error(`API ${response.status}: ${detail}`);
  }

  let result: T | null = null;
  for await (const event of readProgressStream(response)) {
    if (event.type === 'result') {
      result = (event.result ?? null) as T | null;
    } else if (event.type === 'error') {
      throw new Error(event.message);
    } else {
      onEvent?.(event);
    }
  }
  if (result === null) throw new Error('The agent stopped without a result. Check the server log.');
  return result;
}

export const apiClient = {
  getHealth: () => requestJson<HealthStatus>('/health'),

  getModelStack: () => requestJson<ModelStackReport>('/api/system/models'),

  getSampleP001: () => requestJson<PatientIntakePayload>('/api/patients/sample/p001'),

  listScenarios: () =>
    requestJson<{ scenarios: { id: string; patient_id: string; label: string }[] }>(
      '/api/patients/scenarios',
    ),

  getScenario: (scenarioId: string) =>
    requestJson<PatientIntakePayload>(
      `/api/patients/scenarios/${encodeURIComponent(scenarioId)}`,
    ),

  uploadImage: async (file: File, imageType: ImageReference['image_type']) => {
    const form = new FormData();
    form.append('file', file);
    form.append('image_type', imageType);
    const resp = await fetch('/api/triage/upload-image', {
      method: 'POST',
      headers: authHeaders(),
      body: form,
    });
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

  runTriageStream: (payload: PatientIntakePayload, onEvent?: ProgressListener) =>
    postWithProgress<TriageEncounterResult>(
      '/api/triage/run/stream',
      '/api/triage/run',
      payload,
      onEvent,
    ),

  answerFollowUp: (encounterId: string, payload: FollowUpAnswerPayload) =>
    requestJson<TriageEncounterResult>(`/api/triage/encounters/${encounterId}/answer`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  answerFollowUpStream: (
    encounterId: string,
    payload: FollowUpAnswerPayload,
    onEvent?: ProgressListener,
  ) =>
    postWithProgress<TriageEncounterResult>(
      `/api/triage/encounters/${encounterId}/answer/stream`,
      `/api/triage/encounters/${encounterId}/answer`,
      payload,
      onEvent,
    ),

  validateEncounter: (encounterId: string, payload: HumanValidationPayload) =>
    requestJson<TriageEncounterResult>(`/api/triage/encounters/${encounterId}/validate`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  validateEncounterStream: (
    encounterId: string,
    payload: HumanValidationPayload,
    onEvent?: ProgressListener,
  ) =>
    postWithProgress<TriageEncounterResult>(
      `/api/triage/encounters/${encounterId}/validate/stream`,
      `/api/triage/encounters/${encounterId}/validate`,
      payload,
      onEvent,
    ),

  listEncounters: () =>
    requestJson<{ encounters: TriageEncounterResult[] }>('/api/triage/encounters'),

  retryPlannerStream: (encounterId: string, onEvent: ProgressListener) =>
    postWithProgress<TriageEncounterResult>(
      `/api/triage/encounters/${encodeURIComponent(encounterId)}/retry-planner/stream`, null, {}, onEvent,
    ),

  getEncounter: (encounterId: string) =>
    requestJson<TriageEncounterResult>(`/api/triage/encounters/${encounterId}`),

  completeTriage: (encounterId: string) =>
    requestJson<TriageCompletion>(`/api/triage/encounters/${encodeURIComponent(encounterId)}/complete`, { method: 'POST' }),

  getPatientHistory: (patientId: string) =>
    requestJson<PatientHistory>(`/api/patients/${encodeURIComponent(patientId)}/history`),

  getAlerts: () => requestJson<{ alerts: EscalationAlert[] }>('/api/triage/alerts'),

  updateAlertHandoff: (reference: string, action: 'claim' | 'acknowledge') =>
    requestJson<EscalationAlert>(`/api/triage/alerts/${encodeURIComponent(reference)}/${action}`, {
      method: 'POST',
    }),

  getAuditTrail: (encounterId: string) =>
    requestJson<{ encounter_id: string; events: AuditEvent[] }>(`/api/reports/${encounterId}/audit`),

  listKnowledgeDocuments: () =>
    requestJson<{ documents: KnowledgeDocumentSummary[] }>('/api/knowledge/documents'),

  uploadKnowledgeDocument: async (fields: {
    title: string;
    category: string;
    file: File;
    version?: string;
    effectiveDate?: string;
  }): Promise<KnowledgeIngestResponse> => {
    const form = new FormData();
    form.append('file', fields.file);
    form.append('title', fields.title);
    form.append('category', fields.category);
    if (fields.version) form.append('version', fields.version);
    if (fields.effectiveDate) form.append('effective_date', fields.effectiveDate);
    const resp = await fetch('/api/knowledge/documents', {
      method: 'POST',
      headers: authHeaders(),
      body: form,
    });
    if (!resp.ok) {
      const detail = await resp.text();
      throw new Error(`API ${resp.status}: ${detail}`);
    }
    return resp.json() as Promise<KnowledgeIngestResponse>;
  },

  approveKnowledgeDocument: (documentId: string) =>
    requestJson<{ document: KnowledgeDocumentSummary; indexed_chunks_total: number }>(
      `/api/knowledge/documents/${encodeURIComponent(documentId)}/approve`,
      { method: 'POST' },
    ),
};
