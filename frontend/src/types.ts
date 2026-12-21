export type SafetyStatus =
  | 'routine'
  | 'elevated_attention'
  | 'urgent_human_assessment_required';

export type ValidationStatus =
  | 'pending_human_review'
  | 'approved'
  | 'modified'
  | 'rejected'
  | 'additional_info_requested';

export interface HealthStatus {
  status: string;
  app_name: string;
  version: string;
  llm_mode: string;
  demo_enabled?: boolean;
  mcp_enabled?: boolean;
  indexed_protocol_chunks: number;
  disclaimer: string;
}

export type ModelState = 'idle' | 'loading' | 'ready' | 'unavailable' | 'disabled';

export interface ModelRuntime {
  key: string;
  tool_ids: string[];
  model_id: string;
  backend: string;
  purpose: string;
  state: ModelState;
  device: string;
  load_ms: number | null;
  last_error: string | null;
  extra: Record<string, unknown>;
}

export interface MCPStatus {
  enabled: boolean;
  connected: boolean;
  transport: string;
  tools: string[];
  tool_count: number;
  calls: number;
  failures: number;
  last_error: string | null;
}

export interface ModelStackReport {
  mcp: MCPStatus;
  transport_mode: string;
  status_source: string;
  llm: {
    provider: string;
    active_mode: string;
    hf_model: string;
    ollama_model: string;
    timeout_seconds: number;
  };
  device: string;
  models: ModelRuntime[];
  fallbacks: string[];
}

export interface AuditEvent {
  audit_id: string;
  timestamp: string;
  encounter_id: string;
  patient_id: string;
  actor_id: string;
  actor_role: string;
  event_type: string;
  details: Record<string, unknown>;
}

export interface VitalSignsInput {
  age: number | null;
  heart_rate: number | null;
  blood_pressure_systolic: number | null;
  blood_pressure_diastolic: number | null;
  oxygen_saturation: number | null;
  body_temperature: number | null;
  respiratory_rate: number | null;
  other_measurements?: Record<string, unknown>;
}

export interface ImageReference {
  image_path: string;
  image_type: 'X-ray' | 'CT' | 'MRI' | 'Other';
  clinical_context?: string;
}

export interface PatientIntakePayload {
  patient_id: string;
  age: number | null;
  sex: 'F' | 'M' | 'Other' | 'Unknown' | null;
  patient_description: string;
  clinical_notes: string;
  medical_history: string;
  reported_symptoms: string[];
  vital_signs: VitalSignsInput;
  image_references: ImageReference[];
}

export interface ToolExecutionRecord {
  tool_id: string;
  tool_name: string;
  status: 'success' | 'failed' | 'skipped';
  started_at: string;
  completed_at: string;
  input_summary: Record<string, unknown>;
  output_summary: Record<string, unknown>;
  error_message?: string | null;
}

export interface FollowUpQuestion {
  id: string;
  priority?: number;
  question: string;
  fields: string[];
  reason: string;
}

export interface AnsweredQuestion {
  id: string;
  question: string;
  why?: string;
  answer: string | Record<string, number>;
  parsed_vital_signs?: Record<string, number>;
  skipped: boolean;
  answered_by: string;
  timestamp: string;
}

export interface AgentObservation {
  vital_analysis_status?: 'completed' | 'partial' | 'failed' | null;
  symptoms?: string[];
  available_measurements?: Record<string, number>;
  missing_measurements?: string[];
  abnormal_observations?: string[];
  contradictions?: string[];
  protocols?: string[];
  available_images?: { image_type: string; clinical_context?: string | null }[];
  image_findings?: string[];
  safety_status?: string;
  questions_answered?: string[];
}

export interface AgentDecision {
  step: number;
  stage: string;
  mode: string;
  model?: string | null;
  planner_duration_ms?: number;
  observed: AgentObservation;
  considered: string[];
  chose: string;
  rationale: string;
}

export interface ReportVerification {
  supported: boolean;
  claims_checked: number;
  unsupported: string[];
  attempt: number;
}

export interface FollowUpAnswerPayload {
  answer?: string;
  vital_signs?: Record<string, number>;
  skip?: boolean;
  answered_by?: string;
}

export interface ClinicalTriageReport {
  report_id: string;
  patient_id: string;
  encounter_id: string;
  generated_at: string;
  prototype_notice: string;
  patient_summary: string;
  symptoms: string[];
  clinical_observations: string[];
  warning_signs: string[];
  missing_information: string[];
  conflicting_findings: string[];
  supporting_protocols: string[];
  image_findings_summary: string[];
  safety_status: SafetyStatus;
  proposed_priority: string;
  explanation: string;
  tool_failures: string[];
  validation_status: ValidationStatus;
  reviewer_decision?: Record<string, unknown> | null;
}

export interface EscalationAlert {
  alert_id: string;
  patient_id: string;
  encounter_id: string;
  alert_type: string;
  severity: 'CRITICAL' | 'HIGH' | 'MODERATE';
  evidence: string[];
  recipient_role: string;
  notification_status: string;
  timestamp: string;
  audit_reference: string;
  handoff?: {
    owner_id: string;
    owner_role: string;
    claimed_at: string;
    acknowledged_at: string | null;
    owned_by_you: boolean;
  };
}

export interface TriageCompletion {
  encounter_id: string;
  completed_by: string;
  completed_at: string;
}

export interface PatientHistory {
  patient_id: string;
  encounters: Array<Pick<TriageEncounterResult, 'encounter_id' | 'safety_status' | 'validation_status' | 'triage_completion'> & {
    created_at: string;
  }>;
}

export interface TriageEncounterResult {
  encounter_id: string;
  patient_id: string;
  agent_mode?: 'agent' | 'baseline';
  status?: 'awaiting_follow_up' | 'awaiting_human_validation' | 'validated' | 'planner_paused';
  planner_error?: string | null;
  safety_status: SafetyStatus;
  validation_status: ValidationStatus;
  escalation_triggered: boolean;
  escalation_records: EscalationAlert[];
  execution_plan: string[];
  tool_trace: ToolExecutionRecord[];
  triage_report: ClinicalTriageReport | null;
  observations?: AgentObservation | null;
  decision_trace?: AgentDecision[];
  pending_question?: FollowUpQuestion | null;
  answered_questions?: AnsweredQuestion[];
  verification?: ReportVerification | null;
  errors: string[];
  human_decision?: Record<string, unknown> | null;
  intake?: Record<string, unknown>;
  updated_at?: string;
  triage_completion?: TriageCompletion | null;
}

export interface ProgressEvent {
  type: 'stage' | 'thinking' | 'info' | 'result' | 'error';
  message: string;
  node?: string | null;
  status?: 'running' | 'done' | 'failed' | 'paused' | 'info';
  timestamp?: string;
  result?: TriageEncounterResult;
}

export interface HumanValidationPayload {
  action: 'Approve' | 'Modify' | 'Reject' | 'Request_additional_information';
  reviewer_id: string;
  reviewer_role: string;
  modified_priority?: string;
  additional_notes?: string;
  additional_vital_signs?: Record<string, number | null>;
}
