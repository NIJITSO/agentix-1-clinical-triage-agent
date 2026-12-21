"""LangGraph TriageState schema with provenance, tracing, and HITL state."""

from datetime import datetime
from operator import add
from typing import Annotated, Any, Literal, Optional
from typing_extensions import TypedDict

from app.models.triage import SafetyStatus, ToolExecutionRecord, ValidationStatus


def _keep_latest(existing: Any, new: Any) -> Any:
    return new


class TriageState(TypedDict):
    # Encounter metadata
    patient_id: str
    encounter_id: str
    encounter_started_at: datetime
    source: str
    submitted_by_role: str

    # Raw multimodal inputs
    age: Optional[int]
    sex: Optional[str]
    raw_patient_description: Optional[str]
    raw_clinical_notes: Optional[str]
    raw_medical_history: Optional[str]
    reported_symptoms: list[str]
    raw_vital_signs: dict[str, Any]
    image_references: list[dict[str, Any]]
    original_intake: dict[str, Any]

    # Tool outputs
    patient_record: Optional[dict[str, Any]]
    extracted_nlp: Optional[dict[str, Any]]
    vital_signs_analysis: Optional[dict[str, Any]]
    image_analysis: Optional[dict[str, Any]]
    retrieved_protocols: Optional[dict[str, Any]]
    risk_assessment: Optional[dict[str, Any]]

    # Cross-cutting clinical tracking
    missing_information: list[str]
    warning_signs: list[str]
    conflicting_findings: list[str]
    safety_status: SafetyStatus
    escalation_triggered: bool
    escalated_rule_ids: list[str]
    escalation_records: Annotated[list[dict[str, Any]], add]
    vitals_fingerprint: Optional[str]

    # Agent observations & decisions
    agent_mode: Literal["agent", "baseline"]
    observations: Optional[dict[str, Any]]
    decision_trace: Annotated[list[dict[str, Any]], add]
    pending_question: Optional[dict[str, Any]]
    answered_questions: Annotated[list[dict[str, Any]], add]
    questions_asked: int
    max_follow_up_questions: int
    rag_search_count: int
    rag_query_override: Optional[str]

    # Report verification
    verification: Optional[dict[str, Any]]
    verification_attempts: int

    # Orchestration & planning
    execution_plan: Annotated[list[str], add]
    next_action: Optional[str]
    planner_error: Optional[str]
    iteration_count: int
    max_iterations: int

    # Report & HITL
    triage_report: Optional[dict[str, Any]]
    validation_status: ValidationStatus
    human_decision: Optional[dict[str, Any]]

    # Observability & error handling
    tool_trace: Annotated[list[ToolExecutionRecord], add]
    errors: Annotated[list[str], add]
