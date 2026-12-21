"""Domain models for triage tool contracts, tracing, and human validation."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.patient import utc_now


class ValidationStatus(str, Enum):
    PENDING_HUMAN_REVIEW = "pending_human_review"
    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"
    ADDITIONAL_INFO_REQUESTED = "additional_info_requested"


FINAL_VALIDATION_STATUSES = frozenset({ValidationStatus.APPROVED, ValidationStatus.MODIFIED, ValidationStatus.REJECTED})


class TriageCompletion(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    encounter_id: str
    completed_by: str
    completed_at: datetime

    @field_validator("completed_at")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


class SafetyStatus(str, Enum):
    ROUTINE = "routine"
    ELEVATED_ATTENTION = "elevated_attention"
    URGENT_HUMAN_ASSESSMENT_REQUIRED = "urgent_human_assessment_required"


class ToolExecutionRecord(BaseModel):
    """Structured audit record for each tool call made by the orchestrator."""

    tool_id: str
    tool_name: str
    status: Literal["success", "failed", "skipped"]
    started_at: datetime
    completed_at: datetime
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None


class ModelExecutionStatus(BaseModel):
    """Explicit separation of model configuration, dependencies, weights, loading, inference, and validation."""

    model_identifier: Optional[str] = None
    model_configured: bool = False
    dependencies_installed: bool = False
    weights_available: bool = False
    model_loaded: bool = False
    device: str = "cpu"
    inference_status: Literal["completed", "unavailable", "failed", "disabled"] = "disabled"
    inference_duration_ms: Optional[float] = None
    load_duration_ms: Optional[float] = None
    model_labels: list[str] = Field(default_factory=list)
    clinical_validation_status: str = "not_clinically_validated"
    fallback_reason: Optional[str] = None


class NormalizedClinicalEntity(BaseModel):
    """Structured Clinical NER span mapped to standard medical terminologies."""

    surface_text: str
    canonical_term: str
    preferred_display: Optional[str] = None
    entity_type: Literal["SYMPTOM", "CONDITION", "MEDICATION", "ALLERGY", "ANATOMY"]
    terminology_system: Literal["SNOMED-CT", "ICD-10-CM", "RxNorm", "UNMAPPED"]
    concept_code: Optional[str] = None
    terminology_version: Optional[str] = None
    mapping_method: Literal["exact_terminology_lookup", "llm_normalized_lookup", "unmapped"] = "exact_terminology_lookup"
    mapping_confidence: float = 0.0
    mapping_status: Literal["mapped", "unmapped"] = "mapped"
    negated: bool = False
    uncertain: bool = False
    temporal_status: Literal["current", "historical", "resolved", "unknown"] = "unknown"
    recurrent: bool = False
    severity: Optional[str] = None
    confidence: float = 0.0
    start_char: Optional[int] = None
    end_char: Optional[int] = None


class NLPExtractionOutput(BaseModel):
    """TOOL_01 structured output."""

    symptoms: list[str] = Field(default_factory=list)
    negated_symptoms: list[str] = Field(default_factory=list)
    resolved_symptoms: list[str] = Field(default_factory=list)
    recurrent_symptoms: list[str] = Field(default_factory=list)
    anatomical_locations: list[str] = Field(default_factory=list)
    medical_history: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    tests: list[str] = Field(default_factory=list)
    symptom_onset: Optional[str] = None
    symptom_duration: Optional[str] = None
    warning_signs: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    uncertainty_markers: list[str] = Field(default_factory=list)
    normalized_entities: list[NormalizedClinicalEntity] = Field(default_factory=list)
    terminology_codes: dict[str, list[str]] = Field(default_factory=dict)
    confidence: Optional[float] = None
    confidence_note: str = "heuristic_extraction_confidence_not_clinical_probability"
    requires_human_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    model_status: ModelExecutionStatus = Field(default_factory=ModelExecutionStatus)
    extraction_method: str = "structured_hybrid"


class UnitConversionRecord(BaseModel):
    field: str
    original_value: float
    original_unit: str
    normalized_value: float
    normalized_unit: str
    conversion_applied: bool


class VitalTrendFinding(BaseModel):
    trend_type: str
    baseline_value: float
    latest_value: float
    change: float
    time_interval: str
    severity: Literal["CRITICAL", "HIGH", "MODERATE", "INFO"]
    triggered_rule: str
    requires_human_review: bool = False


class VitalSignsAnalysisOutput(BaseModel):
    """TOOL_02 structured output."""

    validated_measurements: dict[str, Any] = Field(default_factory=dict)
    missing_measurements: list[str] = Field(default_factory=list)
    invalid_measurements: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    abnormal_findings: list[str] = Field(default_factory=list)
    safety_alerts: list[str] = Field(default_factory=list)
    unit_conversions: list[str] = Field(default_factory=list)
    unit_conversion_records: list[UnitConversionRecord] = Field(default_factory=list)
    age_group: str = "unspecified"
    threshold_source_version: str = "PALS-2020 / RCP-NEWS2-2017"
    requires_obstetric_review: bool = False
    gestational_age_weeks: Optional[int] = None
    news2_applicable: bool = False
    news2_spec_version: str = "RCP-NEWS2-2017"
    news2_spo2_scale: Optional[int] = None
    news2_component_scores: dict[str, int] = Field(default_factory=dict)
    news2_score: Optional[int] = None
    news2_risk_band: str = "unavailable"
    news2_escalation_guidance: Optional[str] = None
    trend_findings: list[str] = Field(default_factory=list)
    structured_trends: list[VitalTrendFinding] = Field(default_factory=list)
    trend_alerts: list[str] = Field(default_factory=list)
    analysis_status: Literal["completed", "partial", "failed"] = "completed"


class MedicalImageAnalysisOutput(BaseModel):
    """TOOL_03 optional structured output."""

    image_type: Optional[str] = None
    selected_pipeline: Optional[str] = None
    model_backend: str = "preprocessing_only"
    model_status: ModelExecutionStatus = Field(default_factory=ModelExecutionStatus)
    dicom_metadata: dict[str, Any] = Field(default_factory=dict)
    preprocessing_summary: dict[str, Any] = Field(default_factory=dict)
    ct_windowing: Optional[dict[str, Any]] = None
    mri_metadata: Optional[dict[str, Any]] = None
    abnormality_predictions: list[dict[str, Any]] = Field(default_factory=list)
    candidate_findings: list[str] = Field(default_factory=list)
    heatmap_available: bool = False
    grad_cam_available: bool = False
    heatmap_base64: Optional[str] = None
    segmentation_status: str = "unavailable"
    model_confidence: Optional[float] = None
    requires_radiologist_review: bool = True
    pacs_study_uid: Optional[str] = None
    limitations: list[str] = Field(default_factory=list)
    analysis_status: Literal["completed", "skipped", "failed"] = "completed"
    preliminary_notice: str = (
        "Image findings are preliminary and must be interpreted by qualified medical professionals."
    )


class RetrievedProtocol(BaseModel):
    """Metadata and passage for an approved clinical protocol document."""

    document_id: str
    title: str
    category: str
    approval_status: Literal["approved_protocol", "reference_guideline", "pending_review"]
    version: str
    effective_date: str
    passage: str
    relevance_score: float


class KnowledgeRetrievalOutput(BaseModel):
    """TOOL_04 structured output."""

    retrieved_documents: list[RetrievedProtocol] = Field(default_factory=list)
    relevant_passages: list[str] = Field(default_factory=list)
    protocol_references: list[str] = Field(default_factory=list)
    retrieval_confidence: Optional[float] = None
    retrieval_method: str = "hybrid_bm25_biomedical_embeddings"


class RiskAssessmentOutput(BaseModel):
    """TOOL_05 structured output."""

    identified_risk_factors: list[str] = Field(default_factory=list)
    critical_alerts: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    insufficient_evidence_flags: list[str] = Field(default_factory=list)
    proposed_acuity_band: str = "requires_professional_assessment"
    news2_score: Optional[int] = None
    news2_risk_band: str = "unavailable"
    qsofa_score: Optional[int] = None
    risk_score: Optional[float] = None
    model_status: str = "clinical_rules_and_news2_only"
    assessment: Literal["requires_professional_review"] = "requires_professional_review"
    model_version: str = "news2-qsofa-guardrails-v1"
    rule_set_version: str = "ed-redflags-v1.0"


class EscalationOutput(BaseModel):
    """TOOL_08 structured output."""

    alert_id: str
    alert_type: str
    severity: Literal["CRITICAL", "HIGH", "MODERATE"]
    evidence: list[str] = Field(default_factory=list)
    recipient_role: str = "authorized_clinical_staff"
    notification_status: Literal["dispatched", "pending", "failed"] = "dispatched"
    timestamp: datetime = Field(default_factory=utc_now)
    audit_reference: str


class FollowUpAnswer(BaseModel):
    """Clinician answer to an agent follow-up question."""

    answer: Optional[str] = None
    vital_signs: Optional[dict[str, Any]] = None
    skip: bool = False
    answered_by: str = "triage_nurse"
    answered_at: datetime = Field(default_factory=utc_now)


class HumanValidationAction(BaseModel):
    """Clinician review submission for HITL checkpoint."""

    action: Literal["Approve", "Modify", "Reject", "Request_additional_information"]
    # Ignored when a verified clinician token is present. The server always
    # overwrites these fields with the identity from the token.
    reviewer_id: str = Field(default="")
    reviewer_role: str = Field(default="")
    modified_priority: Optional[str] = None
    additional_notes: Optional[str] = None
    additional_vital_signs: Optional[dict[str, Any]] = None
    decided_at: datetime = Field(default_factory=utc_now)
