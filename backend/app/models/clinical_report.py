"""Domain model for the explainable triage clinical report."""

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field

from app.models.patient import utc_now
from app.models.triage import SafetyStatus, ValidationStatus


class ClinicalTriageReport(BaseModel):
    """TOOL_07 structured output and final human-reviewable triage summary."""

    report_id: str
    patient_id: str
    encounter_id: str
    generated_at: datetime = Field(default_factory=utc_now)
    prototype_notice: str = (
        "Clinical Decision-Support Prototype: Requires qualified healthcare professional validation."
    )
    patient_summary: str
    symptoms: list[str] = Field(default_factory=list)
    clinical_observations: list[str] = Field(default_factory=list)
    warning_signs: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_findings: list[str] = Field(default_factory=list)
    supporting_protocols: list[str] = Field(default_factory=list)
    image_findings_summary: list[str] = Field(default_factory=list)
    safety_status: SafetyStatus = SafetyStatus.ROUTINE
    proposed_priority: str = "requires_professional_assessment"
    explanation: str
    tool_failures: list[str] = Field(default_factory=list)
    validation_status: ValidationStatus = ValidationStatus.PENDING_HUMAN_REVIEW
    reviewer_decision: Optional[dict[str, Any]] = None
