"""TOOL_07: Explainable Triage Report Generator."""

from typing import Any, Optional
from uuid import uuid4

from jinja2 import Template
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.clinical_report import ClinicalTriageReport
from app.models.triage import SafetyStatus, ValidationStatus
from app.services.llm_service import llm_service


class ReportGeneratorInput(BaseModel):
    patient_id: str
    encounter_id: str
    patient_information: dict[str, Any] = Field(default_factory=dict)
    extracted_symptoms: dict[str, Any] = Field(default_factory=dict)
    vital_sign_analysis: dict[str, Any] = Field(default_factory=dict)
    image_findings: dict[str, Any] = Field(default_factory=dict)
    retrieved_protocols: list[str] = Field(default_factory=list)
    risk_assessment: dict[str, Any] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_findings: list[str] = Field(default_factory=list)
    safety_status: SafetyStatus = SafetyStatus.ROUTINE
    tool_failures: list[str] = Field(default_factory=list)
    force_deterministic_explanation: bool = False


SUMMARY_TEMPLATE = Template(
    "Patient {{ patient_id }}{% if age is not none %} (Age: {{ age }}){% endif %} "
    "presented with {{ symptoms_text }}. "
    "{% if observations_text %}Key observations: {{ observations_text }}. {% endif %}"
    "{% if missing_text %}Missing measurements/information: {{ missing_text }}.{% endif %}"
)


async def run_report_generator(input_data: ReportGeneratorInput) -> ClinicalTriageReport:
    """Assemble a verified, explainable clinical triage report pending human validation."""
    symptoms: list[str] = list(
        dict.fromkeys(
            (input_data.extracted_symptoms.get("symptoms") or [])
            + (input_data.patient_information.get("reported_symptoms") or [])
        )
    )
    observations: list[str] = list(
        dict.fromkeys(input_data.vital_sign_analysis.get("abnormal_findings") or [])
    )
    warning_signs: list[str] = list(
        dict.fromkeys(
            (input_data.extracted_symptoms.get("warning_signs") or [])
            + (input_data.vital_sign_analysis.get("safety_alerts") or [])
            + (input_data.risk_assessment.get("critical_alerts") or [])
        )
    )
    missing_info: list[str] = list(
        dict.fromkeys(
            (input_data.vital_sign_analysis.get("missing_measurements") or [])
            + (input_data.extracted_symptoms.get("missing_information") or [])
            + input_data.missing_information
        )
    )
    image_summary: list[str] = list(input_data.image_findings.get("candidate_findings") or [])
    if input_data.image_findings.get("limitations"):
        image_summary.extend(input_data.image_findings["limitations"])

    age = input_data.patient_information.get("age")
    patient_summary = SUMMARY_TEMPLATE.render(
        patient_id=input_data.patient_id,
        age=age,
        symptoms_text=", ".join(symptoms) if symptoms else "no structured symptoms extracted",
        observations_text="; ".join(observations),
        missing_text=", ".join(missing_info),
    ).strip()

    verified_context = {
        "symptoms": symptoms,
        "clinical_observations": observations,
        "warning_signs": warning_signs,
        "missing_information": missing_info,
        "supporting_protocols": input_data.retrieved_protocols,
        "safety_status": input_data.safety_status.value,
    }
    # A failed verification retry uses the template, which is built only from tool output
    explanation = (
        llm_service.deterministic_explanation(verified_context)
        if input_data.force_deterministic_explanation
        else await llm_service.synthesize_explanation(verified_context=verified_context)
    )

    proposed_priority = (
        input_data.risk_assessment.get("proposed_acuity_band")
        or "requires_professional_assessment"
    )
    if input_data.safety_status == SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED:
        proposed_priority = "requires_professional_assessment"

    return ClinicalTriageReport(
        report_id=f"RPT-{uuid4().hex[:10].upper()}",
        patient_id=input_data.patient_id,
        encounter_id=input_data.encounter_id,
        patient_summary=patient_summary,
        symptoms=symptoms,
        clinical_observations=observations,
        warning_signs=warning_signs,
        missing_information=missing_info,
        conflicting_findings=list(dict.fromkeys(input_data.conflicting_findings)),
        supporting_protocols=list(dict.fromkeys(input_data.retrieved_protocols)),
        image_findings_summary=image_summary,
        safety_status=input_data.safety_status,
        proposed_priority=proposed_priority,
        explanation=explanation,
        tool_failures=list(input_data.tool_failures),
        validation_status=ValidationStatus.PENDING_HUMAN_REVIEW,
    )


@tool("triage_report_generator", args_schema=ReportGeneratorInput)
async def report_generator_tool(
    patient_id: str,
    encounter_id: str,
    patient_information: Optional[dict[str, Any]] = None,
    extracted_symptoms: Optional[dict[str, Any]] = None,
    vital_sign_analysis: Optional[dict[str, Any]] = None,
    image_findings: Optional[dict[str, Any]] = None,
    retrieved_protocols: Optional[list[str]] = None,
    risk_assessment: Optional[dict[str, Any]] = None,
    missing_information: Optional[list[str]] = None,
    conflicting_findings: Optional[list[str]] = None,
    safety_status: SafetyStatus = SafetyStatus.ROUTINE,
    tool_failures: Optional[list[str]] = None,
    force_deterministic_explanation: bool = False,
) -> dict:
    """Combine verified tool outputs into a structured, explainable triage report awaiting human approval."""
    report = await run_report_generator(
        ReportGeneratorInput(
            patient_id=patient_id,
            encounter_id=encounter_id,
            patient_information=patient_information or {},
            extracted_symptoms=extracted_symptoms or {},
            vital_sign_analysis=vital_sign_analysis or {},
            image_findings=image_findings or {},
            retrieved_protocols=retrieved_protocols or [],
            risk_assessment=risk_assessment or {},
            missing_information=missing_information or [],
            conflicting_findings=conflicting_findings or [],
            safety_status=safety_status,
            tool_failures=tool_failures or [],
            force_deterministic_explanation=force_deterministic_explanation,
        )
    )
    return report.model_dump()
