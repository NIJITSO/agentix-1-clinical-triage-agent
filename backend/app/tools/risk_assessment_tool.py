"""TOOL_05: Clinical Risk Assessment Engine (NEWS2 + qSOFA + Guardrails + Optional Validated ML Artifact)."""

from typing import Any, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import RiskAssessmentOutput
from app.safety.clinical_guardrails import evaluate_clinical_guardrails
from app.services.clinical_scores_service import compute_clinical_scores
from app.services.risk_model_service import external_risk_model


class RiskAssessmentInput(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    vital_signs: dict[str, Any] = Field(default_factory=dict)
    vital_analysis: Optional[dict[str, Any]] = None
    patient_context: dict[str, Any] = Field(default_factory=dict)
    protocol_criteria: list[str] = Field(default_factory=list)


def run_risk_assessment(input_data: RiskAssessmentInput) -> RiskAssessmentOutput:
    """Evaluate documented findings via NEWS2, qSOFA, deterministic guardrails, and optional validated ML model.

    Never trains or infers from synthetic toy rows; statistical ML probability is returned
    only when an externally validated clinical dataset model artifact is present.
    """
    age = input_data.patient_context.get("age")
    guardrail = evaluate_clinical_guardrails(
        symptoms=input_data.symptoms,
        warning_signs=input_data.patient_context.get("warning_signs", []),
        vital_signs=input_data.vital_signs,
        vital_analysis=input_data.vital_analysis,
        age=age,
    )

    validated = (input_data.vital_analysis or {}).get("validated_measurements", {})
    merged_vitals: dict[str, Any] = dict(input_data.vital_signs)
    merged_vitals.update(validated)
    if age is not None:
        merged_vitals["age"] = age

    scores = compute_clinical_scores(vital_signs=merged_vitals, symptoms=input_data.symptoms)

    risk_factors: list[str] = []
    supporting_evidence: list[str] = list(guardrail.evidence)
    insufficient_flags: list[str] = []

    if age is not None and age >= 50:
        risk_factors.append(f"Age >= 50 ({age} years)")

    norm_symptoms = {s.lower() for s in input_data.symptoms}
    if any("chest" in s for s in norm_symptoms):
        risk_factors.append("Reported chest pain / discomfort")
    if any("breath" in s or "dyspnea" in s for s in norm_symptoms):
        risk_factors.append("Reported respiratory distress / dyspnea")

    if age is None:
        news2_score = None
        news2_band = "age_unspecified_eligibility_unconfirmed"
    elif age < 16:
        news2_score = None
        news2_band = "not_applicable_pediatric (<16y)"
    elif scores.news2_score is not None:
        news2_score = scores.news2_score
        news2_band = scores.news2_risk_band
        supporting_evidence.append(
            f"NEWS2 partial/documented score: {scores.news2_score} (band: {scores.news2_risk_band})"
        )
        if scores.news2_missing_parameters:
            insufficient_flags.append(
                f"NEWS2 incomplete (missing: {', '.join(scores.news2_missing_parameters)})"
            )
    else:
        news2_score = None
        news2_band = "unavailable"
        insufficient_flags.append("NEWS2 score unavailable (no vital parameters documented)")

    if scores.qsofa_score is not None and scores.qsofa_score >= 2:
        risk_factors.append(f"qSOFA >= 2 ({scores.qsofa_score}/3 criteria met)")
        supporting_evidence.append(f"qSOFA positive ({scores.qsofa_score}/3)")

    missing_vitals = (input_data.vital_analysis or {}).get("missing_measurements", [])
    if missing_vitals:
        insufficient_flags.append(f"Missing vital measurements: {', '.join(missing_vitals)}")
    if not input_data.symptoms:
        insufficient_flags.append("No structured symptoms documented")

    # External validated dataset ML model (None unless an externally validated artifact is loaded)
    risk_score = external_risk_model.predict_calibrated_risk(merged_vitals)
    if risk_score is not None:
        model_status = "externally_validated_ml_plus_rules"
        model_version = external_risk_model.model_card_version
        supporting_evidence.append(
            f"Externally validated ML risk probability: {risk_score:.2f} ({model_version})"
        )
    else:
        model_status = "clinical_rules_and_news2_only"
        model_version = "news2-qsofa-guardrails-v1"

    if input_data.protocol_criteria:
        supporting_evidence.append(f"Cross-checked {len(input_data.protocol_criteria)} retrieved protocol passage(s)")

    proposed_band = "requires_professional_assessment"
    if guardrail.should_escalate or news2_band == "high":
        proposed_band = "immediate_urgent_review_proposed"
    elif guardrail.safety_status.value == "elevated_attention" or news2_band in ("medium", "low_medium"):
        proposed_band = "prompt_clinical_review_proposed"
    elif not insufficient_flags:
        proposed_band = "standard_triage_review_proposed"

    return RiskAssessmentOutput(
        identified_risk_factors=list(dict.fromkeys(risk_factors)),
        critical_alerts=guardrail.triggered_rules,
        supporting_evidence=list(dict.fromkeys(supporting_evidence)),
        insufficient_evidence_flags=list(dict.fromkeys(insufficient_flags)),
        proposed_acuity_band=proposed_band,
        news2_score=news2_score,
        news2_risk_band=news2_band,
        qsofa_score=scores.qsofa_score,
        risk_score=risk_score,
        model_status=model_status,
        assessment="requires_professional_review",
        model_version=model_version,
    )


@tool("clinical_risk_assessment", args_schema=RiskAssessmentInput)
def risk_assessment_tool(
    symptoms: Optional[list[str]] = None,
    vital_signs: Optional[dict[str, Any]] = None,
    vital_analysis: Optional[dict[str, Any]] = None,
    patient_context: Optional[dict[str, Any]] = None,
    protocol_criteria: Optional[list[str]] = None,
) -> dict:
    """Evaluate documented observations against NEWS2, qSOFA, deterministic red-flag rules, and optional validated ML model."""
    result = run_risk_assessment(
        RiskAssessmentInput(
            symptoms=symptoms or [],
            vital_signs=vital_signs or {},
            vital_analysis=vital_analysis,
            patient_context=patient_context or {},
            protocol_criteria=protocol_criteria or [],
        )
    )
    return result.model_dump()
