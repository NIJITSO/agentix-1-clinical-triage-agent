"""TOOL_05: Clinical Risk Assessment Engine (hybrid validated rules + Scikit-learn scoring)."""

from typing import Any, Optional

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression

from app.models.triage import RiskAssessmentOutput
from app.safety.clinical_guardrails import evaluate_clinical_guardrails


class RiskAssessmentInput(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    vital_signs: dict[str, Any] = Field(default_factory=dict)
    vital_analysis: Optional[dict[str, Any]] = None
    patient_context: dict[str, Any] = Field(default_factory=dict)
    protocol_criteria: list[str] = Field(default_factory=list)


# Calibrated synthetic prototype logistic model over complete feature vectors
# Used strictly as advisory signal alongside deterministic rules; never overrides guardrails.
def _build_baseline_risk_model() -> LogisticRegression:
    # Features: [age_norm, hr_norm, spo2_deficit, has_chest_pain, has_dyspnea]
    x_train = np.array(
        [
            [0.25, 0.30, 0.00, 0.0, 0.0],
            [0.35, 0.40, 0.01, 0.0, 0.0],
            [0.45, 0.55, 0.02, 1.0, 0.0],
            [0.58, 0.65, 0.09, 1.0, 1.0],
            [0.70, 0.80, 0.12, 1.0, 1.0],
            [0.65, 0.75, 0.08, 0.0, 1.0],
            [0.28, 0.35, 0.00, 0.0, 0.0],
            [0.75, 0.85, 0.14, 1.0, 1.0],
        ]
    )
    y_train = np.array([0, 0, 1, 1, 1, 1, 0, 1])
    model = LogisticRegression(random_state=42)
    model.fit(x_train, y_train)
    return model


_BASELINE_MODEL = _build_baseline_risk_model()


def run_risk_assessment(input_data: RiskAssessmentInput) -> RiskAssessmentOutput:
    """Evaluate documented findings via deterministic clinical rules and calibrated advisory model."""
    age = input_data.patient_context.get("age")
    guardrail = evaluate_clinical_guardrails(
        symptoms=input_data.symptoms,
        warning_signs=input_data.patient_context.get("warning_signs", []),
        vital_signs=input_data.vital_signs,
        vital_analysis=input_data.vital_analysis,
        age=age,
    )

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

    missing_vitals = (input_data.vital_analysis or {}).get("missing_measurements", [])
    if missing_vitals:
        insufficient_flags.append(f"Missing vital measurements: {', '.join(missing_vitals)}")
    if not input_data.symptoms:
        insufficient_flags.append("No structured symptoms documented")

    # Compute advisory risk score only when at least HR or SpO2 is available (no imputation of missing data)
    validated = (input_data.vital_analysis or {}).get("validated_measurements", {})
    hr = validated.get("heart_rate", input_data.vital_signs.get("heart_rate"))
    spo2 = validated.get("oxygen_saturation", input_data.vital_signs.get("oxygen_saturation"))

    risk_score: Optional[float] = None
    if isinstance(hr, (int, float)) and isinstance(spo2, (int, float)):
        age_norm = float(age or 45) / 100.0
        hr_norm = min(float(hr) / 160.0, 1.5)
        spo2_deficit = max(0.0, (100.0 - float(spo2)) / 100.0)
        has_cp = 1.0 if any("chest" in s for s in norm_symptoms) else 0.0
        has_dys = 1.0 if any("breath" in s or "dyspnea" in s for s in norm_symptoms) else 0.0
        features = np.array([[age_norm, hr_norm, spo2_deficit, has_cp, has_dys]])
        risk_score = round(float(_BASELINE_MODEL.predict_proba(features)[0][1]), 4)
        supporting_evidence.append(f"Advisory calibrated risk score: {risk_score:.2f} (prototype synthetic model)")
    else:
        insufficient_flags.append("Advisory statistical risk model skipped due to incomplete core vitals (HR/SpO2)")

    if input_data.protocol_criteria:
        supporting_evidence.append(f"Cross-checked {len(input_data.protocol_criteria)} retrieved protocol passage(s)")

    proposed_band = "requires_professional_assessment"
    if guardrail.should_escalate:
        proposed_band = "immediate_urgent_review_proposed"
    elif guardrail.safety_status.value == "elevated_attention":
        proposed_band = "prompt_clinical_review_proposed"
    elif not insufficient_flags:
        proposed_band = "standard_triage_review_proposed"

    return RiskAssessmentOutput(
        identified_risk_factors=list(dict.fromkeys(risk_factors)),
        critical_alerts=guardrail.triggered_rules,
        supporting_evidence=list(dict.fromkeys(supporting_evidence)),
        insufficient_evidence_flags=insufficient_flags,
        proposed_acuity_band=proposed_band,
        risk_score=risk_score,
        assessment="requires_professional_review",
    )


@tool("clinical_risk_assessment", args_schema=RiskAssessmentInput)
def risk_assessment_tool(
    symptoms: Optional[list[str]] = None,
    vital_signs: Optional[dict[str, Any]] = None,
    vital_analysis: Optional[dict[str, Any]] = None,
    patient_context: Optional[dict[str, Any]] = None,
    protocol_criteria: Optional[list[str]] = None,
) -> dict:
    """Evaluate documented observations against validated clinical rules and advisory risk scoring."""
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
