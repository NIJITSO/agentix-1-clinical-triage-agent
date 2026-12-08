"""Deterministic clinical guardrails that operate independently of LLM reasoning."""

from dataclasses import dataclass
from typing import Any, Optional

from app.models.triage import SafetyStatus


@dataclass
class GuardrailEvaluation:
    """Result of evaluating deterministic red-flag escalation rules."""

    should_escalate: bool
    safety_status: SafetyStatus
    alert_type: Optional[str]
    severity: str
    triggered_rules: list[str]
    evidence: list[str]


def _normalize_symptoms(symptoms: list[str]) -> set[str]:
    return {s.strip().lower() for s in symptoms if isinstance(s, str) and s.strip()}


def _has_any_keyword(normalized_items: set[str], keywords: tuple[str, ...]) -> bool:
    for item in normalized_items:
        for kw in keywords:
            if kw in item:
                return True
    return False


def evaluate_clinical_guardrails(
    *,
    symptoms: list[str],
    warning_signs: list[str],
    vital_signs: dict[str, Any],
    vital_analysis: Optional[dict[str, Any]] = None,
    age: Optional[int] = None,
) -> GuardrailEvaluation:
    """Evaluate deterministic red-flag clinical rules.

    Critical escalation never relies solely on LLM reasoning and never treats
    missing (None) measurements as normal.
    """
    triggered_rules: list[str] = []
    evidence: list[str] = []

    norm_symptoms = _normalize_symptoms(symptoms)
    norm_warnings = _normalize_symptoms(warning_signs)
    combined_text = norm_symptoms | norm_warnings

    # Vital sign extraction (validated measurements preferred, fallback to raw non-None)
    validated = (vital_analysis or {}).get("validated_measurements", {})
    spo2 = validated.get("oxygen_saturation", vital_signs.get("oxygen_saturation"))
    hr = validated.get("heart_rate", vital_signs.get("heart_rate"))
    sbp = validated.get("blood_pressure_systolic", vital_signs.get("blood_pressure_systolic"))
    rr = validated.get("respiratory_rate", vital_signs.get("respiratory_rate"))
    temp = validated.get("body_temperature", vital_signs.get("body_temperature"))

    # Rule 1: Severe or clinically concerning hypoxemia
    if isinstance(spo2, (int, float)) and spo2 <= 92:
        triggered_rules.append("RED_FLAG_HYPOXEMIA")
        evidence.append(f"Low oxygen saturation (SpO2={spo2}% <= 92%)")

    # Rule 2: Cardiopulmonary red-flag symptom combination
    has_chest_pain = _has_any_keyword(combined_text, ("chest pain", "chest tightness", "angina"))
    has_dyspnea = _has_any_keyword(
        combined_text, ("difficulty breathing", "shortness of breath", "dyspnea", "breathless")
    )
    if has_chest_pain and has_dyspnea:
        triggered_rules.append("RED_FLAG_CHEST_PAIN_DYSPNEA")
        evidence.append("Concurrent chest pain and difficulty breathing reported")
    elif has_chest_pain and age is not None and age >= 50:
        triggered_rules.append("RED_FLAG_CHEST_PAIN_AGE_50_PLUS")
        evidence.append(f"Chest pain in patient aged {age}")

    # Rule 3: Severe tachycardia or bradycardia
    if isinstance(hr, (int, float)):
        if hr >= 130:
            triggered_rules.append("RED_FLAG_SEVERE_TACHYCARDIA")
            evidence.append(f"Severe tachycardia (HR={hr} bpm >= 130)")
        elif hr <= 40:
            triggered_rules.append("RED_FLAG_SEVERE_BRADYCARDIA")
            evidence.append(f"Severe bradycardia (HR={hr} bpm <= 40)")
        elif hr > 100 and (has_chest_pain or has_dyspnea):
            triggered_rules.append("RED_FLAG_TACHYCARDIA_WITH_CARDIOPULMONARY_SYMPTOMS")
            evidence.append(f"Elevated heart rate (HR={hr} bpm) with cardiopulmonary symptoms")

    # Rule 4: Hypotension
    if isinstance(sbp, (int, float)) and sbp < 90:
        triggered_rules.append("RED_FLAG_HYPOTENSION")
        evidence.append(f"Hypotension (Systolic BP={sbp} mmHg < 90)")

    # Rule 5: Respiratory rate extremity
    if isinstance(rr, (int, float)) and (rr >= 28 or rr <= 8):
        triggered_rules.append("RED_FLAG_ABNORMAL_RESPIRATORY_RATE")
        evidence.append(f"Critical respiratory rate (RR={rr} breaths/min)")

    # Rule 6: Acute neurological warning keywords
    if _has_any_keyword(
        combined_text,
        ("facial droop", "slurred speech", "unresponsive", "seizure", "sudden weakness", "altered mental status"),
    ):
        triggered_rules.append("RED_FLAG_NEUROLOGICAL_EMERGENCY")
        evidence.append("Acute neurological warning sign reported")

    # Rule 7: Elevated attention non-critical abnormalities
    elevated_findings: list[str] = []
    if isinstance(temp, (int, float)) and (temp >= 38.5 or temp <= 35.5):
        elevated_findings.append(f"Abnormal body temperature ({temp} C)")
    if isinstance(hr, (int, float)) and 100 < hr < 130 and not triggered_rules:
        elevated_findings.append(f"Elevated heart rate ({hr} bpm)")
    if isinstance(spo2, (int, float)) and 92 < spo2 < 95:
        elevated_findings.append(f"Borderline oxygen saturation (SpO2={spo2}%)")

    if triggered_rules:
        return GuardrailEvaluation(
            should_escalate=True,
            safety_status=SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED,
            alert_type=triggered_rules[0],
            severity="CRITICAL",
            triggered_rules=triggered_rules,
            evidence=evidence,
        )

    if elevated_findings or (vital_analysis or {}).get("abnormal_findings"):
        return GuardrailEvaluation(
            should_escalate=False,
            safety_status=SafetyStatus.ELEVATED_ATTENTION,
            alert_type=None,
            severity="HIGH" if elevated_findings else "MODERATE",
            triggered_rules=[],
            evidence=elevated_findings or list((vital_analysis or {}).get("abnormal_findings", [])),
        )

    return GuardrailEvaluation(
        should_escalate=False,
        safety_status=SafetyStatus.ROUTINE,
        alert_type=None,
        severity="MODERATE",
        triggered_rules=[],
        evidence=[],
    )
