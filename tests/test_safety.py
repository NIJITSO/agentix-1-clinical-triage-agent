"""Unit tests for deterministic clinical guardrails, contradiction detection, and RBAC."""

from app.models.triage import SafetyStatus
from app.safety.audit import verify_clinical_role
from app.safety.clinical_guardrails import evaluate_clinical_guardrails
from app.safety.data_validation import detect_clinical_contradictions


def test_guardrails_trigger_urgent_escalation_on_low_spo2_independently_of_llm():
    res = evaluate_clinical_guardrails(
        symptoms=["Cough"],
        warning_signs=[],
        vital_signs={"oxygen_saturation": 89},
        age=42,
    )
    assert res.should_escalate is True
    assert res.safety_status == SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED
    assert "RED_FLAG_HYPOXEMIA" in res.triggered_rules


def test_guardrails_never_treat_missing_vitals_as_normal():
    res = evaluate_clinical_guardrails(
        symptoms=["Chest pain", "Difficulty breathing"],
        warning_signs=[],
        vital_signs={"heart_rate": None, "oxygen_saturation": None},
        age=58,
    )
    assert res.should_escalate is True
    assert "RED_FLAG_CHEST_PAIN_DYSPNEA" in res.triggered_rules


def test_contradiction_detection_flags_negated_fever_with_hyperthermia():
    conflicts = detect_clinical_contradictions(
        reported_symptoms=["Cough"],
        negated_symptoms=["Fever"],
        vital_abnormalities=["Elevated temperature / fever (39.1 C)"],
    )
    assert len(conflicts) == 1
    assert "fever" in conflicts[0].lower()


def test_rbac_validation_roles():
    assert verify_clinical_role("emergency_physician") is True
    assert verify_clinical_role("triage_nurse") is True
    assert verify_clinical_role("unverified_guest") is False
