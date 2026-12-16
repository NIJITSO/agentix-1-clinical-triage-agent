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


def test_guardrails_match_paraphrased_red_flags():
    """A red flag expressed in other words must still escalate."""
    cases = [
        (["pain in the chest", "hard to breathe"], "RED_FLAG_CHEST_PAIN_DYSPNEA"),
        (["crushing chest pressure", "gasping for air"], "RED_FLAG_CHEST_PAIN_DYSPNEA"),
        (["oppression thoracique", "difficulte a respirer"], "RED_FLAG_CHEST_PAIN_DYSPNEA"),
        (["douleur dans la poitrine", "essoufflement"], "RED_FLAG_CHEST_PAIN_DYSPNEA"),
        (["face drooping"], "RED_FLAG_NEUROLOGICAL_EMERGENCY"),
        (["slurring words"], "RED_FLAG_NEUROLOGICAL_EMERGENCY"),
        (["weakness on one side"], "RED_FLAG_NEUROLOGICAL_EMERGENCY"),
        (["paralysie faciale"], "RED_FLAG_NEUROLOGICAL_EMERGENCY"),
        (["convulsions"], "RED_FLAG_NEUROLOGICAL_EMERGENCY"),
    ]
    for symptoms, expected_rule in cases:
        result = evaluate_clinical_guardrails(
            symptoms=symptoms,
            warning_signs=[],
            vital_signs={},
        )
        assert result.should_escalate is True, symptoms
        assert expected_rule in result.triggered_rules, symptoms


def test_guardrails_ignore_denied_red_flags():
    """A denial must not raise a red flag."""
    result = evaluate_clinical_guardrails(
        symptoms=["no chest pain", "denies dyspnea", "pas de douleur thoracique"],
        warning_signs=[],
        vital_signs={},
    )
    assert result.should_escalate is False
    assert result.triggered_rules == []


def test_guardrails_match_chest_pain_variant_for_age_rule():
    result = evaluate_clinical_guardrails(
        symptoms=["chest discomfort"],
        warning_signs=[],
        vital_signs={},
        age=61,
    )
    assert "RED_FLAG_CHEST_PAIN_AGE_50_PLUS" in result.triggered_rules
