"""Unit tests for TOOL_05: Clinical Risk Assessment Engine."""

from app.tools.risk_assessment_tool import RiskAssessmentInput, run_risk_assessment


def test_risk_assessment_flags_critical_chest_pain_hypoxemia():
    out = run_risk_assessment(
        RiskAssessmentInput(
            symptoms=["Chest pain", "Difficulty breathing"],
            vital_signs={"heart_rate": 115, "oxygen_saturation": 91},
            vital_analysis={
                "validated_measurements": {"heart_rate": 115.0, "oxygen_saturation": 91.0},
                "missing_measurements": ["Blood pressure", "Temperature", "Respiratory rate"],
            },
            patient_context={"age": 58, "warning_signs": ["Chest pain"]},
            protocol_criteria=["Chest pain with hypoxemia requires immediate bedside evaluation."],
        )
    )

    assert out.assessment == "requires_professional_review"
    assert "RED_FLAG_HYPOXEMIA" in out.critical_alerts
    assert "RED_FLAG_CHEST_PAIN_DYSPNEA" in out.critical_alerts
    assert out.risk_score is not None and out.risk_score > 0.5
    assert any("Missing vital measurements" in f for f in out.insufficient_evidence_flags)


def test_risk_assessment_skips_statistical_model_when_vitals_missing():
    out = run_risk_assessment(
        RiskAssessmentInput(
            symptoms=["Headache"],
            vital_signs={},
            vital_analysis={"validated_measurements": {}, "missing_measurements": ["Heart rate", "Oxygen saturation"]},
            patient_context={"age": 30},
        )
    )

    assert out.risk_score is None
    assert any("skipped due to incomplete core vitals" in flag for flag in out.insufficient_evidence_flags)
