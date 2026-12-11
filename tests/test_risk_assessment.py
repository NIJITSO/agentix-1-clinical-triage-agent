"""Unit tests for TOOL_05: Clinical Risk Assessment Engine (NEWS2, qSOFA, Guardrails, External ML Loader)."""

from app.tools.risk_assessment_tool import RiskAssessmentInput, run_risk_assessment


def test_risk_assessment_flags_critical_chest_pain_hypoxemia_with_news2():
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
    # NEWS2: HR 115 (+2) + SpO2 91 (+3) = 5 (medium band even before BP/RR/Temp)
    assert out.news2_score == 5
    assert out.news2_risk_band == "medium"
    assert out.model_status == "clinical_rules_and_news2_only"
    assert out.risk_score is None
    assert any("NEWS2 incomplete" in f for f in out.insufficient_evidence_flags)
    assert any("Missing vital measurements" in f for f in out.insufficient_evidence_flags)


def test_risk_assessment_skips_news2_when_all_vitals_missing():
    out = run_risk_assessment(
        RiskAssessmentInput(
            symptoms=["Headache"],
            vital_signs={},
            vital_analysis={"validated_measurements": {}, "missing_measurements": ["Heart rate", "Oxygen saturation"]},
            patient_context={"age": 30},
        )
    )

    assert out.news2_score is None
    assert out.news2_risk_band == "unavailable"
    assert out.risk_score is None
    assert any("NEWS2 score unavailable" in flag for flag in out.insufficient_evidence_flags)


def test_qsofa_positive_when_rr_and_sbp_meet_criteria():
    out = run_risk_assessment(
        RiskAssessmentInput(
            symptoms=["Fever"],
            vital_signs={
                "respiratory_rate": 24,
                "blood_pressure_systolic": 92,
                "heart_rate": 108,
                "oxygen_saturation": 96,
                "body_temperature": 39.0,
            },
            patient_context={"age": 65},
        )
    )

    assert out.qsofa_score == 2
    assert any("qSOFA >= 2" in rf for rf in out.identified_risk_factors)
