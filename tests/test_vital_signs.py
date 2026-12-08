"""Unit tests for TOOL_02: Vital Signs Analyzer."""

from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer


def test_vital_signs_p001_detects_abnormalities_and_missing():
    output = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=58,
            heart_rate=115,
            oxygen_saturation=91,
            blood_pressure_systolic=None,
            blood_pressure_diastolic=None,
            body_temperature=None,
            respiratory_rate=None,
        )
    )

    assert output.validated_measurements["heart_rate"] == 115.0
    assert output.validated_measurements["oxygen_saturation"] == 91.0
    assert "Blood pressure" in output.missing_measurements
    assert "Temperature" in output.missing_measurements
    assert "Respiratory rate" in output.missing_measurements
    assert any("Elevated heart rate" in f for f in output.abnormal_findings)
    assert any("Low oxygen saturation" in f for f in output.abnormal_findings)
    assert any("hypoxemia" in a.lower() for a in output.safety_alerts)


def test_vital_signs_rejects_implausible_and_inverted_bp():
    output = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=30,
            heart_rate=500,  # implausible
            blood_pressure_systolic=90,
            blood_pressure_diastolic=110,  # diastolic >= systolic
            oxygen_saturation=98,
        )
    )

    assert "heart_rate" not in output.validated_measurements
    assert any("heart_rate" in err for err in output.invalid_measurements)
    assert any("diastolic" in err for err in output.invalid_measurements)


def test_pediatric_age_specific_thresholds():
    # HR 125 is normal for an infant (age 0), abnormal for adult (age 40)
    infant_out = run_vital_signs_analyzer(VitalSignsAnalyzerInput(age=0, heart_rate=125))
    adult_out = run_vital_signs_analyzer(VitalSignsAnalyzerInput(age=40, heart_rate=125))

    assert infant_out.abnormal_findings == []
    assert any("Elevated heart rate" in f for f in adult_out.abnormal_findings)
